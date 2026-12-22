"""Weight-shift flip correction: the controller core (no ROS). Used by flip_controller.py (ROS 2 / Gazebo) and by
tools/mc_control.py (MuJoCo tuning).

Idea. In the air nothing can twist the board, so its angular momentum L (world frame) is fixed. The weights only
change the inertia I(u), and so how fast the board turns: w = I(u)^-1 R^T L. Given the catch time, we can
therefore PREDICT the board's attitude at the catch for any plan of weight positions, by integrating this
torque-free motion forward. The controller picks the two pair positions u = (u_roll, u_yaw) whose predicted
attitude at the catch is closest to "flat, nose forward" (one Gauss-Newton step every control tick, so the plan is
refined continuously as new gyro data comes in: a receding-horizon / model-predictive controller). The motors then
track those positions (their own PID loop in ros2_control).

Pieces:
  InertiaMap      I(u_roll, u_yaw) from config/inertia_map.yaml (tools/inertia_map.py, from the URDF)
  Predictor       torque-free attitude prediction, many weight plans at once (numpy)
  FlipCorrector   the controller: momentum estimate + Gauss-Newton on the predicted landing error
  PhaseDetector   ready / air / flick / free / catch from the IMU alone (from trick_analysis.py)
  AttitudeEstimator  gravity tilt in the ready phase, then gyro integration
Units: u in [-1, 1] (-1 fully in, 0 home, +1 fully out); angles in rad unless named _deg.
"""
import math
import os

import numpy as np
import yaml

G = 9.81
# rope speed 1 m/s (urdf/weights.xacro rope_speed): full travel (u -1 -> +1) is 65.5 mm of arc for the roll pair and
# 157 mm for the yaw pair, so the pairs can move at most this many u per second
RATE = (2 / 0.0655, 2 / 0.157)


# ------------------------------------------------------------------------------------------------- rotation helpers
def skew(v):
    """batch of 3-vectors (..., 3) -> skew matrices (..., 3, 3)"""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def expso3(phi):
    """rotation vectors (..., 3) -> rotation matrices (Rodrigues)"""
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = skew(phi)
    small = th < 1e-9
    a = np.where(small, 1.0, np.sin(th) / np.where(small, 1.0, th))
    b = np.where(small, 0.5, (1 - np.cos(th)) / np.where(small, 1.0, th ** 2))
    return np.eye(3) + a * K + b * (K @ K)


def rotvec(R):
    """rotation matrices (..., 3, 3) -> rotation vectors (..., 3), robust near 180 deg (via quaternions)"""
    R = np.asarray(R)
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = np.zeros(R.shape[:-2] + (4,))
    # Shepperd's method, vectorised by choosing the largest of w, x, y, z
    cand = np.stack([tr, R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], -1)
    k = np.argmax(cand, -1)
    for idx in range(4):
        m = k == idx
        if not np.any(m):
            continue
        Rm = R[m]
        if idx == 0:
            s = np.sqrt(1 + tr[m]) * 2
            q[m] = np.stack([s / 4, (Rm[:, 2, 1] - Rm[:, 1, 2]) / s, (Rm[:, 0, 2] - Rm[:, 2, 0]) / s,
                             (Rm[:, 1, 0] - Rm[:, 0, 1]) / s], -1)
        else:
            i, j, l = idx - 1, idx % 3, (idx + 1) % 3
            s = np.sqrt(1 + Rm[:, i, i] - Rm[:, j, j] - Rm[:, l, l]) * 2
            qq = np.zeros((len(Rm), 4))
            qq[:, 0] = (Rm[:, l, j] - Rm[:, j, l]) / s
            qq[:, 1 + i] = s / 4
            qq[:, 1 + j] = (Rm[:, j, i] + Rm[:, i, j]) / s
            qq[:, 1 + l] = (Rm[:, l, i] + Rm[:, i, l]) / s
            q[m] = qq
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1)
    ang = 2 * np.arctan2(n, q[..., 0])
    scale = np.where(n < 1e-12, 2.0, ang / np.where(n < 1e-12, 1.0, n))
    return q[..., 1:] * scale[..., None]


def landing_error(R):
    """attitude error at the catch for deck rotation(s) R: rotation vector to 'flat, nose forward' (world frame).
    Its x part is the roll (flip) error, y the nose pitch, z the heading."""
    return rotvec(R)


# ------------------------------------------------------------------------------------------------- inertia map
class InertiaMap:
    def __init__(self, path):
        y = yaml.safe_load(open(path))
        self.u = np.array(y["u"], float)
        self.tab = np.array(y["I"], float)              # (N, N, 6): Ixx Iyy Izz Ixy Ixz Iyz
        self.park = np.array([y["park_u_roll"], y["park_u_yaw"]], float)
        self.joint_full = np.array([y["joint_full_roll"], y["joint_full_yaw"]], float)

    def __call__(self, u):
        """u (..., 2) -> inertia matrices (..., 3, 3), bilinear in the table"""
        u = np.clip(np.asarray(u, float), -1, 1)
        n = len(self.u) - 1
        f = (u + 1) / 2 * n
        i = np.clip(np.floor(f).astype(int), 0, n - 1)
        a = f - i
        T = self.tab
        v = ((1 - a[..., :1]) * (1 - a[..., 1:]) * T[i[..., 0], i[..., 1]]
             + a[..., :1] * (1 - a[..., 1:]) * T[i[..., 0] + 1, i[..., 1]]
             + (1 - a[..., :1]) * a[..., 1:] * T[i[..., 0], i[..., 1] + 1]
             + a[..., :1] * a[..., 1:] * T[i[..., 0] + 1, i[..., 1] + 1])
        I = np.empty(v.shape[:-1] + (3, 3))
        I[..., 0, 0], I[..., 1, 1], I[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
        I[..., 0, 1] = I[..., 1, 0] = v[..., 3]
        I[..., 0, 2] = I[..., 2, 0] = v[..., 4]
        I[..., 1, 2] = I[..., 2, 1] = v[..., 5]
        return I

    def to_joint(self, u):
        return np.asarray(u, float) * self.joint_full

    def from_joint(self, q):
        return np.asarray(q, float) / self.joint_full


# ------------------------------------------------------------------------------------------------- prediction
def _load_c_predictor():
    """the C version of Predictor.run (src/flip_predictor.c, built by colcon): None if it cannot be found"""
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("FLIP_PREDICTOR_LIB", ""), os.path.join(here, "libflip_predictor.so"),
             os.path.join(os.path.dirname(os.path.realpath(__file__)), "libflip_predictor.so"),
             # running from the source tree (tools/): the colcon build folder next to src/
             os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "build", "skateboard_sim",
                          "libflip_predictor.so")]
    try:
        from ament_index_python.packages import get_package_prefix
        cands.append(os.path.join(get_package_prefix("skateboard_sim"), "lib", "skateboard_sim", "libflip_predictor.so"))
    except Exception:
        pass
    for c in cands:
        if c and os.path.exists(c):
            lib = ctypes.CDLL(c)
            P = ctypes.POINTER(ctypes.c_double)
            lib.predict.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_double, ctypes.c_double, P, P, ctypes.c_int, P]
            lib.predict.restype = None
            return lib
    return None


_CPRED = None if os.environ.get("FLIP_PREDICTOR_NUMPY") else _load_c_predictor()


class Predictor:
    """Torque-free rotation with time-varying inertia, for K weight plans at once.
    The pairs move from their present position toward the commanded one at a limited speed (rate, u per s).
    Runs in C (src/flip_predictor.c) when the library is built, else in numpy (same maths)."""

    def __init__(self, imap, rate=RATE, dt=0.002):
        self.I = imap
        self.rate = np.array(rate, float)
        self.dt = dt
        self._tab = np.ascontiguousarray(imap.tab, float)

    def run(self, R0, Lw, u0, u_cmd, horizon):
        u_cmd = np.atleast_2d(u_cmd).astype(float)
        K = len(u_cmd)
        if _CPRED is not None:
            import ctypes
            P = ctypes.POINTER(ctypes.c_double)
            ptr = lambda a: a.ctypes.data_as(P)
            R0c = np.ascontiguousarray(R0, float)
            Lc, u0c = np.ascontiguousarray(Lw, float), np.ascontiguousarray(u0, float)
            uc, out = np.ascontiguousarray(u_cmd), np.empty((K, 3, 3))
            _CPRED.predict(ptr(R0c), ptr(Lc), ptr(u0c), ptr(uc), K, float(max(horizon, 0.0)), float(self.dt),
                           ptr(self.rate), ptr(self._tab), len(self.I.u), ptr(out))
            return out
        R = np.repeat(np.asarray(R0, float)[None], K, 0)
        u = np.repeat(np.asarray(u0, float)[None], K, 0)
        if horizon <= 0:
            return R
        n = max(1, int(math.ceil(horizon / self.dt)))
        h = horizon / n
        Lw = np.asarray(Lw, float)

        def omega(Rk, uk):
            Lb = np.einsum("kji,j->ki", Rk, Lw)                   # R^T L
            return np.linalg.solve(self.I(uk), Lb[..., None])[..., 0]

        for _ in range(n):
            step = np.clip(u_cmd - u, -self.rate * h, self.rate * h)
            w1 = omega(R, u)
            Rm = R @ expso3(w1 * (h / 2))                          # midpoint (2nd order) step
            w2 = omega(Rm, u + step / 2)
            R = R @ expso3(w2 * h)
            u = u + step
        return R


# ------------------------------------------------------------------------------------------------- controller
class FlipCorrector:
    """Call start() at the beginning of the free rotation (foot off the board), then update() at every gyro
    sample. update() returns the target pair positions u_cmd (normalised); the motors follow reference(t), a ramp
    toward u_cmd at the rope speed."""

    def __init__(self, imap, ctrl_dt=0.01, freeze=0.012, delta=0.15, damping=2e-3, weights=(1.0, 1.0, 0.3),
                 rate=RATE, pred_dt=0.002):
        self.imap = imap
        self.pred = Predictor(imap, rate, pred_dt)
        self.rate = np.array(rate, float)
        self.ctrl_dt, self.freeze, self.delta, self.lam = ctrl_dt, freeze, delta, damping
        self.W = np.diag(weights)
        self.log = []
        self.active = False

    def start(self, t, T, u_now):
        self.T = T
        self.u_cmd = np.array(u_now, float)
        self.u_ref = np.array(u_now, float)
        self.t_ref = t
        self.next_t = t
        self.L_sum, self.L_n = np.zeros(3), 0
        self.active = True
        self.log = []

    def momentum(self, R, w_body, u_now):
        """world-frame angular momentum from the gyro and the present weight positions"""
        return R @ (self.imap(u_now) @ w_body)

    def reference(self, t):
        """position reference for the motors: moves toward u_cmd no faster than the rope speed"""
        dt = max(0.0, t - self.t_ref)
        self.t_ref = t
        self.u_ref += np.clip(self.u_cmd - self.u_ref, -self.rate * dt, self.rate * dt)
        return self.u_ref

    def update(self, t, R, w_body, u_now):
        """returns the commanded (target) pair positions u_cmd; reference(t) gives the rate-limited ramp to it"""
        if not self.active:
            return None
        # angular momentum is constant in the air: average every estimate since the foot left
        self.L_sum += self.momentum(R, w_body, u_now)
        self.L_n += 1
        if t + 1e-9 < self.next_t:
            return self.u_cmd
        self.next_t = t + self.ctrl_dt
        horizon = self.T - t
        if horizon <= self.freeze:
            return self.u_cmd                           # too late to change anything: hold the plan
        L = self.L_sum / self.L_n
        d = self.delta
        # finite differences: each pair moved by +d, or by -d where +d would pass the stop (one batched run)
        plans = np.array([self.u_cmd, self.u_cmd, self.u_cmd])
        for j in range(2):
            plans[1 + j, j] = self.u_cmd[j] + d if self.u_cmd[j] + d <= 1 else self.u_cmd[j] - d
        plans = np.clip(plans, -1, 1)
        RT = self.pred.run(R, L, u_now, plans, horizon)
        e = landing_error(RT)                              # (3 plans, 3)
        J = np.stack([(e[1] - e[0]) / (plans[1, 0] - plans[0, 0]),
                      (e[2] - e[0]) / (plans[2, 1] - plans[0, 1])], -1)
        A = J.T @ self.W @ J + self.lam * np.eye(2)
        step = -np.linalg.solve(A, J.T @ self.W @ e[0])
        step = np.clip(step, -1.0, 1.0)
        self.u_cmd = np.clip(self.u_cmd + step, -1, 1)
        self.log.append((t, *self.u_cmd, *np.degrees(e[0]), math.degrees(np.linalg.norm(e[0]))))
        return self.u_cmd


# ------------------------------------------------------------------------------------------------- IMU side
# Phase detection lives in trick_analysis.py (shared with the separate analysis process, trick_analyzer.py):
# take-off = leaving 1 g, flick = accelerometer spike, end of flick = the roll rate goes flat, catch = spike / stop.
from trick_analysis import PhaseDetector  # noqa: E402,F401

# Control goal per trick (the classifier picks it): the target is always "flat, nose forward" at the catch (a 360
# shove-it ends nose forward too); what changes is how much the heading counts. For a kickflip the yaw pair only
# trims the nose; for a tre flip it sets the shove-it rate, so the heading error counts fully.
GOALS = {"kickflip": dict(weights=(1.0, 1.0, 0.3)), "tre_flip": dict(weights=(1.0, 1.0, 1.0))}


class AttitudeEstimator:
    """Deck attitude from the IMU: in the ready phase the accelerometer gives the tilt (gravity direction, heading
    taken as 0 = the direction of travel); afterwards the gyro is integrated."""

    def __init__(self):
        self.R = np.eye(3)
        self.acc_sum, self.acc_n = np.zeros(3), 0
        self.t_last = None

    def ready_sample(self, acc):
        self.acc_sum += acc
        self.acc_n += 1

    def lock_tilt(self):
        """set R from the averaged gravity reading (a resting accelerometer reads +g along world up)"""
        if self.acc_n == 0:
            return
        up_b = self.acc_sum / np.linalg.norm(self.acc_sum)          # world z in body axes
        x_b = np.array([1.0, 0, 0])
        # body x projected horizontal defines heading 0
        zw = up_b
        xw_b = x_b - zw * (x_b @ zw)
        xw_b /= np.linalg.norm(xw_b)
        yw_b = np.cross(zw, xw_b)
        self.R = np.stack([xw_b, yw_b, zw])                           # rows: world axes in body frame -> R (body->world)

    def gyro(self, t, w_body):
        if self.t_last is not None:
            dt = t - self.t_last
            if 0 < dt < 0.05:
                self.R = self.R @ expso3(np.asarray(w_body, float) * dt)
        self.t_last = t
