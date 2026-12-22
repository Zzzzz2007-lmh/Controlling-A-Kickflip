#!/usr/bin/env python3
"""Pop + front-foot flick simulation (MuJoCo, same URDF as the Gazebo package).

t = 0       the board leaves the ground: tail-strike attitude (tail tip and rear wheels on the ground),
            centre-of-mass vertical speed v0 (default 5.0 m/s), pitch rate w0 nose-up (default 5 rad/s).
t = delay   (default 0.05 s) the front foot touches the grip at a start point and moves in a straight line:
            horizontally at angle theta to the board's centreline (toward the nose and toward the right edge)
            with speed vh, and vertically with speed vz (negative = pushing down).
            Foot speeds are relative to the board's own free fall at the moment of the flick: the skater is
            airborne too, so the foot keeps falling with gravity like the board would without the flick.
            The foot is a POINT on the end of a springy leg: the commanded foot path may run "into" the board,
            and the leg spring (5 kN/m) turns that into a pressing force on the real deck surface (concave,
            kicks, outline), plus Coulomb friction (shoe on grip, mu = 1). A perfectly rigid foot just bounces
            off in a few ms; a leg keeps pressing. Contact ends when the foot slides past the edge or lifts
            away; the foot then plays no further part.
t = catch   (default 0.30 s) the result: attitude vs flat and facing forward, full roll count, CoM height.

The moving weights are held at home (their motors hold position).
Usage: python3 tools/pop_flick.py            (needs mujoco, numpy, scipy; xacro on PATH)
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_mujoco as vm      # noqa: E402  (loads the URDF)
import generate_model as gm       # noqa: E402  (exact deck surface functions)

G = 9.81
DT = 0.0002                       # 0.2 ms steps (stiff foot contact)
K_LEG, C_LEG = 5000.0, 60.0       # leg spring behind the foot point (N/m, N s/m)
MAX_PRESS = 0.15                  # the commanded foot path may run up to 15 cm "into" the board (leg compressed)
V_EPS = 0.02                      # friction regularisation speed (m/s)


# pop and timing defaults, shared by all the flick tools (the Gazebo plugin and run_attempt.py use the same)
POP = dict(v0=5.0, w0=5.0, delay=0.05, T=0.30)


def load_park():
    """Park point of the two weight pairs (config/inertia_map.yaml, from tools/inertia_map.py):
    normalised (u_roll, u_yaw) and joint units (rad on the roll arc, m for the yaw pair)."""
    import yaml
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "inertia_map.yaml")
    y = yaml.safe_load(open(path))
    u = (float(y["park_u_roll"]), float(y["park_u_yaw"]))
    return u, [u[0] * float(y["joint_full_roll"]), u[1] * float(y["joint_full_yaw"])]


PARK_U, PARK_J = load_park()

class PopFlick:
    def __init__(self, mu=1.0):
        self.m, self.d, _ = vm.load_model()
        self.m.opt.timestep = DT
        self.m.opt.gravity[:] = (0, 0, -G)
        self.mu = mu
        self.deck = 1
        self.pitch0 = self.tail_strike_angle()

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def top_point(xd, yd):
        """Top-surface point + outward normal at deck-frame (x, y); None outside the outline."""
        if not (gm_x_tab[0] <= xd <= gm_x_tab[-1]):
            return None
        s = np.interp(xd, gm_x_tab, gm_s_tab)
        if abs(yd) > float(gm.HW(s)):
            return None
        p = gm.offset_point(np.array(s), np.array(yd), gm.T_DECK / 2)
        n = gm.surface_normal(np.array(s), np.array(yd))
        return np.asarray(p, float), np.asarray(n, float)

    def tail_strike_angle(self):
        """Nose-up angle when the tail tip and the rear wheels both touch the ground."""
        xt, zt, phi = gm.centreline(np.array(-gm.HALF_LEN))
        tail = np.array([xt, zt]) + (gm.T_DECK / 2) * np.array([-np.sin(phi), -np.cos(phi)]) * np.array([-1, 1])
        tail = np.array([float(xt) - (gm.T_DECK / 2) * np.sin(float(phi)), float(zt) - (gm.T_DECK / 2) * np.cos(float(phi))])
        wheel = np.array([-gm.TRUCK_X, -gm.T_DECK / 2 - gm.AXLE_DROP - gm.WHEEL_R])
        u = tail - wheel
        return float(np.arctan2(u[1], -u[0]))

    # ------------------------------------------------------------------ helpers
    def com(self):
        return self.d.subtree_com[self.deck].copy()

    def com_vel(self):
        mujoco.mj_subtreeVel(self.m, self.d)
        return self.d.subtree_linvel[self.deck].copy()

    def R(self):
        return self.d.xmat[self.deck].reshape(3, 3).copy()

    def point_vel(self, P):
        v0 = self.d.qvel[0:3]
        w = self.R() @ self.d.qvel[3:6]
        return v0 + np.cross(w, P - self.d.xpos[self.deck])

    def reset(self, v0, w0):
        m, d = self.m, self.d
        vm.reset(m, d, PARK_U)                                        # weights parked (see load_park)
        a = self.pitch0
        d.qpos[3:7] = [np.cos(a / 2), 0, -np.sin(a / 2), 0]          # nose up = negative rotation about y
        d.qpos[0:3] = 0
        mujoco.mj_forward(m, d)
        # put the tail tip on the ground (z = 0)
        xt, zt, phi = gm.centreline(np.array(-gm.HALF_LEN))
        tip = np.array([float(xt) - (gm.T_DECK / 2) * np.sin(float(phi)), 0, float(zt) - (gm.T_DECK / 2) * np.cos(float(phi))])
        d.qpos[2] -= (self.R() @ tip + d.xpos[self.deck])[2]
        d.qvel[3:6] = (0, -w0, 0)                                     # body frame; nose up
        mujoco.mj_forward(m, d)
        wv = self.R() @ d.qvel[3:6]
        d.qvel[0:3] = np.array([0, 0, v0]) - np.cross(wv, self.com() - d.xpos[self.deck])
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------ run
    def run(self, vh, vz, theta_deg, xs=0.13, ys=0.01, v0=POP["v0"], w0=POP["w0"], delay=POP["delay"], T=POP["T"],
            log=False, weights=None):
        """weights: optional function (t, state) -> [roll_target, yaw_target] for the two weight pairs, in joint
        units (roll: rad on the arc, -0.0687 fully in .. +0.0687 fully out; yaw: m, -0.0785 .. +0.0785).
        state is "before", "contact" or "done" (foot). None holds both pairs at the park point."""
        m, d = self.m, self.d
        self.reset(v0, w0)
        z_start = self.com()[2]
        c_start = self.com().copy()
        roll_acc = 0.0
        foot = None            # dict once the flick starts
        state = "before"       # before -> contact -> done
        L = {k: [] for k in ("t", "R", "com", "F", "foot", "qpos", "roll")} if log else None
        impulse = np.zeros(3)
        peak_F = 0.0
        t_contact = 0.0
        while d.time < T - 1e-12:
            F = np.zeros(3)
            if state == "before" and d.time >= delay - 1e-12:
                tp = self.top_point(xs, ys)
                if tp is None:                       # start point is off the deck: no flick at all
                    foot, state = None, "done"
                    continue
                Rb = self.R()
                P0 = Rb @ tp[0] + d.xpos[self.deck]
                hx = Rb[:, 0].copy(); hx[2] = 0; hx /= np.linalg.norm(hx)
                hy = np.cross([0, 0, 1.0], hx)
                th = np.radians(theta_deg)
                v_rel = vh * (np.cos(th) * hx - np.sin(th) * hy) + np.array([0, 0, vz])
                foot = dict(P0=P0, t0=d.time, v=self.com_vel() + v_rel)
                state = "contact"
            if state == "contact":
                tau = d.time - foot["t0"]
                P = foot["P0"] + foot["v"] * tau - np.array([0, 0, 0.5 * G * tau ** 2])
                Vf = foot["v"] - np.array([0, 0, G * tau])
                Rb = self.R()
                p = Rb.T @ (P - d.xpos[self.deck])
                tp = self.top_point(p[0], p[1])
                touching = False
                if tp is not None:
                    pt, n = tp
                    depth = float((pt - p) @ n)
                    if -1e-4 < depth < MAX_PRESS:
                        nw = Rb @ n
                        vrel = Vf - self.point_vel(P)
                        vn = float(vrel @ nw)
                        Fn = max(0.0, K_LEG * max(depth, 0.0) - C_LEG * vn)
                        vt = vrel - vn * nw
                        Ft = self.mu * Fn * vt / np.sqrt(vt @ vt + V_EPS ** 2)
                        F = -Fn * nw + Ft
                        touching = depth > 0 or tau < 0.002
                if not touching and tau > 0.002:
                    state = "done"
                    F = np.zeros(3)
                if np.any(F):
                    d.xfrc_applied[self.deck, 0:3] = F
                    d.xfrc_applied[self.deck, 3:6] = np.cross(P - d.xipos[self.deck], F)
                    impulse += F * DT
                    peak_F = max(peak_F, float(np.linalg.norm(F)))
                    t_contact += DT
                else:
                    d.xfrc_applied[self.deck, :] = 0
                foot["P"] = P.copy()
            vm.hold_step(m, d, PARK_J if weights is None else weights(d.time, state))
            d.xfrc_applied[self.deck, :] = 0
            roll_acc += d.qvel[3] * DT
            if log:
                L["t"].append(d.time); L["R"].append(self.R()); L["com"].append(self.com()); L["F"].append(F.copy())
                L["qpos"].append(d.qpos.copy()); L["roll"].append(roll_acc)
                L["foot"].append(foot["P"].copy() if state == "contact" else None)
        Rf = self.R()
        xb, zb = Rf[:, 0], Rf[:, 2]
        res = dict(err=vm.geodesic_deg(np.eye(3), Rf), roll_turns=np.degrees(roll_acc) / 360.0,
                   nose_pitch=np.degrees(np.arcsin(np.clip(xb[2], -1, 1))),
                   heading=np.degrees(np.arctan2(xb[1], xb[0])),
                   tilt=np.degrees(np.arccos(np.clip(zb[2], -1, 1))),
                   dz=self.com()[2] - z_start, dz_ballistic=v0 * T - 0.5 * G * T ** 2,
                   vz_end=self.com_vel()[2], impulse=impulse, peak_F=peak_F, t_contact=t_contact,
                   flick_started=foot is not None)
        res["dz_extra"] = res["dz"] - res["dz_ballistic"]
        # the skater has no horizontal speed relative to the board at take-off, so this is how far the
        # board's centre has moved away from under the skater's feet by the catch (x = forward, y = left)
        dxy = (self.com() - c_start)[:2]
        res["drift_x"], res["drift_y"] = float(dxy[0]), float(dxy[1])
        res["drift"] = float(np.hypot(*dxy))
        if log:
            res["log"] = L
        return res


# deck centreline x(s) lookup (monotonic) used by top_point
gm_s_tab = np.linspace(-gm.HALF_LEN, gm.HALF_LEN, 4001)
gm_x_tab = np.asarray(gm.centreline(gm_s_tab)[0], float)


def cost(r, roll_target=1.0):
    """Kickflip score: flat + facing forward at the catch, exactly one roll, no added lift, still under the feet."""
    c = (r["err"] / 10.0) ** 2
    c += ((r["roll_turns"] - roll_target) / 0.05) ** 2
    c += (max(0.0, r["dz_extra"]) / 0.02) ** 2 + (r["dz_extra"] / 0.50) ** 2   # no added lift; mild limit on push-down
    c += (r.get("drift", 0.0) / 0.08) ** 2     # board must still be under the feet at the catch
    if r["t_contact"] <= 0:
        c += 100.0
    return c


if __name__ == "__main__":
    pf = PopFlick()
    print(f"tail-strike angle at lift-off: {np.degrees(pf.pitch0):.1f} deg nose-up")
    r = pf.run(0.0, 0.0, 30.0)
    print("no flick (foot just rests):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("impulse",)})
    for vh, vz in ((1.5, -1.0), (2.5, -1.5)):
        r = pf.run(vh, vz, 30.0)
        print(f"vh={vh} vz={vz}:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("impulse",)})
