"""Trick phases and attempt report from the IMU alone (no ROS here). Used by:
  flip_controller.py  PhaseDetector, live (to know when the free rotation starts)
  trick_analyzer.py   the separate analysis process (ROS 2 node): report after every attempt
  trick_report.py     the same report from a recorded attempt CSV

Phases, from the deck IMU (gyro w in rad/s, accelerometer a in m/s^2, 1 kHz):
  ready     board held (tail down): |a| about 1 g, no rotation
  take-off  the pop: |a| leaves 1 g (spike, then about 0 g: the board is falling freely)
  flick     the front foot: a spike in |a| while the roll rate climbs
  free      the foot is off: the roll rate is FLAT (constant angular velocity), |a| quiet
  catch     the feet land on the board: a spike in |a| and the spin stops abruptly
  landing   (if recorded) the board and rider hit the ground: the free fall ends (spike, or back to 1 g)
Attitude: the tilt is taken from gravity while ready (heading 0 = the direction of travel), then the gyro is
integrated. At the catch this gives the roll (flip) angle, nose pitch, heading and the error from flat.
"""
import math

import numpy as np

G = 9.81
MAX_CATCH_ERR = 75.0    # deg: a "catch" further from flat than this is the uncaught board hitting the ground
MAX_CATCH_S = 0.6       # a catch comes within this time of the pop; a later spike is the board hitting the ground

# ------------------------------------------------------------------------------------------------- trick kinds
# Which trick is it? Decided in the first ms of the free rotation from the body yaw rate (gyro z): a kickflip spins
# almost only about the deck's long axis (|yaw rate| ~3 rad/s from the leftover wobble), a tre flip adds the 360
# shove-it (|yaw rate| ~16 rad/s). This picks the control goal. A first, simple classifier: later ones can use the
# whole first part of the free rotation (and more trick kinds: varial flip, hardflip, ...).
CLASSIFY_S = 0.008          # window after the start of the free rotation
YAW_RATE_TRE = 8.0          # rad/s: above = tre flip
TRICKS = {
    "kickflip": dict(name="Kickflip", flips=1, shove_its=0, goal="one flip, no shove-it: flat and nose forward"),
    "tre_flip": dict(name="Tre flip", flips=1, shove_its=1,
                     goal="one flip + a 360 shove-it: flat and nose forward"),
}


def classify(yaw_rate_abs_mean):
    """kind of flip from the mean |body yaw rate| (rad/s) over the first CLASSIFY_S of free rotation"""
    return "tre_flip" if yaw_rate_abs_mean > YAW_RATE_TRE else "kickflip"


# ------------------------------------------------------------------------------------------------- live detector
class PhaseDetector:
    """Live phase detector, one IMU sample at a time (no look-ahead). update(t, |a|, body rates) -> phase.
    Also classifies the trick (self.trick) CLASSIFY_S after the free rotation starts."""

    def __init__(self, fall=3.0, spike=20.0, flat=40.0, flat_ms=5.0, min_flick=0.006, stop=400.0, spinning=12.0):
        self.fall, self.spike, self.flat, self.flat_ms, self.min_flick, self.stop, self.spinning = \
            fall, spike, flat, flat_ms / 1000.0, min_flick, stop, spinning
        self.reset()

    def reset(self):
        self.phase = "ready"
        self.t_launch = self.t_flick = self.t_free = self.t_catch = None
        self.n_fall = 0
        self.t_first_fall = None
        self.t_flat_start = None
        self.hist = []                     # (t, wx) of the last few ms, for the roll-rate derivative
        self.n_stop = 0
        self.trick, self.yaw_rate, self.transverse_rate = None, None, None
        self._recent = []                  # (t, |wz|, sqrt(wy^2+wz^2)) of the last 30 ms, for the classifier

    def _dwx(self, t, wx):
        """roll acceleration over the last ~2 ms (rad/s^2)"""
        self.hist.append((t, wx))
        while len(self.hist) > 2 and t - self.hist[0][0] > 0.002:
            self.hist.pop(0)
        t0, w0 = self.hist[0]
        return (wx - w0) / (t - t0) if t > t0 else 0.0

    def update(self, t, acc_norm, gyro):
        """gyro: (wx, wy, wz) body rates, rad/s"""
        wx = gyro[0]
        wn = math.sqrt(gyro[0] ** 2 + gyro[1] ** 2 + gyro[2] ** 2)
        dwx = self._dwx(t, wx)
        self._recent.append((t, abs(gyro[2]), math.hypot(gyro[1], gyro[2])))
        while self._recent and t - self._recent[0][0] > 0.03:
            self._recent.pop(0)
        if self.phase == "ready":
            # free fall, the pop spike, or (tre flip: the feet leave a board that is already spinning; the IMU is
            # ~1 cm off the centre of mass, so the spin's centripetal acceleration hides the free fall) a spin no
            # board standing under the feet can have
            if acc_norm < self.fall or acc_norm > G + 3 * self.spike or wn > self.spinning:
                if self.n_fall == 0:
                    self.t_first_fall = t
                self.n_fall += 1
                if self.n_fall >= 3:
                    self.phase, self.t_launch = "air", self.t_first_fall
            else:
                self.n_fall = 0
        elif self.phase == "air":
            if acc_norm > self.spike:
                self.phase, self.t_flick, self.t_flat_start = "flick", t, None
            elif wn > self.spinning:
                # spinning fast without any foot spike: the feet left the board spinning (tre flip start), free
                # rotation straight away (its roll rate is not flat: a tre flip's spin axis wobbles)
                if self.t_flat_start is None:
                    self.t_flat_start = t
                if t - self.t_flat_start >= self.flat_ms:
                    self.phase, self.t_free = "free", self.t_flat_start
            else:
                self.t_flat_start = None
        elif self.phase == "flick":
            if t - self.t_flick >= self.min_flick and abs(dwx) < self.flat and acc_norm < self.spike:
                if self.t_flat_start is None:
                    self.t_flat_start = t
                if t - self.t_flat_start >= self.flat_ms:
                    self.phase, self.t_free = "free", self.t_flat_start
            else:
                self.t_flat_start = None
        elif self.phase == "free":
            if self.trick is None and t - self.t_free >= CLASSIFY_S:   # (t_free is back-dated to the flat start)
                a = np.array([r[1:] for r in self._recent if r[0] >= self.t_free - 1e-9])
                self.yaw_rate, self.transverse_rate = float(a[:, 0].mean()), float(a[:, 1].mean())
                self.trick = classify(self.yaw_rate)
            if acc_norm > 2 * self.spike or abs(dwx) > self.stop:
                self.n_stop += 1
                if self.n_stop >= 3:
                    self.phase, self.t_catch = "catch", t - 0.002
            else:
                self.n_stop = 0
        return self.phase


# ------------------------------------------------------------------------------------------------- attitude
def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _exp(phi):
    th = np.linalg.norm(phi)
    K = _skew(phi)
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * (K @ K)


def tilt_from_gravity(acc_mean):
    """deck attitude (body -> world) from a resting accelerometer reading; heading 0"""
    z = acc_mean / np.linalg.norm(acc_mean)          # world up, in body axes
    x = np.array([1.0, 0, 0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if ang > math.pi - 1e-6:
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, -1] * ang
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * ang / (2 * math.sin(ang))


# ------------------------------------------------------------------------------------------------- analysis
def analyze(t, gyro, acc, success_deg=20.0):
    """Analyse one attempt from IMU samples (t in s, gyro and acc (N, 3)). Returns a dict of phases and numbers.
    Times in the result are relative to the take-off (the pop)."""
    t = np.asarray(t, float)
    gyro = np.asarray(gyro, float)
    acc = np.asarray(acc, float)
    an = np.linalg.norm(acc, axis=1)
    det = PhaseDetector()
    idx = {}
    for i in range(len(t)):
        ph = det.update(t[i], an[i], gyro[i])
        if ph not in idx:
            idx[ph] = i
        if ph == "catch":
            break
    out = dict(found=dict(take_off=det.t_launch is not None, flick=det.t_flick is not None,
                          free=det.t_free is not None, catch=det.t_catch is not None))
    if det.t_launch is None:
        out["verdict"] = "no take-off found"
        return out
    t0 = det.t_launch
    rel = lambda x: None if x is None else float(x - t0)
    late_hit = None
    if det.t_catch is not None and det.t_catch - t0 > MAX_CATCH_S:
        late_hit, det.t_catch = det.t_catch, None     # too late for a catch: the board hit the ground uncaught
    # landing: a big spike after the catch, following a stretch of free fall
    t_land = late_hit
    t_search = None if late_hit is not None else (
        det.t_catch + 0.05 if det.t_catch is not None else (det.t_free + 0.1 if det.t_free is not None else None))
    if t_search is not None:
        after = np.nonzero(t > t_search)[0]
        if len(after):
            k = after[0]
            uncaught = det.t_catch is None    # still spinning: the IMU reads the spin, so only an impact counts
            fell = False
            for i in range(k, len(t)):
                if an[i] < 3:
                    fell = True
                # back on the ground: an impact spike, or (after a free fall) about 1 g stays (soft wheels)
                if (an[i] > 30 and (fell or uncaught)) or (fell and an[i] > 6 and np.all(an[i:i + 20] > 5)):
                    t_land = t[i]
                    break
    out["phases"] = dict(take_off=0.0, flick_start=rel(det.t_flick),
                         flick_end=rel(det.t_free) if det.t_flick is not None else None,
                         free_start=rel(det.t_free), catch=rel(det.t_catch), landing=rel(t_land))
    # attitude: tilt from the ready phase, gyro integrated from there to the catch (or, if never caught, to the
    # landing / end of data); along the way the error from flat, to find when the board was flattest
    ready = (t < t0 - 0.002) & (t > t0 - 0.3) & (np.abs(an - G) < 1.0)
    R = tilt_from_gravity(acc[ready].mean(0) if ready.any() else np.array([0, 0, G]))
    tilt0 = math.degrees(math.asin(np.clip(R[2, 0], -1, 1)))         # nose-up angle at take-off
    roll_acc = 0.0
    t_end = det.t_catch if det.t_catch is not None else (t_land - 0.01 if t_land is not None else t[-1])
    i0 = int(np.searchsorted(t, t0 - 0.002))
    i1 = min(int(np.searchsorted(t, t_end)), len(t) - 1)
    trace = []
    yaw_acc, h_prev = 0.0, math.atan2(R[1, 0], R[0, 0])
    for i in range(i0 + 1, i1 + 1):
        dt = t[i] - t[i - 1]
        R = R @ _exp(gyro[i] * dt)
        roll_acc += gyro[i, 0] * dt
        h = math.atan2(R[1, 0], R[0, 0])                                 # the shove-it: how far the nose turned
        yaw_acc += math.remainder(h - h_prev, 2 * math.pi)
        h_prev = h
        trace.append((t[i] - t0, math.degrees(roll_acc), math.degrees(math.asin(np.clip(R[2, 0], -1, 1))),
                      math.degrees(np.linalg.norm(rotvec(R)))))
    out["attitude_trace"] = trace
    out["trick"] = dict(kind=det.trick or "unknown", name=TRICKS.get(det.trick, {}).get("name", "unknown"),
                        yaw_rate=det.yaw_rate, transverse_rate=det.transverse_rate, threshold=YAW_RATE_TRE,
                        window_ms=1000 * CLASSIFY_S)
    if det.t_free is not None:
        tf = det.t_free - t0
        cand = [r for r in trace if r[0] >= tf and r[1] > 180]       # after the flick, past half a flip
        if cand:
            b = min(cand, key=lambda r: r[3])
            out["best_catch"] = dict(t=b[0], error_deg=b[3])
    e = rotvec(R)
    xb, zb = R[:, 0], R[:, 2]
    err = math.degrees(np.linalg.norm(e))
    if det.t_catch is not None and err > MAX_CATCH_ERR:
        # nobody catches a board this far off: that "catch" was the board hitting the ground
        out["phases"]["landing"] = out["phases"]["catch"]
        out["phases"]["catch"] = None
        det.t_catch = None
    if det.t_catch is not None:
        out["catch_attitude"] = dict(
            error_deg=err, roll_deg=math.degrees(e[0]), pitch_deg=math.degrees(e[1]),
            heading_deg=math.degrees(e[2]), roll_turns=roll_acc / (2 * math.pi), shove_turns=yaw_acc / (2 * math.pi),
            nose_pitch_deg=math.degrees(math.asin(np.clip(xb[2], -1, 1))),
            tilt_deg=math.degrees(math.acos(np.clip(zb[2], -1, 1))))
    # numbers per phase
    def window(a, b):
        return (t >= a) & (t < b)
    pop = window(t0 + 0.002, t0 + 0.012)
    out["pop"] = dict(nose_up_at_takeoff_deg=tilt0,
                      pitch_rate_deg_s=float(-np.degrees(gyro[pop, 1].mean())) if pop.any() else None)
    if det.t_flick is not None:
        fe = det.t_free if det.t_free is not None else det.t_flick + 0.03
        fl = window(det.t_flick, fe)
        after = window(fe, fe + 0.005)
        out["flick"] = dict(delay_s=float(det.t_flick - t0), duration_s=float(fe - det.t_flick),
                            peak_accel_g=float(an[fl].max() / G) if fl.any() else None,
                            roll_rate_after=float(gyro[after, 0].mean()) if after.any() else None,
                            pitch_rate_after=float(gyro[after, 1].mean()) if after.any() else None,
                            yaw_rate_after=float(gyro[after, 2].mean()) if after.any() else None)
    if det.t_free is not None:
        tc = det.t_catch if det.t_catch is not None else t_end
        fr = window(det.t_free, tc)
        out["free"] = dict(duration_s=float(tc - det.t_free), roll_rate_mean=float(gyro[fr, 0].mean()),
                           spin_start=float(np.linalg.norm(gyro[fr][:5].mean(0))),
                           roll_rate_start=float(gyro[fr, 0][:5].mean()), roll_rate_end=float(gyro[fr, 0][-5:].mean()))
    ok = det.t_catch is not None and err < success_deg
    out["success"] = bool(ok)
    out["verdict"] = ("SUCCESS" if ok else "FAIL") if det.t_catch is not None else "FAIL (not caught)"
    out["advice"] = advice(out)
    return out


def flick_change_pct(roll_deg, free):
    """how much faster / slower the flip would have to spin to finish the remaining roll_deg (%, + = softer)"""
    w = free.get("roll_rate_mean")
    rot = math.degrees(abs(w) * free["duration_s"]) if w else float("nan")
    return 100 * roll_deg / rot if rot else float("nan")


def advice(r):
    """Room for improvement, for the rider: what to change next time, from the IMU numbers alone.
    Only things a rider can actually change: how hard to flick, where to pop, foot placement. No catch timing in
    milliseconds: nobody can catch 10 ms later on purpose."""
    tips = []
    ca, fl, fr, best = r.get("catch_attitude"), r.get("flick"), r.get("free"), r.get("best_catch")
    if not ca:
        if best:
            return [f"Not caught: the board was too far from flat when the feet came down (for a moment in the "
                    f"air it was within {best['error_deg']:.0f}° of flat).",
                    "With weight correction on, the board can be brought back toward flat in time for the catch."]
        return ["Not caught, and the flick could not be found: no advice."]
    roll = ca["roll_deg"]
    if fr and abs(roll) > 8:
        pct = flick_change_pct(roll, fr)
        if roll > 0:
            tips.append(f"Over-rotated by {roll:.0f}° of flip: flick a little softer (about {abs(pct):.0f} % less "
                        "flip speed), or pop a little less far back on the tail.")
        else:
            tips.append(f"Under-rotated by {-roll:.0f}° of flip: flick harder (about {abs(pct):.0f} % more flip "
                        "speed): pop a little further back on the tail, so the front foot drags off the edge with "
                        "more force.")
    pitch = ca["nose_pitch_deg"]
    if abs(pitch) > 8:
        if pitch > 0:
            tips.append(f"Nose was {pitch:.0f}° up at the catch: the front foot levelled the board too little "
                        "(push the nose down more during the flick, or pop with less nose-up spin).")
        else:
            tips.append(f"Nose was {-pitch:.0f}° down at the catch: the front foot pushed the nose down too much.")
    kind = r.get("trick", {}).get("kind")
    if kind == "tre_flip":
        hd, turns = ca["heading_deg"], ca.get("shove_turns", 1.0)
        if abs(hd) > 8:
            over = hd * (1 if turns >= 0 else -1) > 0
            tips.append(f"Shove-it {'over' if over else 'under'}-rotated by {abs(hd):.0f}°: scoop "
                        f"{'less' if over else 'harder'} with the back foot (the back-foot scoop sets the 360 spin).")
    elif abs(ca["heading_deg"]) > 8:
        tips.append(f"The board turned {abs(ca['heading_deg']):.0f}° sideways (yaw): flick more along the board.")
    if fl and fl.get("delay_s") is not None and fl["delay_s"] > 0.08:
        tips.append(f"The flick came {1000 * fl['delay_s']:.0f} ms after the pop: flicking sooner leaves more time.")
    if not tips:
        tips.append("Clean: flip, level and heading all within tolerance. Keep this timing.")
    return tips


def control_summary(rows, park=None, mm_per_u=None, trick="kickflip"):
    """What the weights did, from the controller's log (t since launch, phase, targets, measured positions,
    predicted landing error)."""
    rows = [r for r in rows if not any(isinstance(v, float) and math.isnan(v) for v in r[:6]) and int(r[1]) == 3]
    if not rows:                                  # (phase 3 = free rotation: the control steps themselves)
        return None
    a = np.array([r[:11] for r in rows], float)
    t, ur_c, uy_c, ur, uy, perr = a[:, 0], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 9]
    on = bool(a[0, 10] > 0.5)
    pk = park if park is not None else (ur[0], uy[0])

    def pair(name, cmd, meas, p, fast_word, slow_word):
        k = int(np.argmax(np.abs(cmd - p)))
        far = float(cmd[k])
        sat = float(np.mean(np.abs(cmd) > 0.98)) * (t[-1] - t[0])
        moves = int(np.sum(np.diff(np.sign(np.diff(cmd))) != 0)) if len(cmd) > 2 else 0
        track = float(np.mean(np.abs(cmd - meas)))
        if mm_per_u is not None:
            track *= mm_per_u[0 if name.startswith("roll") else 1]
        direction = "out" if far > p + 0.02 else ("in" if far < p - 0.02 else "stayed")
        effect = slow_word if direction == "out" else (fast_word if direction == "in" else "no change")
        return dict(name=name, furthest=far, direction=direction, effect=effect, saturated_s=sat,
                    reversals=moves, mean_tracking=track, end=float(cmd[-1]))
    return dict(control_on=on, t_start=float(t[0]), t_end=float(t[-1]), n_updates=len(t),
                predicted_uncorrected_deg=float(perr[0]), predicted_final_deg=float(perr[-1]),
                predicted_uncorrected_xyz=[float(a[0, 6]), float(a[0, 7]), float(a[0, 8])], tracking_unit="mm" if mm_per_u else "u",
                roll=pair("roll pair", ur_c, ur, pk[0], "sped the flip up", "slowed the flip down"),
                yaw=pair("yaw pair", uy_c, uy, pk[1], *(("sped the shove-it up", "slowed the shove-it down")
                         if trick == "tre_flip" else ("sped the nose pitch up", "slowed the nose pitch down"))),
                series=dict(t=t.tolist(), ur_cmd=ur_c.tolist(), uy_cmd=uy_c.tolist(), ur=ur.tolist(), uy=uy.tolist(),
                            pred=perr.tolist()))
