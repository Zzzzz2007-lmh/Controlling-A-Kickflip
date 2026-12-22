#!/usr/bin/env python3
"""Side-by-side demo video: the same attempt without and with the weight correction.

    python3 tools/compose_demo.py --off <run_dir_off> --on <run_dir_on> --out demo.mp4

Each run dir holds what one recorded attempt produced (see README section 9):
    frames/*.jpg            camera frames named by simulation time in ns (scripts/record_camera.py)
    attempt_001.csv         IMU / truth / weight positions (scripts/run_attempt.py)
    attempt_001_control.csv controller status (scripts/flip_controller.py)
    summary.csv             inputs, result and the launch time
Layout (1920 x 1080): top, the two Gazebo renders; bottom left, the IMU; bottom right, the weights seen from above.
Time runs at 10x slow motion (the camera renders 300 frames per simulated second, played at 30 fps), and 30x while
the front foot is on the board (kickflip), with the foot ringed and its push drawn as an arrow. The video ends just
after the board lands. The trick the IMU classifier identified (kickflip / tre flip) is shown once it is known.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_model as gm  # noqa: E402  (deck outline, weight geometry)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import trick_analysis as ta  # noqa: E402  (landing time from the IMU)

W, H = 1920, 1080
TOP = 64                      # title bar
VID_H = 540                   # render panels (960 x 540)
BOT = TOP + VID_H             # bottom panels start
BOT_H = H - BOT
INK, INK2, GRID, BG = (25, 25, 25), (102, 102, 102), (230, 230, 230), (255, 255, 255)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
RED_W, BLUE_W = (224, 74, 74), (60, 110, 200)   # roll pair (red) / yaw pair (blue), as in the 3D model
GOOD, BAD = (22, 140, 72), (200, 50, 50)
FOOT = (244, 114, 48)                          # foot marker (RGB)
TRICK_NAMES = {0: "Kickflip", 1: "Tre flip"}
TRICK_GOALS = {0: "one flip, no shove-it", 1: "one flip + 360 shove-it"}
SLOW_FLICK = 3                                   # extra slow-down while the foot is on the board

# the slow-motion camera of worlds/pop_world_camera.sdf (pose x y z roll pitch yaw, horizontal fov, image size)
CAM_POS, CAM_PITCH, CAM_YAW, CAM_HFOV, CAM_W, CAM_H = np.array([2.030, -1.673, 0.758]), 0.08, 2.44, 0.80, 1280, 720


def project(P):
    """world points (..., 3) -> camera pixels (..., 2) (Gazebo camera: looks along its x axis)"""
    cy, sy, cp, sp = np.cos(CAM_YAW), np.sin(CAM_YAW), np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    q = (np.asarray(P, float) - CAM_POS) @ R
    f = (CAM_W / 2) / np.tan(CAM_HFOV / 2)
    return np.stack([CAM_W / 2 - f * q[..., 1] / q[..., 0], CAM_H / 2 - f * q[..., 2] / q[..., 0]], -1)


def font(size, bold=False):
    for name in (("Inter-SemiBold.otf" if bold else "Inter-Regular.otf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        for d in ("/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------------------------------------- data
class Run:
    def __init__(self, d):
        self.dir = d
        s = list(csv.DictReader(open(os.path.join(d, "summary.csv"))))[0]
        self.summary = s
        self.t_launch = float(s["sim_launch"])
        rows = list(csv.DictReader(open(os.path.join(d, "attempt_001.csv"))))
        self.t = np.array([float(r["t"]) for r in rows])
        self.phase = np.array([r["phase"] for r in rows])
        self.gyro = np.array([[float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")] for r in rows])
        self.acc = np.array([[float(r[k]) for k in ("acc_x", "acc_y", "acc_z")] for r in rows])
        self.u = np.array([[float(r.get("u_roll", "nan") or "nan"), float(r.get("u_yaw", "nan") or "nan")] for r in rows])
        self.pos = np.array([[float(r[k]) for k in ("pos_x", "pos_y", "pos_z")] for r in rows])
        self.force = np.array([[float(r.get(k, "nan") or "nan") for k in ("foot_fx", "foot_fy", "foot_fz")] for r in rows])
        self.foot = np.array([[float(r.get(k, "nan") or "nan") for k in ("foot_px", "foot_py", "foot_pz")] for r in rows])
        cp = os.path.join(d, "attempt_001_control.csv")
        crow = list(csv.DictReader(open(cp))) if os.path.exists(cp) else []
        # the trick the IMU classifier identified (controller status), and when
        cls = [r for r in crow if r.get("trick", "nan") not in ("nan", "") and int(float(r["phase"])) == 3]
        self.trick = int(float(cls[0]["trick"])) if cls else None
        self.yaw_rate = float(cls[0]["yaw_rate"]) if cls else None
        self.t_class = float(cls[0]["t"]) if cls else None
        res = ta.analyze(self.t, self.gyro, self.acc)
        self.landing = (res.get("phases") or {}).get("landing")
        self.free_start = (res.get("phases") or {}).get("free_start")
        # the foot on the board: contact force above 1 N
        fm = np.linalg.norm(np.nan_to_num(self.force), axis=1)
        on_board = np.nonzero(fm > 1.0)[0]
        self.flick = (self.t[on_board[0]], self.t[on_board[-1]]) if len(on_board) else None
        self.ctl = np.array([[float(r[k]) for k in ("t", "u_cmd_roll", "u_cmd_yaw", "pred_err_deg")]
                             for r in crow]) if crow else np.zeros((0, 4))
        if np.isnan(self.u).all() and crow:
            # no joint-state samples in the attempt CSV: use the controller's measured positions (100 Hz in the
            # free phase), parked before the first and after the last
            park = yaml_park()["park"]
            tc = np.array([float(r["t"]) for r in crow])
            uc = np.array([[float(r["u_roll"]), float(r["u_yaw"])] for r in crow])
            self.u = np.stack([np.interp(self.t, tc, uc[:, k], left=park[k], right=uc[-1, k]) for k in (0, 1)], 1)
        fs = sorted(glob.glob(os.path.join(d, "frames", "*.jpg")))
        self.frame_t = np.array([int(os.path.basename(f)[:-4]) * 1e-9 - self.t_launch for f in fs])
        self.frames = fs

    def at(self, arr, t):
        return arr[min(len(arr) - 1, max(0, int(np.searchsorted(self.t, t))))]

    def frame(self, t, crop):
        """camera frame at t (blended between the two nearest renders, for the extra slow motion), cropped to
        crop = (x0, y0, w, h) so the board is larger"""
        i = int(np.searchsorted(self.frame_t, t)) - 1
        i = min(max(i, 0), len(self.frames) - 1)
        j = min(i + 1, len(self.frames) - 1)
        im = self._img(i)
        if j != i and self.frame_t[j] > self.frame_t[i]:
            a = float(np.clip((t - self.frame_t[i]) / (self.frame_t[j] - self.frame_t[i]), 0, 1))
            if a > 0.02:
                im = cv2.addWeighted(im, 1 - a, self._img(j), a, 0)
        x0, y0, cw, ch = crop
        return im[y0:y0 + ch, x0:x0 + cw]

    _cache = {}

    def _img(self, i):
        key = (self.dir, i)
        if key not in Run._cache:
            if len(Run._cache) > 8:
                Run._cache.clear()
            Run._cache[key] = cv2.imread(self.frames[i])
        return Run._cache[key]

    def ctl_at(self, t):
        """latest controller row at time t (since launch)"""
        if len(self.ctl) == 0:
            return None
        i = np.searchsorted(self.ctl[:, 0], t, side="right") - 1
        return self.ctl[i] if i >= 0 else None

    def phase_at(self, t):
        return self.at(self.phase, t)


# ------------------------------------------------------------------------------------------------- static parts
def imu_panel(off, on, t0, t1, w, h):
    """IMU plot (static) and the function mapping time -> x pixel"""
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0.085, 0.36, 0.89, 0.50])
    ax2 = fig.add_axes([0.085, 0.10, 0.89, 0.18], sharex=ax)
    for a in (ax, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color("#666666")
        a.tick_params(colors="#666666", labelsize=9)
        a.grid(True, axis="y", color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
    m = (on.t >= t0) & (on.t <= t1)
    mo = (off.t >= t0) & (off.t <= t1)
    ax.plot(off.t[mo], off.gyro[mo, 0], color=GREY, lw=1.6, ls=(0, (4, 2)), label="roll rate, no correction")
    ax.plot(on.t[m], on.gyro[m, 0], color=BLUE, lw=2.2, label="roll rate, with correction")
    ax.plot(on.t[m], on.gyro[m, 1], color=ORANGE, lw=1.2, label="pitch rate")
    ax.plot(on.t[m], on.gyro[m, 2], color=AQUA, lw=1.2, label="yaw rate")
    ax.set_ylabel("gyro, rad/s", color="#666666", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.26, 1.34), ncol=2, frameon=False, fontsize=9)
    ax2.plot(on.t[m], np.linalg.norm(on.acc[m], axis=1), color="#191919", lw=1.2)
    ax2.set_ylim(0, 60)
    ax2.set_ylabel("|accel|\nm/s²", color="#666666", fontsize=9)
    ax2.set_xlabel(XLABEL, color="#666666", fontsize=9)
    ax.set_xlim(t0, t1)
    plt.setp(ax.get_xticklabels(), visible=False)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0 = ax.transData.transform((t0, 0))[0]
    x1 = ax.transData.transform((t1, 0))[0]
    ytop = h - ax.get_window_extent().y1
    ybot = h - ax2.get_window_extent().y0
    plt.close(fig)
    return img, (lambda t: x0 + (t - t0) / (t1 - t0) * (x1 - x0)), (ytop, ybot)


def weights_panel(on, t0, t1, w, h, park, tight=False):
    """target vs actual position of both pairs over time (static); zooms in when the moves are small"""
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0.085, 0.25, 0.89, 0.58])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#666666")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)
    m = (on.t >= t0) & (on.t <= t1)
    c = on.ctl
    if len(c):
        tc = np.concatenate([[t0], c[:, 0], [t1]])
        for k, col, nm in ((0, "#d24a4a", "roll pair"), (1, "#3c6ec8", "yaw pair")):
            yc = np.concatenate([[park[k]], c[:, 1 + k], [c[-1, 1 + k]]])
            ax.step(tc, yc, where="post", color=col, lw=1.3, ls=(0, (3, 2)), label=f"{nm} target")
            ax.plot(on.t[m], on.u[m, k], color=col, lw=2.0, label=f"{nm} actual")
    dev = np.nanmax(np.abs(on.u[m] - park)) if m.any() else 1
    if tight:                                      # focus: the range actually used, to show the fine adjustments
        vals = np.concatenate([on.u[m].ravel(), c[:, 1:3].ravel() if len(c) else []])
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        pad = 0.08 * max(hi - lo, 0.2)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel("position (−1 in … +1 out)", color="#666666", fontsize=9)
        ax.text(0.99, 0.04, "zoomed to the range used", transform=ax.transAxes, ha="right", fontsize=9, color="#666666")
    elif dev < 0.35:                               # small correction: zoom in to show the fine adjustments
        lo, hi = park.min() - dev - 0.04, park.max() + dev + 0.04
        ax.set_ylim(lo, hi)
        ax.text(0.99, 0.95, "zoomed in", transform=ax.transAxes, ha="right", fontsize=9, color="#666666")
    else:
        ax.set_ylim(-1.1, 1.1)
        ax.set_yticks([-1, 0, 1])
        ax.set_yticklabels(["in", "mid", "out"])
    if not tight:
        ax.set_ylabel("position", color="#666666", fontsize=9)
    ax.set_xlim(t0, t1)
    ax.set_xlabel(XLABEL, color="#666666", fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0 = ax.transData.transform((t0, ax.get_ylim()[0]))[0]
    x1 = ax.transData.transform((t1, ax.get_ylim()[0]))[0]
    ytop, ybot = h - ax.get_window_extent().y1, h - ax.get_window_extent().y0
    plt.close(fig)
    return img, (lambda t: x0 + (t - t0) / (t1 - t0) * (x1 - x0)), (ytop, ybot)


class DeckView:
    """top view of the deck with the four weights; x of the deck -> screen x, y (left) -> screen up"""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.s = (w - 260) / (2 * 0.405)          # pixels per metre
        self.cx, self.cy = w / 2, 150
        s = np.linspace(-gm.HALF_LEN, gm.HALF_LEN, 400)
        x = np.array([float(gm.centreline(np.array(v))[0]) for v in s])
        hw = gm.HW(s)
        self.outline = np.concatenate([np.stack([x, hw], 1), np.stack([x[::-1], -hw[::-1]], 1)])
        p = yaml_park()
        self.joint_full = p["joint_full"]
        self.park = p["park"]

    def px(self, x, y):
        return (int(round(self.cx + x * self.s)), int(round(self.cy - y * self.s)))

    def roll_y(self, u):
        q = u * self.joint_full[0]
        return gm.R_CONC * np.sin(ROLL_PHI_HOME + q)

    def yaw_x(self, u):
        return YAW_X_HOME + u * self.joint_full[1]

    def draw_static(self, img):
        pts = np.array([self.px(x, y) for x, y in self.outline], np.int32)
        cv2.fillPoly(img, [pts], (238, 244, 247), cv2.LINE_AA)   # BGR: light beige
        cv2.polylines(img, [pts], True, (150, 150, 150), 2, cv2.LINE_AA)
        # rails (travel ranges)
        for sg in (1, -1):
            a, b = self.roll_y(-1), self.roll_y(1)
            cv2.line(img, self.px(0, sg * a), self.px(0, sg * b), (200, 200, 200), 26, cv2.LINE_AA)
            a, b = self.yaw_x(-1), self.yaw_x(1)
            cv2.line(img, self.px(sg * a, 0), self.px(sg * b, 0), (200, 200, 200), 26, cv2.LINE_AA)
        for sg in (1, -1):                         # truck bolt patterns
            for dx in (-gm.HOLE_DX / 2 if hasattr(gm, "HOLE_DX") else -0.027, 0.027):
                for dy in (-0.0206, 0.0206):
                    cv2.circle(img, self.px(sg * (gm.TRUCK_X + dx), dy), 4, (170, 170, 170), -1, cv2.LINE_AA)

    def rect(self, img, cx, cy, lx, ly, col, fill=True, th=2):
        a = self.px(cx - lx / 2, cy + ly / 2)
        b = self.px(cx + lx / 2, cy - ly / 2)
        if fill:
            cv2.rectangle(img, a, b, col[::-1], -1, cv2.LINE_AA)
        cv2.rectangle(img, a, b, (40, 40, 40) if fill else col[::-1], th, cv2.LINE_AA)

    def draw_weights(self, img, u, ghost=None):
        if ghost is not None:                       # park position, outlined
            for sg in (1, -1):
                self.rect(img, 0, sg * self.roll_y(ghost[0]), gm.ROLL_L, gm.ROLL_W, (190, 190, 190), False, 1)
                self.rect(img, sg * self.yaw_x(ghost[1]), 0, gm.YAW_L, gm.YAW_W, (190, 190, 190), False, 1)
        for sg in (1, -1):
            self.rect(img, 0, sg * self.roll_y(u[0]), gm.ROLL_L, gm.ROLL_W, RED_W)
            self.rect(img, sg * self.yaw_x(u[1]), 0, gm.YAW_L, gm.YAW_W, BLUE_W)


def yaml_park():
    import yaml
    y = yaml.safe_load(open(os.path.join(os.path.dirname(HERE), "config", "inertia_map.yaml")))
    return dict(park=np.array([y["park_u_roll"], y["park_u_yaw"]]),
                joint_full=np.array([y["joint_full_roll"], y["joint_full_yaw"]]))


def prop(name):
    import re
    s = open(os.path.join(os.path.dirname(HERE), "urdf", "generated_properties.xacro")).read()
    return float(re.search(rf'name="{name}" value="([-0-9.eE]+)"', s).group(1))


XLABEL = "time since the pop, s"
ROLL_PHI_HOME = prop("roll_phi_home")
YAW_X_HOME = prop("yaw_x_home")


# ------------------------------------------------------------------------------------------------- compose
class Tracker:
    """a virtual camera: a 16:9 crop of the 1280 x 720 render (zoom) that follows the boards up and down, so they
    stay large from the start to the landing; the same crop for both renders, so they compare directly"""

    def __init__(self, runs, t0, t1, zoom=1.3):
        self.cw, self.ch = int(CAM_W / zoom), int(CAM_H / zoom)
        self.ts = np.arange(t0 - 0.2, t1 + 0.2, 0.002)
        ys, xs = [], []
        for r in runs:
            P = project(np.stack([np.interp(self.ts, r.t, r.pos[:, k]) for k in range(3)], 1))
            xs.append(P[:, 0])
            ys.append(P[:, 1])
        y = np.clip(np.mean(ys, 0) - 20, self.ch / 2, CAM_H - self.ch / 2)
        k = np.exp(-0.5 * (np.arange(-60, 61) * 0.002 / 0.05) ** 2)          # smooth the pan (sigma 50 ms)
        k /= k.sum()
        yp = np.pad(y, 60, mode="edge")
        self.y = np.convolve(yp, k, mode="valid")
        self.x0 = int(np.clip(np.mean(xs) - self.cw / 2, 0, CAM_W - self.cw))

    def __call__(self, t):
        yc = float(np.interp(t, self.ts, self.y))
        return self.x0, int(round(np.clip(yc - self.ch / 2, 0, CAM_H - self.ch))), self.cw, self.ch


def main():
    global XLABEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--t0", type=float, default=None, help="start (s); default: 0.10 s before the pop / feet off")
    ap.add_argument("--t1", type=float, default=None, help="end (s); default: just after the later landing")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--focus", action="store_true", help="larger, zoomed weight-position plot (fine corrections)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--stills", default=None, help="comma-separated times: write PNG stills (<out>_<t>.png), no video")
    a = ap.parse_args()
    off, on = Run(a.off), Run(a.on)
    T = float(on.summary["T"])
    trick = on.trick if on.trick is not None else off.trick
    tre = trick == 1
    tname = TRICK_NAMES.get(trick, "trick")
    if tre:
        XLABEL = "time since the feet left the board, s"
    t0 = a.t0 if a.t0 is not None else (-0.05 if tre else -0.10)
    lands = [r.landing for r in (off, on) if r.landing is not None]
    t1 = a.t1 if a.t1 is not None else (max(lands) + 0.08 if lands else T + 0.5)
    title = a.title or f"Active-mass skateboard: one {tname.lower()} attempt, without and with in-board weight correction"
    res = {k: dict(err=float(r.summary["err"]), rolls=float(r.summary["roll_turns"]),
                   caught=r.summary.get("caught", "1") == "1", landing=r.landing) for k, r in (("off", off), ("on", on))}
    track = Tracker((off, on), t0, t1)

    # static canvas
    base = np.full((H, W, 3), 255, np.uint8)
    plot, tx, (py0, py1) = imu_panel(off, on, t0, t1, 960, BOT_H - 10)
    base[BOT + 10:BOT + 10 + plot.shape[0], 0:960] = plot[:, :, ::-1]
    deck_w, deck_h = 960, BOT_H
    deckimg = np.full((deck_h, deck_w, 3), 255, np.uint8)
    dv = DeckView(deck_w, deck_h)
    WP_Y = 262                                      # weights time plot, below the deck view
    if a.focus:                                     # smaller top view, taller plot
        dv.s *= 0.62
        dv.cy = 128
        WP_Y = 205
    dv.draw_static(deckimg)
    wplot, wtx, (wy0, wy1) = weights_panel(on, t0, t1, 960, deck_h - WP_Y, dv.park, tight=a.focus)
    deckimg[WP_Y:WP_Y + wplot.shape[0], :] = wplot[:, :, ::-1]
    base[BOT:BOT + deck_h, 960:] = deckimg
    pil = Image.fromarray(base[:, :, ::-1])
    dr = ImageDraw.Draw(pil)
    dr.text((24, 14), title, font=font(26, True), fill=INK)
    if tre:
        sub = ("Gazebo, 10x slow motion. The tre flip starts when both feet have left the board (the foot work is "
               f"not modelled): same spin in both; the catch is at {T:.3f} s.")
    else:
        sub = (f"Gazebo, 10x slow motion (30x while the front foot flicks). Same pop and flick in both; the catch "
               f"is at {T:.3f} s.")
    dr.text((24, 44), a.subtitle or sub, font=font(16), fill=INK2)
    dr.text((980, BOT + 8), "Weights, seen from above (correction run)", font=font(18, True), fill=INK)
    dr.text((980, BOT + 32), "red: roll pair (sideways), blue: yaw pair (lengthwise); outline = park position",
            font=font(14), fill=INK2)
    dr.text((980, BOT + WP_Y - 16), "Weight positions: target from the controller (dashed) and actual (motor PID)",
            font=font(14, True), fill=INK)
    dr.text((24, BOT + 8), "IMU (deck centre)", font=font(18, True), fill=INK)
    base = np.asarray(pil)[:, :, ::-1].copy()

    # time line: 1/300 s per frame (10x), 1/900 s while the foot is on the board (30x)
    fl = on.flick if on.flick is not None else off.flick
    times, t = [], t0
    while t <= t1 + 1e-9:
        times.append(t)
        slow = fl is not None and fl[0] - 0.006 <= t <= fl[1] + 0.006
        t += 1 / 300 / (SLOW_FLICK if slow else 1)
    times = np.array(times)
    times = np.concatenate([times, np.full(int(a.hold * a.fps), times[-1])])

    if a.stills:
        times = np.array([float(v) for v in a.stills.split(",")])
    ff = None if a.stills else subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    f_big, f_mid, f_small = font(30, True), font(20, True), font(16)
    for t in times:
        crop = track(t)
        sx, sy = 960 / crop[2], VID_H / crop[3]
        img = base.copy()
        slow = fl is not None and fl[0] - 0.006 <= t <= fl[1] + 0.006
        for k, (run, x0) in enumerate(((off, 0), (on, 960))):
            fr = cv2.resize(run.frame(t, crop), (960, VID_H), interpolation=cv2.INTER_AREA)
            # the front foot: ring and push arrow while it touches the board, thin ring while it moves
            j = min(len(run.t) - 1, max(0, int(np.searchsorted(run.t, t))))
            fp, fo = run.foot[j], run.force[j]
            shown = run.flick is not None and run.flick[0] - 0.004 <= t <= run.flick[1] + 0.03
            if shown and np.all(np.isfinite(fp)) and np.any(fp != 0):
                c = project(fp)
                cx, cy = int((c[0] - crop[0]) * sx), int((c[1] - crop[1]) * sy)
                rr = int(0.05 * (CAM_W / 2) / np.tan(CAM_HFOV / 2) / max(np.linalg.norm(fp - CAM_POS), 0.1) * sx)
                fmag = float(np.linalg.norm(np.nan_to_num(fo)))
                col = FOOT[::-1]
                if fmag > 1.0:
                    cv2.circle(fr, (cx, cy), rr + 6, col, 4, cv2.LINE_AA)
                    tip = project(fp + np.nan_to_num(fo) / max(fmag, 1e-6) * min(0.06 + fmag / 2500, 0.22))
                    tx_, ty_ = int((tip[0] - crop[0]) * sx), int((tip[1] - crop[1]) * sy)
                    cv2.arrowedLine(fr, (cx, cy), (tx_, ty_), col, 5, cv2.LINE_AA, tipLength=0.3)
                else:
                    cv2.circle(fr, (cx, cy), rr + 4, col, 2, cv2.LINE_AA)
            img[TOP:TOP + VID_H, x0:x0 + 960] = fr
        # cursor and future fade on the IMU plot
        x = int(tx(min(max(t, t0), t1)))
        y0, y1 = BOT + 10 + int(py0), BOT + 10 + int(py1)
        if x + 2 < int(tx(t1)):
            region = img[y0:y1, x + 2:int(tx(t1)) + 2]
            img[y0:y1, x + 2:int(tx(t1)) + 2] = cv2.addWeighted(region, 0.35, np.full_like(region, 255), 0.65, 0)
        cv2.line(img, (x, y0), (x, y1), (40, 40, 40), 2, cv2.LINE_AA)
        # weights
        u = on.at(on.u, t)
        u = np.where(np.isnan(u), dv.park, u)             # before the first joint-state sample: parked
        subimg = img[BOT:BOT + deck_h, 960:].copy()
        dv.draw_weights(subimg, u, ghost=dv.park)
        img[BOT:BOT + deck_h, 960:] = subimg
        # texts
        pil = Image.fromarray(img[:, :, ::-1])
        dr = ImageDraw.Draw(pil)
        for k, (run, x0, label) in enumerate(((off, 0, "No correction (weights parked)"),
                                              (on, 960, "With weight correction"))):
            # top left: which run; below it what the classifier found. Top right: the result. Bottom: time.
            wl = int(dr.textlength(label, font=f_mid)) + 28
            dr.rounded_rectangle((x0 + 14, TOP + 12, x0 + 14 + wl, TOP + 52), 8, fill=(255, 255, 255))
            dr.text((x0 + 28, TOP + 20), label, font=f_mid, fill=INK)
            r = res["off" if k == 0 else "on"]
            if r["landing"] is not None and t >= r["landing"]:
                ph = "landed"
            elif t > T:
                ph = "caught" if r["caught"] else "falling (not caught)"
            else:
                ph = run.phase_at(t)
                if tre and ph == "ready":
                    ph = "feet still on (not modelled)"
                elif tre and ph == "air":
                    ph = "free"
            txt = f"t = {t:+.3f} s   {ph}"
            yb = TOP + VID_H - 44
            dr.rounded_rectangle((x0 + 14, yb, x0 + 14 + int(dr.textlength(txt, font=f_small)) + 24, yb + 30), 8,
                                 fill=(255, 255, 255))
            dr.text((x0 + 26, yb + 5), txt, font=f_small, fill=INK)
            # the trick the classifier identified (both runs run it; only the correction run moves the weights)
            yc = TOP + 62
            if run.t_class is not None and t >= run.t_class:
                txt = f"Identified: {TRICK_NAMES.get(run.trick, '?')}  (|yaw rate| {run.yaw_rate:.1f} rad/s)"
                wt = int(dr.textlength(txt, font=f_small)) + 24
                dr.rounded_rectangle((x0 + 14, yc, x0 + 14 + wt, yc + 30), 8, fill=(25, 25, 25))
                dr.text((x0 + 26, yc + 5), txt, font=f_small, fill=(255, 255, 255))
                if k == 1:
                    gt = f"control goal: {TRICK_GOALS.get(run.trick, '')}, land flat, nose forward"
                    wg = int(dr.textlength(gt, font=f_small)) + 24
                    dr.rounded_rectangle((x0 + 14, yc + 36, x0 + 14 + wg, yc + 66), 8, fill=(255, 255, 255))
                    dr.text((x0 + 26, yc + 41), gt, font=f_small, fill=INK)
            elif run.free_start is not None and t >= run.free_start and run.t_class is not None:
                txt = "identifying the trick from the gyro…"
                wt = int(dr.textlength(txt, font=f_small)) + 24
                dr.rounded_rectangle((x0 + 14, yc, x0 + 14 + wt, yc + 30), 8, fill=(102, 102, 102))
                dr.text((x0 + 26, yc + 5), txt, font=f_small, fill=(255, 255, 255))
            if t >= T:
                ok = r["err"] < 20
                txt = (f"caught {r['err']:.0f}° from flat" if r["caught"] else f"not caught ({r['err']:.0f}° off)") + \
                    ("  ✓" if ok and r["caught"] else "  ✗")
                wb = int(dr.textlength(txt, font=f_mid)) + 32
                dr.rounded_rectangle((x0 + 946 - wb, TOP + 10, x0 + 946, TOP + 54), 10, fill=GOOD if ok else BAD)
                dr.text((x0 + 962 - wb, TOP + 20), txt, font=f_mid, fill=(255, 255, 255))
        if slow:                                           # the flick banner, across both renders
            txt = "FLICK: the front foot drags off the board's edge  ·  slow motion 30x"
            wt = int(dr.textlength(txt, font=f_mid)) + 36
            yf = TOP + VID_H - 50
            dr.rounded_rectangle((960 - wt // 2, yf, 960 + wt // 2, yf + 40), 10, fill=FOOT)
            dr.text((960 - wt // 2 + 18, yf + 8), txt, font=f_mid, fill=(255, 255, 255))
        c = on.ctl_at(t)
        if c is not None and t <= T:
            txt = f"predicted error at the catch: {c[3]:.1f}°"
        elif len(on.ctl) and t < on.ctl[0, 0]:
            txt = "parked; correction starts once the trick is identified"
        else:
            txt = ""
        if txt:
            dr.text((1896 - int(dr.textlength(txt, font=f_small)), BOT + 12), txt, font=f_small, fill=INK)
        ff_img = np.asarray(pil)[:, :, ::-1].copy()
        # cursor on the weights plot
        xw = 960 + int(wtx(min(max(t, t0), t1)))
        y0w, y1w = BOT + WP_Y + int(wy0), BOT + WP_Y + int(wy1)
        xe = 960 + int(wtx(t1))
        if xw + 2 < xe:
            reg = ff_img[y0w:y1w, xw + 2:xe + 2]
            ff_img[y0w:y1w, xw + 2:xe + 2] = cv2.addWeighted(reg, 0.35, np.full_like(reg, 255), 0.65, 0)
        cv2.line(ff_img, (xw, y0w), (xw, y1w), (40, 40, 40), 2, cv2.LINE_AA)
        if ff is None:
            cv2.imwrite(f"{os.path.splitext(a.out)[0]}_{t:+.3f}.png", ff_img)
            continue
        ff.stdin.write(ff_img.tobytes())
    if ff is None:
        print(f"stills: {list(times)}; t1 {t1:.3f}")
        return
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}: {len(times)} frames, {len(times) / a.fps:.1f} s")


if __name__ == "__main__":
    main()
