#!/usr/bin/env python3
"""Annotated hardware figure for the README: doc/hardware_overview.png.

Renders the URDF in MuJoCo (orthographic X-ray top view, side view, close-up of a truck pod; white background)
and labels the parts. Run from a terminal where the workspace is sourced (xacro must find the package):

    python3 tools/draw_hardware.py
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                      # noqa: E402
import mujoco                           # noqa: E402
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import validate_mujoco as vm            # noqa: E402
import pop_flick as P                   # noqa: E402

PKG = os.path.dirname(HERE)
INK, INK2 = "#191919", "#555555"
Z0 = 1.5                                # the model is reset with the deck centre at z = 1.5 m


def render(m, d, r, az, el, extent, look, ortho=True, dist=1.0):
    """image (H, W, 3) with a white background; for ortho views also the world -> pixel scale (px per m)"""
    m.vis.global_.fovy = 2 * np.degrees(np.arctan(extent / (2 * dist))) if ortho else 30
    cam = mujoco.MjvCamera()
    cam.lookat[:] = look
    cam.azimuth, cam.elevation, cam.distance, cam.orthographic = az, el, dist, int(ortho)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1                  # visual geoms only
    r.update_scene(d, camera=cam, scene_option=opt)
    img = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam, scene_option=opt)
    seg = r.render()
    r.disable_segmentation_rendering()
    img[seg[:, :, 0] < 0] = 255
    return img, (r.height / extent if extent else None)


def main():
    m, d, _ = vm.load_model()
    vm.reset(m, d, P.PARK_U)
    mujoco.mj_forward(m, d)
    # see-through deck and pod housings, so the inside shows
    for g in range(m.ngeom):
        rgba = m.geom_rgba[g]
        if abs(rgba[3] - 0.45) < 1e-3:          # deck shell
            m.geom_rgba[g] = (0.62, 0.50, 0.38, 0.22)
        elif abs(rgba[3] - 0.55) < 1e-3:        # pod housings (clear aluminium)
            m.geom_rgba[g] = (0.80, 0.82, 0.85, 0.35)
    W, H = 2000, 900
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    r = mujoco.Renderer(m, H, W)
    top, s_top = render(m, d, r, 90, -90, 0.40, (0, 0, Z0))
    side, s_side = render(m, d, r, 90, 0, 0.46, (0, 0, Z0 - 0.01))
    r2 = mujoco.Renderer(m, 900, 1200)
    for g in range(m.ngeom):                    # close-up: deck less see-through
        if abs(m.geom_rgba[g][3] - 0.22) < 1e-3:
            m.geom_rgba[g] = (0.55, 0.42, 0.30, 0.55)
    close, _ = render(m, d, r2, 215, 22, 0, (0.18, -0.01, Z0 - 0.02), ortho=False, dist=0.34)

    def tp(x, y):          # top view: world (x, y) -> pixel
        return W / 2 + s_top * x, H / 2 - s_top * y

    def sp(x, z):          # side view: world (x, z) -> pixel
        return W / 2 + s_side * x, H / 2 - s_side * (z - (Z0 - 0.01) + Z0 - Z0)

    fig = plt.figure(figsize=(20, 17.5), dpi=100)
    fig.text(0.02, 0.975, "Inside the board: two pairs of sliding tungsten weights, rope-driven from the trucks",
             fontsize=24, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.952, "MuJoCo render of the simulation model (the same URDF as in Gazebo); deck drawn see-through. "
             "Weights at their park point.", fontsize=14, color=INK2, va="top")

    # ------------------------------------------------------------------ top (X-ray) view
    ax = fig.add_axes([0.0, 0.50, 1.0, 0.44])
    ax.imshow(top[90:-90])
    ax.axis("off")
    off = 90

    def call(xy_world, text, xytext, ha="left"):
        x, y = tp(*xy_world)
        ax.annotate(text, (x, y - off), xytext=xytext, textcoords="data", fontsize=13.5, color=INK, ha=ha,
                    va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.2, shrinkA=4, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", lw=0.8))
    call((0.0, 0.055), "Roll pair: 2 × 225 g tungsten, curved to the concave,\nslides sideways 22 → 81 mm "
         "(changes the flip spin ±16 %)", (560, 20), "left")
    call((-0.143, 0.0), "Yaw pair: 2 × 225 g tungsten on the centreline,\nslides 71 → 196 mm (nose tilt / "
         "shove-it ±8 %)", (40, 110), "left")
    call((0.0, 0.0), "IMU (gyro + accelerometer, 1 kHz)\nat the centre of the cross", (1230, 20), "left")
    call((0.09, -0.0855), "Closed rope loop (Dyneema in PTFE sleeves)\nper pair: the two weights ride opposite "
         "strands,\nso they always move in mirror; CoM stays centred", (1120, 650), "left")
    call((0.158, -0.022), "Front pod: drives the roll loop", (1480, 470), "left")
    call((-0.158, 0.022), "Rear pod: drives the yaw loop", (80, 600), "left")
    call((0.0, -0.075), "Rails sunk into the 11 mm hollow deck:\nnothing above the grip tape", (420, 640), "left")

    # ------------------------------------------------------------------ side view
    ax2 = fig.add_axes([0.0, 0.29, 1.0, 0.22])
    o2 = 300
    crop = side[o2:o2 + 375]
    ax2.imshow(crop)
    ax2.axis("off")

    def call2(xz, text, xytext, ha="left"):
        x, y = W / 2 + s_side * xz[0], H / 2 - s_side * (xz[1] + 0.01)
        ax2.annotate(text, (x, y - o2), xytext=xytext, textcoords="data", fontsize=13.5, color=INK, ha=ha,
                     va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.2, shrinkA=4, shrinkB=2),
                     bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", lw=0.8))
    call2((-0.33, 0.02), "8.0\" × 31.5\" popsicle, 14\" wheelbase, 20° kicks,\nconcave measured from a real deck mold",
          (40, 30))
    call2((0.0, 0.002), "11 mm composite deck (a 7-ply maple deck is 10–13 mm);\nthe weights slide inside it",
          (720, 30))
    call2((0.152, -0.021), "Motor + battery pod: tucked between the baseplate\nand the deck, inside the "
          "truck's footprint", (700, 300))
    call2((0.205, -0.06), "Standard-size trucks and 52 mm wheels:\nsame ride height and turning", (1500, 120))

    # ------------------------------------------------------------------ truck close-up + spec box
    ax3 = fig.add_axes([0.02, 0.0, 0.5, 0.265])
    ax3.imshow(close[60:-40, 60:-60])
    ax3.axis("off")
    fig.text(0.02, 0.285, "Front truck from below: the pod (motor, battery, driver) is an inboard extension of the "
             "kingpin boss", fontsize=13.5, color=INK, va="top", weight="bold")
    rows = [("Motor (one per pair)", "16 × 17 mm brushless gearmotor in each truck pod; shaft up into the deck to "
             "a 10 mm drive pulley; 30 N of rope pull, up to 1 m/s (full sweep 65 ms roll, 160 ms yaw); must not "
             "back-drive, so the pop can't shift the weights"),
            ("Battery", "1S LiPo (~400 mAh) beside each motor, with the driver + MCU: no wires across the deck "
             "apart from the IMU link; the weight sits low, over the trucks, like hardware does"),
            ("Weights", "4 × 225 g tungsten (0.9 kg): dense, so thin enough to fit inside the deck"),
            ("Whole board", "2.75 kg (typical complete: 2.0–2.9 kg). Standard bolt pattern, 54 × 41.3 mm")]
    y = 0.27
    fig.text(0.545, y + 0.008, "Key parts", fontsize=17, weight="bold", color=INK)
    y -= 0.022
    import textwrap
    for k, v in rows:
        fig.text(0.545, y, k, fontsize=13.5, weight="bold", color=INK, va="top")
        for i, ln in enumerate(textwrap.wrap(v, 64)):
            fig.text(0.66, y - i * 0.0155, ln, fontsize=12.5, color=INK, va="top")
        y -= 0.0155 * len(textwrap.wrap(v, 64)) + 0.012
    out = os.path.join(PKG, "doc", "hardware_overview.png")
    fig.savefig(out, dpi=100, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
