#!/usr/bin/env python3
"""Figures for the pop + flick study: doc/flick_timeline.png (time plots) and doc/flick_filmstrip.png (frames)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pop_flick as P
DOC = os.path.join(os.path.dirname(HERE), "doc")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = dict(free="#257de0", theta30="#f47230", nofoot="#9c9c9c")
LAB = dict(free="Best flick (all inputs free)", theta30="Flick at 30° (start free)", nofoot="No flick (ollie only)")

def series(pf, s):
    if s is None:
        r = pf.run(0, 0, 0, delay=1.0, log=True)             # flick after the catch = no flick
    else:
        r = pf.run(s["vh"], s["vz"], s["theta"], xs=s["xs"], ys=s["ys"], log=True)
    L = r["log"]; t = np.array(L["t"])
    R = np.array(L["R"]); com = np.array(L["com"])
    xb = R[:, :, 0]
    out = dict(t=t, roll=np.degrees(np.array(L["roll"])),
               pitch=np.degrees(np.unwrap(np.arctan2(xb[:, 2], xb[:, 0]))),   # continuous past vertical
               yaw=np.degrees(np.arcsin(np.clip(xb[:, 1], -1, 1))),              # sideways angle of the nose
               dzb=(com[:, 2] - com[0, 2] - (5.0 * (t - t[0] + P.DT) - 0.5 * P.G * (t - t[0] + P.DT) ** 2)) * 100,
               F=np.linalg.norm(np.array(L["F"]), axis=1), L=L, r=r)
    return out

def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)

def timeline(S):
    fig, axs = plt.subplots(5, 1, figsize=(9, 11), sharex=True, gridspec_kw=dict(hspace=0.28))
    rows = [("roll", "Roll (kickflip) angle, deg", [0, 360]),
            ("pitch", "Nose pitch, deg (+ = nose up)", [0]),
            ("yaw", "Heading, deg (+ = nose turns left)", [0]),
            ("dzb", "Height vs. no-push ballistic path, cm", [0]),
            ("F", "Foot force on the deck, N", [])]
    for ax, (k, title, refs) in zip(axs, rows):
        style(ax)
        for y in refs:
            ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)))
        for name, s in S.items():
            ax.plot(s["t"], s[k], color=COL[name], lw=2, label=LAB[name])
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=4)
        ax.axvline(P.POP["delay"], color=INK2, lw=0.8); ax.axvline(P.POP["T"], color=INK2, lw=0.8)
    axs[0].text(P.POP["delay"] + 0.001, 380, "flick", color=INK2, fontsize=8.5, va="bottom")
    axs[0].text(0.299, 380, "catch", color=INK2, fontsize=8.5, va="bottom", ha="right")
    axs[0].set_ylim(-40, 420)
    axs[-1].set_xlabel("time since the board leaves the ground, s", color=INK2)
    axs[-1].set_xlim(0, 0.30)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.935))
    fig.suptitle("Pop + front-foot flick: board attitude, height and foot force", x=0.125, ha="left",
                 fontsize=13, color=INK, y=0.965)
    fig.savefig(os.path.join(DOC, "flick_timeline.png"), dpi=130, bbox_inches="tight", facecolor="white")

def filmstrip(pf, s, times, fname, title):
    m, d = pf.m, pf.d
    L = s["L"]; t = np.array(L["t"])
    r = mujoco.Renderer(m, 360, 300)
    opt = mujoco.MjvOption()
    tiles = []
    for tt in times:
        i = int(np.argmin(abs(t - tt)))
        d.qpos[:] = L["qpos"][i]; mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera(); cam.lookat[:] = pf.com(); cam.azimuth, cam.elevation, cam.distance = 215, -22, 1.25
        r.update_scene(d, cam, opt)
        f = L["foot"][i]
        if f is not None and r.scene.ngeom < r.scene.maxgeom:
            g = r.scene.geoms[r.scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.018, 0, 0]), f, np.eye(3).flatten(),
                                np.array([0.93, 0.27, 0.28, 1.0], np.float32))
            r.scene.ngeom += 1
        img = r.render().copy()
        img[img.max(axis=2) < 4] = 246                        # empty background -> light grey
        tiles.append((t[i], img, f is not None, (pf.com()[2] - L["com"][0][2])))
    fig, axs = plt.subplots(1, len(tiles), figsize=(2.3 * len(tiles), 2.55))
    fig.subplots_adjust(left=0.005, right=0.995, wspace=0.04, top=0.82, bottom=0.1)
    for ax, (ti, img, contact, h) in zip(axs, tiles):
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(f"t = {ti:.3f} s", fontsize=9, color=INK, pad=3)
        ax.text(0.5, -0.07, f"height {int(round(h*100)):+d} cm" + ("  · foot on" if contact else ""), transform=ax.transAxes,
                ha="center", va="top", fontsize=7.8, color=INK2)
    fig.suptitle(title, x=0.005, ha="left", fontsize=11, color=INK, y=0.99)
    fig.savefig(os.path.join(DOC, fname), dpi=140, facecolor="white")
    r.close()

if __name__ == "__main__":
    sols = json.load(open(os.path.join(HERE, "flick_solutions.json")))
    pf = P.PopFlick()
    S = {"free": series(pf, sols["free"]), "theta30": series(pf, sols["theta30"]), "nofoot": series(pf, None)}
    timeline(S)
    filmstrip(pf, series(pf, sols["free"]), [0.0, 0.03, 0.05, 0.065, 0.08, 0.12, 0.17, 0.23, 0.30], "flick_filmstrip.png",
              "Best flick, seen from the front-right (red dot = front foot; camera follows the board)")
    print("wrote doc/flick_timeline.png, doc/flick_filmstrip.png")
