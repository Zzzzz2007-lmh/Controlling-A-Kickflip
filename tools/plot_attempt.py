#!/usr/bin/env python3
"""Plot one recorded attempt (a CSV from run_attempt.py): IMU gyro and accelerometer with the trick phases.
Usage: python3 tools/plot_attempt.py <attempt_XXX.csv> [out.png] [--tmax 0.6]"""
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SER = ["#257de0", "#f47230", "#00b894"]
BAND = {"ready": "#f2f2f2", "air": "#ffffff", "flick": "#fde3d6", "free": "#ffffff", "catch": "#f2f2f2",
        "after": "#ffffff"}
NAMES = {"ready": "ready\n(tail down)", "air": "pop", "flick": "flick", "free": "free rotation",
         "catch": "catch", "after": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("out", nargs="?", default="attempt.png")
    ap.add_argument("--tmax", type=float, default=0.6)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    t = np.array([float(r["t"]) for r in rows])
    ph = np.array([r["phase"] for r in rows])
    g = np.array([[float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")] for r in rows])
    acc = np.array([[float(r[k]) for k in ("acc_x", "acc_y", "acc_z")] for r in rows])
    m = t <= a.tmax
    t, ph, g, acc = t[m], ph[m], g[m], acc[m]

    fig, axs = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw=dict(hspace=0.12))
    # phase bands
    edges = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]] + [len(ph)]
    for ax in axs:
        for i0, i1 in zip(edges[:-1], edges[1:]):
            ax.axvspan(t[i0], t[min(i1, len(t) - 1)], color=BAND.get(ph[i0], "#ffffff"), lw=0, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    narrow = 0
    for i0, i1 in zip(edges[:-1], edges[1:]):
        name = NAMES.get(ph[i0], ph[i0])
        width = t[min(i1, len(t) - 1)] - t[i0]
        if not name or width < 0.005:
            continue
        y = 1.02
        if width < 0.06:                      # short phases: stagger the labels so they don't collide
            y = 1.02 + 0.07 * (narrow % 2)
            narrow += 1
        axs[0].text((t[i0] + t[min(i1, len(t) - 1)]) / 2, y, name, transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8.5, color=INK2)
    for k, (lab, c) in enumerate(zip(("x (roll / flip)", "y (pitch)", "z (yaw)"), SER)):
        axs[0].plot(t, g[:, k], color=c, lw=1.8, label=lab)
    axs[0].set_ylabel("gyro, rad/s", color=INK2)
    axs[0].legend(loc="upper left", frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(0, 0.98))
    for k, (lab, c) in enumerate(zip(("x", "y", "z"), SER)):
        axs[1].plot(t, acc[:, k], color=c, lw=1.5, label=lab)
    axs[1].plot(t, np.linalg.norm(acc, axis=1), color=INK, lw=1.2, ls=(0, (3, 2)), label="magnitude")
    axs[1].axhline(9.81, color=INK2, lw=0.8, ls=(0, (1, 2)))
    axs[1].text(t[0] + 0.005, 11.5, "1 g", color=INK2, fontsize=8)
    axs[1].set_ylabel("accelerometer, m/s²", color=INK2)
    axs[1].legend(loc="upper left", frameon=False, fontsize=9, ncol=4)
    axs[1].set_ylim(-80, 100)
    axs[1].set_xlabel("time since the pop, s", color=INK2)
    axs[1].set_xlim(t[0], t[-1])
    fig.suptitle("Recorded IMU of one kickflip attempt in Gazebo (deck centre, 1 kHz)", x=0.125, ha="left",
                 fontsize=12.5, color=INK, y=0.995)
    fig.savefig(a.out, dpi=130, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
