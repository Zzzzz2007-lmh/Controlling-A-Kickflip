#!/usr/bin/env python3
"""Attempt report (a 16:9 slide, PNG) from the IMU alone, plus what the weights did if the correction was on.

    ros2 run skateboard_sim trick_report.py attempt_001.csv [--control attempt_001_control.csv] [--out report.png]

Only the IMU columns of the attempt CSV are used (t, gyro_*, acc_*). The live version of this is the
trick_analyzer.py node, which writes the same report after every attempt.
"""
import argparse
import csv
import math
import os
import sys
import textwrap

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trick_analysis as ta  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, RED, GREEN = "#257de0", "#f47230", "#00b894", "#c83232", "#168c48"
BAND = {"pop": "#f2f2f2", "flick": "#fde3d6", "free": "#ffffff", "catch": "#e8eefb", "landing": "#f2f2f2"}


def load_imu_csv(path):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows])
    g = np.array([[float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")] for r in rows])
    a = np.array([[float(r[k]) for k in ("acc_x", "acc_y", "acc_z")] for r in rows])
    return t, g, a


def load_control_csv(path):
    return [tuple(float(r[k]) for k in ("t", "phase", "u_cmd_roll", "u_cmd_yaw", "u_roll", "u_yaw", "pred_roll_deg",
                                        "pred_pitch_deg", "pred_heading_deg", "pred_err_deg", "control"))
            for r in csv.DictReader(open(path))]


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _bands(ax, ph, t_max, label=False):
    fs = ph.get("free_start", ph.get("flick_end"))
    marks = [("pop", 0.0, ph.get("flick_start") or fs), ("flick", ph.get("flick_start"), ph.get("flick_end")),
             ("free", fs, ph.get("catch")), ("catch", ph.get("catch"), ph.get("landing") or t_max)]
    for name, a, b in marks:
        if a is None or b is None:
            continue
        ax.axvspan(a, min(b, t_max), color=BAND[name], lw=0, zorder=0)
        if label and b - a > 0.012:
            ax.text((a + min(b, t_max)) / 2, 1.01, name, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=10, color=INK2)
    for key in ("flick_start", "free_start", "catch", "landing"):
        if ph.get(key) is not None and ph[key] <= t_max:
            ax.axvline(ph[key], color=INK2, lw=0.8, ls=(0, (2, 2)))


def render(t, gyro, acc, res, ctl, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    t0 = None
    ph = res.get("phases", {})
    # time axis relative to the take-off
    if ph:
        det = ta.PhaseDetector()
        an = np.linalg.norm(acc, axis=1)
        for i in range(len(t)):
            if det.update(t[i], an[i], gyro[i]) == "air":
                t0 = det.t_launch
                break
    tt = t - (t0 if t0 is not None else 0.0)
    t_max = min(tt[-1], (ph.get("catch") or 0.45) + 0.12)
    m = (tt >= -0.08) & (tt <= t_max)

    ok = res.get("success", False)
    ca = res.get("catch_attitude")
    trick = res.get("trick", {})
    tre = trick.get("kind") == "tre_flip"
    fig.text(0.035, 0.935, title, fontsize=27, color=INK, weight="bold")
    sub = ("Weight correction ON" if ctl and ctl["control_on"] else "Weight correction OFF") + \
        " · phases and attitude from the deck IMU only"
    fig.text(0.035, 0.902, sub, fontsize=14, color=INK2)
    badge = (f"SUCCESS · {ca['error_deg']:.0f}° from flat" if ok else
             (f"FAIL · {ca['error_deg']:.0f}° from flat" if ca else "FAIL · not caught"))
    fig.text(0.965, 0.93, "  " + badge + "  ", fontsize=22, color="white", weight="bold", ha="right",
             bbox=dict(boxstyle="round,pad=0.45", fc=GREEN if ok else RED, ec="none"))

    # --- IMU with the detected phases
    ax = fig.add_axes([0.045, 0.52, 0.54, 0.29])
    _style(ax)
    _bands(ax, ph, t_max, label=True)
    ax.plot(tt[m], gyro[m, 0], color=BLUE, lw=2.2, label="roll rate (flip)")
    ax.plot(tt[m], gyro[m, 1], color=ORANGE, lw=1.4, label="pitch rate")
    ax.plot(tt[m], gyro[m, 2], color=AQUA, lw=1.4, label="yaw rate")
    ax.set_ylabel("gyro, rad/s", color=INK2, fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=10, ncol=3, bbox_to_anchor=(1.0, 1.16))
    ax.set_xlim(-0.08, t_max)
    ax.text(0.0, 1.13, "IMU and the detected phases", transform=ax.transAxes, fontsize=15, color=INK, weight="bold")
    ax2 = fig.add_axes([0.045, 0.415, 0.54, 0.085], sharex=ax)
    _style(ax2)
    _bands(ax2, ph, t_max)
    ax2.plot(tt[m], np.linalg.norm(acc[m], axis=1), color=INK, lw=1.2)
    ax2.set_ylim(0, 60)
    ax2.set_ylabel("|accel|\nm/s²", color=INK2, fontsize=10)
    plt.setp(ax.get_xticklabels(), visible=False)

    # --- second panel: flip progress (off) or the weights (on)
    ax3 = fig.add_axes([0.045, 0.085, 0.54, 0.25], sharex=ax)
    _style(ax3)
    _bands(ax3, ph, t_max)
    if ctl and ctl["control_on"]:
        s = ctl["series"]
        ax3.step(s["t"], s["ur_cmd"], where="post", color=RED, lw=1.4, ls=(0, (3, 2)), label="roll pair: target")
        ax3.plot(s["t"], s["ur"], color=RED, lw=2.2, label="roll pair: actual")
        ax3.step(s["t"], s["uy_cmd"], where="post", color=BLUE, lw=1.4, ls=(0, (3, 2)), label="yaw pair: target")
        ax3.plot(s["t"], s["uy"], color=BLUE, lw=2.2, label="yaw pair: actual")
        ax3.axhline(1, color=INK2, lw=0.8)
        ax3.axhline(-1, color=INK2, lw=0.8)
        ax3.set_ylim(-1.15, 1.15)
        ax3.set_yticks([-1, 0, 1])
        ax3.set_yticklabels(["in", "mid", "out"])
        ax3.set_ylabel("weight position", color=INK2, fontsize=11)
        ax3.legend(loc="lower left", frameon=False, fontsize=10, ncol=4, bbox_to_anchor=(0, -0.3))
        ax3.text(0.0, 1.04, "What the weights did (controller log)", transform=ax3.transAxes, fontsize=15,
                 color=INK, weight="bold")
    else:
        tr = np.array(res.get("attitude_trace", [[0, 0, 0, 0]]))
        ax3.plot(tr[:, 0], tr[:, 3], color=INK, lw=2.2, label="error from flat")
        ax3.set_ylim(0, 180)
        ax3.axhline(20, color=GREEN, lw=1, ls=(0, (4, 3)))
        ax3.text(t_max, 22, "success < 20°", ha="right", fontsize=10, color=GREEN)
        ax3.set_ylabel("error from flat, deg", color=INK2, fontsize=11)
        b = res.get("best_catch")
        if b and not (ca and abs(b["t"] - ph["catch"]) < 0.008):     # skip when the flattest moment is the catch
            ax3.plot([b["t"]], [b["error_deg"]], "o", ms=9, color=GREEN, zorder=5)
            ax3.annotate(f"flattest: {b['error_deg']:.0f}° at {1000 * b['t']:.0f} ms", (b["t"], b["error_deg"]),
                         xytext=(-10, 28), textcoords="offset points", ha="right", fontsize=11, color=GREEN)
        if ca:
            tc = ph["catch"]
            ax3.plot([tc], [ca["error_deg"]], "o", ms=9, color=GREEN if ok else RED, zorder=5)
            ax3.annotate(f"catch: {ca['error_deg']:.0f}°", (tc, ca["error_deg"]), xytext=(10, 12),
                         textcoords="offset points", fontsize=11, color=GREEN if ok else RED)
        ax3.text(0.0, 1.04, "How close to flat the board was (from the gyro)", transform=ax3.transAxes,
                 fontsize=15, color=INK, weight="bold")
    ax3.set_xlabel("time since the feet left the board, s" if tre else "time since the pop (take-off), s",
                   color=INK2, fontsize=11)

    # --- right column: numbers and advice
    x0, y = 0.635, 0.845

    def head(txt):
        nonlocal y
        fig.text(x0, y, txt, fontsize=16, color=INK, weight="bold")
        y -= 0.034

    def row(k, v):
        nonlocal y
        fig.text(x0 + 0.005, y, k, fontsize=12.5, color=INK2)
        fig.text(0.965, y, v, fontsize=12.5, color=INK, ha="right")
        y -= 0.026

    def para(txt, width=62, color=INK):
        nonlocal y
        lines = textwrap.wrap(txt, width)
        for i, ln in enumerate(lines):
            fig.text(x0 + 0.005, y, ("•  " if i == 0 else "    ") + ln, fontsize=12.5, color=color)
            y -= 0.025
        y -= 0.006

    pop, fl, fr = res.get("pop", {}), res.get("flick", {}), res.get("free", {})
    fmt = lambda v, f="{:.0f}": "–" if v is None else f.format(v)
    head("Trick identified")
    if trick.get("yaw_rate") is not None:
        row("Identified as", f"{trick['name']}")
        row(f"|Yaw rate|, first {trick['window_ms']:.0f} ms of free rotation",
            f"{trick['yaw_rate']:.1f} rad/s ({'above' if tre else 'below'} {trick['threshold']:.0f}: "
            f"{'tre flip' if tre else 'kickflip'})")
        row("Control goal", ta.TRICKS[trick["kind"]]["goal"].split(": ")[0] + ", land flat, nose forward")
    else:
        row("Identified as", "– (no free rotation found)")
    y -= 0.012
    head("Key numbers")
    if tre:
        row("Feet off: nose up / spin", f"{fmt(pop.get('nose_up_at_takeoff_deg'))}° / "
            f"{fmt(fr.get('spin_start'), '{:.1f}')} rad/s")
    else:
        row("Nose up at take-off / pop spin", f"{fmt(pop.get('nose_up_at_takeoff_deg'))}° / "
            f"{fmt(pop.get('pitch_rate_deg_s'))}°/s")
        row("Flick: start after pop / length", f"{fmt(fl.get('delay_s') and 1000 * fl['delay_s'])} ms / "
            f"{fmt(fl.get('duration_s') and 1000 * fl['duration_s'])} ms")
        row("Flick: peak / roll rate after", f"{fmt(fl.get('peak_accel_g'), '{:.1f}')} g / "
            f"{fmt(fl.get('roll_rate_after'), '{:.1f}')} rad/s")
    row("Free rotation: length / mean roll rate", f"{fmt(fr.get('duration_s') and 1000 * fr['duration_s'])} ms / "
        f"{fmt(fr.get('roll_rate_mean'), '{:.1f}')} rad/s")
    after = "after the feet left" if tre else "after the pop"
    row(f"Catch {after}", f"{fmt(ph.get('catch') and 1000 * ph['catch'])} ms" if ph.get("catch") else "not caught")
    if ca:
        row("Flip / shove-it at the catch" if tre else "Flip at the catch",
            f"{ca['roll_turns']:.2f} / {ca['shove_turns']:.2f} turns" if tre else f"{ca['roll_turns']:.2f} turns")
        row("Off flat: flip / nose / heading", f"{ca['roll_deg']:+.0f}° / {ca['nose_pitch_deg']:+.0f}° / "
            f"{ca['heading_deg']:+.0f}°")
    if ph.get("landing"):
        row(f"Landing {after}", f"{1000 * ph['landing']:.0f} ms")
    y -= 0.012
    if ctl and ctl["control_on"]:
        head("What the weights did")
        lag = 1000 * (ctl['t_start'] - (ph.get('free_start') or 0))
        para(f"Correction started {lag:.0f} ms into the free rotation, as soon as the trick was identified, "
             f"and re-planned {ctl['n_updates']} times (every 10 ms) until the catch.")
        ach = f"{ca['error_deg']:.0f}°" if ca else "not caught"
        para(f"Predicted landing without correction: {ctl['predicted_uncorrected_deg']:.0f}° off flat. "
             f"Landed: {ach}.")
        for p in (ctl["roll"], ctl["yaw"]):
            if p["direction"] == "stayed":
                para(f"{p['name'].capitalize()}: stayed near park (no change needed).")
                continue
            sat = f", at its limit for {1000 * p['saturated_s']:.0f} ms" if p["saturated_s"] > 0.005 else ""
            n = p["reversals"]
            adj = f"; {n} fine adjustment{'s' if n != 1 else ''}" if n > 0 else ""
            unit = ctl.get("tracking_unit", "u")
            para(f"{p['name'].capitalize()}: moved {p['direction']} to {p['furthest']:+.2f} ({p['effect']}){sat}{adj}; "
                 f"followed its target within {p['mean_tracking']:.1f} {unit} on average.")
        y -= 0.008
    head("Room for improvement")
    tips = list(res.get("advice", []))
    if ctl and ctl["control_on"]:
        # the rider's own attempt: what it would have been without the weights (the controller's first prediction)
        px = ctl["predicted_uncorrected_xyz"]
        if ctl["predicted_uncorrected_deg"] > 12:
            w = (res.get("free") or {}).get("roll_rate_mean")
            big = int(np.argmax(np.abs(px))) if tre else (0 if abs(px[0]) >= abs(px[1]) else 1)
            sh = (ca or {}).get("shove_turns", 1.0)
            what = [("flip over-rotated" if px[0] > 0 else "flip under-rotated"),
                    ("nose up" if px[1] < 0 else "nose down"),
                    ("shove-it over-rotated" if px[2] * (1 if sh >= 0 else -1) > 0 else "shove-it under-rotated")][big]
            if not tre:
                what = what.replace("flip ", "")
            extra = ""
            if big == 0 and res.get("free"):
                pct = ta.flick_change_pct(px[0], res["free"])
                extra = f": flick about {abs(pct):.0f} % {'softer' if px[0] > 0 else 'harder'} next time"
            tips = [f"The weights saved this one: without them it would have landed "
                    f"{ctl['predicted_uncorrected_deg']:.0f}° off ({what}){extra}."] + \
                [x for x in tips if not x.startswith("Clean")]
    for tip in tips:
        para(tip)
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    return out


def mm_per_u():
    """weight travel per unit of u (mm), from config/inertia_map.yaml (source tree or installed package)"""
    import yaml
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(here), "config", "inertia_map.yaml")]
    try:
        from ament_index_python.packages import get_package_share_directory
        cands.append(os.path.join(get_package_share_directory("skateboard_sim"), "config", "inertia_map.yaml"))
    except Exception:
        pass
    for c in cands:
        if os.path.exists(c):
            y = yaml.safe_load(open(c))
            return (1000 * y["joint_full_roll"] * 0.4765, 1000 * y["joint_full_yaw"])   # roll: arc radius R_conc
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--control", default=None, help="attempt_NNN_control.csv (what the weights did)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None, help="default: '<identified trick> attempt'")
    ap.add_argument("--park", default=None, help="park point 'u_roll,u_yaw' (default: from the log)")
    a = ap.parse_args()
    t, g, acc = load_imu_csv(a.csv)
    res = ta.analyze(t, g, acc)
    cpath = a.control
    if cpath is None:
        guess = a.csv.replace(".csv", "_control.csv")
        cpath = guess if os.path.exists(guess) else None
    ctl = None
    if cpath:
        park = tuple(float(v) for v in a.park.split(",")) if a.park else None
        ctl = ta.control_summary(load_control_csv(cpath), park, mm_per_u(), res.get("trick", {}).get("kind"))
    out = a.out or a.csv.replace(".csv", "_report.png")
    render(t, g, acc, res, ctl, out, a.title or f"{res.get('trick', {}).get('name', 'Trick').capitalize()} attempt")
    ca = res.get("catch_attitude")
    print(f"{res['verdict']}" + (f": {ca['error_deg']:.1f} deg from flat" if ca else "") + f" -> {out}")


if __name__ == "__main__":
    main()
