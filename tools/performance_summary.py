#!/usr/bin/env python3
"""Performance summary of one trick across sessions: a slide showing a FUTURE feature of the app.

There is no real riding data yet, so this draws the slide from a SAMPLE: a made-up rider practising kickflips over
eight sessions (no simulation; a few lines of statistics below). Every number on the slide comes from that sample
and the slide is marked "sample data".

    python3 tools/performance_summary.py --out doc/reports/performance_summary_sample.png [--seed 11]

What the app would do with real attempts (each one analysed by trick_analysis.py):
  * success rate per session, for the rider alone (weights parked) and with weight correction
  * average pop height and catch time, and how they moved
  * why attempts missed (under / over-rotated flip, nose up or down, sideways, not caught)
  * advice for the rider from the most common miss and from what the successful attempts did differently
"""
import argparse
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, RED, GREEN = "#257de0", "#f47230", "#c83232", "#168c48"
SAMPLE = "#8a5a00"


# ------------------------------------------------------------------------------------------------- the sample
def make_sample(seed, sessions=8, per_session=36):
    """a rider getting better at kickflips: per attempt the pop height, catch time, flick strength and the
    resulting flip / nose / heading errors at the catch, with and without the weight correction"""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sessions):
        skill = s / (sessions - 1)                                     # 0 -> 1 over the sessions
        for _ in range(per_session):
            pop = rng.normal(0.27 + 0.07 * skill, 0.045)                # board CoM rise, m
            lean = rng.normal(-0.6 + 0.4 * skill, 1.0)                  # how far back the pop is (+ = further back)
            # flick strength (1 = the flip is complete when the board is flattest): too weak more often than too
            # strong; stronger with a pop that is further back (the nose comes up and the front foot drags off the
            # edge with more force) and with a higher pop (no rushed flick)
            flick = rng.normal(0.945 + 0.05 * skill + 0.035 * lean + 1.1 * (pop - 0.30), 0.04)
            t_flat = 0.29 + 0.25 * (pop - 0.3)                          # when the board is flattest, s after the pop
            catch = t_flat + rng.normal(-0.020 + 0.008 * skill, 0.013)   # the rider tends to catch early
            roll = 360 * (flick * catch / t_flat - 1)                   # flip error at the catch, deg
            nose = rng.normal(6 - 4 * skill, 7)                         # nose up at the catch, deg
            head = rng.normal(0, 9 - 3 * skill)                          # sideways, deg
            caught = pop > 0.17 and abs(roll) < 75
            err = float(np.sqrt(roll ** 2 + nose ** 2 + head ** 2))
            # correction: shrinks the flip error by ~15 % of the spin and the nose by ~8 % (the weights' range)
            roll_c = np.sign(roll) * max(abs(roll) - 0.16 * 360 * catch / 0.3 * 0.55, 0)
            nose_c = np.sign(nose) * max(abs(nose) - 6, 0)
            err_c = float(np.sqrt(roll_c ** 2 + nose_c ** 2 + head ** 2))
            rows.append(dict(session=s + 1, pop=pop, lean=lean, flick=flick, catch=catch, t_flat=t_flat,
                             roll=roll, nose=nose, head=head, err=err, err_c=err_c,
                             ok=caught and err < 20, ok_c=(pop > 0.17 and abs(roll_c) < 75) and err_c < 20))
    return rows


def miss_kind(r):
    if r["pop"] <= 0.17:
        return "Pop too low (no time to flip)"
    if abs(r["roll"]) >= 75:
        return "Not caught (way off)"
    parts = {"Flip under-rotated": -r["roll"], "Flip over-rotated": r["roll"], "Nose up at the catch": r["nose"],
             "Nose down at the catch": -r["nose"], "Board turned sideways": abs(r["head"])}
    return max(parts, key=parts.get)


# ------------------------------------------------------------------------------------------------- the slide
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10.5)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def render(rows, out, trick="Kickflip", rider="Sample rider"):
    S = np.array([r["session"] for r in rows])
    ns = int(S.max())
    sessions = np.arange(1, ns + 1)
    rate = np.array([100 * np.mean([r["ok"] for r in rows if r["session"] == s]) for s in sessions])
    rate_c = np.array([100 * np.mean([r["ok_c"] for r in rows if r["session"] == s]) for s in sessions])
    pops = np.array([r["pop"] for r in rows])
    catches = np.array([r["catch"] for r in rows])
    ok = np.array([r["ok"] for r in rows])
    last = S >= ns - 1                                                  # the last two sessions
    misses = [miss_kind(r) for r in rows if not r["ok"] and r["session"] >= ns - 2]
    kinds, counts = np.unique(misses, return_counts=True)
    order = np.argsort(counts)
    kinds, counts = kinds[order], counts[order]
    share = 100 * counts / max(counts.sum(), 1)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.text(0.035, 0.935, f"{trick} · performance summary", fontsize=27, color=INK, weight="bold")
    fig.text(0.035, 0.902, f"{rider} · {len(rows)} attempts in {ns} sessions · every attempt analysed from the deck IMU",
             fontsize=14, color=INK2)
    fig.text(0.965, 0.93, "  SAMPLE DATA · future feature, proof of concept  ", fontsize=16, color="white",
             weight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.45", fc=SAMPLE, ec="none"))

    # --- stat tiles
    tiles = [(f"{rate[-2:].mean():.0f} %", "landed, rider alone", f"last 2 sessions (was {rate[:2].mean():.0f} %)"),
             (f"{rate_c[-2:].mean():.0f} %", "landed with weight correction", "last 2 sessions, same attempts"),
             (f"{100 * pops[last].mean():.0f} cm", "average pop height", f"± {100 * pops[last].std():.0f} cm "
              f"(was {100 * pops[S <= 2].mean():.0f} cm)"),
             (f"{1000 * catches[last].mean():.0f} ms", "average catch time", f"± {1000 * catches[last].std():.0f} ms "
              "after the pop")]
    for i, (big, lab, sub) in enumerate(tiles):
        x = 0.035 + i * 0.141
        fig.patches.append(matplotlib.patches.FancyBboxPatch((x, 0.735), 0.128, 0.13, boxstyle="round,pad=0.004",
                                                             transform=fig.transFigure, fc="#f5f6f8", ec="none"))
        fig.text(x + 0.01, 0.815, big, fontsize=30, color=INK, weight="bold")
        fig.text(x + 0.01, 0.775, lab, fontsize=12, color=INK)
        fig.text(x + 0.01, 0.75, sub, fontsize=10.5, color=INK2)

    # --- success rate per session (one axis, %)
    ax = fig.add_axes([0.05, 0.39, 0.52, 0.27])
    _style(ax)
    ax.plot(sessions, rate_c, color=BLUE, lw=2.4, marker="o", ms=8, mec="white", mew=2, label="with weight correction")
    ax.plot(sessions, rate, color=ORANGE, lw=2.4, marker="o", ms=8, mec="white", mew=2, label="rider alone (weights parked)")
    ax.text(ns + 0.15, rate_c[-1], f"with correction {rate_c[-1]:.0f} %", va="center", fontsize=11, color=INK)
    ax.text(ns + 0.15, rate[-1], f"rider alone {rate[-1]:.0f} %", va="center", fontsize=11, color=INK)
    ax.set_xlim(0.7, ns + 1.6)
    ax.set_ylim(0, 100)
    ax.set_xticks(sessions)
    ax.set_xlabel("session", color=INK2, fontsize=11)
    ax.set_ylabel("landed (< 20° from flat), %", color=INK2, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=2, bbox_to_anchor=(0, 1.13))
    ax.text(0.0, 1.17, "Success rate per session", transform=ax.transAxes, fontsize=15, color=INK, weight="bold")

    # --- why attempts missed (last 3 sessions)
    ax2 = fig.add_axes([0.16, 0.1, 0.17, 0.19])
    _style(ax2)
    ax2.grid(True, axis="x", color=GRID, lw=0.8)
    ax2.grid(False, axis="y")
    y = np.arange(len(kinds))
    ax2.barh(y, share, color=[ORANGE if k == kinds[-1] else "#b9bec7" for k in kinds], height=0.62)
    for yi, v in zip(y, share):
        ax2.text(v + 1, yi, f"{v:.0f} %", va="center", fontsize=10.5, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels(kinds, fontsize=10.5, color=INK)
    ax2.set_xlim(0, max(share) * 1.25)
    ax2.set_xlabel("share of misses, %", color=INK2, fontsize=10.5)
    ax2.text(-0.66, 1.13, f"Why attempts missed (last 3 sessions, {len(misses)} misses)", transform=ax2.transAxes,
             fontsize=15, color=INK, weight="bold")

    # --- how far the flip got (last 3 sessions): the shape of the main miss
    ax3 = fig.add_axes([0.40, 0.1, 0.17, 0.19])
    _style(ax3)
    d = np.array([r["roll"] for r in rows if r["session"] >= ns - 2 and abs(r["roll"]) < 75])
    bins = np.arange(-75, 76, 10)
    ax3.axvspan(-20, 20, color="#e3f1e8", lw=0, zorder=0)
    ax3.hist(d, bins=bins, color="#b9bec7", ec="white", lw=1.5, zorder=2)
    ax3.set_ylim(0, ax3.get_ylim()[1] * 1.3)
    ax3.text(0, ax3.get_ylim()[1] * 0.93, "lands", color=GREEN, fontsize=10.5, ha="center", va="top")
    ax3.text(-72, ax3.get_ylim()[1] * 0.93, "short", color=INK2, fontsize=10.5, va="top")
    ax3.text(72, ax3.get_ylim()[1] * 0.93, "too far", color=INK2, fontsize=10.5, va="top", ha="right")
    ax3.set_xlabel("flip at the catch, ° from a full turn", color=INK2, fontsize=10.5)
    ax3.set_ylabel("attempts", color=INK2, fontsize=10.5)
    ax3.text(0.0, 1.13, "How far the flip got (last 3 sessions)", transform=ax3.transAxes, fontsize=15,
             color=INK, weight="bold")

    # --- coach's notes (from the sample's numbers)
    x0, yy = 0.625, 0.845
    fig.text(x0, yy, "Coach's notes", fontsize=18, color=INK, weight="bold")
    yy -= 0.04
    under = share[list(kinds).index("Flip under-rotated")] if "Flip under-rotated" in kinds else 0
    recent = [r for r in rows if r["session"] >= ns - 2]
    back = np.array([r["lean"] for r in recent]) > 0
    roll_back = np.mean([r["roll"] for r, b in zip(recent, back) if b])
    roll_fwd = np.mean([r["roll"] for r, b in zip(recent, back) if not b])
    high = np.array([r["pop"] for r in recent]) > np.median(pops[last])
    ok_hi = 100 * np.mean([r["ok"] for r, h in zip(recent, high) if h])
    ok_lo = 100 * np.mean([r["ok"] for r, h in zip(recent, high) if not h])
    nose_up = 100 * np.mean([r["nose"] > 8 for r in recent])
    saved = sum(r["ok_c"] and not r["ok"] for r in recent)
    notes = [
        ("Main fix: the flip comes up short.",
         f"{under:.0f} % of your misses are under-rotated flips. Pop a little further back on the tail, so the nose "
         f"rises more and your front foot drags off the heel edge with more force: when your pop was further back "
         f"the flip ended {roll_back:+.0f}° from complete on average, against {roll_fwd:+.0f}° otherwise "
         f"(− = short)."),
        ("Pop height pays off.",
         f"Attempts popped above {100 * np.median(pops[last]):.0f} cm landed {ok_hi:.0f} % of the time, the lower "
         f"ones {ok_lo:.0f} %. More height gives the flip time to finish before your feet come down."),
        ("Level the nose.",
         f"The nose was still up at {nose_up:.0f} % of catches: slide the front foot further up toward the nose "
         "before the flick, so it levels the board as it goes."),
        ("Weight correction.",
         f"In the last 3 sessions the weights turned {saved} near-misses into landings. They trim a flip that is "
         "nearly right; they cannot rescue a pop that is too low."),
    ]
    for head, body in notes:
        fig.text(x0, yy, head, fontsize=13.5, color=INK, weight="bold")
        yy -= 0.03
        for ln in textwrap.wrap(body, 66):
            fig.text(x0 + 0.004, yy, ln, fontsize=12.5, color=INK)
            yy -= 0.025
        yy -= 0.018
    fig.text(0.035, 0.012, "Sample data generated for illustration (tools/performance_summary.py): not real riding data. "
             "With real attempts, every number comes from the IMU analysis of each attempt (trick_analysis.py).",
             fontsize=10.5, color=INK2)
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="performance_summary_sample.png")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--trick", default="Kickflip")
    a = ap.parse_args()
    rows = make_sample(a.seed)
    print(f"wrote {render(rows, a.out, a.trick)}")
