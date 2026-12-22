#!/usr/bin/env python3
"""Find front-foot flick inputs that land a kickflip at the catch time, by iterating the simulation.

Inputs: vh (horizontal foot speed relative to the falling board, m/s), vz (vertical, m/s, - = down),
theta (foot path angle from the centreline, deg; + = toward the right edge, - = toward the left), xs/ys (flick start on the deck, m).
Four cases, from fully free to the exact path in the sketch:
  free        all five free
  theta30     theta = 30 deg, start point free
  start_fixed start (0.13, +0.01) as in the sketch, theta free
  sketch      start (0.13, +0.01) and theta = 30 deg, only the two speeds free
Search: differential evolution, then Nelder-Mead polish. Writes tools/flick_solutions.json.
Run:  python3 tools/search_flick.py [case ...]
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import differential_evolution, minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pop_flick as P

NAMES = ("vh", "vz", "theta", "xs", "ys")
BOUNDS = dict(vh=(0.5, 5.0), vz=(-5.0, 0.5), theta=(-30.0, 80.0), xs=(0.03, 0.30), ys=(-0.08, 0.05))
CASES = dict(free={}, theta30=dict(theta=30.0), start_fixed=dict(xs=0.13, ys=0.01),
             sketch=dict(theta=30.0, xs=0.13, ys=0.01))
_pf = None

def sim():
    global _pf
    if _pf is None:
        _pf = P.PopFlick()
    return _pf

def full(x, fixed):
    it = iter(x)
    return {k: fixed[k] if k in fixed else float(next(it)) for k in NAMES}

def f(x, fixed):
    v = full(x, fixed)
    return P.cost(sim().run(v["vh"], v["vz"], v["theta"], xs=v["xs"], ys=v["ys"]))

def evaluate(v):
    r = sim().run(v["vh"], v["vz"], v["theta"], xs=v["xs"], ys=v["ys"])
    keys = ("err", "roll_turns", "nose_pitch", "heading", "tilt", "dz", "dz_ballistic", "dz_extra",
            "vz_end", "drift_x", "drift_y", "drift", "peak_F", "t_contact")
    out = dict(v, **{k: float(r[k]) for k in keys})
    out["impulse"] = [float(a) for a in r["impulse"]]
    out["cost"] = float(P.cost(r))
    return out

def solve(case, seed=3):
    fixed = CASES[case]
    b = [BOUNDS[k] for k in NAMES if k not in fixed]
    rd = differential_evolution(f, b, args=(fixed,), popsize=max(10, 6 * len(b)) // len(b) + 4, maxiter=30, tol=1e-7,
                                seed=seed, workers=2, updating="deferred", polish=False)
    rn = minimize(f, rd.x, args=(fixed,), method="Nelder-Mead", bounds=b, options=dict(maxfev=250, xatol=1e-4, fatol=1e-4))
    x = rn.x if rn.fun < rd.fun else rd.x
    return evaluate(full(x, fixed))

YAML_NAMES = {"free": "best", "theta30": "theta30", "start_fixed": "start_fixed", "sketch": "sketch"}


def export_yaml(sols):
    """config/flick_solutions.yaml: the flick inputs by name, for run_attempt.py (Gazebo)."""
    out = os.path.join(os.path.dirname(HERE), "config", "flick_solutions.yaml")
    lines = ["# Flick inputs found by tools/search_flick.py (MuJoCo) for a kickflip caught at T.",
             "# v0, w0, delay, T are the pop and timing; vh, vz (m/s) theta (deg) xs, ys (m) the front foot.",
             "# err/roll_turns/dz_extra/drift: the MuJoCo result at the catch, for comparison."]
    for case, name in YAML_NAMES.items():
        if case not in sols:
            continue
        s = sols[case]
        lines.append(f"{name}:")
        for k in ("v0", "w0", "delay", "T"):
            lines.append(f"  {k}: {P.POP[k]}")
        for k in ("vh", "vz", "theta", "xs", "ys"):
            lines.append(f"  {k}: {s[k]:.5f}")
        for k in ("err", "roll_turns", "dz_extra", "drift"):
            lines.append(f"  {k}: {s[k]:.4f}")
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    path = os.path.join(HERE, "flick_solutions.json")
    sols = json.load(open(path)) if os.path.exists(path) else {}
    for case in (sys.argv[1:] or list(CASES)):
        t0 = time.time()
        sols[case] = solve(case)
        s = sols[case]
        print(f"{case:12s} vh {s['vh']:.2f} vz {s['vz']:+.2f} th {s['theta']:5.1f} start ({s['xs']:.3f},{s['ys']:+.3f}) | "
              f"err {s['err']:5.1f} roll {s['roll_turns']:.3f} pitch {s['nose_pitch']:+5.1f} head {s['heading']:+5.1f} "
              f"dz_extra {s['dz_extra']*100:+5.1f}cm drift ({s['drift_x']*100:+.1f},{s['drift_y']*100:+.1f})cm "
              f"F {s['peak_F']:.0f}N contact {s['t_contact']*1000:.0f}ms cost {s['cost']:.2f}  [{time.time()-t0:.0f}s]", flush=True)
        json.dump(sols, open(path, "w"), indent=2)
        export_yaml(sols)
