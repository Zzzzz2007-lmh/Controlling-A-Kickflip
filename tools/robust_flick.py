#!/usr/bin/env python3
"""How forgiving is a flick solution? One-at-a-time sensitivity + Monte Carlo with human-scale scatter.
Writes tools/flick_robustness.json.  Run: python3 tools/robust_flick.py [case ...]"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pop_flick as P

# 1-sigma scatter of a consistent skater (assumed): timing 10 ms, pop speed 0.25 m/s, pop spin 0.5 rad/s,
# foot speeds 7 %, foot angle 4 deg, foot placement 1 cm
SIG = dict(delay=0.010, v0=0.25, w0=0.5, vh=0.07, vz=0.07, theta=4.0, xs=0.01, ys=0.01)
STEPS = dict(delay=(-0.015, +0.015), v0=(-0.5, +0.5), w0=(-1.0, +1.0), vh=(-0.10, +0.10), vz=(-0.10, +0.10),
             theta=(-5.0, +5.0), xs=(-0.02, +0.02), ys=(-0.02, +0.02))
REL = ("vh", "vz")          # these steps/sigmas are relative

def landable(r):
    return r["err"] < 20 and abs(r["roll_turns"] - 1) < 0.1 and r["drift"] < 0.20

def run(pf, a):
    r = pf.run(a["vh"], a["vz"], a["theta"], xs=a["xs"], ys=a["ys"], v0=a["v0"], w0=a["w0"], delay=max(0.0, a["delay"]))
    return dict(err=float(r["err"]), roll_turns=float(r["roll_turns"]), drift=float(r["drift"]),
                dz_extra=float(r["dz_extra"]), ok=bool(landable(r)))

def perturb(base, k, dv):
    a = dict(base)
    a[k] = a[k] * (1 + dv) if k in REL else a[k] + dv
    return a

def mc_chunk(args):
    base, seed, n = args
    pf = P.PopFlick(); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        a = dict(base)
        for k, s in SIG.items():
            a[k] = a[k] * (1 + rng.normal(0, s)) if k in REL else a[k] + rng.normal(0, s)
        out.append(run(pf, a))
    return out

if __name__ == "__main__":
    sols = json.load(open(os.path.join(HERE, "flick_solutions.json")))
    cases = sys.argv[1:] or ["free", "theta30"]
    out_path = os.path.join(HERE, "flick_robustness.json")
    rep = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for c in cases:
        s = sols[c]
        base = dict(vh=s["vh"], vz=s["vz"], theta=s["theta"], xs=s["xs"], ys=s["ys"], **{k: P.POP[k] for k in ("v0", "w0", "delay")})
        pf = P.PopFlick()
        sens = {k: [run(pf, perturb(base, k, dv)) for dv in STEPS[k]] for k in STEPS}
        with Pool(2) as p:
            mc = sum(p.map(mc_chunk, [(base, 11, 150), (base, 12, 150)]), [])
        e = np.array([m["err"] for m in mc]); ok = np.mean([m["ok"] for m in mc])
        rep[c] = dict(base=base, sensitivity=sens, mc_n=len(mc), mc_landable=float(ok),
                      mc_err_median=float(np.median(e)), mc_err_p90=float(np.percentile(e, 90)), mc=mc)
        print(f"== {c}: Monte Carlo {len(mc)} runs: landable {ok*100:.0f}%  err median {np.median(e):.1f} p90 {np.percentile(e,90):.1f}")
        for k, v in sens.items():
            print(f"   {k:6s} {STEPS[k][0]:+g}: err {v[0]['err']:5.1f} roll {v[0]['roll_turns']:.2f}   "
                  f"{STEPS[k][1]:+g}: err {v[1]['err']:5.1f} roll {v[1]['roll_turns']:.2f}")
    json.dump(rep, open(out_path, "w"), indent=1)
