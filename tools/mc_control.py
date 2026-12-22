#!/usr/bin/env python3
"""Monte Carlo of the weight-shift correction in MuJoCo: the same scattered attempts with the controller OFF
(weights parked) and ON (scripts/flip_control.py, given the true catch time of each attempt).
Sensing here is ideal (true attitude, angular velocity, weight positions); the Gazebo run uses the IMU.

  python3 tools/mc_control.py --n 300            # writes tools/mc_control.json
  python3 tools/mc_control.py --calibrate        # how fast the pairs move (for the predictor's rate model)
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import pop_flick as P            # noqa: E402
import validate_mujoco as vm     # noqa: E402
import flip_control as fc        # noqa: E402

PKG = os.path.dirname(HERE)
IMAP = fc.InertiaMap(os.path.join(PKG, "config", "inertia_map.yaml"))
DIST = yaml.safe_load(open(os.path.join(PKG, "config", "attempt_distribution.yaml")))
KEYS = ("v0", "w0", "delay", "T", "vh", "vz", "theta", "xs", "ys")


def base_inputs(name="best"):
    s = yaml.safe_load(open(os.path.join(PKG, "config", "flick_solutions.yaml")))[name]
    return {k: float(s[k]) for k in KEYS}


def scatter(base, rng):
    a = dict(base)
    for k, s in DIST["sigma"].items():
        if k.endswith("_rel"):
            a[k[:-4]] *= 1 + rng.normal(0, s)
        else:
            a[k] += rng.normal(0, s)
    a["delay"] = max(0.0, a["delay"])
    return a


def leaders(m, d):
    return np.array([d.qpos[m.jnt_qposadr[vm.jid(m, n)]] for n in vm.LEADERS])


def attempt(pf, a, control, log=False, **ckw):
    m, d = pf.m, pf.d
    ctl = fc.FlipCorrector(IMAP, **ckw) if control else None
    rec = []

    def weights(t, state):
        u_now = IMAP.from_joint(leaders(m, d))
        if log:
            rec.append((t, *u_now))
        if ctl is None or state != "done":
            return P.PARK_J
        if not ctl.active:
            ctl.start(t, a["T"], u_now)
        ctl.update(t, pf.R(), d.qvel[3:6].copy(), u_now)
        return list(IMAP.to_joint(ctl.reference(t)))

    r = pf.run(a["vh"], a["vz"], a["theta"], xs=a["xs"], ys=a["ys"], v0=a["v0"], w0=a["w0"], delay=a["delay"],
               T=a["T"], weights=weights)
    out = dict(err=float(r["err"]), roll_deg=float((r["roll_turns"] - 1) * 360), pitch=float(r["nose_pitch"]),
               heading=float(r["heading"]), drift=float(r["drift"]))
    if log:
        out["u_log"] = rec
        out["ctl_log"] = ctl.log if ctl else []
    return out


def chunk(args):
    seeds, ckw = args
    pf = P.PopFlick()
    base = base_inputs()
    res = []
    for s in seeds:
        a = scatter(base, np.random.default_rng(s))
        res.append(dict(seed=int(s), inputs=a, off=attempt(pf, a, False), on=attempt(pf, a, True, **ckw)))
    return res


def landable(r):
    return r["err"] < 20 and r["drift"] < 0.20


def calibrate():
    """step each pair from park to fully out and time it (u per second, 10-90 %)"""
    pf = P.PopFlick()
    m, d = pf.m, pf.d
    for k, name in enumerate(("roll", "yaw")):
        vm.reset(m, d, P.PARK_U)
        tgt = list(P.PARK_J)
        tgt[k] = IMAP.joint_full[k]
        ts, us = [], []
        for i in range(2000):
            vm.hold_step(m, d, tgt)
            ts.append(d.time)
            us.append(IMAP.from_joint(leaders(m, d))[k])
        us = np.array(us)
        u0, u1 = P.PARK_U[k], 1.0
        t10 = ts[np.argmax(us > u0 + 0.1 * (u1 - u0))]
        t90 = ts[np.argmax(us > u0 + 0.9 * (u1 - u0))]
        print(f"{name} pair: park -> fully out, 10-90 % in {1000 * (t90 - t10):.0f} ms, "
              f"rate {0.8 * (u1 - u0) / (t90 - t10):.1f} u/s, settled at u = {us[-1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "mc_control.json"))
    a = ap.parse_args()
    if a.calibrate:
        calibrate()
        return
    seeds = np.arange(a.seed0, a.seed0 + a.n)
    with Pool(2) as p:
        res = sum(p.map(chunk, [(seeds[0::2], {}), (seeds[1::2], {})]), [])
    off = np.array([r["off"]["err"] for r in res])
    on = np.array([r["on"]["err"] for r in res])
    lo = np.mean([landable(r["off"]) for r in res])
    ln = np.mean([landable(r["on"]) for r in res])
    print(f"{len(res)} attempts (catch time scattered, sigma {1000 * DIST['sigma']['T']:.0f} ms):")
    print(f"  no correction : landable {100 * lo:.0f} %, error median {np.median(off):.1f} deg, p90 {np.percentile(off, 90):.1f}")
    print(f"  correction on : landable {100 * ln:.0f} %, error median {np.median(on):.1f} deg, p90 {np.percentile(on, 90):.1f}")
    for k in ("roll_deg", "pitch", "heading"):
        print(f"  |{k}| median  off {np.median([abs(r['off'][k]) for r in res]):5.1f}  on {np.median([abs(r['on'][k]) for r in res]):5.1f}")
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
