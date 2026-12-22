#!/usr/bin/env python3
"""Tre flips in MuJoCo, starting when the feet leave the board (the free rotation): nominal start, scatter, and the
weight correction off vs on. The same start is used in Gazebo (PopFlick start=free) by run_attempt.py --trick tre_flip.

The feet-off state: deck at height z, nose up `pitch` deg, centre of mass moving at (cvx, cvy, cvz), spinning at
(wx, wy, wz) in deck axes; weights parked. A tre flip = one flip (about the deck's long axis) + a 360 shove-it (about
the vertical), flat and nose forward at the catch. By the time the feet are off, a tre flip has almost levelled out
(nominal start 2 deg nose up: a level start is what lands the flip + 360 shove-it flat; see --solve).

  python3 tools/tre_flip.py --solve          # nominal spin -> config/tre_flip.yaml
  python3 tools/tre_flip.py --mc 300         # scattered attempts, correction off and on -> tools/mc_tre.json
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import mujoco
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PKG, "scripts"))
import pop_flick as P            # noqa: E402
import validate_mujoco as vm     # noqa: E402
import flip_control as fc        # noqa: E402
import trick_analysis as ta      # noqa: E402

IMAP = fc.InertiaMap(os.path.join(PKG, "config", "inertia_map.yaml"))
CFG = os.path.join(PKG, "config", "tre_flip.yaml")
KEYS = ("wx", "wy", "wz", "cvx", "cvy", "cvz", "roll", "pitch", "yaw", "z", "T")
NOMINAL = dict(cvx=0.0, cvy=0.0, cvz=1.62, roll=0.0, pitch=2.0, yaw=0.0, z=0.45, T=0.33)
SIGMA = dict(wx_rel=0.06, wy=0.8, wz_rel=0.08, cvz=0.15, pitch=3.0, roll=2.0, T=0.015)


def rot(roll, pitch, yaw):
    """deck attitude from degrees (pitch + = nose up)"""
    r, p, y = math.radians(roll), -math.radians(pitch), math.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def leaders(m, d):
    return np.array([d.qpos[m.jnt_qposadr[vm.jid(m, n)]] for n in vm.LEADERS])


def attempt(pf, a, control, log=False, classify_s=0.008):
    """one tre-flip attempt from feet-off to the catch at a['T'] (ideal sensing); returns the result at the catch"""
    m, d = pf.m, pf.d
    vm.reset(m, d, P.PARK_U)
    R0 = rot(a["roll"], a["pitch"], a["yaw"])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R0.flatten())
    d.qpos[3:7] = q
    d.qpos[0:3] = [0, 0, a["z"]]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    wb = np.array([a["wx"], a["wy"], a["wz"]])
    ww = R0 @ wb
    com, org = d.subtree_com[pf.deck].copy(), d.xpos[pf.deck].copy()
    V = np.array([a["cvx"], a["cvy"], a["cvz"]])
    d.qvel[0:3] = V - np.cross(ww, com - org)          # free joint: linear velocity of the body origin (world)
    d.qvel[3:6] = wb                                     # angular velocity in body axes
    m.opt.gravity[:] = (0, 0, -9.81)
    d.time = 0.0
    mujoco.mj_forward(m, d)
    ctl = None
    rec, roll, yaw, det_w = [], 0.0, 0.0, []
    h_prev = math.atan2(R0[1, 0], R0[0, 0])
    while d.time < a["T"] - 1e-9:
        t = d.time
        u_now = IMAP.from_joint(leaders(m, d))
        R = pf.R()
        w_b = d.qvel[3:6].copy()
        if t < classify_s:
            det_w.append(abs(w_b[2]))           # the classifier's input: body yaw rate, first ms of free rotation
        target = P.PARK_J
        if control and t >= classify_s:
            if ctl is None:
                trick = ta.classify(np.mean(det_w)) if det_w else "kickflip"
                ctl = fc.FlipCorrector(IMAP, **fc.GOALS[trick])
                ctl.start(t, a["T"], u_now)
            ctl.update(t, R, w_b, u_now)
            target = list(IMAP.to_joint(ctl.reference(t)))
        if log:
            rec.append((t, *u_now))
        vm.hold_step(m, d, target)
        roll += d.qvel[3] * P.DT
        Rn = pf.R()
        h = math.atan2(Rn[1, 0], Rn[0, 0])          # shove-it: how far the nose turned about the vertical
        yaw += math.remainder(h - h_prev, 2 * math.pi)
        h_prev = h
    R = pf.R()
    e = fc.rotvec(R)
    out = dict(err=float(np.degrees(np.linalg.norm(e))), roll_deg=float(np.degrees(e[0])),
               pitch=float(np.degrees(e[1])), heading=float(np.degrees(e[2])),
               flip_turns=float(roll / (2 * math.pi)), shove_turns=float(yaw / (2 * math.pi)))
    if log:
        out["u_log"] = rec
        out["ctl_log"] = ctl.log if ctl else []
    return out


def solve():
    from scipy.optimize import least_squares
    pf = P.PopFlick()
    a = dict(NOMINAL)
    fy = yaml.safe_load(open(os.path.join(PKG, "config", "flicks.yaml")))
    tf = fy.get("tre_flip", {})
    w_guess = np.array(tf.get("clean_spin", [21.4, 4.5, 16.3]), float) * float(tf.get("catch_time", 0.36)) / a["T"]

    def res(w, turns):
        b = dict(a, wx=w[0], wy=w[1], wz=w[2])
        r = attempt(pf, b, False)
        e = [r["roll_deg"], r["pitch"], r["heading"]]
        if turns:   # stay on the "one flip + one 360 shove-it" branch (landing flat has other solutions)
            e += [40 * (r["shove_turns"] - 1)]
        return e
    sol = least_squares(res, w_guess, args=(True,), x_scale=[5, 2, 5], diff_step=1e-3)
    sol = least_squares(res, sol.x, args=(True,), x_scale=[5, 2, 5], diff_step=1e-4)   # polish, same branch
    a.update(wx=float(sol.x[0]), wy=float(sol.x[1]), wz=float(sol.x[2]))
    r = attempt(pf, a, False)
    lines = ["# Nominal tre flip, starting when the feet leave the board (tools/tre_flip.py --solve, MuJoCo,",
             "# weights parked). Deck axes: x nose, y left, z up; pitch + = nose up; angles in deg, spins in rad/s.",
             f"# Result: {r['err']:.2f} deg from flat, {r['flip_turns']:.3f} flips, {r['shove_turns']:.3f} shove-it turns.",
             "nominal:"] + [f"  {k}: {a[k]:.5g}" for k in KEYS] + \
            ["# 1-sigma scatter for random attempts (keys ending in _rel are relative)", "sigma:"] + \
            [f"  {k}: {v}" for k, v in SIGMA.items()]
    open(CFG, "w").write("\n".join(lines) + "\n")
    print(f"nominal tre flip: w = ({a['wx']:.3f}, {a['wy']:.3f}, {a['wz']:.3f}) rad/s -> err {r['err']:.2f} deg, "
          f"{r['flip_turns']:.3f} flips, {r['shove_turns']:.3f} shove-its; wrote {CFG}")


def scatter(base, rng):
    a = dict(base)
    for k, s in SIGMA.items():
        if k.endswith("_rel"):
            a[k[:-4]] *= 1 + rng.normal(0, s)
        else:
            a[k] += rng.normal(0, s)
    return a


def chunk(seeds):
    pf = P.PopFlick()
    base = {k: float(v) for k, v in yaml.safe_load(open(CFG))["nominal"].items()}
    out = []
    for s in seeds:
        a = scatter(base, np.random.default_rng(int(s)))
        out.append(dict(seed=int(s), inputs=a, off=attempt(pf, a, False), on=attempt(pf, a, True)))
    return out


def mc(n):
    seeds = np.arange(5000, 5000 + n)
    with Pool(2) as p:
        res = sum(p.map(chunk, [seeds[0::2], seeds[1::2]]), [])
    off = np.array([r["off"]["err"] for r in res])
    on = np.array([r["on"]["err"] for r in res])
    print(f"{len(res)} tre flips (catch time scattered): landable (< 20 deg) off {100 * np.mean(off < 20):.0f} % -> "
          f"on {100 * np.mean(on < 20):.0f} %; median error {np.median(off):.1f} -> {np.median(on):.1f} deg")
    for k in ("roll_deg", "pitch", "heading"):
        print(f"  |{k}| median off {np.median([abs(r['off'][k]) for r in res]):5.1f}  on {np.median([abs(r['on'][k]) for r in res]):5.1f}")
    json.dump(res, open(os.path.join(HERE, "mc_tre.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--mc", type=int, default=0)
    a = ap.parse_args()
    if a.solve:
        solve()
    if a.mc:
        mc(a.mc)
