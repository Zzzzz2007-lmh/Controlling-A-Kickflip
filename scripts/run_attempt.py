#!/usr/bin/env python3
"""Run kickflip or tre-flip attempts in the pop world (pop.launch.py) and record them.

Kickflip: ready (tail held down) -> pop -> flick -> free rotation -> catch -> landing.
Tre flip: the foot work of a tre flip (both feet, starting before the pop) is not modelled, so the attempt starts
when the feet have left the board: ready (held in the air) -> free rotation (started by a 1-step velocity impulse,
spin and centre-of-mass velocity from config/tre_flip.yaml) -> catch -> landing.
For each attempt this node sends the inputs to the PopFlick Gazebo system, records the IMU and the ground truth,
and writes
    <out>/attempt_<id>.csv   1 kHz: time since the pop (tre flip: since the feet left), phase label, IMU (gyro,
                             accel), true pose/velocities, foot force and position, weight positions
    <out>/summary.csv        one row per attempt: inputs + result at the catch (error, rolls, height, drift, ...)

Examples
    ros2 run skateboard_sim run_attempt.py --solution best                 # the best flick from the search
    ros2 run skateboard_sim run_attempt.py --solution best --vh 2.4        # ... with one input changed
    ros2 run skateboard_sim run_attempt.py --no-flick                      # an ollie: pop only
    ros2 run skateboard_sim run_attempt.py --random 50 --seed 1            # 50 attempts with normal scatter
                                                                           #   (config/attempt_distribution.yaml)
    ros2 run skateboard_sim run_attempt.py --random 20 --control both      # each attempt without, then with,
                                                                           #   the weight correction
    ros2 run skateboard_sim run_attempt.py --trick tre_flip                # the nominal tre flip
    ros2 run skateboard_sim run_attempt.py --trick tre_flip --random 20 --control both
Weight correction (flip_controller.py, started by pop.launch.py): --control on (default), off, or both.
Inputs (SI units, angles in degrees): v0 pop speed, w0 pop pitch rate, delay pop->flick, T catch time,
vh/vz foot speeds relative to the falling board, theta foot angle (+ = toward the right edge), xs/ys flick start.
Tre flip inputs: wx wy wz spin in deck axes (rad/s), cvx cvy cvz centre-of-mass velocity (m/s), roll pitch yaw
start attitude (deg, pitch + = nose up), z start height of the deck (m), T catch time (s, from the feet leaving).
"""
import argparse
import csv
import datetime
import math
import os
import time

import numpy as np
import yaml
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, WrenchStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String

KEYS = ("v0", "w0", "delay", "T", "vh", "vz", "theta", "xs", "ys")
TRE_KEYS = ("wx", "wy", "wz", "cvx", "cvy", "cvz", "roll", "pitch", "yaw", "z", "T")
DEFAULTS = dict(v0=5.0, w0=5.0, delay=0.05, T=0.30, theta=30.0, xs=0.13, ys=0.01)
RESULT_KEYS = ("err", "roll_turns", "shove_turns", "nose_pitch", "heading", "tilt", "dz", "dz_extra", "drift", "drift_x",
               "drift_y", "vz_end", "peak_F", "t_contact", "caught")


def stamp(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def parse_kv(s):
    out = {}
    for tok in s.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


class Runner(Node):
    def __init__(self):
        super().__init__("pop_flick_runner", parameter_overrides=[Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=5000, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(String, "/pop_flick/attempt", 10)
        self.create_subscription(String, "/pop_flick/events", self.on_event, 100)
        self.create_subscription(Imu, "/imu", self.on_imu, q)
        self.create_subscription(Odometry, "/pop_flick/truth", self.on_truth, q)
        self.create_subscription(WrenchStamped, "/pop_flick/foot", self.on_foot, q)
        self.create_subscription(PoseStamped, "/pop_flick/foot_pose", self.on_foot_pose, q)
        self.settle = None
        self.create_subscription(JointState, "/joint_states", self.on_joints, q)
        self.create_subscription(Float64MultiArray, "/flip_controller/status", self.on_status, q)
        self.reset()

    def reset(self):
        self.events, self.imu, self.truth, self.foot, self.joints, self.ctl = [], [], [], [], [], []
        self.foot_pose = []

    def on_joints(self, m):
        pos = dict(zip(m.name, m.position))
        if "roll_weight_left_joint" in pos and "yaw_weight_front_joint" in pos:
            self.joints.append((stamp(m), pos["roll_weight_left_joint"], pos["yaw_weight_front_joint"]))

    def on_status(self, m):
        self.ctl.append(tuple(m.data))

    def on_event(self, msg):
        self.events.append(parse_kv(msg.data))

    def on_imu(self, m):
        a, w = m.linear_acceleration, m.angular_velocity
        self.imu.append((stamp(m), w.x, w.y, w.z, a.x, a.y, a.z))

    def on_truth(self, m):
        p, o, v, w = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear, m.twist.twist.angular
        self.truth.append((stamp(m), p.x, p.y, p.z, o.w, o.x, o.y, o.z, v.x, v.y, v.z, w.x, w.y, w.z))

    def on_foot(self, m):
        f = m.wrench.force
        self.foot.append((stamp(m), f.x, f.y, f.z))

    def on_foot_pose(self, m):
        p = m.pose.position
        self.foot_pose.append((stamp(m), p.x, p.y, p.z))

    def wait_ready(self, timeout=60.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.pub.get_subscription_count() > 0 and self.count_publishers("/pop_flick/events") > 0:
                # give the flip controller (if running) time to be discovered, so its status is recorded from attempt 1
                t1 = time.time()
                while time.time() - t1 < 10.0 and self.count_publishers("/flip_controller/status") == 0:
                    rclpy.spin_once(self, timeout_sec=0.1)
                t1 = time.time()                    # and until joint states and IMU samples actually arrive
                self.reset()
                while time.time() - t1 < 10.0 and not (self.joints and self.imu):
                    rclpy.spin_once(self, timeout_sec=0.05)
                t1 = time.time()
                while time.time() - t1 < 1.0:
                    rclpy.spin_once(self, timeout_sec=0.05)
                return True
        return False

    def attempt(self, aid, inputs, flick=True, timeout=120.0, control=True, trick="kickflip"):
        self.reset()
        if trick == "tre_flip":
            s = f"id={aid} start=free " + " ".join(f"{k}={inputs[k]:.6g}" for k in TRE_KEYS if k in inputs)
        else:
            s = f"id={aid} " + " ".join(f"{k}={inputs[k]:.6g}" for k in KEYS
                                        if k in inputs and (flick or k not in ("vh", "vz")))
            if not flick:
                s += " flick=0"
        s += f" control={int(control)}"
        if self.settle is not None:
            s += f" settle={self.settle:g}"
        self.pub.publish(String(data=s))
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if any(e.get("event") == "done" and e.get("id") == str(aid) for e in self.events):
                for _ in range(20):           # let the last samples arrive
                    rclpy.spin_once(self, timeout_sec=0.01)
                return True
        self.get_logger().error(f"attempt {aid}: no 'done' event after {timeout:.0f} s")
        return False


def phase_times(events, aid):
    ev = {e["event"]: e for e in events if e.get("id") == str(aid)}
    sim = {k: float(v["sim"]) for k, v in ev.items() if "sim" in v}
    return ev, sim


def label(ts, sim):
    """phase for absolute sim times ts: ready, air, flick, free, caught/after"""
    lab = np.full(len(ts), "ready", dtype=object)
    order = [("launch", "air"), ("foot_on", "flick"), ("foot_off", "free"), ("catch", "catch"), ("done", "after")]
    for ev, name in order:
        if ev in sim:
            lab[ts >= sim[ev] - 1e-9] = name
    return lab


def write_attempt(path, node, sim, joint_full):
    imu = np.array(node.imu) if node.imu else np.zeros((0, 7))
    jt = np.array(node.joints) if node.joints else np.zeros((0, 3))
    if len(jt):
        jt[:, 1:] /= joint_full                       # weight pair positions as u: -1 fully in .. +1 fully out
    tr = np.array(node.truth) if node.truth else np.zeros((0, 14))
    ft = np.array(node.foot) if node.foot else np.zeros((0, 4))
    fp = np.array(node.foot_pose) if node.foot_pose else np.zeros((0, 4))
    if "ready" in sim:
        imu, tr, ft, fp = (a[a[:, 0] >= sim["ready"] - 1e-9] for a in (imu, tr, ft, fp))
    t_launch = sim.get("launch", 0.0)

    def nearest(src, ts, ncol):
        if len(src) == 0:
            return np.full((len(ts), ncol), np.nan)
        i = np.clip(np.searchsorted(src[:, 0], ts), 0, len(src) - 1)
        j = np.clip(i - 1, 0, len(src) - 1)
        k = np.where(np.abs(src[j, 0] - ts) < np.abs(src[i, 0] - ts), j, i)
        return src[k, 1:]

    ts = imu[:, 0]
    TR, FT, JT, FP = nearest(tr, ts, 13), nearest(ft, ts, 3), nearest(jt, ts, 2), nearest(fp, ts, 3)
    lab = label(ts, sim)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z",
                    "pos_x", "pos_y", "pos_z", "q_w", "q_x", "q_y", "q_z",
                    "com_vel_x", "com_vel_y", "com_vel_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
                    "foot_fx", "foot_fy", "foot_fz", "u_roll", "u_yaw", "foot_px", "foot_py", "foot_pz"])
        for r in range(len(ts)):
            w.writerow([f"{ts[r] - t_launch:.4f}", lab[r]] + [f"{v:.6g}" for v in imu[r, 1:]]
                       + [f"{v:.6g}" for v in TR[r]] + [f"{v:.6g}" for v in FT[r]] + [f"{v:.5g}" for v in JT[r]]
                       + [f"{v:.5g}" for v in FP[r]])
    if node.ctl:                                      # the controller's plans: one row per control step
        with open(path.replace(".csv", "_control.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "phase", "u_cmd_roll", "u_cmd_yaw", "u_roll", "u_yaw", "pred_roll_deg", "pred_pitch_deg",
                        "pred_heading_deg", "pred_err_deg", "control", "trick", "yaw_rate"])
            for row in node.ctl:
                w.writerow([f"{v:.6g}" for v in row])
    return len(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trick", choices=("kickflip", "tre_flip"), default="kickflip",
                    help="kickflip (pop + foot flick) or tre_flip (starts when the feet leave the board)")
    ap.add_argument("--solution", default=None, help="start from a named flick in config/flick_solutions.yaml")
    for k in dict.fromkeys(KEYS + TRE_KEYS):
        ap.add_argument(f"--{k}", type=float, default=None)
    ap.add_argument("--no-flick", action="store_true", help="pop only (an ollie without the front foot)")
    ap.add_argument("--random", type=int, default=0, help="run N attempts with normal scatter")
    ap.add_argument("--dist", default=None, help="scatter file (default config/attempt_distribution.yaml)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output folder (default ~/skateboard_runs/<time>)")
    ap.add_argument("--control", choices=("on", "off", "both"), default="on",
                    help="weight correction by flip_controller.py: on, off, or both (each attempt twice)")
    ap.add_argument("--settle", type=float, default=None,
                    help="seconds to keep recording after the catch hold (default: the world's 0.8 s; shorter saves "
                         "rendering time when filming)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="wall-clock seconds to wait for one attempt (rendering a camera slows Gazebo down)")
    args = ap.parse_args()

    share = get_package_share_directory("skateboard_sim")
    im = yaml.safe_load(open(os.path.join(share, "config", "inertia_map.yaml")))
    joint_full = np.array([im["joint_full_roll"], im["joint_full_yaw"]])
    tre = args.trick == "tre_flip"
    if tre:
        cfg = yaml.safe_load(open(os.path.join(share, "config", "tre_flip.yaml")))
        dist = yaml.safe_load(open(args.dist)) if args.dist else cfg
        base = {k: float(v) for k, v in cfg["nominal"].items()}
        keys = TRE_KEYS
        flick = False
    else:
        sols = yaml.safe_load(open(os.path.join(share, "config", "flick_solutions.yaml")))
        dist = yaml.safe_load(open(args.dist or os.path.join(share, "config", "attempt_distribution.yaml")))
        base = dict(DEFAULTS)
        name = args.solution or (dist.get("base") if args.random else None)
        if name:
            base.update({k: float(v) for k, v in sols[name].items() if k in KEYS})
        keys = KEYS
    for k in keys:
        if getattr(args, k) is not None:
            base[k] = getattr(args, k)
    if not tre:
        flick = not args.no_flick and "vh" in base and "vz" in base
        if not args.no_flick and not flick:
            print("no flick inputs given (use --solution or --vh/--vz): running the pop only")

    out = args.out or os.path.join(os.path.expanduser("~"), "skateboard_runs",
                                   datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    sig = dist.get("sigma", {})
    plans = []
    for i in range(max(1, args.random)):
        a = dict(base)
        if args.random:
            for k, s in sig.items():
                if k.endswith("_rel"):
                    kk = k[:-4]
                    if kk in a:
                        a[kk] = a[kk] * (1 + rng.normal(0, s))
                elif k in a:
                    a[k] = a[k] + rng.normal(0, s)
        plans.append(a)

    rclpy.init()
    node = Runner()
    if not node.wait_ready():
        print("PopFlick not found: is `ros2 launch skateboard_sim pop.launch.py` running?")
        return
    node.settle = args.settle
    rows = []
    modes = {"on": [True], "off": [False], "both": [False, True]}[args.control]
    aid = 0
    for i, a, ctl in [(i, a, c) for i, a in enumerate(plans) for c in modes]:
        aid += 1
        ok = node.attempt(aid, a, flick=flick, timeout=args.timeout, control=ctl, trick=args.trick)
        ev, sim = phase_times(node.events, aid)
        n = write_attempt(os.path.join(out, f"attempt_{aid:03d}.csv"), node, sim, joint_full)
        res = ev.get("catch", {})
        row = {"id": aid, "trick": args.trick, "plan": i + 1, "control": int(ctl),
               "sim_launch": f"{sim.get('launch', float('nan')):.6f}", **{k: a.get(k, "") for k in keys}, "flick": int(flick),
               **{k: res.get(k, "") for k in RESULT_KEYS}, "samples": n, "complete": int(ok)}
        rows.append(row)
        if res:
            print(f"attempt {aid} (plan {i + 1}, correction {'on' if ctl else 'off'}): "
                  f"error {float(res['err']):5.1f} deg, rolls {float(res['roll_turns']):.3f}, "
                  f"shove-it {float(res.get('shove_turns', 0) or 0):.3f}, "
                  f"height vs ballistic {100 * float(res['dz_extra']):+.0f} cm, drift {100 * float(res['drift']):.0f} cm, "
                  f"{'caught' if res.get('caught') == '1' else 'NOT caught'}")
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    def clean(r):
        try:
            return float(r["err"]) < 20 and float(r["drift"]) < 0.20
        except (KeyError, ValueError):
            return False
    for ctl in modes:
        sel = [r for r in rows if r["control"] == int(ctl)]
        errs = [float(r["err"]) for r in sel if r.get("err") not in ("", None)]
        print(f"correction {'on ' if ctl else 'off'}: {sum(r.get('caught') == '1' for r in sel)}/{len(sel)} caught, "
              f"{sum(clean(r) for r in sel)}/{len(sel)} clean (< 20 deg), median error "
              f"{np.median(errs) if errs else float('nan'):.1f} deg")
    print(f"files in {out}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
