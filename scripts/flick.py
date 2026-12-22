#!/usr/bin/env python3
"""Flick the board in Gazebo: give it the spin of a kickflip / varial flip / tre flip.

Gazebo has no 'initial velocity' setting, so this applies a torque for ONE physics step on the deck
(the ApplyLinkWrench system in worlds/flip_world.sdf). The angular impulse torque * dt equals the
angular momentum the flick should give:  L = I_board * w_release.  I_board and the clean release spins
come from config/flicks.yaml (computed from the same URDF by tools/validate_mujoco.py).

    ros2 run skateboard_sim flick.py kickflip
    ros2 run skateboard_sim flick.py tre_flip --roll-scale 1.08 --yaw-scale 0.92    # a sloppy flick

The board must be level and still (fresh launch). The spin is expressed in the board's starting frame.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trick", choices=["kickflip", "varial_flip", "tre_flip"])
    ap.add_argument("--roll-scale", type=float, default=1.0, help="multiply the flick (roll) spin, e.g. 1.1 = too hard")
    ap.add_argument("--yaw-scale", type=float, default=1.0, help="multiply the scoop (yaw) spin")
    ap.add_argument("--pitch", type=float, default=0.0, help="extra pitch spin, rad/s")
    ap.add_argument("--world", default="flip_world")
    ap.add_argument("--model", default="skateboard")
    ap.add_argument("--dt", type=float, default=0.001, help="physics step of the world, s")
    ap.add_argument("--dry-run", action="store_true", help="print the gz command without sending it")
    args = ap.parse_args(rclpy_args_stripped())

    cfg = yaml.safe_load(open(os.path.join(get_package_share_directory("skateboard_sim"), "config", "flicks.yaml")))
    I = np.array(cfg["inertia_home"])
    t = cfg["tricks"][args.trick]
    w = np.array(t["clean_spin"], float)
    w[0] *= args.roll_scale
    w[2] *= args.yaw_scale
    w[1] += args.pitch
    L = I @ w                       # angular momentum, world frame = board frame at release
    tau = L / args.dt               # applied for exactly one physics step
    msg = (f'entity: {{name: "{args.model}", type: MODEL}}, '
           f'wrench: {{torque: {{x: {tau[0]:.6f}, y: {tau[1]:.6f}, z: {tau[2]:.6f}}}}}')
    cmd = ["gz", "topic", "-t", f"/world/{args.world}/wrench", "-m", "gz.msgs.EntityWrench", "-p", msg]
    print(f"{args.trick}: release spin {np.round(w, 2)} rad/s (roll, pitch, yaw), angular momentum {np.round(L, 4)} N m s")
    print(f"perfect catch expected at t = {t['catch_time']} s after the flick")
    print(" ".join(cmd[:6]) + f" '{msg}'")
    if not args.dry_run:
        subprocess.run(cmd, check=True)


def rclpy_args_stripped():
    """Drop ROS arguments that `ros2 run` may append."""
    out, skip = [], False
    for a in sys.argv[1:]:
        if a == "--ros-args":
            skip = True
        elif not skip:
            out.append(a)
    return out


if __name__ == "__main__":
    main()
