#!/usr/bin/env python3
"""Move the two weight pairs (a small rclpy example node).

Positions are normalised: -1 = fully IN, 0 = home (mid-travel), +1 = fully OUT.
The move is a straight line at the given duration; the trajectory controller turns it into rope force.

    ros2 run skateboard_sim move_weights.py --roll 1.0 --yaw -1.0 --time 0.15
"""
import argparse
import sys

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# joint limits (must match urdf/generated_properties.xacro)
ROLL_LIMIT = 0.068712   # rad on the concave arc  (+-32.7 mm of rope travel)
YAW_LIMIT = 0.0785      # m


class MoveWeights(Node):
    def __init__(self, roll, yaw, t):
        super().__init__("move_weights")
        self.pub = self.create_publisher(JointTrajectory, "/weight_controller/joint_trajectory", 10)
        self.msg = JointTrajectory()
        self.msg.joint_names = ["roll_weight_left_joint", "yaw_weight_front_joint"]
        p = JointTrajectoryPoint()
        p.positions = [max(-1, min(1, roll)) * ROLL_LIMIT, max(-1, min(1, yaw)) * YAW_LIMIT]
        p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        self.msg.points = [p]
        self.timer = self.create_timer(0.5, self.send)   # give discovery a moment

    def send(self):
        self.pub.publish(self.msg)
        self.get_logger().info(f"sent roll={self.msg.points[0].positions[0]:.4f} rad, "
                               f"yaw={self.msg.points[0].positions[1]:.4f} m")
        self.timer.cancel()
        raise SystemExit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roll", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--time", type=float, default=0.15, help="seconds to reach the target")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = MoveWeights(args.roll, args.yaw, args.time)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
