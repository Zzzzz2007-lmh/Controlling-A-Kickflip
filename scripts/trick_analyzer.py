#!/usr/bin/env python3
"""Trick analyzer: a separate process that watches the deck IMU, finds each attempt and its phases, and writes
a report after it (trick_analysis.py does the analysis, trick_report.py draws the slide).

  in   /imu                     the only data used for the phases and the attitude
  in   /flip_controller/status  (optional) what the weights did, for the control part of the report
  out  /trick_report            std_msgs/String, JSON: verdict, phases, numbers, advice
  out  <out_dir>/attempt_NNN.png and .json

    ros2 run skateboard_sim trick_analyzer.py --ros-args -p out_dir:=$HOME/skateboard_reports
(pop.launch.py starts it with analyzer:=true, the default.)
"""
import collections
import json
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray, String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trick_analysis as ta  # noqa: E402
import trick_report as tr    # noqa: E402

BUFFER_S = 4.0          # seconds of IMU kept
AFTER_CATCH_S = 0.6     # wait this long after the catch (landing) before reporting
NO_CATCH_S = 1.5        # report anyway this long after the take-off if no catch is seen


class TrickAnalyzer(Node):
    def __init__(self):
        super().__init__("trick_analyzer", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.declare_parameter("out_dir", os.path.join(os.path.expanduser("~"), "skateboard_reports"))
        self.declare_parameter("title", "")         # empty: "<identified trick> attempt"
        self.out_dir = self.get_parameter("out_dir").value
        os.makedirs(self.out_dir, exist_ok=True)
        q = QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Imu, "/imu", self.on_imu, q)
        self.create_subscription(Float64MultiArray, "/flip_controller/status", self.on_status, q)
        self.pub = self.create_publisher(String, "/trick_report", 10)
        self.buf = collections.deque()
        self.ctl = []
        self.n = 0
        self.mm = tr.mm_per_u()
        self.reset()
        self.get_logger().info(f"trick analyzer: reports go to {self.out_dir}")

    def reset(self):
        self.det = ta.PhaseDetector()
        self.ctl = []
        self.t_rest = None
        self.rest_before = 0.0
        self.t_rest_end = -1e9

    def on_status(self, m):
        if self.det.t_launch is not None:          # only during an attempt
            self.ctl.append(tuple(m.data))

    def on_imu(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        g = (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
        a = (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)
        self.buf.append((t, *g, *a))
        while self.buf and t - self.buf[0][0] > BUFFER_S:
            self.buf.popleft()
        an = float(np.linalg.norm(a))
        if self.det.phase == "ready":               # how long the board has been resting (held, ~1 g)
            if abs(an - ta.G) < 1.5:
                if self.t_rest is None:
                    self.t_rest = t
            elif self.t_rest is not None:            # just left rest: remember how long it lasted
                # (a blip back to ~1 g within 50 ms of a long rest, e.g. a spinning tre-flip start, keeps the long one)
                recent = self.rest_before if t - self.t_rest_end < 0.05 else 0.0
                self.rest_before = max(t - self.t_rest, recent)
                self.t_rest_end = t
                self.t_rest = None
        was_ready = self.det.phase == "ready"
        self.det.update(t, an, g)
        d = self.det
        if d.t_launch is None:
            return
        # how long the board rested before this take-off; still "resting" by the accelerometer when the take-off is
        # found by the spin alone (a tre flip's spin can read about 1 g on the IMU)
        rest = self.rest_before if self.t_rest is None else max(self.rest_before, t - self.t_rest)
        if was_ready and rest < 0.2:                  # no proper wind-up before this "take-off" (e.g. spawning): ignore
            self.reset()
            return
        if (d.t_catch is not None and t > d.t_catch + AFTER_CATCH_S) or (t > d.t_launch + NO_CATCH_S):
            self.report(d.t_launch)
            self.reset()

    def report(self, t_launch):
        data = np.array([r for r in self.buf if r[0] >= t_launch - 0.5])
        t, gyro, acc = data[:, 0], data[:, 1:4], data[:, 4:7]
        res = ta.analyze(t, gyro, acc)
        ctl = ta.control_summary(self.ctl, None, self.mm, res.get("trick", {}).get("kind")) if self.ctl else None
        self.n += 1
        base = os.path.join(self.out_dir, f"attempt_{self.n:03d}")
        title = self.get_parameter("title").value or f"{res.get('trick', {}).get('name', 'Trick')} attempt"
        try:
            tr.render(t, gyro, acc, res, ctl, base + ".png", f"{title} {self.n}")
        except Exception as e:   # a drawing problem must not stop the analysis
            self.get_logger().error(f"report drawing failed: {e}")
        summary = {k: v for k, v in res.items() if k != "attitude_trace"}
        if ctl:
            summary["control"] = {k: v for k, v in ctl.items() if k != "series"}
        json.dump(summary, open(base + ".json", "w"), indent=1, default=float)
        self.pub.publish(String(data=json.dumps(summary, default=float)))
        ca = res.get("catch_attitude")
        self.get_logger().info(f"attempt {self.n} ({res.get('trick', {}).get('name', '?')}): {res['verdict']}"
                               + (f", {ca['error_deg']:.1f} deg from flat" if ca else "") + f" -> {base}.png")


def main():
    rclpy.init()
    n = TrickAnalyzer()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
