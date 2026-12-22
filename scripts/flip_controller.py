#!/usr/bin/env python3
"""ROS 2 node: weight-shift correction of a flip trick, from the IMU alone (the controller core is flip_control.py).

  /imu (1 kHz)         -> phase detection (ready / air / flick / free / caught) and attitude (gravity tilt, then gyro);
                          in the first 8 ms of the free rotation the body yaw rate says which trick it is (kickflip or
                          tre flip, trick_analysis.classify), and that picks the control goal (flip_control.GOALS)
  /joint_states        -> where the two weight pairs are (the motor encoders)
  /pop_flick/attempt   -> the attempt's catch time T (the "oracle": a stand-in until catch-time prediction exists)
                          and control=0/1 (correction off/on for this attempt)
  -> /weight_controller/joint_trajectory   pair targets (ros2_control PID tracks them)
  -> /flip_controller/status               Float64MultiArray, see STATUS below

Between attempts and until the foot has left the board, the pairs sit at the park point (config/inertia_map.yaml):
from there each can speed the spin up or slow it down by the same amount.

    ros2 run skateboard_sim flip_controller.py          (pop.launch.py starts it)
"""
import math
import os
import sys

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flip_control as fc  # noqa: E402

JOINTS = ["roll_weight_left_joint", "yaw_weight_front_joint"]
PHASES = ["ready", "air", "flick", "free", "catch"]
# status: [t since launch, phase index, target u_roll, target u_yaw, measured u_roll, measured u_yaw,
#          predicted landing error x (roll), y (pitch), z (heading) in deg, |error| deg, control on,
#          trick (0 kickflip, 1 tre flip), mean |body yaw rate| the classifier used (rad/s)]
STATUS = ("t,phase,u_cmd_roll,u_cmd_yaw,u_roll,u_yaw,pred_roll_deg,pred_pitch_deg,pred_heading_deg,pred_err_deg,"
          "control,trick,yaw_rate")
TRICK_CODES = {"kickflip": 0.0, "tre_flip": 1.0}


class FlipController(Node):
    def __init__(self):
        super().__init__("flip_controller", parameter_overrides=[Parameter("use_sim_time", value=True)])
        share = get_package_share_directory("skateboard_sim")
        self.declare_parameter("inertia_map", os.path.join(share, "config", "inertia_map.yaml"))
        self.declare_parameter("pred_dt", 0.002)       # C predictor: a plan takes ~0.3 ms
        self.declare_parameter("ctrl_dt", 0.01)
        self.imap = fc.InertiaMap(self.get_parameter("inertia_map").value)
        self.pred_dt = float(self.get_parameter("pred_dt").value)
        self.ctrl_dt = float(self.get_parameter("ctrl_dt").value)
        q = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_traj = self.create_publisher(JointTrajectory, "/weight_controller/joint_trajectory", 10)
        self.pub_status = self.create_publisher(Float64MultiArray, "/flip_controller/status", 50)
        self.create_subscription(Imu, "/imu", self.on_imu, q)
        self.create_subscription(JointState, "/joint_states", self.on_joints, q)
        self.create_subscription(String, "/pop_flick/attempt", self.on_attempt, 10)
        self.u_now = self.imap.park.copy()
        self.T_rel, self.control, self.armed = 0.30, True, False
        self.reset()
        self.create_timer(1.0, self.keep_parked_when_idle)
        self.get_logger().info(f"flip controller ready; park u = {np.round(self.imap.park, 3)}")

    # ---------------------------------------------------------------------------------------------- inputs
    def reset(self):
        self.det = fc.PhaseDetector()
        self.att = fc.AttitudeEstimator()
        self.ring = []
        self.ctl = None
        self.t_catch = None
        self.parked_after = False

    def on_attempt(self, msg):
        kv = dict(tok.split("=", 1) for tok in msg.data.split() if "=" in tok)
        self.T_rel = float(kv.get("T", kv.get("catch_time", 0.30)))
        self.control = kv.get("control", "1") not in ("0", "false", "off")
        self.reset()
        self.armed = True
        self.send(self.imap.park, 0.15)

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in JOINTS):
            self.u_now = self.imap.from_joint([pos[j] for j in JOINTS])

    def on_imu(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        an = float(np.linalg.norm(a))
        if not self.armed:
            return
        phase = self.det.update(t, an, w)
        # attitude: while held, the tilt from gravity (only samples that read about 1 g); always integrate the gyro
        if phase == "ready" and abs(an - fc.G) < 1.0:
            self.ring.append(a)
            self.ring = self.ring[-100:]
            self.att.acc_sum, self.att.acc_n = np.sum(self.ring, 0), len(self.ring)
            self.att.lock_tilt()
            self.att.t_last = t
        else:
            self.att.gyro(t, w)
        if self.det.t_launch is not None and self.t_catch is None:
            self.t_catch = self.det.t_launch + self.T_rel
        tl = t - self.det.t_launch if self.det.t_launch is not None else float("nan")

        if phase == "free" and self.t_catch is not None and t < self.t_catch and self.det.trick is not None:
            if self.ctl is None:                                    # the trick is known: its goal sets the weights
                self.ctl = fc.FlipCorrector(self.imap, ctrl_dt=self.ctrl_dt, pred_dt=self.pred_dt,
                                            **fc.GOALS[self.det.trick])
                self.ctl.start(t, self.t_catch, self.u_now)
                self.get_logger().info(f"free rotation: {self.det.trick} (|yaw rate| {self.det.yaw_rate:.1f} rad/s)")
            n_before = len(self.ctl.log)
            if self.control:
                self.ctl.update(t, self.att.R, w, self.u_now)
            if len(self.ctl.log) > n_before:                       # a new plan: send it to the motors
                u = self.ctl.u_cmd
                dur = max(self.ctrl_dt, float(np.max(np.abs(u - self.u_now) / np.array(fc.RATE))))
                self.send(u, dur)
                e = self.ctl.log[-1]
                self.status(tl, phase, u, e[3:6], e[6])
            elif not self.control and (len(self.ctl.log) == 0 or t >= self.ctl.next_t):
                # correction off: still report the prediction for the parked weights, at the same rate
                self.ctl.next_t = t + self.ctrl_dt
                self.ctl.L_sum += self.ctl.momentum(self.att.R, w, self.u_now)
                self.ctl.L_n += 1
                RT = self.ctl.pred.run(self.att.R, self.ctl.L_sum / self.ctl.L_n, self.u_now,
                                       self.u_now[None], self.t_catch - t)
                e = np.degrees(fc.landing_error(RT)[0])
                self.ctl.log.append((t, *self.u_now, *e, float(np.linalg.norm(e))))
                self.status(tl, phase, self.u_now, e, float(np.linalg.norm(e)))
        elif self.t_catch is not None and t >= self.t_catch + 0.05 and not self.parked_after:
            self.parked_after = True                               # caught: back to the park point
            self.send(self.imap.park, 0.15)
            self.armed = False
            self.status(tl, "catch", self.imap.park, [math.nan] * 3, math.nan)

    def keep_parked_when_idle(self):
        if not self.armed:
            self.send(self.imap.park, 0.15)

    # ---------------------------------------------------------------------------------------------- outputs
    def send(self, u, duration):
        q = self.imap.to_joint(np.clip(u, -1, 1))
        tr = JointTrajectory()
        tr.joint_names = JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        sec = int(duration)
        pt.time_from_start = Duration(sec=sec, nanosec=int((duration - sec) * 1e9))
        tr.points = [pt]
        self.pub_traj.publish(tr)

    def status(self, tl, phase, u_cmd, e_xyz, e_norm):
        m = Float64MultiArray()
        m.data = [float(tl), float(PHASES.index(phase) if phase in PHASES else -1), float(u_cmd[0]), float(u_cmd[1]),
                  float(self.u_now[0]), float(self.u_now[1]), *[float(v) for v in e_xyz], float(e_norm),
                  1.0 if self.control else 0.0, TRICK_CODES.get(self.det.trick, math.nan),
                  float(self.det.yaw_rate) if self.det.yaw_rate is not None else math.nan]
        self.pub_status.publish(m)


def main():
    rclpy.init()
    node = FlipController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
