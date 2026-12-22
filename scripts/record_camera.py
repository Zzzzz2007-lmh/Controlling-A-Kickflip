#!/usr/bin/env python3
"""Save the slow-motion camera of worlds/pop_world_camera.sdf as JPEG frames named by simulation time.

Gazebo only renders a camera that has a subscriber, so this node also switches the camera on. The camera renders
300 frames per simulated second; at 30 fps that is 10x slow motion. Frame names are the simulation time in ns,
so frames line up with the IMU and ground-truth CSVs written by run_attempt.py.

    ros2 launch skateboard_sim pop.launch.py world:=<share>/worlds/pop_world_camera.sdf \\
        bridge:=<share>/config/bridge_pop_camera.yaml
    ros2 run skateboard_sim record_camera.py --out /tmp/frames        # leave running during the attempt
    ros2 run skateboard_sim run_attempt.py --solution best
"""
import argparse
import os

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class Recorder(Node):
    def __init__(self, out, quality):
        super().__init__("record_camera")
        self.out, self.quality, self.n = out, quality, 0
        os.makedirs(out, exist_ok=True)
        self.create_subscription(Image, "/slowmo/image", self.on_image,
                                 QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))

    def on_image(self, m):
        ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        ch = 4 if m.encoding in ("rgba8", "bgra8") else 3
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // ch, ch)[:, :m.width, :3]
        if m.encoding.startswith("bgr"):
            a = a[:, :, ::-1]
        PILImage.fromarray(a).save(os.path.join(self.out, f"{ns:015d}.jpg"), quality=self.quality)
        self.n += 1
        if self.n % 100 == 0:
            self.get_logger().info(f"{self.n} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/skateboard_frames")
    ap.add_argument("--quality", type=int, default=92)
    a, _ = ap.parse_known_args()
    rclpy.init()
    n = Recorder(a.out, a.quality)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
