"""Pop + flick world: gravity on, the PopFlick system, the front foot, IMU and ground truth bridged to ROS 2.

    ros2 launch skateboard_sim pop.launch.py                    # Gazebo GUI + RViz
    ros2 launch skateboard_sim pop.launch.py rviz:=false gz_flags:=-s   # headless (no windows)

Then:   ros2 run skateboard_sim run_attempt.py --solution best
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("skateboard_sim")
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([pkg, "launch", "sim.launch.py"])),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "bridge": LaunchConfiguration("bridge"),
            "rviz": LaunchConfiguration("rviz"),
            "gz_flags": LaunchConfiguration("gz_flags"),
        }.items())
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value=PathJoinSubstitution([pkg, "worlds", "pop_world.sdf"]),
                              description="pop_world.sdf, or pop_world_camera.sdf to save video frames"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("gz_flags", default_value=""),
        DeclareLaunchArgument("bridge", default_value=PathJoinSubstitution([pkg, "config", "bridge_pop.yaml"])),
        DeclareLaunchArgument("controller", default_value="true",
                              description="start flip_controller.py (weight-shift correction; per attempt control=0/1)"),
        sim,
        DeclareLaunchArgument("analyzer", default_value="true",
                              description="start trick_analyzer.py (phases + report after every attempt, IMU only)"),
        DeclareLaunchArgument("report_dir", default_value=os.path.join(os.path.expanduser("~"), "skateboard_reports")),
        TimerAction(period=8.0, actions=[
            Node(package="skateboard_sim", executable="flip_controller.py", output="screen",
                 condition=IfCondition(LaunchConfiguration("controller"))),
            Node(package="skateboard_sim", executable="trick_analyzer.py", output="screen",
                 parameters=[{"out_dir": LaunchConfiguration("report_dir")}],
                 condition=IfCondition(LaunchConfiguration("analyzer")))]),
    ])
