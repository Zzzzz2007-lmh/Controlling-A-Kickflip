"""Gazebo (Harmonic) + ros2_control + RViz.

    ros2 launch skateboard_sim sim.launch.py            # zero-g flip world, RViz on
    ros2 launch skateboard_sim sim.launch.py rviz:=false

Then, in another terminal:
    ros2 run skateboard_sim move_weights.py --roll 1.0 --yaw -1.0     # move the weight pairs
    ros2 run skateboard_sim flick.py kickflip                          # spin the board like a flick
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = get_package_share_directory("skateboard_sim")
    pkg = FindPackageShare("skateboard_sim")
    world = LaunchConfiguration("world")
    rviz = LaunchConfiguration("rviz")
    gz_flags = LaunchConfiguration("gz_flags")

    robot_description = ParameterValue(
        Command(["xacro ", PathJoinSubstitution([pkg, "urdf", "skateboard.urdf.xacro"]), " use_gazebo:=true"]),
        value_type=str)

    # lets Gazebo resolve package://skateboard_sim/meshes/... in the URDF
    resource_path = AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(share))

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": ["-r -v 3 ", gz_flags, " ", world], "on_exit_shutdown": "true"}.items())

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": robot_description, "use_sim_time": True}])

    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "skateboard", "-z", "1.5"])

    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                  parameters=[{"config_file": LaunchConfiguration("bridge"),
                               "use_sim_time": True}])

    # generous switch timeout: with a camera rendering (pop_world_camera.sdf) simulated time runs slowly
    jsb = Node(package="controller_manager", executable="spawner",
               arguments=["joint_state_broadcaster", "--switch-timeout", "60"])
    weights = Node(package="controller_manager", executable="spawner",
                   arguments=["weight_controller", "--switch-timeout", "60"])

    rviz_node = Node(package="rviz2", executable="rviz2", condition=IfCondition(rviz),
                     arguments=["-d", PathJoinSubstitution([pkg, "rviz", "skateboard.rviz"])],
                     parameters=[{"use_sim_time": True}])

    return LaunchDescription([
        DeclareLaunchArgument("world", default_value=PathJoinSubstitution([pkg, "worlds", "flip_world.sdf"])),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("bridge", default_value=PathJoinSubstitution([pkg, "config", "bridge.yaml"])),
        DeclareLaunchArgument("gz_flags", default_value="", description="extra gz sim flags, e.g. -s for no GUI"),
        resource_path, gazebo, rsp, spawn, bridge,
        # start the controllers only after the board exists in Gazebo
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb])),
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[weights])),
        rviz_node,
    ])
