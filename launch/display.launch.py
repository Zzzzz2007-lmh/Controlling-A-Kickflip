"""RViz only: look at the model and move the joints with sliders (no Gazebo).

    ros2 launch skateboard_sim display.launch.py
"""
from launch import LaunchDescription
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("skateboard_sim")
    xacro_file = PathJoinSubstitution([pkg, "urdf", "skateboard.urdf.xacro"])
    robot_description = ParameterValue(Command(["xacro ", xacro_file, " use_gazebo:=false"]), value_type=str)

    return LaunchDescription([
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        # sliders for the two actuated joints; mimic joints follow automatically
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui"),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", PathJoinSubstitution([pkg, "rviz", "skateboard.rviz"])]),
    ])
