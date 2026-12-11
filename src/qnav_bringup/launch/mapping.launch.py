"""Build a map and a landmark map: sim + perception + slam_toolbox + landmark mapper (+ RViz).

    ros2 launch qnav_bringup mapping.launch.py robot:=a2 world:=office rviz:=false
    ros2 run qnav_bringup scenario_runner --world office --out /data/maps     # drive it (sim only)

Pieces that are not installed (perception, localization) are skipped with a warning.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from qnav_bringup.launch_utils import include_optional


def _setup(context):
    cfg = {k: LaunchConfiguration(k).perform(context)
           for k in ("robot", "world", "x", "y", "yaw", "gui", "rear_lidar", "walk", "landmarks")}
    share = get_package_share_directory("qnav_bringup")
    landmarks = cfg["landmarks"] or f"/tmp/qnav_{cfg['world']}_landmarks.yaml"
    actions = include_optional("qnav_sim", "sim.launch.py", {
        k: cfg[k] for k in ("robot", "world", "x", "y", "yaw", "gui", "rear_lidar", "walk")})
    actions += include_optional("qnav_perception", "perception.launch.py", {
        "robot": cfg["robot"], "rear_lidar": cfg["rear_lidar"], "use_sim_time": "true"})
    actions.append(Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
                        output="screen",
                        parameters=[os.path.join(share, "config", "slam_toolbox.yaml"), {"use_sim_time": True}]))
    actions += include_optional("qnav_localization", "localization.launch.py", {
        "mode": "mapping", "landmarks": landmarks, "use_sim_time": "true"})
    actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
                        arguments=["-d", os.path.join(share, "rviz", "nav.rviz")],
                        parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="a2", description="go2 | a2 | as2"),
        DeclareLaunchArgument("world", default_value="office", description="office | warehouse | corridor"),
        DeclareLaunchArgument("rviz", default_value="true", description="open RViz"),
        DeclareLaunchArgument("gui", default_value="false", description="open the Gazebo window"),
        DeclareLaunchArgument("rear_lidar", default_value="true", description="a2: use the optional rear LiDAR (360 degree coverage)"),
        DeclareLaunchArgument("walk", default_value="true",
                              description="visual only: animate the legs (trot) while the robot moves"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("landmarks", default_value="",
                              description="where the landmark mapper writes its yaml (default /tmp/qnav_<world>_landmarks.yaml)"),
        OpaqueFunction(function=_setup),
    ])
