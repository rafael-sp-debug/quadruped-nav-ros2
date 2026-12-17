"""Localization: map_server + AMCL + landmark_map + pose_fusion (mode:=localization), or only the
landmark mapper (mode:=mapping; slam_toolbox is started by the bringup launch).

    ros2 launch qnav_localization localization.launch.py map:=/data/maps/office.yaml landmarks:=/data/maps/office_landmarks.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    pkg = get_package_share_directory("qnav_localization")
    params = os.path.join(pkg, "config", "localization.yaml")
    mode = LaunchConfiguration("mode").perform(context)
    landmarks = LaunchConfiguration("landmarks").perform(context)
    use_sim = {"use_sim_time": LaunchConfiguration("use_sim_time").perform(context).lower() == "true"}
    scan_topic = LaunchConfiguration("scan_topic").perform(context)
    if mode not in ("localization", "mapping"):
        raise RuntimeError(f"mode must be localization or mapping, got {mode!r}")

    if mode == "mapping":
        return [Node(package="qnav_localization", executable="landmark_map", name="landmark_map", output="screen",
                     parameters=[params, use_sim, {"mode": "mapping", "robot_pose_source": "tf",
                                                   "landmarks_file": landmarks}])]
    return [
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[params, use_sim, {"yaml_filename": LaunchConfiguration("map").perform(context)}]),
        Node(package="nav2_amcl", executable="amcl", name="amcl", output="screen",
             parameters=[params, use_sim, {"scan_topic": scan_topic}]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_localization",
             output="screen", parameters=[params, use_sim]),
        Node(package="qnav_localization", executable="landmark_map", name="landmark_map", output="screen",
             parameters=[params, use_sim, {"mode": "localization", "robot_pose_source": "amcl",
                                           "landmarks_file": landmarks}]),
        Node(package="qnav_localization", executable="pose_fusion", name="pose_fusion", output="screen",
             parameters=[params, use_sim]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value="map.yaml", description="occupancy map yaml (localization)"),
        DeclareLaunchArgument("landmarks", default_value="landmarks.yaml",
                              description="landmark yaml: loaded in localization mode, written in both"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("scan_topic", default_value="/scan",
                              description="LaserScan topic AMCL reads (/scan_static = moving objects removed)"),
        DeclareLaunchArgument("mode", default_value="localization", description="localization | mapping"),
        OpaqueFunction(function=_setup),
    ])
