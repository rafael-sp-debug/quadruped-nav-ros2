"""Perception chain: LiDAR self filter -> /points_filtered -> /scan, plus the ArUco detector
and, with person_detection:=true, the person detector of the front camera.

    ros2 launch qnav_perception perception.launch.py robot:=a2 [rear_lidar:=true]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    from qnav_description.urdf_builder import load_config

    robot = LaunchConfiguration("robot").perform(context)
    rear = LaunchConfiguration("rear_lidar").perform(context).lower() == "true"
    sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    cfg = load_config()
    if robot not in cfg:
        raise RuntimeError(f"unknown robot '{robot}', expected one of {sorted(cfg)}")
    topics = [f"/{l['name']}/points" for l in cfg[robot]["lidars"] if rear or not l.get("optional")]
    params = os.path.join(get_package_share_directory("qnav_perception"), "config", "perception.yaml")
    common = {"use_sim_time": sim_time}
    people = LaunchConfiguration("person_detection").perform(context).lower() == "true"
    nodes = [
        Node(package="qnav_perception", executable="cloud_self_filter", name="cloud_self_filter", output="screen",
             parameters=[params, {"robot": robot, "input_topics": topics, **common}]),
        Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan",
             remappings=[("cloud_in", "/points_filtered"), ("scan", "/scan")], output="screen",
             parameters=[{"target_frame": "base_footprint", "transform_tolerance": 0.1, "min_height": 0.1,
                          "max_height": 1.2, "angle_min": -3.14159, "angle_max": 3.14159, "angle_increment": 0.0087,
                          "scan_time": 0.1, "range_min": 0.1, "range_max": 12.0, "use_inf": True, **common}]),
        Node(package="qnav_perception", executable="aruco_detector", name="aruco_detector", output="screen",
             parameters=[params, common]),
    ]
    if people:
        nodes.append(Node(package="qnav_perception", executable="person_detector", name="person_detector",
                          output="screen",
                          parameters=[LaunchConfiguration("detector_params").perform(context) or params, common]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="a2", description="go2 | a2 | as2"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("rear_lidar", default_value="false", description="include the optional rear LiDAR (a2)"),
        DeclareLaunchArgument("person_detection", default_value="false",
                              description="find people in the front camera image (/camera/people)"),
        DeclareLaunchArgument("detector_params", default_value="",
                              description="YAML of the person_detector node, to use another network; empty = perception.yaml"),
        OpaqueFunction(function=_setup),
    ])
