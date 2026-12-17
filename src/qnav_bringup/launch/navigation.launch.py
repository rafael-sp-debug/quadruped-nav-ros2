"""Navigate on a saved map: sim + perception + localization + Nav2 + route manager (+ RViz).

    ros2 launch qnav_bringup navigation.launch.py robot:=a2 world:=office rviz:=false
    ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute "{name: patrol, loop: false}"

The robot is spawned at x, y, yaw and the same pose is sent once to /initialpose (initial_pose:=false
to skip it, e.g. when placing the pose by hand in RViz).
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from qnav_bringup.launch_utils import include_optional, truthy


def without_prediction(params: str) -> str:
    """A copy of the Nav2 parameters with both people plugins switched off."""
    with open(params) as f:
        tree = yaml.safe_load(f)
    tree["controller_server"]["ros__parameters"]["FollowPath"]["PeopleCritic"]["enabled"] = False
    tree["global_costmap"]["global_costmap"]["ros__parameters"]["people_layer"]["enabled"] = False
    with tempfile.NamedTemporaryFile("w", prefix="nav2_", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(tree, f)
    return f.name


def _setup(context):
    cfg = {k: LaunchConfiguration(k).perform(context)
           for k in ("robot", "world", "map", "landmarks", "x", "y", "yaw", "gui", "rear_lidar", "walk", "initial_pose",
                                     "people", "people_file", "tracking", "person_detection", "detector_params", "dynamic_filter", "predict_people",
                                     "truth_viz", "rviz")}
    share = get_package_share_directory("qnav_bringup")
    nav_share = get_package_share_directory("qnav_navigation")
    robot, world = cfg["robot"], cfg["world"]
    map_yaml = cfg["map"] or os.path.join(share, "maps", f"{world}.yaml")
    landmarks = cfg["landmarks"] or os.path.join(share, "maps", f"{world}_landmarks.yaml")
    params = os.path.join(nav_share, "config", f"nav2_{robot}.yaml")
    routes = os.path.join(nav_share, "routes", f"{world}.yaml")
    for what, path in (("map", map_yaml), ("nav2 params", params), ("routes", routes)):
        if not os.path.isfile(path):
            raise RuntimeError(f"{what} file not found: {path}")

    if not truthy(cfg["predict_people"]):
        params = without_prediction(params)

    # dynamic_filter implies tracking: without the tracker nobody publishes /scan_static and AMCL would get no scan.
    dynamic = truthy(cfg["dynamic_filter"])
    tracking = dynamic or truthy(cfg["tracking"])
    person_detection = tracking and truthy(cfg["person_detection"] or "true")
    truth_viz = truthy(cfg["truth_viz"] or cfg["rviz"])

    actions = include_optional("qnav_sim", "sim.launch.py", {
        **{k: cfg[k] for k in ("robot", "world", "x", "y", "yaw", "gui", "rear_lidar", "walk", "people", "people_file")}})
    actions += include_optional("qnav_perception", "perception.launch.py", {
        "robot": robot, "rear_lidar": cfg["rear_lidar"], "use_sim_time": "true",
        "person_detection": str(person_detection).lower(), "detector_params": cfg["detector_params"]})
    actions += include_optional("qnav_localization", "localization.launch.py", {
        "mode": "localization", "map": map_yaml, "landmarks": landmarks, "use_sim_time": "true",
        "scan_topic": "/scan_static" if dynamic else "/scan"})
    if tracking:
        actions += include_optional("qnav_tracking", "tracking.launch.py", {"use_sim_time": "true"})
    if truth_viz:
        actions.append(Node(package="qnav_sim", executable="truth_viz", name="truth_viz", output="log",
                            parameters=[{"use_sim_time": True}]))
    actions += include_optional("nav2_bringup", "navigation_launch.py", {
        "params_file": params, "use_sim_time": "true", "autostart": "true"})
    actions.append(Node(package="qnav_navigation", executable="route_manager", name="route_manager",
                        output="screen", parameters=[{"routes_file": routes, "use_sim_time": True,
                                     "behavior_tree": os.path.join(nav_share, "behavior_trees", "through_poses.xml")}]))
    if truthy(cfg["initial_pose"]):
        actions.append(Node(package="qnav_bringup", executable="initial_pose", name="initial_pose",
                            output="screen", parameters=[{"x": float(cfg["x"]), "y": float(cfg["y"]),
                                                          "yaw": float(cfg["yaw"]), "use_sim_time": True}]))
    actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
                        arguments=["-d", os.path.join(share, "rviz", "nav.rviz")],
                        parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="a2", description="go2 | a2 | as2"),
        DeclareLaunchArgument("world", default_value="office", description="office | warehouse | corridor"),
        DeclareLaunchArgument("map", default_value="", description="map yaml (default: bringup maps/<world>.yaml)"),
        DeclareLaunchArgument("landmarks", default_value="",
                              description="landmark yaml (default: bringup maps/<world>_landmarks.yaml)"),
        DeclareLaunchArgument("rviz", default_value="true", description="open RViz"),
        DeclareLaunchArgument("gui", default_value="false", description="open the Gazebo window"),
        DeclareLaunchArgument("rear_lidar", default_value="true", description="a2: use the optional rear LiDAR (360 degree coverage)"),
        DeclareLaunchArgument("walk", default_value="true",
                              description="visual only: animate the legs (trot) while the robot moves"),
        DeclareLaunchArgument("x", default_value="0.0", description="spawn x (map frame)"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("initial_pose", default_value="true",
                              description="publish the spawn pose once on /initialpose"),
        DeclareLaunchArgument("people", default_value="false",
                              description="spawn the scripted pedestrians of people_file (visual only)"),
        DeclareLaunchArgument("people_file", default_value="",
                              description="people script; empty = qnav_sim worlds/<world>_people.yaml"),
        DeclareLaunchArgument("tracking", default_value="false",
                              description="run the moving-object tracker (/tracking/objects, /tracking/markers)"),
        DeclareLaunchArgument("person_detection", default_value="",
                              description="with tracking: recognise people in the front camera; empty = true"),
        DeclareLaunchArgument("detector_params", default_value="",
                              description="YAML of the person_detector node, to use another network"),
        DeclareLaunchArgument("dynamic_filter", default_value="false",
                              description="implies tracking; AMCL reads /scan_static (moving objects removed)"),
        DeclareLaunchArgument("predict_people", default_value="true",
                              description="with tracking: plan and steer around where people are going, not where they are"),
        DeclareLaunchArgument("truth_viz", default_value="",
                              description="ground truth vs estimate paths and uncertainty ellipse; empty = value of rviz"),
        OpaqueFunction(function=_setup),
    ])
