"""Gazebo world + one Unitree quadruped + the ROS bridge + legged-style odometry.

    ros2 launch qnav_sim sim.launch.py robot:=a2 world:=office x:=0 y:=0 yaw:=0 gui:=false

Topics on the ROS side:
  /clock, /cmd_vel (in), /<lidar>/points (one PointCloud2 per LiDAR of the robot),
  /front_camera/image_raw + /front_camera/camera_info, /ground_truth/odom, /odom, /robot_description
TF: odom -> base_footprint (odom_drift), base_footprint -> sensors (robot_state_publisher).

With people:=true the pedestrians of people_file walk their scripts, stepping aside for the robot, the walls and each
other (visual only, no collision), and their true poses are published on /people/ground_truth.

With walk:=true the legs trot (visual only): the 12 leg joints stay movable, a leg animator publishes
/joint_states and the Gazebo joint commands from the body velocity, and robot_state_publisher then also
serves the leg TFs. Nothing about localisation or navigation changes.
"""
import math
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

MODEL = "robot"


def _setup(context):
    robot = LaunchConfiguration("robot").perform(context)
    world = LaunchConfiguration("world").perform(context)
    gui = LaunchConfiguration("gui").perform(context).lower() == "true"
    rear = LaunchConfiguration("rear_lidar").perform(context).lower() == "true"
    walk = LaunchConfiguration("walk").perform(context).lower() == "true"
    people_on = LaunchConfiguration("people").perform(context).lower() == "true"
    pose = [float(LaunchConfiguration(k).perform(context)) for k in ("x", "y", "yaw")]

    from qnav_description.urdf_builder import DescriptionBuilder

    builder = DescriptionBuilder(robot)
    built = builder.build("sim", rear_lidar=rear, uri="file", name=MODEL, walk=walk)
    urdf_path = os.path.join(tempfile.gettempdir(), f"qnav_{robot}_sim.urdf")
    with open(urdf_path, "w") as f:
        f.write(built.xml)
    from qnav_sim.sdf_tools import frictionless_contacts, hide_body_from_own_sensors, urdf_to_sdf

    sdf = frictionless_contacts(urdf_to_sdf(urdf_path))
    if not builder.cfg.get("sensors_see_body", True):
        sdf = hide_body_from_own_sensors(sdf)
    model_path = os.path.join(tempfile.gettempdir(), f"qnav_{robot}_sim.sdf")
    with open(model_path, "w") as f:
        f.write(sdf)

    sim_share = get_package_share_directory("qnav_sim")
    world_path = world if world.endswith(".sdf") else os.path.join(sim_share, "worlds", f"{world}.sdf")
    world_name = os.path.splitext(os.path.basename(world_path))[0]

    lidars = [l["name"] for l in builder.cfg["lidars"] if rear or not l.get("optional")]
    cam = builder.cfg["camera"]["name"]
    bridge = [
        {"ros_topic_name": "/clock", "gz_topic_name": "/clock", "ros_type_name": "rosgraph_msgs/msg/Clock",
         "gz_type_name": "ignition.msgs.Clock", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": "/cmd_vel", "gz_topic_name": f"/model/{MODEL}/cmd_vel",
         "ros_type_name": "geometry_msgs/msg/Twist", "gz_type_name": "ignition.msgs.Twist", "direction": "ROS_TO_GZ"},
        {"ros_topic_name": "/ground_truth/odom", "gz_topic_name": f"/model/{MODEL}/ground_truth",
         "ros_type_name": "nav_msgs/msg/Odometry", "gz_type_name": "ignition.msgs.Odometry", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": f"/{cam}/image_raw", "gz_topic_name": f"/{cam}/image",
         "ros_type_name": "sensor_msgs/msg/Image", "gz_type_name": "ignition.msgs.Image", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": f"/{cam}/camera_info", "gz_topic_name": f"/{cam}/camera_info",
         "ros_type_name": "sensor_msgs/msg/CameraInfo", "gz_type_name": "ignition.msgs.CameraInfo",
         "direction": "GZ_TO_ROS"},
    ]
    for lidar in lidars:
        bridge.append({"ros_topic_name": f"/{lidar}/points", "gz_topic_name": f"/{lidar}/scan/points",
                       "ros_type_name": "sensor_msgs/msg/PointCloud2", "gz_type_name": "ignition.msgs.PointCloudPacked",
                       "direction": "GZ_TO_ROS"})
    if walk:
        from qnav_sim.gait import LEGS, PARTS

        for leg in LEGS:
            for part in PARTS:
                joint = f"{leg}_{part}_joint"
                bridge.append({"ros_topic_name": f"/legs/{joint}/cmd_pos",
                               "gz_topic_name": f"/model/{MODEL}/joint/{joint}/cmd_pos",
                               "ros_type_name": "std_msgs/msg/Float64", "gz_type_name": "ignition.msgs.Double",
                               "direction": "ROS_TO_GZ"})
    people = []
    people_file = ""
    if people_on:
        from qnav_sim.people import bridge_entries, load_people, mesh_of, person_sdf

        people_file = LaunchConfiguration("people_file").perform(context) or os.path.join(
            sim_share, "worlds", f"{world_name}_people.yaml")
        if not os.path.isfile(people_file):
            raise RuntimeError(f"people:=true but the people script does not exist: {people_file}")
        people = load_people(people_file)
        meshes = os.path.join(sim_share, "models", "people")
        if any(mesh_of(p, meshes) is None for p in people):
            print("[sim.launch] 3D people not found, using plain shapes that the camera detector will not recognise: "
                  "run scripts/fetch_perception_models.sh and rebuild")
        bridge += bridge_entries([p.name for p in people])
    bridge_path = os.path.join(tempfile.gettempdir(), f"qnav_{robot}_bridge.yaml")
    with open(bridge_path, "w") as f:
        yaml.safe_dump(bridge, f)

    gz_args = ["ign", "gazebo", "-r", world_path]
    if not gui:
        gz_args[2:2] = ["-s", "--headless-rendering"]
    use_sim = {"use_sim_time": True}
    walker = []
    if walk:
        walker = [Node(package="qnav_sim", executable="leg_animator", parameters=[{"robot": robot}, use_sim],
                       output="log")]
    spawn_people = []
    for p in people:
        person_path = os.path.join(tempfile.gettempdir(), f"qnav_person_{p.name}.sdf")
        with open(person_path, "w") as f:
            f.write(person_sdf(p, meshes))
        (x0, y0), (x1, y1) = p.waypoints[0], p.waypoints[1]
        spawn_people.append(ExecuteProcess(
            cmd=["ros2", "run", "ros_gz_sim", "create", "-file", person_path, "-name", p.name,
                 "-x", str(x0), "-y", str(y0), "-z", "0.0", "-Y", str(math.atan2(y1 - y0, x1 - x0))],
            output="log"))
    if people:
        xs, ys = zip(*builder.cfg["footprint"])
        box = [float(min(xs)), float(max(xs)), float(min(ys)), float(max(ys))]
        plan = os.path.join(sim_share, "maps", f"{world_name}_plan.yaml")
        spawn_people.append(Node(package="qnav_sim", executable="pedestrians", output="log",
                                 parameters=[{"people_file": people_file, "robot_box": box,
                                              "map_file": plan if os.path.isfile(plan) else ""}, use_sim]))
    return [
        SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", os.path.join(sim_share, "models") + os.pathsep
                               + os.environ.get("IGN_GAZEBO_RESOURCE_PATH", "")),
        ExecuteProcess(cmd=gz_args, output="log"),
        ExecuteProcess(cmd=["ros2", "run", "ros_gz_sim", "create", "-file", model_path, "-name", MODEL,
                            "-x", str(pose[0]), "-y", str(pose[1]), "-z", "0.02", "-Y", str(pose[2])],
                       output="log"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge",
             parameters=[{"config_file": bridge_path}, use_sim], output="log"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": built.xml}, use_sim], output="log"),
        Node(package="qnav_sim", executable="odom_drift", parameters=[use_sim], output="log",
             remappings=[("ground_truth/odom", "/ground_truth/odom"), ("odom", "/odom")]),
    ] + walker + spawn_people


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="a2", description="go2 | a2 | as2"),
        DeclareLaunchArgument("world", default_value="office", description="office | warehouse | corridor | path.sdf"),
        DeclareLaunchArgument("gui", default_value="false", description="open the Gazebo window"),
        DeclareLaunchArgument("rear_lidar", default_value="true", description="A2: simulate the rear LiDAR too"),
        DeclareLaunchArgument("walk", default_value="true",
                              description="visual only: the legs trot while the robot moves (leg animator)"),
        DeclareLaunchArgument("people", default_value="false",
                              description="spawn the scripted pedestrians of people_file and start the pedestrians node"),
        DeclareLaunchArgument("people_file", default_value="",
                              description="people script; empty = <qnav_sim share>/worlds/<world>_people.yaml"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        OpaqueFunction(function=_setup),
    ])
