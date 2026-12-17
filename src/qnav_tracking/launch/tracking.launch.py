"""Moving-object tracker: /scan + /map + TF -> /tracking/objects, /tracking/markers, /tracking/stats, /scan_static.

    ros2 launch qnav_tracking tracking.launch.py [use_sim_time:=true] [params_file:=...]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("qnav_tracking"), "config", "tracking.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true", description="use the simulation clock"),
        DeclareLaunchArgument("params_file", default_value=default_params, description="YAML with the node parameters"),
        Node(package="qnav_tracking", executable="moving_object_tracker", name="moving_object_tracker",
             output="screen",
             parameters=[LaunchConfiguration("params_file"),
                         {"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}]),
    ])
