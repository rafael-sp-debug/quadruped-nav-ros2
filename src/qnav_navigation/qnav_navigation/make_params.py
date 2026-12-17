"""Generate the Nav2 parameter files config/nav2_<robot>.yaml.

One template, three robots: only the footprint (read from qnav_description's robots.yaml, so the
costmaps and the description can never disagree) and the speed limits differ. Generating the files
instead of hand-editing three copies keeps them consistent when a tuning value changes.

    python3 -m qnav_navigation.make_params            # rewrites config/nav2_{go2,a2,as2}.yaml

Design notes (the "why" of the main choices):
  * MPPI with the Omni motion model: the quadrupeds strafe, so sampling vy too lets the controller slide
    sideways around obstacles instead of turning in place first.
  * SmacPlanner2D on the global costmap: cost-aware A* that keeps paths away from walls, which suits a
    robot with a long body better than plain NavFn.
  * Two obstacle sources locally: /scan (cheap, clears free space by ray tracing) and /points_filtered
    (sees obstacles above and below the scan plane, between 0.1 and 1.2 m).
  * Conservative accelerations: a legged gait needs ramps; abrupt velocity steps make it stumble.
  * No amcl / map_server here: the localization launch owns them.
"""
from __future__ import annotations

import argparse
import copy
import os

import yaml

from qnav_description.urdf_builder import load_config

# vx, vy, wz limits [m/s, m/s, rad/s] per robot
SPEED_LIMITS = {
    "go2": (0.8, 0.4, 1.2),
    "a2": (0.8, 0.4, 1.0),
    "as2": (0.9, 0.4, 1.2),
}
ACCEL = (0.8, 0.5, 1.5)     # conservative: vx, vy, wz [m/s^2, m/s^2, rad/s^2]

BT_PLUGINS = [
    "nav2_compute_path_to_pose_action_bt_node", "nav2_compute_path_through_poses_action_bt_node",
    "nav2_smooth_path_action_bt_node", "nav2_follow_path_action_bt_node", "nav2_spin_action_bt_node",
    "nav2_wait_action_bt_node", "nav2_back_up_action_bt_node", "nav2_drive_on_heading_bt_node",
    "nav2_clear_costmap_service_bt_node", "nav2_is_stuck_condition_bt_node",
    "nav2_goal_reached_condition_bt_node", "nav2_goal_updated_condition_bt_node",
    "nav2_globally_updated_goal_condition_bt_node", "nav2_is_path_valid_condition_bt_node",
    "nav2_initial_pose_received_condition_bt_node", "nav2_reinitialize_global_localization_service_bt_node",
    "nav2_rate_controller_bt_node", "nav2_distance_controller_bt_node", "nav2_speed_controller_bt_node",
    "nav2_truncate_path_action_bt_node", "nav2_truncate_path_local_action_bt_node",
    "nav2_goal_updater_node_bt_node", "nav2_recovery_node_bt_node", "nav2_pipeline_sequence_bt_node",
    "nav2_round_robin_node_bt_node", "nav2_transform_available_condition_bt_node",
    "nav2_time_expired_condition_bt_node", "nav2_path_expiring_timer_condition",
    "nav2_distance_traveled_condition_bt_node", "nav2_single_trigger_bt_node",
    "nav2_goal_updated_controller_bt_node", "nav2_is_battery_low_condition_bt_node",
    "nav2_navigate_through_poses_action_bt_node", "nav2_navigate_to_pose_action_bt_node",
    "nav2_remove_passed_goals_action_bt_node", "nav2_planner_selector_bt_node",
    "nav2_controller_selector_bt_node", "nav2_goal_checker_selector_bt_node",
    "nav2_controller_cancel_bt_node", "nav2_path_longer_on_approach_bt_node", "nav2_wait_cancel_bt_node",
    "nav2_spin_cancel_bt_node", "nav2_back_up_cancel_bt_node", "nav2_drive_on_heading_cancel_bt_node",
]


def _footprint_string(polygon) -> str:
    """Nav2 reads the footprint as a string like '[[x, y], ...]'."""
    return "[" + ", ".join(f"[{x:.3f}, {y:.3f}]" for x, y in polygon) + "]"


def _scan_source(max_range: float) -> dict:
    return {"topic": "/scan", "data_type": "LaserScan", "clearing": False, "marking": True,
            "min_obstacle_height": 0.0, "max_obstacle_height": 2.0,
            "obstacle_min_range": 0.0, "obstacle_max_range": max_range}


def _cloud_source(max_range: float) -> dict:
    return {"topic": "/points_filtered", "data_type": "PointCloud2", "clearing": False, "marking": True,
            "min_obstacle_height": 0.1, "max_obstacle_height": 1.2,
            "obstacle_min_range": 0.0, "obstacle_max_range": max_range}


def _free_source(max_range: float) -> dict:
    """What erases obstacles. Scan and cloud only hold hits, so with open space behind somebody who left nothing would
    erase them and everybody would leave a wall behind; /points_free also says where beams met nothing."""
    return {"topic": "/points_free", "data_type": "PointCloud2", "clearing": True, "marking": False,
            "min_obstacle_height": 0.0, "max_obstacle_height": 2.0,
            "raytrace_min_range": 0.0, "raytrace_max_range": max_range + 0.5}


def build_params(robot: str, config: dict | None = None) -> dict:
    """Return the full Nav2 parameter tree for one robot."""
    if robot not in SPEED_LIMITS:
        raise ValueError(f"unknown robot '{robot}', expected one of {sorted(SPEED_LIMITS)}")
    cfg = config if config is not None else load_config()
    if robot not in cfg:
        raise KeyError(f"robot '{robot}' missing from robots.yaml")
    footprint = _footprint_string(cfg[robot]["footprint"])
    vx, vy, wz = SPEED_LIMITS[robot]
    ax, ay, aw = ACCEL
    sim = {"use_sim_time": True}

    local_costmap = {
        "update_frequency": 5.0, "publish_frequency": 2.0,
        "global_frame": "odom", "robot_base_frame": "base_footprint", **sim,
        "rolling_window": True, "width": 4, "height": 4, "resolution": 0.05,
        "footprint": footprint, "footprint_padding": 0.02,
        "plugins": ["obstacle_layer", "inflation_layer"],
        "obstacle_layer": {"plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True,
                           "observation_sources": "scan cloud free", "scan": _scan_source(3.5),
                           "cloud": _cloud_source(3.5), "free": _free_source(3.5)},
        "inflation_layer": {"plugin": "nav2_costmap_2d::InflationLayer", "cost_scaling_factor": 4.0,
                            "inflation_radius": 0.45},
        "always_send_full_costmap": True,
    }
    global_costmap = {
        "update_frequency": 1.0, "publish_frequency": 1.0,
        "global_frame": "map", "robot_base_frame": "base_footprint", **sim,
        "resolution": 0.05, "footprint": footprint, "footprint_padding": 0.02,
        "track_unknown_space": True,
        "plugins": ["static_layer", "obstacle_layer", "inflation_layer", "people_layer"],
        "static_layer": {"plugin": "nav2_costmap_2d::StaticLayer", "map_subscribe_transient_local": True},
        "obstacle_layer": {"plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True,
                           "observation_sources": "scan free", "scan": _scan_source(6.0),
                           "free": _free_source(6.0)},
        "inflation_layer": {"plugin": "nav2_costmap_2d::InflationLayer", "cost_scaling_factor": 3.0,
                            "inflation_radius": 0.55},
        # where the robot would meet a walking person (needs tracking:=true, otherwise it does nothing)
        "people_layer": {"plugin": "qnav_prediction::PeopleLayer", "enabled": True, "topic": "/tracking/objects",
                         "max_age": 0.5, "horizon": 5.0, "cruise_speed": 0.7, "tolerance": 1.5, "reach": 0.8,
                         "max_cost": 200.0},
        "always_send_full_costmap": True,
    }
    mppi = {
        "plugin": "nav2_mppi_controller::MPPIController",
        "time_steps": 30, "model_dt": 0.1, "batch_size": 1000,      # 3 s horizon, one step per control cycle
        "vx_std": 0.2, "vy_std": 0.15, "wz_std": 0.35,
        "vx_max": vx, "vx_min": -0.2, "vy_max": vy, "wz_max": wz,
        "iteration_count": 1, "prune_distance": 1.7, "transform_tolerance": 0.2,
        "temperature": 0.3, "gamma": 0.015, "motion_model": "Omni",
        "visualize": False, "reset_period": 1.0, "regenerate_noises": True,
        "critics": ["ConstraintCritic", "ObstaclesCritic", "GoalCritic", "GoalAngleCritic",
                    "PathAlignCritic", "PathFollowCritic", "PathAngleCritic", "PeopleCritic"],
        "ConstraintCritic": {"enabled": True, "cost_power": 1, "cost_weight": 4.0},
        "GoalCritic": {"enabled": True, "cost_power": 1, "cost_weight": 5.0, "threshold_to_consider": 1.0},
        "GoalAngleCritic": {"enabled": True, "cost_power": 1, "cost_weight": 3.0,
                            "threshold_to_consider": 0.5},
        "ObstaclesCritic": {"enabled": True, "cost_power": 1, "repulsion_weight": 1.5,
                            "critical_weight": 20.0, "consider_footprint": True, "collision_cost": 10000.0,
                            "collision_margin_distance": 0.1, "near_goal_distance": 0.5,
                            "inflation_radius": 0.45, "cost_scaling_factor": 4.0},
        "PathAlignCritic": {"enabled": True, "cost_power": 1, "cost_weight": 14.0,
                            "max_path_occupancy_ratio": 0.05, "trajectory_point_step": 3,
                            "threshold_to_consider": 0.5, "offset_from_furthest": 20,
                            "use_path_orientations": False},
        "PathFollowCritic": {"enabled": True, "cost_power": 1, "cost_weight": 5.0,
                             "offset_from_furthest": 5, "threshold_to_consider": 1.0},
        "PathAngleCritic": {"enabled": True, "cost_power": 1, "cost_weight": 2.0,
                            "offset_from_furthest": 4, "threshold_to_consider": 0.5,
                            "max_angle_to_furthest": 1.0, "mode": 0},
        # compares each trajectory with where people will be at the same instant (needs tracking:=true)
        "PeopleCritic": {"enabled": True, "topic": "/tracking/objects", "max_age": 0.5, "body_radius": 0.25,
                         "comfort_distance": 0.5, "spread": 0.1, "memory": 2.0, "collision_weight": 200.0,
                         "comfort_weight": 30.0},
    }
    return {
        "bt_navigator": {"ros__parameters": {
            **sim, "global_frame": "map", "robot_base_frame": "base_footprint", "odom_topic": "/odom",
            "bt_loop_duration": 10, "default_server_timeout": 20, "wait_for_service_timeout": 1000,
            "plugin_lib_names": BT_PLUGINS}},
        "bt_navigator_navigate_through_poses_rclcpp_node": {"ros__parameters": dict(sim)},
        "bt_navigator_navigate_to_pose_rclcpp_node": {"ros__parameters": dict(sim)},
        "controller_server": {"ros__parameters": {
            **sim, "controller_frequency": 10.0, "min_x_velocity_threshold": 0.001,
            "min_y_velocity_threshold": 0.001, "min_theta_velocity_threshold": 0.001,
            "failure_tolerance": 0.5, "progress_checker_plugin": "progress_checker",
            "goal_checker_plugins": ["general_goal_checker"], "controller_plugins": ["FollowPath"],
            "progress_checker": {"plugin": "nav2_controller::SimpleProgressChecker",
                                 "required_movement_radius": 0.3, "movement_time_allowance": 15.0},
            "general_goal_checker": {"plugin": "nav2_controller::SimpleGoalChecker", "stateful": True,
                                     "xy_goal_tolerance": 0.3, "yaw_goal_tolerance": 0.3},
            "FollowPath": mppi}},
        "local_costmap": {"local_costmap": {"ros__parameters": local_costmap}},
        "global_costmap": {"global_costmap": {"ros__parameters": global_costmap}},
        "planner_server": {"ros__parameters": {
            **sim, "expected_planner_frequency": 5.0, "planner_plugins": ["GridBased"],
            "GridBased": {"plugin": "nav2_smac_planner/SmacPlanner2D", "tolerance": 0.3,
                          "downsample_costmap": False, "downsampling_factor": 1, "allow_unknown": True,
                          "max_iterations": 1000000, "max_on_approach_iterations": 1000,
                          "max_planning_time": 2.0, "cost_travel_multiplier": 2.0,
                          "use_final_approach_orientation": False}}},
        "smoother_server": {"ros__parameters": {
            **sim, "robot_base_frame": "base_footprint", "smoother_plugins": ["simple_smoother"],
            "simple_smoother": {"plugin": "nav2_smoother::SimpleSmoother", "tolerance": 1.0e-10,
                                "max_its": 1000, "do_refinement": True}}},
        "behavior_server": {"ros__parameters": {
            **sim, "costmap_topic": "local_costmap/costmap_raw",
            "footprint_topic": "local_costmap/published_footprint", "cycle_frequency": 10.0,
            "behavior_plugins": ["spin", "backup", "wait"],
            "spin": {"plugin": "nav2_behaviors/Spin"}, "backup": {"plugin": "nav2_behaviors/BackUp"},
            "wait": {"plugin": "nav2_behaviors/Wait"},
            "global_frame": "odom", "robot_base_frame": "base_footprint", "transform_tolerance": 0.2,
            "simulate_ahead_time": 2.0, "max_rotational_vel": min(wz, 0.8), "min_rotational_vel": 0.2,
            "rotational_acc_lim": aw}},
        "waypoint_follower": {"ros__parameters": {
            **sim, "loop_rate": 20, "stop_on_failure": False,
            "waypoint_task_executor_plugin": "wait_at_waypoint",
            "wait_at_waypoint": {"plugin": "nav2_waypoint_follower::WaitAtWaypoint", "enabled": True,
                                 "waypoint_pause_duration": 0}}},
        "velocity_smoother": {"ros__parameters": {
            **sim, "smoothing_frequency": 20.0, "scale_velocities": False, "feedback": "OPEN_LOOP",
            "max_velocity": [vx, vy, wz], "min_velocity": [-0.2, -vy, -wz],
            "max_accel": [ax, ay, aw], "max_decel": [-ax, -ay, -aw],
            "odom_topic": "/odom", "odom_duration": 0.1, "deadband_velocity": [0.0, 0.0, 0.0],
            "velocity_timeout": 1.0}},
    }


def write_all(out_dir: str, robots=None) -> list[str]:
    cfg = load_config()
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for robot in robots or sorted(SPEED_LIMITS):
        path = os.path.join(out_dir, f"nav2_{robot}.yaml")
        vx, vy, wz = SPEED_LIMITS[robot]
        with open(path, "w") as f:
            f.write(f"# Generated by qnav_navigation/make_params.py - edit the template, not this file.\n"
                    f"# robot: {robot}   limits: vx {vx} m/s, vy {vy} m/s, wz {wz} rad/s\n")
            yaml.safe_dump(copy.deepcopy(build_params(robot, cfg)), f, sort_keys=False, width=110)
        written.append(path)
    return written


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(os.path.dirname(here), "config")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=default_out, help="output directory (default: the package config/)")
    ap.add_argument("--robot", action="append", choices=sorted(SPEED_LIMITS), help="limit to some robots")
    args = ap.parse_args()
    for p in write_all(args.out, args.robot):
        print("wrote", p)


if __name__ == "__main__":
    main()
