#!/usr/bin/env python3
"""Localization benchmark: run ONE scenario in simulation and record truth vs. estimates to CSV.

Runs inside the simulation image (it needs ROS 2, Gazebo and the built workspace). It starts the
navigation launch itself, waits until the stack is ready, selects the localization configuration, drives
the world's route and records at 10 Hz:

* the simulator's exact pose (/ground_truth/odom, world frame == map frame),
* odometry alone: /odom re-expressed in the map frame by composing it with the true start pose,
* /amcl_pose, and the fused /localization/pose with its covariance,
* counters from /localization/stats (marker / AMCL updates accepted).

Configurations (pose_fusion run-time switches, see pose_fusion.py):

    A  odom   use_amcl=false use_markers=false   only the odometry prediction (the filter keeps its seed)
    B  amcl   use_amcl=true  use_markers=false   LiDAR scan matching against the map
    C  fused  use_amcl=true  use_markers=true    scan matching + ArUco landmarks in the same EKF

Benchmarks use the exact floor-plan maps (src/qnav_sim/maps/<world>_plan.*) rather than SLAM maps, so the
numbers measure the localizer and not the errors of a mapped occupancy grid. Landmarks are the ones
estimated by the mapping run (src/qnav_bringup/maps/<world>_landmarks.yaml).

    python3 tools/eval/run_benchmark.py --scenario corridor --config C --out /ws/src/repo/docs/results/raw

The "kidnapped" scenario (warehouse) gives the localizer an initial pose one aisle (3.3 m) away from the
true one and drives a fixed path along the true aisle (a closed-loop controller on the simulator's truth,
like scenario_runner: simulation only) so B and C can be compared on how fast they recover.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from qnav_bringup.scenario_runner import body_command
from qnav_interfaces.msg import TrackedObjectArray
from qnav_interfaces.srv import StartRoute
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

REPO = "/ws/src/repo"
CONFIGS = {  # name -> (use_amcl, use_markers)
    "A": (False, False),
    "B": (True, False),
    "C": (True, True),
    "D": (False, True),
}
# scenario -> robot, world, spawn pose (x, y, yaw), route, max sim seconds
SCENARIOS = {
    "corridor": dict(robot="a2", world="corridor", pose=(-16.5, 0.0, 0.0), route="end_to_end", max_time=300.0),
    "warehouse": dict(robot="a2", world="warehouse", pose=(-8.0, -3.35, 0.0), route="aisles", max_time=300.0),
    "office": dict(robot="a2", world="office", pose=(-8.0, 0.0, 0.0), route="patrol", max_time=240.0),
    "office_go2": dict(robot="go2", world="office", pose=(-8.0, 0.0, 0.0), route="patrol", max_time=240.0),
    "office_as2": dict(robot="as2", world="office", pose=(-8.0, 0.0, 0.0), route="patrol", max_time=240.0),
    # wrong start: robot really at pose, the localizer is told pose + offset
    "kidnapped": dict(robot="a2", world="warehouse", pose=(-8.0, -3.35, 0.0), offset=(0.0, 3.35, 0.0),
                      route=None, max_time=150.0,
                      path=[(-8.0, -3.35), (8.0, -3.35), (-8.0, -3.35)]),
    # same idea in the featureless corridor: 3.3 m too far east along the corridor, where LiDAR matching alone
    # cannot tell where along the corridor it is
    "kidnapped_corridor": dict(robot="a2", world="corridor", pose=(-8.0, 0.0, 0.0), offset=(3.3, 0.0, 0.0),
                               route=None, max_time=150.0, path=[(-8.0, 0.0), (14.0, 0.0)]),
    # same as the scenarios above, plus pedestrians (worlds/<world>_people.yaml) and the moving-object tracker
    "office_people": dict(robot="a2", world="office", pose=(-8.0, 0.0, 0.0), route="patrol", max_time=240.0,
                          people=True),
    "corridor_people": dict(robot="a2", world="corridor", pose=(-16.5, 0.0, 0.0), route="end_to_end",
                            max_time=300.0, people=True),
    # people who never step aside cross the robot's way (worlds/hall_people.yaml): avoiding them is up to the robot
    "hall_people": dict(robot="a2", world="hall", pose=(-9.0, 0.0, 0.0), route="back_and_forth", loop=True,
                        max_time=240.0, people=True),
    "hall": dict(robot="a2", world="hall", pose=(-9.0, 0.0, 0.0), route="back_and_forth", loop=True, max_time=240.0),
    "kidnapped_people": dict(robot="a2", world="warehouse", pose=(-8.0, -3.35, 0.0), offset=(0.0, 3.35, 0.0),
                             route=None, max_time=150.0, people=True,
                             path=[(-8.0, -3.35), (8.0, -3.35), (-8.0, -3.35)]),
}
COLUMNS = ["t", "truth_x", "truth_y", "truth_yaw", "odom_x", "odom_y", "odom_yaw", "amcl_x", "amcl_y",
           "amcl_yaw", "loc_x", "loc_y", "loc_yaw", "cov_xy", "cov_yaw", "marker_used", "marker_rejected",
           "amcl_used", "amcl_rejected", "route_state", "route_waypoint", "loc_var_x", "loc_var_y", "loc_cov_xy"]
PEOPLE_COLUMNS = ["t", "person", "x", "y"]
TRACK_COLUMNS = ["t", "stamp", "id", "x", "y", "vx", "vy", "confirmed", "moving", "person"]


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def se2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def se2_parts(m):
    return float(m[0, 2]), float(m[1, 2]), math.atan2(m[1, 0], m[0, 0])


class Bench(Node):
    def __init__(self):
        super().__init__("benchmark_recorder")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.truth = self.odom = self.amcl = self.loc = None
        self.stats: dict = {}
        self.route: dict = {}
        self.create_subscription(Odometry, "/ground_truth/odom", lambda m: setattr(self, "truth", m), 20)
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "odom", m), 20)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: setattr(self, "amcl", m), 10)
        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose",
                                 lambda m: setattr(self, "loc", m), 10)
        self.create_subscription(String, "/localization/stats", lambda m: setattr(self, "stats", json.loads(m.data)), 5)
        self.create_subscription(String, "/route_manager/status", lambda m: setattr(self, "route", json.loads(m.data)), 5)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.rows: list[list] = []
        self.people_rows: list[list] = []
        self.track_rows: list[list] = []
        self.people = None          # latest /people/ground_truth
        self.tracking_stats: dict = {}
        self.align = None          # map <- odom, from the true start pose
        self.t0 = None

    def enable_people_topics(self):
        """Subscribe to the pedestrian truth and the tracker output (only for scenarios with pedestrians)."""
        self.create_subscription(PoseArray, "/people/ground_truth", lambda m: setattr(self, "people", m), 10)
        self.create_subscription(TrackedObjectArray, "/tracking/objects", self.on_tracks, 10)
        self.create_subscription(String, "/tracking/stats", lambda m: setattr(self, "tracking_stats", json.loads(m.data)), 5)

    def on_tracks(self, msg):
        if self.t0 is None:
            return
        # t and stamp share one origin: the node clock and the message stamps are both simulation time
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 - self.t0
        t = self.now() - self.t0
        for o in msg.objects:
            self.track_rows.append([round(t, 3), round(stamp, 3), o.id, round(o.position.x, 4), round(o.position.y, 4),
                                    round(o.velocity.x, 4), round(o.velocity.y, 4), o.confirmed, o.moving, o.person])

    # ------------------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def spin(self, seconds: float, until=None, wall_limit: float | None = None) -> bool:
        """Spin for `seconds` of sim time; return early (True) when `until()` holds."""
        end = self.now() + seconds
        wall_end = time.time() + (wall_limit if wall_limit is not None else 10 * seconds + 30)
        while rclpy.ok() and self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if until is not None and until():
                return True
            if time.time() > wall_end:
                raise RuntimeError("wall-clock limit while waiting (is the simulation running?)")
        return False

    def wait(self, what, cond, timeout_wall):
        end = time.time() + timeout_wall
        while rclpy.ok() and not cond():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() > end:
                raise RuntimeError(f"timed out waiting for {what}")

    def call(self, client, request, timeout=30.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {client.srv_name} not available")
        fut = client.call_async(request)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if not fut.done():
            raise RuntimeError(f"service {client.srv_name} did not answer in {timeout}s")
        return fut.result()

    def set_fusion(self, use_amcl: bool, use_markers: bool):
        client = self.create_client(SetParameters, "/pose_fusion/set_parameters")
        req = SetParameters.Request()
        for name, val in (("use_amcl", use_amcl), ("use_markers", use_markers)):
            req.parameters.append(Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_BOOL,
                                                                           bool_value=val)))
        for r in self.call(client, req).results:
            if not r.successful:
                raise RuntimeError(f"could not set pose_fusion parameter: {r.reason}")

    def send_initial_pose(self, x, y, yaw, xy_std=0.25, yaw_std=0.15, repeats=3):
        """Same message as qnav_bringup/initial_pose (AMCL may still be configuring: repeat once a second)."""
        self.wait("subscribers of /initialpose", lambda: self.init_pub.get_subscription_count() >= 2, 90)
        for _ in range(repeats):
            m = PoseWithCovarianceStamped()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.pose.pose.position.x, m.pose.pose.position.y = x, y
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            cov = [0.0] * 36
            cov[0] = cov[7] = xy_std ** 2
            cov[35] = yaw_std ** 2
            m.pose.covariance = cov
            self.init_pub.publish(m)
            self.spin(1.0)

    # ------------------------------------------------------------------------------ recording
    def sample(self):
        if self.truth is None or self.odom is None or self.loc is None:
            return
        tp, to, tl = self.truth.pose.pose, self.odom.pose.pose, self.loc.pose.pose
        truth = (tp.position.x, tp.position.y, yaw_of(tp.orientation))
        od = (to.position.x, to.position.y, yaw_of(to.orientation))
        if self.align is None:
            self.align = se2(*truth) @ np.linalg.inv(se2(*od))
            self.t0 = self.now()
        ox, oy, oyaw = se2_parts(self.align @ se2(*od))
        nan = float("nan")
        ax = ay = ayaw = nan
        if self.amcl is not None:
            a = self.amcl.pose.pose
            ax, ay, ayaw = a.position.x, a.position.y, yaw_of(a.orientation)
        c = self.loc.pose.covariance
        s = self.stats
        self.rows.append([
            round(self.now() - self.t0, 3), *(round(v, 4) for v in truth), round(ox, 4), round(oy, 4), round(oyaw, 4),
            ax, ay, ayaw, tl.position.x, tl.position.y, yaw_of(tl.orientation), c[0] + c[7], c[35],
            s.get("marker_used", 0), s.get("marker_rejected", 0), s.get("amcl_used", 0), s.get("amcl_rejected", 0),
            self.route.get("state", ""), self.route.get("waypoint", ""), c[0], c[7], c[1]])
        if self.people is not None:
            t = round(self.now() - self.t0, 3)
            for i, p in enumerate(self.people.poses):
                self.people_rows.append([t, i, round(p.position.x, 4), round(p.position.y, 4)])

    def record_until(self, done, max_time):
        """Sample at 10 Hz of sim time until done() or max_time sim seconds after the first sample."""
        period = 0.1
        nxt = self.now()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.now() >= nxt:
                self.sample()
                nxt += period
                if nxt < self.now():
                    nxt = self.now() + period
            if self.t0 is not None and self.now() - self.t0 > max_time:
                return "timeout"
            if done():
                return "done"

    def drive_path(self, path, vmax=0.5, wmax=0.5, tol=0.25):
        """Closed-loop on the true pose (simulation only), sampling as it goes. Returns when finished."""
        state = {"i": 0}

        def step():
            if state["i"] >= len(path) or self.truth is None:
                return state["i"] >= len(path)
            tp = self.truth.pose.pose
            pose = (tp.position.x, tp.position.y, yaw_of(tp.orientation))
            cmd = body_command(pose, path[state["i"]], vmax, wmax, tol)
            if cmd is None:
                state["i"] += 1
                return state["i"] >= len(path)
            t = Twist()
            t.linear.x, t.linear.y, t.angular.z = cmd
            self.cmd.publish(t)
            return False

        return step


def start_launch(sc, landmarks_copy, log_path, rear_lidar="true", dynamic_filter=False, predict=True):
    plan = f"{REPO}/src/qnav_sim/maps/{sc['world']}_plan.yaml"
    x, y, yaw = sc["pose"]
    cmd = ["ros2", "launch", "qnav_bringup", "navigation.launch.py", f"robot:={sc['robot']}",
           f"world:={sc['world']}", f"map:={plan}", f"landmarks:={landmarks_copy}", "rviz:=false",
           f"rear_lidar:={rear_lidar}", "walk:=false", f"x:={x}", f"y:={y}", f"yaw:={yaw}", f"initial_pose:={'false' if 'offset' in sc else 'true'}"]
    if sc.get("people"):
        cmd += ["people:=true", "tracking:=true"]
    if not predict:
        cmd.append("predict_people:=false")
    if dynamic_filter:
        cmd.append("dynamic_filter:=true")
    log = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True), log


def stop_launch(proc, log):
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    finally:
        log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS), help="A odom, B amcl, C amcl+markers, D markers only")
    ap.add_argument("--out", required=True, help="directory for <scenario>_<config>.csv / .json / launch log")
    ap.add_argument("--rear-lidar", default="true", choices=["true", "false"], help="A2 rear LiDAR (launch argument)")
    ap.add_argument("--survey", action="store_true",
                    help="survey the landmarks on the floor-plan map (AMCL only, config B) and save them to --survey-out")
    ap.add_argument("--survey-out", help="directory for <world>_landmarks_survey.yaml (with --survey)")
    ap.add_argument("--tag", default="", help="suffix for the output file names (e.g. rear_off)")
    ap.add_argument("--dynamic-filter", action="store_true",
                    help="launch with dynamic_filter:=true (AMCL reads the scan without moving objects); default tag 'dyn'")
    ap.add_argument("--no-prediction", action="store_true",
                    help="launch with predict_people:=false (people are plain obstacles); default tag 'nopred'")
    ap.add_argument("--max-time", type=float, help="override the scenario's sim-time limit [s]")
    opts = ap.parse_args()
    sc = SCENARIOS[opts.scenario]
    if opts.dynamic_filter and not opts.tag:
        opts.tag = "dyn"
    if opts.no_prediction and not opts.tag:
        opts.tag = "nopred"
    people = bool(sc.get("people"))
    max_time = opts.max_time or sc["max_time"]
    os.makedirs(opts.out, exist_ok=True)
    name = f"{opts.scenario}_{opts.config}" + (f"_{opts.tag}" if opts.tag else "")
    landmarks_copy = f"/tmp/{sc['world']}_landmarks.yaml"
    if opts.survey:
        # a file that does not exist: landmark_map starts empty and learns markers from AMCL on this map
        if opts.config != "B" or not sc["route"] or not opts.survey_out:
            ap.error("--survey needs a route scenario, --config B and --survey-out")
        name = f"survey_{sc['world']}"
        landmarks_copy = f"/tmp/{sc['world']}_survey.yaml"
        if os.path.exists(landmarks_copy):
            os.remove(landmarks_copy)
    else:
        # surveyed on the same floor-plan map (see --survey); the SLAM-run files live in qnav_bringup/maps
        shutil.copyfile(f"{REPO}/src/qnav_sim/maps/{sc['world']}_landmarks_survey.yaml", landmarks_copy)

    proc, log = start_launch(sc, landmarks_copy, os.path.join(opts.out, f"{name}.launch.log"), opts.rear_lidar, opts.dynamic_filter,
                             not opts.no_prediction)
    rclpy.init()
    node = None
    meta = {"scenario": opts.scenario, "config": opts.config, "robot": sc["robot"], "world": sc["world"],
            "route": sc["route"], "rear_lidar": opts.rear_lidar, "tag": opts.tag, "people": people, "dynamic_filter": opts.dynamic_filter,
            "prediction": not opts.no_prediction,
            "start_pose": sc["pose"], "max_time": max_time, "ended": None, "error": None}
    try:
        node = Bench()
        if people:
            node.enable_people_topics()
        # --- ready: sensors, localizer seeded, landmarks usable, Nav2 up
        node.wait("simulation topics", lambda: node.truth is not None and node.odom is not None, 180)
        if "offset" in sc:
            ox, oy, oyaw = sc["offset"]
            x, y, yaw = sc["pose"]
            node.wait("pose_fusion", lambda: node.stats != {}, 120)
            node.send_initial_pose(x + ox, y + oy, yaw + oyaw)
        node.wait("localizer initialised", lambda: node.stats.get("initialised") is True and node.loc is not None, 120)
        if not opts.survey:
            # not fatal: landmarks whose sigma is still above pose_fusion's limit are simply not used; the
            # count is recorded so a run without usable markers is visible in the results
            try:
                node.wait("usable landmarks", lambda: node.stats.get("landmarks_usable", 0) > 0, 40)
            except RuntimeError as e:
                print(f"WARNING: {e}: config C will have nothing to correct with", file=sys.stderr)
        meta["landmarks_usable"] = node.stats.get("landmarks_usable", 0)
        if sc["route"]:
            start = node.create_client(StartRoute, "/route_manager/start")
            node.wait("route_manager", lambda: node.route != {}, 90)
        node.spin(8.0)    # let AMCL / costmaps settle with the initial pose

        use_amcl, use_markers = CONFIGS[opts.config]
        node.set_fusion(use_amcl, use_markers)
        meta["use_amcl"], meta["use_markers"] = use_amcl, use_markers
        # counters of the stats message are cumulative: remember the values at the start of the run
        node.spin(1.5)
        base = {k: node.stats.get(k, 0) for k in ("marker_used", "marker_rejected", "amcl_used", "amcl_rejected")}

        if sc["route"]:
            deadline = time.time() + 180
            while True:
                req = StartRoute.Request()
                req.name, req.loop = sc["route"], opts.survey or sc.get("loop", False)   # survey: loop, more sightings per marker
                res = node.call(start, req)
                if res.accepted:
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"route not accepted: {res.message}")
                node.spin(3.0)       # Nav2 still starting
            finished = lambda: node.route.get("state") in ("done", "done_with_failures", "cancelled")  # noqa: E731
        else:
            finished = node.drive_path(sc["path"], vmax=sc.get("speed", 0.5))
        meta["ended"] = node.record_until(finished, max_time)
        if opts.survey:
            node.spin(5.0)
            res = node.call(node.create_client(Trigger, "/landmark_map/save"), Trigger.Request())
            if not res.success:
                raise RuntimeError(f"landmark_map save failed: {res.message}")
            written = res.message.rsplit(" to ", 1)[1]
            os.makedirs(opts.survey_out, exist_ok=True)
            shutil.copyfile(written, os.path.join(opts.survey_out, f"{sc['world']}_landmarks_survey.yaml"))
            meta["survey"] = res.message
        node.cmd.publish(Twist())
        if sc["route"]:
            meta["route_final"] = node.route
            if meta["ended"] == "timeout":
                node.call(node.create_client(Trigger, "/route_manager/cancel"), Trigger.Request())
        meta["sim_seconds"] = round(node.now() - node.t0, 1) if node.t0 is not None else None
        meta["stats_final"] = node.stats
        meta["stats_at_start"] = base
        with open(os.path.join(opts.out, f"{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(node.rows)
        if people:
            for suffix, cols, rows in (("people", PEOPLE_COLUMNS, node.people_rows),
                                       ("tracks", TRACK_COLUMNS, node.track_rows)):
                with open(os.path.join(opts.out, f"{name}_{suffix}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(cols)
                    w.writerows(rows)
            meta["people_file"] = f"{name}_people.csv"
            meta["tracking_stats_final"] = node.tracking_stats
        print(f"{name}: {len(node.rows)} samples, ended {meta['ended']}, sim {meta['sim_seconds']} s")
    except Exception as e:          # keep the failure on record, then fail loudly
        meta["error"] = repr(e)
        raise
    finally:
        with open(os.path.join(opts.out, f"{name}.json"), "w") as f:
            json.dump(meta, f, indent=1, default=str)
        if node is not None:
            node.cmd.publish(Twist())
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        stop_launch(proc, log)


if __name__ == "__main__":
    sys.exit(main())
