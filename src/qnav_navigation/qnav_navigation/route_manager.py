"""route_manager: run named waypoint routes through Nav2's navigate_through_poses action.

Why legs of <= 5 waypoints: one long goal gives one all-or-nothing result, so a failure near the end
loses all knowledge of progress. Short legs bound that loss, and Nav2's `number_of_poses_remaining`
feedback tells us exactly which waypoint is the one that failed (see route_logic.RouteProgress).

Services
  /route_manager/list    (qnav_interfaces/srv/ListRoutes)
  /route_manager/start   (qnav_interfaces/srv/StartRoute)   loop = request.loop OR the route's own flag
  /route_manager/cancel  (std_srvs/srv/Trigger)
Topics
  /route_manager/routes  (MarkerArray, 2 Hz)   line + numbered spheres + yaw arrows, active route highlighted
  /route_manager/status  (String JSON, 2 Hz)   route, waypoint index/name, state, retries, failures
"""
from __future__ import annotations

import json

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped
from nav2_msgs.action import NavigateThroughPoses
from qnav_interfaces.srv import ListRoutes, StartRoute
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from qnav_navigation.route_logic import RouteProgress, load_routes, yaw_to_quaternion

IDLE_COLOUR = (0.25, 0.30, 0.40, 0.9)
ACTIVE_COLOUR = (1.0, 0.55, 0.0, 1.0)
DONE_COLOUR = (0.20, 0.70, 0.35, 1.0)
FAILED_COLOUR = (0.85, 0.15, 0.15, 1.0)


def _colour(rgba) -> ColorRGBA:
    return ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])


class RouteManager(Node):
    def __init__(self):
        super().__init__("route_manager")
        self.declare_parameter("routes_file", "")     # YAML with the routes (required)
        self.declare_parameter("action_name", "navigate_through_poses")
        self.declare_parameter("max_leg_waypoints", 5)    # waypoints per Nav2 goal
        # behavior tree file sent with every goal ("" = Nav2's default tree); see behavior_trees/through_poses.xml
        self.declare_parameter("behavior_tree", "")
        path = self.get_parameter("routes_file").value
        if not path:
            raise RuntimeError("parameter 'routes_file' is required")
        self.frame, self.routes = load_routes(path)
        self.max_leg = int(self.get_parameter("max_leg_waypoints").value)
        self.behavior_tree = self.get_parameter("behavior_tree").value
        self.get_logger().info(f"loaded {len(self.routes)} route(s) from {path}: {', '.join(self.routes)}")

        self.progress: RouteProgress | None = None
        self.goal_handle = None
        self.goal_token = 0              # identifies the leg in flight; stale callbacks are ignored
        self.cancelling = False

        self.client = ActionClient(self, NavigateThroughPoses, self.get_parameter("action_name").value)
        self.create_service(ListRoutes, "/route_manager/list", self.on_list)
        self.create_service(StartRoute, "/route_manager/start", self.on_start)
        self.create_service(Trigger, "/route_manager/cancel", self.on_cancel)
        self.marker_pub = self.create_publisher(MarkerArray, "/route_manager/routes", 1)
        self.status_pub = self.create_publisher(String, "/route_manager/status", 1)
        self.create_timer(0.5, self.publish)

    # ---------------------------------------------------------------- services
    def on_list(self, _req, res):
        res.names = list(self.routes)
        res.waypoints = [len(r.waypoints) for r in self.routes.values()]
        return res

    def on_start(self, req, res):
        if req.name not in self.routes:
            res.accepted, res.message = False, f"unknown route '{req.name}'; known: {list(self.routes)}"
        elif self.progress is not None and not self.progress.finished:
            res.accepted, res.message = False, f"route '{self.progress.route.name}' is running; cancel it first"
        elif not self.client.wait_for_server(timeout_sec=0.0):
            res.accepted, res.message = False, "Nav2 action server not available"
        else:
            route = self.routes[req.name]
            self.progress = RouteProgress(route, bool(req.loop) or route.loop, max_leg=self.max_leg)
            self.get_logger().info(f"starting route '{req.name}' ({len(route.waypoints)} waypoints, "
                                   f"loop={self.progress.loop})")
            self.send_leg()
            res.accepted, res.message = True, "started"
        if not res.accepted:
            self.get_logger().warn(res.message)
        return res

    def on_cancel(self, _req, res):
        if self.progress is None or self.progress.finished:
            res.success, res.message = False, "no route running"
            return res
        self.progress.cancel()
        self.goal_token += 1             # whatever result arrives for the old goal is now stale
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
        self.get_logger().info("route cancelled")
        res.success, res.message = True, "cancelled"
        return res

    # ---------------------------------------------------------------- execution
    def pose(self, wp) -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = self.frame
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = wp.x, wp.y
        q = yaw_to_quaternion(wp.yaw)
        p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w = q
        return p

    def send_leg(self):
        pr = self.progress
        start, end = pr.current_leg()
        goal = NavigateThroughPoses.Goal()
        goal.poses = [self.pose(w) for w in pr.route.waypoints[start:end]]
        goal.behavior_tree = self.behavior_tree
        self.goal_token += 1
        token = self.goal_token
        self.get_logger().info(f"leg: waypoints {start}..{end - 1} of '{pr.route.name}'")
        future = self.client.send_goal_async(goal, feedback_callback=lambda fb: self.on_feedback(token, fb))
        future.add_done_callback(lambda f: self.on_goal_response(token, f))

    def on_feedback(self, token, fb):
        if token == self.goal_token and self.progress is not None and not self.progress.finished:
            self.progress.on_feedback(int(fb.feedback.number_of_poses_remaining))

    def on_goal_response(self, token, future):
        if token != self.goal_token:
            # cancelled before Nav2 answered: if it accepted, stop it so the robot does not drive off
            handle = future.result()
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn("Nav2 rejected the leg")
            self.leg_failed()
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_result(token, f))

    def on_result(self, token, future):
        if token != self.goal_token:
            return
        self.goal_handle = None
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.progress.on_leg_succeeded()
            self.continue_route()
        else:
            self.get_logger().warn(f"leg ended with status {status}")
            self.leg_failed()

    def leg_failed(self):
        pr = self.progress
        failed_name = pr.route.waypoints[min(pr.next_index, pr.total - 1)].name
        action = pr.on_leg_failed()
        if action == "retry":
            self.get_logger().warn(f"retrying from waypoint '{failed_name}'")
        else:
            self.get_logger().error(f"skipping waypoint '{failed_name}' after a second failure")
        self.continue_route()

    def continue_route(self):
        pr = self.progress
        if pr.finished:
            self.get_logger().info(f"route '{pr.route.name}' finished: {pr.state}, "
                                   f"{len(pr.failures)} skipped waypoint(s)")
            return
        self.send_leg()

    # ---------------------------------------------------------------- publishing
    def publish(self):
        status = self.progress.status() if self.progress else {
            "route": None, "state": "idle", "waypoint": None, "waypoint_name": None, "total": 0,
            "lap": 0, "loop": False, "retries": 0, "failures": []}
        self.status_pub.publish(String(data=json.dumps(status)))
        self.marker_pub.publish(self.markers())

    def markers(self) -> MarkerArray:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        active = self.progress.route.name if self.progress and not self.progress.finished else None
        skipped = {f["index"] for f in self.progress.failures} if self.progress else set()
        for ridx, (name, route) in enumerate(self.routes.items()):
            is_active = name == active
            base = ridx * 1000
            colour = ACTIVE_COLOUR if is_active else IDLE_COLOUR

            def marker(mid, kind, ns):
                m = Marker()
                m.header.frame_id, m.header.stamp = self.frame, stamp
                m.ns, m.id, m.type, m.action = ns, base + mid, kind, Marker.ADD
                m.pose.orientation.w = 1.0
                m.lifetime = Duration(sec=2)
                return m

            line = marker(0, Marker.LINE_STRIP, "line")
            line.scale.x = 0.09 if is_active else 0.05
            line.color = _colour(colour)
            pts = [Point(x=w.x, y=w.y, z=0.05) for w in route.waypoints]
            if route.loop:
                pts.append(pts[0])
            line.points = pts
            arr.markers.append(line)
            for i, w in enumerate(route.waypoints):
                if is_active and i < self.progress.next_index:
                    c = FAILED_COLOUR if i in skipped else DONE_COLOUR
                elif is_active and i == self.progress.next_index:
                    c = ACTIVE_COLOUR
                else:
                    c = colour
                s = marker(1 + i, Marker.SPHERE, "waypoint")
                s.pose.position.x, s.pose.position.y, s.pose.position.z = w.x, w.y, 0.12
                s.scale.x = s.scale.y = s.scale.z = 0.28 if is_active else 0.2
                s.color = _colour(c)
                arr.markers.append(s)
                a = marker(300 + i, Marker.ARROW, "yaw")
                a.pose.position.x, a.pose.position.y, a.pose.position.z = w.x, w.y, 0.12
                q = yaw_to_quaternion(w.yaw)
                a.pose.orientation.x, a.pose.orientation.y, a.pose.orientation.z, a.pose.orientation.w = q
                a.scale.x, a.scale.y, a.scale.z = 0.45, 0.07, 0.07
                a.color = _colour(c)
                arr.markers.append(a)
                if active and not is_active:
                    continue          # routes share places: their names would be drawn over the active numbers
                t = marker(600 + i, Marker.TEXT_VIEW_FACING, "label")
                t.pose.position.x, t.pose.position.y, t.pose.position.z = w.x, w.y, 0.55
                t.scale.z = 0.3
                t.color = ColorRGBA(r=0.1, g=0.1, b=0.1, a=1.0)
                t.text = f"{name}:{i + 1}" if not is_active else str(i + 1)
                arr.markers.append(t)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = RouteManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
