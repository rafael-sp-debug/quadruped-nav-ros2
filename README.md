# quadruped-nav-ros2 — ROS 2 navigation for Unitree quadrupeds with ArUco-aided localisation

A ROS 2 (Humble) navigation stack for the Unitree **Go2**, **A2** and **AS2**: it builds a map with the robot's
LiDARs, localises on it, and drives named routes with Nav2. On top of the usual LiDAR localisation (AMCL) it
keeps a **map of ArUco markers**, each refined by its own **Kalman filter**, and fuses odometry, AMCL and every
marker in view in an **EKF** that rejects corrections that disagree too much and recovers when the robot has
been placed in the wrong spot. Everything runs and is measured in Gazebo, in three test worlds.

The robots are modelled from Unitree's **official** descriptions, with every LiDAR exactly where the official
URDF mounts it (front and rear Hesai units on the A2, the L1 under the Go2's head). In simulation the body
moves at the commanded velocity on frictionless contact feet while a leg animator trots the 12 leg joints, so
the robots walk in Gazebo and RViz; the stack itself only sends velocity commands, and on a real robot Unitree's
own locomotion controller does the walking. Each node is a small, documented Python component; the maths
(filters, gating, consensus) lives in ROS-free modules with unit tests.

![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)
![Nav2](https://img.shields.io/badge/Nav2-MPPI_omni-2b8a3e)
![Gazebo](https://img.shields.io/badge/Gazebo-Fortress-F58113)
![OpenCV](https://img.shields.io/badge/OpenCV-ArUco-5C3EE8?logo=opencv&logoColor=white)
![Robots](https://img.shields.io/badge/Unitree-Go2_%7C_A2_%7C_AS2-555555)
![License](https://img.shields.io/badge/License-MIT-blue)

## Demo

![The Go2 walking the office patrol: Gazebo chase camera (left) and RViz following the robot with map, costmaps, route graph and landmarks (right)](docs/media/demo.gif)

One clip per robot, each in a different world (Gazebo chase camera left, RViz following the robot right, 2x):

| Go2 — office patrol | A2 — warehouse aisles | AS2 — corridor end to end |
|---|---|---|
| [go2_office.mp4](docs/media/go2_office.mp4) | [a2_warehouse.mp4](docs/media/a2_warehouse.mp4) | [as2_corridor.mp4](docs/media/as2_corridor.mp4) |

Overview clips: [mapping the office](docs/media/mapping_office.mp4) (Gazebo + the map growing in RViz, 4x, see
[Mapping](#mapping-a-world)) · [navigation in the office](docs/media/navigation_office.mp4) (overhead view, 2x).

| | |
|---|---|
| **Task** | Map, localise and follow routes on a quadruped, indoors |
| **Robots** | Unitree Go2 (L1 LiDAR), A2 (front + rear Hesai JT128), AS2 (front LiDAR) |
| **Inputs** | LiDAR point clouds, front camera, odometry (`/odom` + TF), routes file |
| **Outputs** | `/cmd_vel` (vx, vy, wz), `map → odom` TF, `/localization/pose` with covariance |
| **Mapping** | slam_toolbox (online async) + ArUco landmark mapper |
| **Localisation** | AMCL (omni model) + Kalman filter per marker + EKF fusion with gating and relocalisation |
| **Navigation** | Nav2: SmacPlanner2D, MPPI controller (omni), route manager on NavigateThroughPoses |
| **Simulation** | Gazebo Fortress, 3 worlds with ArUco markers, legged-style drifting odometry |
| **Runs in** | Docker (`osrf/ros:humble-desktop-full` + Nav2, slam_toolbox, ros_gz), GPU optional |

## How it works

![ROS 2 node graph](docs/node_graph.svg)

| Node (package) | Role | Inputs | Outputs |
|---|---|---|---|
| `cloud_self_filter` (qnav_perception) | Merge every LiDAR into one cloud in `base_footprint`; drop the robot's own body, the floor and far points | `/<lidar>/points`, TF | `/points_filtered` |
| `pointcloud_to_laserscan` (standard) | Flatten the cleaned cloud for 2D mapping/localisation | `/points_filtered` | `/scan` |
| `aruco_detector` (qnav_perception) | Detect DICT_4X4_50 markers, estimate their pose and a distance/angle-dependent covariance | camera image + info | `/aruco/observations`, `/aruco/debug_image` |
| `slam_toolbox` (standard, mapping runs) | Build the occupancy map | `/scan`, TF | `/map`, `map → odom` |
| `map_server` + `AMCL` (Nav2) | Serve the saved map; LiDAR particle-filter localisation (its TF output is off) | `/scan`, `/map` | `/amcl_pose` |
| `landmark_map` (qnav_localization) | One Kalman filter per marker: where it is on the map and how sure; save/load YAML | observations, robot pose (TF or AMCL) | `/landmarks`, `/landmarks/markers` |
| `pose_fusion` (qnav_localization) | EKF over (x, y, yaw): odometry predicts, AMCL and markers correct; gating, relocalisation, AMCL re-seed | `/odom` TF, `/amcl_pose`, observations, `/landmarks` | `map → odom`, `/localization/pose`, `/localization/stats` |
| `route_manager` (qnav_navigation) | Named routes from YAML, split into NavigateThroughPoses legs, retry/skip, status | routes file, services | Nav2 goals, `/route_manager/routes`, `/route_manager/status` |
| Nav2 (standard) | Plan on the costmaps (static + LiDAR + 3D cloud) and follow with MPPI (omni) | `/map`, `/scan`, `/points_filtered` | `/cmd_vel` |
| `odom_drift` (qnav_sim, simulation only) | Turn Gazebo's exact motion into odometry that drifts like a walking robot's | `/ground_truth/odom` | `/odom`, `odom → base_footprint` |
| `leg_animator` (qnav_sim, simulation only, visual) | Trot the 12 leg joints from the body velocity: diagonal pairs, stance feet that do not slide, analytic leg IK, stand pose when idle | `/ground_truth/odom` | `/joint_states`, Gazebo joint commands |

### How the position is estimated

![Localisation data flow](docs/fusion_flow.svg)

- **Odometry predicts** at 30 Hz. Its covariance grows with the distance walked and the angle turned (not with
  the number of updates), so the filter knows how much legged odometry can be trusted after a few metres.
- **AMCL corrects** whenever it publishes. Its pose is moved forward to "now" with the odometry since its
  timestamp, and its covariance has a floor so a too-confident particle cloud cannot lock the filter.
- **Each mapped marker in view corrects** with its range/bearing/heading relative to the robot. The landmark's
  own map uncertainty is added to the measurement noise, so a freshly mapped marker pulls less than one seen a
  hundred times. At most one update per marker every 0.5 s (consecutive sightings share their errors).
- **Gating**: a correction whose Mahalanobis distance exceeds the 99 % bound is rejected and counted.
- **Recovery**: if AMCL is rejected many times in a row with no marker backing the filter, the EKF re-seeds
  from AMCL; if several rejected marker sightings agree with each other (≥ 4 from ≥ 2 markers within 5 s) and
  not with the filter, the EKF relocalises to them and re-seeds AMCL through `/initialpose`.

## Sensor mounts

![Sensor frames on the simulated Go2, A2 and AS2](docs/sensor_mounts.png)

The frames are generated from [`robots.yaml`](src/qnav_description/config/robots.yaml), which records where
every number comes from:

| Robot | Sensor | Frame (parent, xyz m, rpy rad) | Source |
|---|---|---|---|
| Go2 | L1 4D LiDAR (360° × 90° dome) | `base`, (0.289, 0, −0.047), (0, 2.878, 0) | official URDF, `radar_joint` |
| Go2 | front camera | `base`, (0.327, 0, 0.043) | official URDF |
| A2 | front LiDAR, Hesai JT128 | `base_link`, (0.338, 0, 0.081), (π/2, 0, π/2) | official URDF, `front_lidar_joint` |
| A2 | rear LiDAR, Hesai JT128 (optional) | `front_lidar`, (0, 0.006, −0.618), (0, π, 0) | official URDF, `rear_lidar_joint` |
| A2 | front camera | `base_link`, (0.338, 0.034, 0.053) | official URDF |
| AS2 | front LiDAR | `base_link`, (0.297, 0, 0.083), (π/2, 0, π/2) | **estimated**: on the LiDAR dome of the official body mesh |
| AS2 | front camera | `base_link`, (0.315, 0.046, 0.086) | **estimated**: on the lens left of the dome |

Unitree's AS2 description has no sensor frames. Its drawing puts the LiDAR in the nose with the camera beside
it; a sphere fitted to the dome of the official body mesh gives its centre, and the frame is placed with the
same offset the A2's official mount has from its own dome. A circle fitted to the lens ring gives the camera.

In Gazebo the Go2's and AS2's sensors sit inside the closed body mesh (on the real robot that shell is the
sensor window), so those robots' own sensors are made blind to their body with Gazebo visibility masks. The A2's
official mount sits outside its dome and, like the real robot, its LiDARs do see parts of the body: that is what
`cloud_self_filter` removes before the scan reaches mapping, AMCL and the costmaps.

## Validation in simulation

Three worlds, generated from plain floor plans by [`make_worlds.py`](src/qnav_sim/tools/make_worlds.py), each
with ArUco markers on the walls at camera height and their true poses saved for scoring:

| World | Size | What it tests |
|---|---|---|
| `office` | 20 × 12 m, 7 rooms, furniture | Doors, rooms, a patrol route |
| `warehouse` | 24 × 16 m, 4 identical shelf rows | Repetitive aisles: the LiDAR cannot tell them apart |
| `corridor` | 40 × 2.6 m, smooth walls | Along the corridor every scan looks the same |

| The three robots in the office | ArUco detection (`/aruco/debug_image`) |
|---|---|
| ![Go2, A2 and AS2 in the office](docs/media/robots_office.png) | ![Marker detected with its pose axes](docs/media/aruco_view.png) |

![RViz during navigation: map, costmaps, route graph, landmarks and plan](docs/media/rviz_navigation.png)

### Mapping a world

Before navigating, each world is mapped once. The robot walks a fixed tour while slam_toolbox builds the
occupancy grid from the LiDAR scan and `landmark_map` places every ArUco marker it sees; at the end the
occupancy map is saved with Nav2's `map_saver` and the marker map as YAML.

[![Mapping the office: the A2 walking the tour in Gazebo (left) while the map is built in RViz (right)](docs/media/mapping_office_final.png)](docs/media/mapping_office.mp4)

**▶ [Watch the mapping clip](docs/media/mapping_office.mp4)** (48 s, 4x speed): Gazebo chase camera on the left,
the map growing in RViz on the right. The picture above is the last frame: the finished office map.

How to read the map view: light grey is free space, black lines are walls, dark grey is not seen yet; the red
points are the current LiDAR scan. Each dot is a mapped marker, coloured by how sure the filter is of its
position (green precise, amber fair, red poor); the halo is its 2-sigma uncertainty, drawn 10x larger to be
visible.

| Step | What happens | Node / tool |
|---|---|---|
| 1. Drive | A tour on corridor and room centre lines, through every door and back (revisits give loop closures) | `scenario_runner` (or teleop / Nav2 on a real robot) |
| 2. Build the grid | Scan matching between consecutive scans, loop closure when a place is seen again, Ceres pose-graph optimisation; 5 cm cells | `slam_toolbox` (online async) |
| 3. Map markers | Each marker sighting, transformed with the current SLAM pose, updates that marker's Kalman filter; its uncertainty shrinks with every new view | `aruco_detector` → `landmark_map` |
| 4. Save | `<world>.yaml/.pgm` and `<world>_landmarks.yaml` | `map_saver_cli`, `/landmark_map/save` |
| 5. (optional) Survey | Re-map the markers while localising with AMCL on the saved map, so they share the exact frame navigation uses | `landmark_map` parameter `survey:=true`, as `tools/eval/run_benchmark.py --survey` runs it |

The tour starts along the robot's heading and only turns once the scan has structure to lock on to: turning in
place at the very start, with nothing yet in the map, left a heading offset in early tests.

Odometry in simulation is not Gazebo's exact pose: `odom_drift` adds what a walking robot accumulates (stride
scale error, sideways slip, heading drift per metre and per turn, noise). Without that, localisation has nothing
to fix.

## Technical approach

- **Official geometry, recorded provenance.** The description builder reads Unitree's URDF at a pinned commit and
  adds the sensors from one table that says, per number, whether it is official, derived or estimated. The same
  builder produces the real-robot description (moving legs, for `robot_state_publisher`) and the simulation one,
  so the TF tree the stack sees is identical in both.
- **One clean cloud before anything else.** All LiDARs are merged in `base_footprint` and the robot's own body,
  the floor and far points are cut in one vectorised step (≈ 3–10 ms per cloud). Mapping, AMCL and both costmaps
  read the result, so a robot that sees its own frame does not see a phantom obstacle in front of it.
- **AMCL for the map, markers for certainty.** AMCL is good at following the LiDAR map and bad where the map is
  ambiguous (long corridors, identical aisles). Markers are unambiguous but sparse. The EKF takes both, weighted
  by their covariances, and a Mahalanobis gate keeps either from dragging the estimate when it is wrong.
- **A Kalman filter per marker.** Each sighting becomes a map-frame measurement whose covariance comes from the
  robot pose uncertainty and the camera model (lateral error ∝ distance, depth error ∝ distance², heading worse
  at grazing angles). The marker's covariance shrinks with independent sightings and has a floor, so it never
  claims millimetres. Markers can be mapped during the SLAM run or surveyed later on an existing map
  (`survey:=true`), which keeps them in the exact frame AMCL localises in.
- **Honest odometry noise.** The process noise is proportional to distance and rotation, independent of the
  update rate; an earlier version that added noise per step made the EKF over-confident and locked AMCL out, which
  a unit test now reproduces.
- **Walking legs without walking physics.** Simulating a trot with physics would need a locomotion
  controller, which is Unitree's job on the real robot and not this repo's. Instead the 12 leg joints stay movable
  in Gazebo, driven by position controllers from a trot generator: diagonal pairs, phase advanced by distance and
  rotation, stance feet moving opposite to the body (including the turn) so they do not slide, and analytic 2-link
  IK on the official link lengths. The legs are weightless and collision-free; the body rests on four
  frictionless contact spheres. The sensors hang off the body, so their frames are identical with and without it.
- **Omnidirectional control.** Quadrupeds strafe, so Nav2 uses MPPI with the omni motion model and the robot's
  velocity limits per model. A custom behaviour tree drops passed waypoints on every tick: with Nav2's default
  (every 3 s) a robot at 0.8 m/s could pass a waypoint between checks and turn back for it.
- **Routes as data.** Routes are YAML waypoints in the map frame, split into short NavigateThroughPoses legs; a
  failed leg is retried once and then the waypoint is skipped and reported, instead of aborting the whole patrol.

## Installation

Requirements: Linux with Docker; an NVIDIA GPU with the container toolkit is used for Gazebo's sensors when
present (CPU rendering works, slower).

```bash
git clone https://github.com/rafael-sp-debug/quadruped-nav-ros2.git
cd quadruped-nav-ros2
docker build -t qnav:humble docker              # ROS 2 Humble + Nav2 + slam_toolbox + Gazebo Fortress
./scripts/fetch_unitree_models.sh                # official Unitree URDFs + meshes (BSD-3), pinned commit
docker/build.sh                                  # colcon build into .data/ws
```

`docker/run.sh "<command>"` runs any command inside the image with the workspace sourced (X11 forwarded when
`DISPLAY` is set, so RViz and the Gazebo GUI open on the host).

## Usage

**1. Map a world** (the scenario runner drives a fixed tour in simulation, then saves the map and the markers):

```bash
docker/run.sh "ros2 launch qnav_bringup mapping.launch.py robot:=a2 world:=office landmarks:=/data/maps/office_landmarks.yaml & \
  sleep 20; ros2 run qnav_bringup scenario_runner --world office --out /data/maps"
```

**2. Navigate** on a saved map and start a route:

```bash
docker/run.sh "ros2 launch qnav_bringup navigation.launch.py robot:=a2 world:=office x:=-8 y:=0"
docker/run.sh "ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute '{name: patrol, loop: false}'"
```

| Launch argument | Default | Meaning |
|---|---|---|
| `robot` | `a2` | `go2`, `a2` or `as2` |
| `world` | `office` | `office`, `warehouse`, `corridor`, or a path to an `.sdf` |
| `map` / `landmarks` | `maps/<world>.yaml` / `maps/<world>_landmarks.yaml` | saved map and marker map |
| `rear_lidar` | `true` | A2 only: simulate and use the rear LiDAR |
| `walk` | `true` | animate the legs (visual only; the benchmark runs with `false`) |
| `rviz` / `gui` | `true` / `false` | open RViz / the Gazebo window |
| `x`, `y`, `yaw` | `0` | spawn pose (also sent as the initial pose) |

| Interface | Type | Use |
|---|---|---|
| `/route_manager/start` | `qnav_interfaces/srv/StartRoute` | `{name, loop}` |
| `/route_manager/list`, `/route_manager/cancel` | `ListRoutes`, `std_srvs/Trigger` | list / stop |
| `/landmark_map/save` | `std_srvs/Trigger` | write the marker map |
| `/pose_fusion` params `use_amcl`, `use_markers` | bool, settable at run time | ablations |
| `/localization/stats` | `std_msgs/String` (JSON) | used / rejected corrections, relocalisations |

**On a real robot** the stack needs the same inputs the simulator provides; the robot-side drivers are not part
of this repo:

| Topic | Provided by |
|---|---|
| `/<lidar>/points` (`PointCloud2`) | the LiDAR driver (Hesai driver for the A2's JT128, Unitree's L1 stream on the Go2) |
| `/front_camera/image_raw` + `camera_info` | the camera driver, calibrated |
| `/odom` + `odom → base_footprint` | the robot's state estimate (e.g. Unitree's sport-mode state over DDS) |
| `/cmd_vel` → robot | a bridge to Unitree's high-level velocity command; the robot's controller walks |
| `/robot_description` | `ros2 run qnav_description build_urdf <robot> --mode real` + `robot_state_publisher` |

## Results

Position error against Gazebo's true pose, A2 unless noted, on exact floor-plan maps, with the marker maps
surveyed on those maps (`survey:=true`). **A** odometry only · **B** odometry + AMCL · **C** odometry + AMCL +
ArUco markers (the full EKF). One run per cell with a fixed odometry-noise seed: differences of a few
centimetres are within run-to-run variation. Raw data and scripts: [`docs/results/`](docs/results),
[`tools/eval/`](tools/eval).

![Position error per world and configuration](docs/benchmark_error_summary.svg)

| World (route) | Config | Route | RMSE (m) | 95th pct (m) | Worst (m) | Marker updates used |
|---|---|---|---|---|---|---|
| corridor 40 m (`end_to_end`, 68 m) | A | lost, stopped at waypoint 5/12 | 0.99 | 1.40 | 1.53 | — |
| | B | done | 0.23 | 0.39 | 0.41 | — |
| | C | done | **0.16** | **0.32** | **0.36** | 53 |
| warehouse (`aisles`, 62 m) | A | lost, waypoint 6/11 | 4.06 | 7.49 | 7.58 | — |
| | B | done | 0.24 | 0.37 | 0.43 | — |
| | C | done | 0.24 | 0.40 | 0.46 | 4 |
| office (`patrol`, 240 s) | A | lost, waypoint 8/11 | 0.80 | 1.24 | 1.32 | — |
| | B | loops | 0.11 | 0.21 | 0.24 | — |
| | C | loops | **0.10** | **0.18** | **0.21** | 109 |
| office, **Go2** | C | loops | 0.11 | 0.18 | 0.21 | 134 |
| office, **AS2** | C | loops | 0.13 | 0.19 | 0.22 | 144 |

![Error over time](docs/benchmark_error_over_time.svg)

**What it shows**
- **Odometry alone gets lost** in every world (0.8–4 m RMSE, up to 7.6 m), so Nav2 stops making progress:
  legged odometry needs a map correction.
- **Where the LiDAR map is ambiguous, markers help.** In the featureless corridor AMCL alone reached 0.23 m RMSE
  (0.41 m worst); with markers 0.16 m (0.36 m worst), about 30 % less. The big win in the corridor is the wrong
  start pose below: AMCL alone cannot tell where along the corridor it is, markers can.
- **Where the LiDAR map is rich, AMCL is already good.** In the office AMCL alone reached 0.11 m and markers
  0.10 m, within one run's variation, because the surveyed marker map itself is off by 15 cm on average (next
  table). In the warehouse almost no marker was trustworthy enough to use, so C ≈ B.
- The three robots localise equally well with the same nodes (0.10–0.13 m in the office).

![Robots compared](docs/benchmark_robots.svg)

**Marker map accuracy** (error of each mapped marker against its true pose):

| World | Surveyed on the floor-plan map (AMCL pose) | Mapped during the SLAM run |
|---|---|---|
| corridor | 8 / 10 markers, mean 16.8 cm, max 43.6 cm | 8 / 10, mean 25.2 cm, max 42.1 cm |
| warehouse | 6 / 16, mean 24.3 cm, max 37.4 cm | 11 / 16, mean 32.3 cm, max 73.8 cm |
| office | 10 / 16, mean 15.3 cm, max 22.8 cm | 10 / 16, mean 8.4 cm, max 14.3 cm |

![Landmark map accuracy](docs/benchmark_landmarks.svg)

A marker can only be as accurate as the robot pose used to map it. Markers mapped during the SLAM run live in
the SLAM map's frame, which is slightly rotated and stretched against the world; using them on another map moved
them by up to 74 cm, which is why the benchmark surveys them on the map it localises on. Their reported
uncertainty (7–39 cm after the survey) now matches the real error; the first version claimed 1–4 cm.

**Robot placed in the wrong spot** (start pose 3.3 m off, recovered = error < 0.3 m for 3 s):

| Scenario | B (AMCL) | C (AMCL + markers) |
|---|---|---|
| corridor, 3.3 m off along the corridor | not recovered (3.49 m after 44 s) | **recovered in 28.7 s** (1 marker relocalisation, 0.14 m at the end) |
| warehouse, started in the neighbouring aisle | not recovered (3.53 m) | not recovered (3.48 m): no marker map good enough to trust |

![Wrong start pose](docs/benchmark_kidnapped.svg)

Relocalisation works when the robot sees mapped markers it trusts; in the warehouse the markers sit at the shelf
ends and are seen too rarely from the aisles to be mapped below the trust threshold (15 cm), so neither
configuration recovers there. More markers along the aisles, or a survey from a known pose, would fix that.

## Strengths & limitations

**Strengths**
- Same nodes, same TF tree for three robots; sensor frames from Unitree's official models with provenance.
- Markers lower the error where the LiDAR map is ambiguous (featureless corridor, about 30 % less) and recover a
  robot started in the wrong place along it, which AMCL alone cannot, when trusted markers are in view.
- Every correction is gated and counted; the statistics topic shows what the filter used and rejected.
- Reproducible: worlds, maps, routes, benchmark scripts and raw results are in the repo.

**Limitations**
- **Simulation only.** Nothing here has been run on a real Go2, A2 or AS2; the drivers and the velocity bridge
  to Unitree's controller are not included.
- **The gait is kinematic.** The legs trot for the eye, but the body moves at the commanded velocity; real gait
  dynamics (bounce, foot slip, terrain) only enter through the odometry drift model.
- **AS2 sensor frames are estimated** from the body mesh and Unitree's drawing, not published values.
- **2D navigation.** Flat floors only; stairs and slopes would need a 2.5D/3D map.
- **Markers must be mapped.** Their accuracy depends on the pose used while mapping them: mapped during a SLAM
  run they live in the SLAM map's frame, which is what AMCL must also use.
- **Single runs.** Each benchmark cell is one run with a fixed odometry-noise seed.
- **Markers do not always help.** With a rich LiDAR map (office) AMCL alone was about as good; the marker map
  is only as good as the pose used to survey it (15–24 cm mean error here).
- **Sparse markers are not trusted.** In the warehouse few markers were seen often enough to be used, so the
  wrong-aisle start is not recovered there.

## Project structure

```
quadruped-nav-ros2/
├── docker/                      # Dockerfile, run.sh (GPU/X11, per-run isolation), build.sh (colcon)
├── scripts/fetch_unitree_models.sh   # official Unitree descriptions at a pinned commit (not committed)
├── src/
│   ├── qnav_interfaces/         # MarkerObservation(Array), Landmark(Array), StartRoute, ListRoutes
│   ├── qnav_description/        # robots.yaml (sensor mounts + provenance), urdf_builder.py (real / sim)
│   ├── qnav_sim/                # worlds + markers generator, floor-plan maps, sim launch, odom_drift, leg_animator
│   ├── qnav_perception/         # cloud_self_filter, aruco_detector (+ pure cloud_ops / aruco_core)
│   ├── qnav_localization/       # filters.py (KF, EKF, consensus), landmark_map, pose_fusion
│   ├── qnav_navigation/         # Nav2 params generator + params, behaviour tree, route_manager, routes/
│   └── qnav_bringup/            # mapping / navigation launches, RViz configs, saved maps, scenario_runner
├── tools/
│   ├── eval/                    # benchmark runner and plots
│   └── docs/                    # sensor-mount figure, video and screenshot recording
└── docs/                        # diagrams (diagrams.py), charts, results/, media/
```

## Authors

Rafael Soto Padilla — design and implementation.

## References

1. S. Macenski, F. Martín, R. White, J. Ginés Clavero. *The Marathon 2: A Navigation System*. IROS 2020 — Nav2. https://docs.nav2.org
2. S. Macenski, I. Jambrecic. *SLAM Toolbox: SLAM for the dynamic world*. JOSS 6(61), 2021. https://github.com/SteveMacenski/slam_toolbox
3. S. Thrun, W. Burgard, D. Fox. *Probabilistic Robotics*. MIT Press, 2005 — EKF, odometry motion model, Monte Carlo localisation.
4. D. Fox. *KLD-Sampling: Adaptive Particle Filters*. NIPS 2001 — the basis of AMCL.
5. G. Williams et al. *Information Theoretic MPC for Model-Based Reinforcement Learning*. ICRA 2017 — MPPI.
6. S. Garrido-Jurado, R. Muñoz-Salinas, F. J. Madrid-Cuevas, M. J. Marín-Jiménez. *Automatic generation and detection of highly reliable fiducial markers under occlusion*. Pattern Recognition 47(6), 2014 — ArUco.
7. T. Collins, A. Bartoli. *Infinitesimal Plane-Based Pose Estimation*. IJCV 109, 2014 — IPPE, used for the marker pose.
8. ROS 2 Humble documentation and REP 103 / REP 105 (units, frames). https://docs.ros.org/en/humble
9. Gazebo Fortress and ros_gz. https://gazebosim.org
10. Unitree Robotics, `unitree_ros` robot descriptions (BSD-3-Clause). https://github.com/unitreerobotics/unitree_ros

## License

MIT, see [LICENSE](LICENSE). The Unitree robot descriptions fetched by `scripts/fetch_unitree_models.sh` keep
their own BSD-3-Clause license; media credits in [docs/media/CREDITS.md](docs/media/CREDITS.md).
