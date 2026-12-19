# quadruped-nav-ros2 — ROS 2 navigation for Unitree quadrupeds with ArUco-aided localisation

A ROS 2 (Humble) navigation stack for the Unitree **Go2**, **A2** and **AS2**: it builds a map with the robot's
LiDARs, localises on it, and drives named routes with Nav2. On top of the usual LiDAR localisation (AMCL) it
keeps a **map of ArUco markers**, each refined by its own **Kalman filter**, and fuses odometry, AMCL and every
marker in view in an **EKF** that rejects corrections that disagree too much and recovers when the robot has
been placed in the wrong spot. An optional tracker follows whatever moves in the LiDAR scan, and the front camera
tells which of those objects are people, with a detection network you can swap for your own. With the tracker on, Nav2
also plans with **where people will be**, not only with where they stand.
Everything runs and is measured in Gazebo, in four test worlds.

The robots are modelled from Unitree's **official** descriptions, with every LiDAR exactly where the official
URDF mounts it (front and rear Hesai units on the A2, the L1 under the Go2's head). In simulation the body
moves at the commanded velocity on frictionless contact feet while a leg animator trots the 12 leg joints, so
the robots walk in Gazebo and RViz; the stack itself only sends velocity commands, and on a real robot Unitree's
own locomotion controller does the walking. Each node is a small, documented Python component; the maths
(filters, gating, consensus) lives in ROS-free modules with unit tests.

![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)
![Nav2](https://img.shields.io/badge/Nav2-MPPI_omni-2b8a3e)
![Gazebo](https://img.shields.io/badge/Gazebo-Fortress-F58113)
![OpenCV](https://img.shields.io/badge/OpenCV-ArUco_%2B_DNN-5C3EE8?logo=opencv&logoColor=white)
![Robots](https://img.shields.io/badge/Unitree-Go2_%7C_A2_%7C_AS2-555555)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

## Demo

![The Go2 walking the office patrol: Gazebo chase camera (left) and RViz following the robot with map, costmaps, route graph and landmarks (right)](docs/media/demo.gif)

One clip per robot, each in a different world (Gazebo chase camera left, RViz following the robot right, 2x):

| Go2 — office patrol | A2 — warehouse aisles | AS2 — corridor end to end |
|---|---|---|
| [go2_office.mp4](docs/media/go2_office.mp4) | [a2_warehouse.mp4](docs/media/a2_warehouse.mp4) | [as2_corridor.mp4](docs/media/as2_corridor.mp4) |

**Where the robot is, where it thinks it is, and what a marker fixes.** The corridor run below uses odometry and
ArUco markers only (LiDAR matching off), so each correction is visible:

![Left: the A2 walking the corridor in Gazebo. Right: RViz with the true pose in black, odometry alone in violet and the estimate in green; the green square lands on the mapped marker while the violet one drifts away](docs/media/uncertainty_corridor.gif)

| Truth, odometry and estimate ([how to read it](#seeing-the-uncertainty)) | People, with LiDAR and camera ([how it works](#tracking-moving-objects-and-recognising-people)) |
|---|---|
| [uncertainty_corridor.mp4](docs/media/uncertainty_corridor.mp4) | [people_corridor.mp4](docs/media/people_corridor.mp4) |

**Walking among people who do not step aside.** The dots are where each person will be in 1, 2 and 3 seconds; the robot
plans to pass behind them ([how it works](#planning-around-people)):

![Left: people cross in front of the A2 in a hall. Right: RViz with each person in magenta, three dots for their predicted positions and the planned path in blue going around them; bottom, the front camera](docs/media/people_hall.gif)

Overview clips: [crossing people](docs/media/people_hall.mp4) (2x) · [mapping the office](docs/media/mapping_office.mp4) (Gazebo + the map growing in RViz, 4x, see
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
| **Moving objects** | Optional: LiDAR points the map does not explain, followed by an ML-RANSAC multi-target tracker; can clean the scan AMCL reads |
| **People** | Optional: the front camera recognises them (YOLOX-s by default, or any detector you plug in) and labels the LiDAR tracks |
| **Planning around people** | With the tracker on: a costmap layer and an MPPI critic (C++ Nav2 plugins) use the predicted positions |
| **Simulation** | Gazebo Fortress, 4 worlds with ArUco markers, scripted pedestrians, legged-style drifting odometry |
| **Runs in** | Docker (`osrf/ros:humble-desktop-full` + Nav2, slam_toolbox, ros_gz), GPU optional |

## How it works

![ROS 2 node graph](docs/node_graph.svg)

| Node (package) | Role | Inputs | Outputs |
|---|---|---|---|
| `cloud_self_filter` (qnav_perception) | Merge every LiDAR into one cloud in `base_footprint`; drop the robot's own body, the floor and far points | `/<lidar>/points`, TF | `/points_filtered`, `/points_free` (directions with nothing in them, to clear the costmaps) |
| `pointcloud_to_laserscan` (standard) | Flatten the cleaned cloud for 2D mapping/localisation | `/points_filtered` | `/scan` |
| `aruco_detector` (qnav_perception) | Detect DICT_4X4_50 markers, estimate their pose and a distance/angle-dependent covariance | camera image + info | `/aruco/observations`, `/aruco/debug_image` |
| `person_detector` (qnav_perception, optional) | Find people in the front camera with a network chosen in the parameters | camera image + info | `/camera/people`, `/camera/people_image` |
| `slam_toolbox` (standard, mapping runs) | Build the occupancy map | `/scan`, TF | `/map`, `map → odom` |
| `map_server` + `AMCL` (Nav2) | Serve the saved map; LiDAR particle-filter localisation (its TF output is off) | `/scan`, `/map` | `/amcl_pose` |
| `landmark_map` (qnav_localization) | One Kalman filter per marker: where it is on the map and how sure; save/load YAML | observations, robot pose (TF or AMCL) | `/landmarks`, `/landmarks/markers` |
| `pose_fusion` (qnav_localization) | EKF over (x, y, yaw): odometry predicts, AMCL and markers correct; gating, relocalisation, AMCL re-seed | `/odom` TF, `/amcl_pose`, observations, `/landmarks` | `map → odom`, `/localization/pose`, `/localization/stats` |
| `route_manager` (qnav_navigation) | Named routes from YAML, split into NavigateThroughPoses legs, retry/skip, status | routes file, services | Nav2 goals, `/route_manager/routes`, `/route_manager/status` |
| Nav2 (standard) | Plan on the costmaps (static + LiDAR + 3D cloud) and follow with MPPI (omni) | `/map`, `/scan`, `/points_filtered`, `/points_free` | `/cmd_vel` |
| `PeopleLayer`, `PeopleCritic` (qnav_prediction, plugins inside Nav2) | Make the planner avoid the places where robot and person would meet, and the controller the moves that would touch them | `/tracking/objects` | costs |
| `moving_object_tracker` (qnav_tracking, optional) | Find what the map does not explain, follow each object with its own Kalman filter, decide with the camera which are people, remove people and moving objects from the scan | `/scan`, `/map`, `/camera/people`, TF | `/tracking/objects`, `/tracking/markers`, `/tracking/stats`, `/scan_static` |
| `odom_drift` (qnav_sim, simulation only) | Turn Gazebo's exact motion into odometry that drifts like a walking robot's | `/ground_truth/odom` | `/odom`, `odom → base_footprint` |
| `leg_animator` (qnav_sim, simulation only, visual) | Trot the 12 leg joints from the body velocity: diagonal pairs, stance feet that do not slide, analytic leg IK, stand pose when idle | `/ground_truth/odom` | `/joint_states`, Gazebo joint commands |
| `pedestrians` (qnav_sim, simulation only) | Walk the scripted people of `worlds/<world>_people.yaml`, stepping aside for the robot, the walls and each other, and publish where they really are | people file, floor plan, `/ground_truth/odom` | `/people/ground_truth`, `/people/markers` |
| `truth_viz` (qnav_sim, simulation only) | Draw truth, odometry and estimate side by side, the 95 % ellipse and the ArUco overlay | `/ground_truth/odom`, `/odom`, `/localization/pose`, observations, `/landmarks` | `/viz/*` |

### What it does at each moment

![State machines of the route manager and of the localisation filter](docs/state_machine.svg)

- **The route never gets stuck on one waypoint.** A leg is at most five waypoints; if it fails it is sent once more from
  the first waypoint not reached, and a second failure at the same place skips that waypoint and notes it.
- **The position has three ways back.** Which one is used depends on who agrees with whom: markers against the filter,
  AMCL against a filter without markers, or filter and markers against AMCL.
- The state of the route is in `/route_manager/status`; the corrections used, ignored and reset are counted in
  `/localization/stats`.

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

### Tracking moving objects and recognising people

![Moving-object tracker data flow](docs/tracking_flow.svg)

The data association follows ML-RANSAC (Bahraini, Rad and Bozorg [11]), adapted to a robot that already has a map:

| In the paper | Here |
|---|---|
| Moving objects and robot pose in one SLAM state | Decoupled: the pose comes from the EKF above and each object has its own constant-velocity Kalman filter |
| Camera detections give the position | The LiDAR gives it: it takes points farther than 25 cm from anything on the map, grouped into person-sized clusters |
| RANSAC picks the set of matches most tracks agree on, in rounds with a growing gate | Same idea; small problems are solved exhaustively instead of by sampling |

**Two sensors, one job each.** The LiDAR measures where an object is and how it moves, all around the robot, but a
person and a box look alike to it. The camera recognises a person, but only in front and with a poor idea of the
distance. So the LiDAR tracks keep the position and the camera adds evidence, image by image, to one number per track:
how likely it is a person.

| What the image shows | What happens to the track |
|---|---|
| A box in the same direction and at a similar distance | More likely a person; two images are enough to say so |
| The track is in view, nobody in front of it, and there is no box | Less likely, in smaller steps: a detector that misses somebody tends to miss them again |
| The track is outside the image, hidden, too close or too far | Nothing changes: somebody recognised in front is still a person behind the robot |

The distance of a box comes from where the feet touch the floor or, if they are cut off, from the height of the person.
A box never creates or moves a track, so a false detection cannot put an object where the LiDAR sees none. A track
nobody sees is shown for one second and remembered for five, so a person who walks behind a pillar keeps their number.

The tracker is off by default. With `dynamic_filter:=true` AMCL reads `/scan_static`, the scan without confirmed
moving objects and recognised people, even if they stand still. If more than 25 % of the points are unexplained the robot is probably lost, so the scan passes through
untouched: a lost robot must not delete walls. The tracker itself pauses with the same limit, but it does not count
person-sized objects that stand clear of the walls: in an open hall somebody one metre away fills a third of the scan, and
that is when they must not be lost.

### Planning around people

![How the planner and the controller use the predicted positions](docs/prediction_flow.svg)

Nav2 alone sees a person as an obstacle where they are *now*: it plans through the place they are about to enter. Here
the velocity of each track is used in the two places where Nav2 decides:

| | Planner | Controller |
|---|---|---|
| Plugin | `qnav_prediction::PeopleLayer`, a layer of the global costmap | `PeopleCritic`, one more critic of MPPI |
| How often | The route is computed again every second | A move is chosen 10 times per second, looking 3 s ahead |
| Question | Which places would the robot and a person reach at about the same time (within 1.5 s)? | For each candidate move: how far is the robot from each person, instant by instant? |
| Answer | Those places become expensive, never forbidden | Touching somebody costs most; closer than 0.5 m costs less |

- **Time matters, not only place.** A path that crosses where somebody *was* is free, so the robot can pass behind them
  instead of waiting or turning away.
- **The guess is only a guess.** Speed and direction are taken as constant, the margin grows and the weight fades with
  every second ahead, and the planner's extra cost stays below "blocked", so a wrong prediction cannot close a door.
- **Nothing to predict, nothing changes.** Without the tracker, or if its last message is older than half a second, both
  plugins add no cost. `predict_people:=false` switches them off.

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

Four worlds, generated from plain floor plans by [`make_worlds.py`](src/qnav_sim/tools/make_worlds.py), each
with ArUco markers on the walls at camera height and their true poses saved for scoring:

| World | Size | What it tests |
|---|---|---|
| `office` | 20 × 12 m, 7 rooms, furniture | Doors, rooms, a patrol route |
| `warehouse` | 24 × 16 m, 4 identical shelf rows | Repetitive aisles: the LiDAR cannot tell them apart |
| `corridor` | 40 × 2.6 m, smooth walls | Along the corridor every scan looks the same |
| `hall` | 24 × 11 m, open, 4 pillars | Room to go around people who walk straight at the robot or across its way |

| The three robots in the office | ArUco detection (`/aruco/debug_image`) |
|---|---|
| ![Go2, A2 and AS2 in the office](docs/media/robots_office.png) | ![Marker detected with its pose axes](docs/media/aruco_view.png) |

![RViz during navigation: map, costmaps, route graph, landmarks and plan](docs/media/rviz_navigation.png)

### Mapping a world

Before navigating, each world is mapped once. The robot walks a fixed tour while slam_toolbox builds the
occupancy grid from the LiDAR scan and `landmark_map` places every ArUco marker it sees; at the end the
occupancy map is saved with Nav2's `map_saver` and the marker map as YAML.

![Mapping the office: the A2 walking the tour in Gazebo (left) while the map is built in RViz (right), 12x](docs/media/mapping_office.gif)

**▶ [Watch the full mapping video](docs/media/mapping_office.mp4)** (49 s, 4x speed, higher resolution): Gazebo
chase camera on the left, the map growing in RViz on the right. The GIF above is the same run at 12x.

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

### Seeing the uncertainty

![Truth, odometry and estimate in the corridor](docs/media/uncertainty_corridor.png)

`truth_viz` runs with RViz (or with `truth_viz:=true`) and compares three answers to "where is the robot and where is
it looking?":

| In RViz | Meaning |
|---|---|
| **Black** arrow, dot and line | The true pose, from the simulator |
| **Violet** arrow and line | Odometry alone, started from the true pose |
| **Green** arrow and line | The filter's estimate |
| Green ellipse | Where the filter says the robot is, with 95 % confidence; the green wedge is the same for the heading |
| Black-and-white pattern | A mapped ArUco marker, drawn flat and enlarged |
| Violet / green square | Where the camera's sighting of that marker falls if the violet / green pose were right |

When the green square slides onto the pattern, the marker has corrected the estimate: the green arrow turns onto the
black one and the ellipse shrinks. The gap left by the violet square is the drift odometry would have kept. The squares
land on the *mapped* marker, so an error in the marker map stays in the estimate.

### Pedestrians

`people:=true` adds scripted people to any world with a `worlds/<world>_people.yaml` file (waypoints, speed, start
delay). They are 3D models of people, so the detector can recognise them as it would in a photograph; the mesh glides
in a fixed walking pose. Like real people they do not walk into the robot: each one tries a fan of directions,
looks two seconds ahead and keeps at least 15 cm from the robot and clear of the walls and the others. Whoever cannot get
through for a few seconds turns back and tries again.

The scripts have to fit the building too. The corridor is 2.4 m wide, the A2 0.46 m and a person 0.5 m, so people walk
0.75 m beside the robot's line and both fit; the 1.2 m office doors are too narrow for two, so nobody is scripted to
use them: two that want to cross in opposite directions would wait for each other.
The unit tests check both: the clearance of every lane on the floor plan, and whole routes with a robot that never gives
way. The models have no physical collision; keeping the distance is the job of
the avoidance.

**People who do not step aside.** A person with `yields: false` walks their line as if the robot were not there, like
somebody looking at a phone. In `hall` all five do so: four cross the robot's way and one walks against it. There the
robot alone is responsible for keeping the distance, so that world measures the prediction.

![Left: people pass the A2 in the corridor. Right: RViz with the recognised people in magenta on top of their true positions in black; bottom, the front camera with the detected people](docs/media/people_corridor.gif)

## Technical approach

- **Official geometry, recorded provenance.** The description builder reads Unitree's URDF at a pinned commit and
  adds the sensors from one table that says, per number, whether it is official, derived or estimated. The same
  builder produces the real-robot description (moving legs, for `robot_state_publisher`) and the simulation one,
  so the TF tree the stack sees is identical in both.
- **One clean cloud before anything else.** All LiDARs are merged in `base_footprint` and the robot's own body,
  the floor and far points are cut in one vectorised step (≈ 3–10 ms per cloud). Mapping, AMCL and both costmaps
  read the result, so a robot that sees its own frame does not see a phantom obstacle in front of it.
  The clouds are joined one from each LiDAR, not by how long ago they arrived: an age limit on the computer's clock made
  the rear LiDAR vanish whenever the simulator ran slower than real time.
- **Free space has to be reported too.** Nav2 erases an obstacle when it sees something *behind* it. In an open hall
  there is nothing within range behind a person who walked away, and they left a wall of old obstacles across the room.
  `/points_free` says "nothing up to here" for each direction without a return, and the costmaps clear with it.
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
- **Moving objects by map difference.** The map is known, so anything the scan shows that the map does not is a
  candidate, whatever it is. A track needs three detections in a row to count, and its beams are only
  removed if it moves and stands clear of every wall.
- **The network is a plug, not a dependency.** The node only knows "image in, boxes out". Which class does it is a
  parameter, the network can run on any library, and the fusion never sees it. It always works on the newest image in its
  own thread, so a slow network lowers the rate but does not add delay, and each result is placed with the robot pose
  *of its image*.
- **Uncertainty that can be checked.** The estimate is scored not only by its error but by how often that error falls
  inside the 95 % region the filter reports: a small ellipse in the wrong place is worse than a large one.
- **Walking legs without walking physics.** Simulating a trot with physics would need a locomotion
  controller, which is Unitree's job on the real robot and not this repo's. Instead the 12 leg joints stay movable
  in Gazebo, driven by position controllers from a trot generator: diagonal pairs, phase advanced by distance and
  rotation, stance feet moving opposite to the body (including the turn) so they do not slide, and analytic 2-link
  IK on the official link lengths. The legs are weightless and collision-free; the body rests on four
  frictionless contact spheres. The sensors hang off the body, so their frames are identical with and without it.
- **Prediction inside Nav2, not around it.** The two plugins only add cost, so the planner and the controller still
  weigh people against walls, the route and the robot's limits. The formulas live in one header without ROS
  ([`prediction.hpp`](src/qnav_prediction/include/qnav_prediction/prediction.hpp)) and have their own tests.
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
./scripts/fetch_perception_models.sh             # YOLOX-s (Apache-2.0) and two 3D people (CC0), 90 MB, checked hashes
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
| `world` | `office` | `office`, `warehouse`, `corridor`, `hall`, or a path to an `.sdf` |
| `map` / `landmarks` | `maps/<world>.yaml` / `maps/<world>_landmarks.yaml` | saved map and marker map |
| `rear_lidar` | `true` | A2 only: simulate and use the rear LiDAR |
| `walk` | `true` | animate the legs (visual only; the benchmark runs with `false`) |
| `rviz` / `gui` | `true` / `false` | open RViz / the Gazebo window |
| `x`, `y`, `yaw` | `0` | spawn pose (also sent as the initial pose) |
| `people` / `people_file` | `false` / `worlds/<world>_people.yaml` | add scripted pedestrians |
| `tracking` | `false` | follow moving objects |
| `person_detection` | `true` with `tracking` | recognise people in the front camera |
| `detector_params` | `perception.yaml` | parameters of `person_detector`, to use another network |
| `dynamic_filter` | `false` | AMCL reads the scan without people and moving objects (turns `tracking` on) |
| `predict_people` | `true` | Nav2 plans with where people will be; needs `tracking:=true` |
| `truth_viz` | same as `rviz` | truth / odometry / estimate overlay, simulation only |

To see the comparison live, use the exact floor plan and the markers surveyed on it (a SLAM map is slightly rotated
against the simulated world, which would look like a localisation error):

```bash
docker/run.sh "M=/ws/src/repo/src/qnav_sim/maps; cp \$M/corridor_landmarks_survey.yaml /data/corridor_landmarks.yaml; \
  ros2 launch qnav_bringup navigation.launch.py world:=corridor x:=-16.5 people:=true tracking:=true \
  map:=\$M/corridor_plan.yaml landmarks:=/data/corridor_landmarks.yaml"
```

To watch the robot cross the hall among people who do not step aside (this world also uses its floor plan as the map):

```bash
docker/run.sh "M=/ws/src/repo/src/qnav_sim/maps; cp \$M/hall_landmarks_survey.yaml /data/hall_landmarks.yaml; \
  ros2 launch qnav_bringup navigation.launch.py world:=hall x:=-9 people:=true tracking:=true \
  map:=\$M/hall_plan.yaml landmarks:=/data/hall_landmarks.yaml"
docker/run.sh "ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute '{name: back_and_forth, loop: true}'"
```

| Interface | Type | Use |
|---|---|---|
| `/route_manager/start` | `qnav_interfaces/srv/StartRoute` | `{name, loop}` |
| `/route_manager/list`, `/route_manager/cancel` | `ListRoutes`, `std_srvs/Trigger` | list / stop |
| `/landmark_map/save` | `std_srvs/Trigger` | write the marker map |
| `/pose_fusion` params `use_amcl`, `use_markers` | bool, settable at run time | ablations |
| `/localization/stats` | `std_msgs/String` (JSON) | used / rejected corrections, relocalisations |
| `/tracking/objects` | `qnav_interfaces/TrackedObjectArray` | position, velocity and covariance of each object, and whether it is a person |
| `/camera/people` | `qnav_interfaces/PersonDetectionArray` | people in the image, in pixels |
| `/camera/people_image` | `sensor_msgs/Image` | the camera with the boxes drawn, for RViz |
| `/scan_static` | `sensor_msgs/LaserScan` | the scan without moving objects |

The parameters of the tracker and of the fusion are documented in
[`tracking.yaml`](src/qnav_tracking/config/tracking.yaml).

### Using your own network

The detector is a class that takes an image and returns boxes. Write one in any installed Python package, with the
library you like (PyTorch, ONNX Runtime, TensorRT, a remote service...):

```python
# my_package/my_detector.py
from qnav_perception.detectors import Box

class MyDetector:
    def __init__(self, model: str = "/data/my_network.pt", min_score: float = 0.5):
        self.net, self.min_score = load_my_network(model), min_score

    def __call__(self, bgr):                      # numpy array, height x width x 3, BGR
        return [Box(score, x, y, width, height)   # pixels of that image
                for score, x, y, width, height in self.net(bgr) if score >= self.min_score]
```

and name it in a parameter file. The arguments of the constructor become ROS parameters:

```yaml
# my_detector.yaml  ->  ros2 launch qnav_bringup navigation.launch.py tracking:=true detector_params:=my_detector.yaml
person_detector:
  ros__parameters:
    detector: my_package.my_detector:MyDetector
    options: {model: /data/my_network.pt, min_score: 0.6}
```

| Included | What it is | Needs |
|---|---|---|
| `qnav_perception.yolox:YoloxDetector` (default) | YOLOX through OpenCV, on the CPU; any size from nano to x exported to ONNX | the file of `fetch_perception_models.sh`, or yours in `options.model` |
| `qnav_perception.hog:HogDetector` | HOG + SVM, no network: a short example, and a fallback | nothing; misses people who are close or partly hidden |

A detector in another language or on another computer can skip the class: publish `qnav_interfaces/PersonDetectionArray`
on `/camera/people`, with the stamp of the image, and launch with `person_detection:=false`.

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
ArUco markers (the full EKF). One run per cell with a fixed odometry-noise seed, except the corridor with B and C, run
three times (mean, and lowest to highest). Even with the same seed the runs differ: by up to 13 cm in the corridor with
AMCL alone, so do not read much into a few centimetres. Raw data and scripts: [`docs/results/`](docs/results),
[`tools/eval/`](tools/eval).

![Position error per world and configuration](docs/benchmark_error_summary.svg)

| World (route) | Config | Route | RMSE (m) | 95th pct (m) | Worst (m) | Marker updates used |
|---|---|---|---|---|---|---|
| corridor 40 m (`end_to_end`, 68 m) | A | lost, stopped at waypoint 7/12 | 1.05 | 1.43 | 1.51 | — |
| | B (3 runs) | done | 0.36 (0.30–0.43) | 0.65 (0.60–0.74) | 0.68 (0.62–0.79) | — |
| | C (3 runs) | done | **0.16** (0.15–0.17) | **0.33** (0.31–0.35) | **0.43** (0.38–0.47) | 59–62 |
| warehouse (`aisles`, 62 m) | A | lost, waypoint 6/11 | 1.71 | 2.06 | 2.19 | — |
| | B | done | 0.16 | 0.25 | 0.28 | — |
| | C | done | 0.19 | 0.29 | 0.34 | 4 |
| office (`patrol`, 240 s) | A | lost, waypoint 9/11 | 1.11 | 1.22 | 1.22 | — |
| | B | loops | 0.10 | 0.18 | 0.24 | — |
| | C | loops | **0.08** | **0.15** | **0.17** | 138 |
| office, **Go2** | C | loops | 0.11 | 0.18 | 0.22 | 144 |
| office, **AS2** | C | loops | 0.12 | 0.19 | 0.26 | 138 |

![Error over time](docs/benchmark_error_over_time.svg)

**What it shows**
- **Odometry alone gets lost** in every world (1.1–1.7 m RMSE, up to 2.2 m), so Nav2 stops making progress:
  legged odometry needs a map correction.
- **Where the LiDAR map is ambiguous, markers help.** In the featureless corridor they more than halve the error, from
  0.36 to 0.16 m RMSE, and the worst of three runs with markers is well below the best without. They also recover a wrong
  start pose (below): AMCL alone cannot tell where along the corridor it is, markers can.
- **Where the LiDAR map is rich, AMCL is already good.** In the office AMCL alone reached 0.10 m and markers
  0.08 m, within the variation between runs, because the surveyed marker map itself is off by 15 cm on average (next
  table). In the warehouse almost no marker was trustworthy enough to use, so C ≈ B.
- The three robots localise about equally well with the same nodes (0.08–0.12 m in the office).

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
| corridor, 3.3 m off along the corridor | not recovered (3.78 m after 44 s) | **recovered in 28.2 s** (1 marker relocalisation, 0.17 m at the end) |
| warehouse, started in the neighbouring aisle | not recovered (3.43 m) | not recovered (3.48 m): no marker map good enough to trust |

![Wrong start pose](docs/benchmark_kidnapped.svg)

Relocalisation works when the robot sees mapped markers it trusts; in the warehouse the markers sit at the shelf
ends and are seen too rarely from the aisles to be mapped below the trust threshold (15 cm), so neither
configuration recovers there. More markers along the aisles, or a survey from a known pose, would fix that.

**Does the filter know how wrong it is?** Share of the time the real error was inside the 95 % region the filter
reported (95 % would be ideal; much lower means over-confident):

![Real error against reported uncertainty](docs/benchmark_uncertainty.svg)

| World | A odometry | B + AMCL | C + AMCL + ArUco | D odometry + ArUco, no AMCL |
|---|---|---|---|---|
| corridor | 100 % | 52 % | 86 % | 94 % |
| warehouse | 93 % | 85 % | 72 % | — |
| office | 100 % | 99 % | 88 % | — |

With AMCL in the loop the filter is often over-confident, most of all in the corridor: AMCL's errors persist from one
update to the next, but the filter counts each update as fresh evidence. With odometry and markers only it is close to
honest, and its error in the corridor (0.16 m RMSE) equals that of the full stack.

**With people walking around who step aside** (configuration C, one run each, prediction on):

![Localisation and progress with pedestrians](docs/benchmark_dynamic.svg)

| World | Condition | RMSE (m) | 95th pct (m) | Walked | Waypoints skipped | Closest to a person | Contacts |
|---|---|---|---|---|---|---|---|
| corridor | nobody | 0.17 | 0.35 | 68 m in 112 s | 0 | — | — |
| | pedestrians | 0.12 | 0.24 | 69 m in 118 s | 0 | 17 cm | 0 |
| | pedestrians + filter | 0.19 | 0.38 | 69 m in 115 s | 0 | 20 cm | 0 |
| office | nobody | 0.08 | 0.15 | 105 m in 240 s | 0 | — | — |
| | pedestrians | 0.07 | 0.14 | 99 m in 240 s | 0 | 14 cm | 0 |
| | pedestrians + filter | 0.07 | 0.14 | 100 m in 240 s | 0 | 16 cm | 0 |

- **The filter brought no gain.** AMCL already tolerates a few people in a full scan: the differences
  with and without them, and with and without the filter, are within the variation between runs. These are single runs, but none of them speaks for the filter, so it is off by default.
- **People cost little time.** The robot walks around them and covers about 6 % less in the office.
- **It does not rescue a lost robot.** Started in the wrong warehouse aisle, the robot is not recovered with or
  without people or filter.

**With people who do not step aside** (world `hall`, three runs of 4 minutes each way, tracker on in all of them):

![Contacts, distance and progress with and without prediction](docs/benchmark_crossing.svg)

| Nav2 plans with... | Encounters | Contacts | Closer than 30 cm, no contact | Typical closest distance | Walked |
|---|---|---|---|---|---|
| people where they stand | 118 | 55 (15, 20, 20) | 19 | 0–15 cm | 320 m |
| **where they will be** | 117 | **3** (1, 1, 1) | 8 | **60–69 cm** | 349 m |

An encounter is a person closer than 1.5 m to the robot's body; distances are measured between bodies, from the true
positions.

- **Prediction removes 95 % of the contacts and does not slow the robot down**: it walks slightly farther in the same time.
- **What is left is not zero.** Two of the three contacts are the person who walks against the robot turning around about
  two metres away and coming straight back; in the third, somebody crossed diagonally while the tracker was not sure of them.
- **Single cases matter.** Two faults of this stack were only found here: people left a trail of old obstacles in the
  costmaps, and the tracker paused when somebody stood close in an open room. Both are fixed and have tests.

![Tracking quality](docs/benchmark_tracking.svg)

| World | Filter | People with a track (recall) | Tracks that were people: LiDAR alone | Tracks that were people: camera-confirmed | Tracked people in front that the camera recognised | MOTA [12] | Track-to-person distance | Identity switches |
|---|---|---|---|---|---|---|---|---|
| corridor | off | 84 % | 83 % | **92 %** | 88 % | 0.66 | 23 cm | 24 |
| | on | 78 % | 73 % | **88 %** | 88 % | 0.47 | 23 cm | 27 |
| office | off | 85 % | 88 % | **96 %** | 89 % | 0.73 | 17 cm | 42 |
| | on | 82 % | 89 % | **97 %** | 91 % | 0.71 | 18 cm | 46 |

Both precision columns come from the same run: the first counts every track, the second only those labelled *person*.
"In front" is the camera's field of view between 1.2 and 7 m.

- **The camera removes about four fifths of the false people** in both worlds. Those left are not boxes or walls taken
  for a person: practically every one had been on a real person less than 5 s earlier and had drifted off.
- **The price is coverage.** Only people who have been in front of the robot get the label: 40 % of those visible all
  around it in the corridor and 56 % in the office. The others are still tracked, as unlabelled objects, and the
  prediction uses them too.
- **Distance is the LiDAR's limit.** Few beams hit a person beyond 5 m, so many far people have no track yet, even when
  the camera already sees them.

## Strengths & limitations

**Strengths**
- Same nodes, same TF tree for three robots; sensor frames from Unitree's official models with provenance.
- Markers lower the error where the LiDAR map is ambiguous (featureless corridor, less than half) and recover a
  robot started in the wrong place along it, which AMCL alone cannot, when trusted markers are in view.
- The robot plans with where people will be: 3 contacts instead of 55 with people who never step aside.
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
- **The filter is over-confident with AMCL on.** The real error leaves the reported 95 % region more often than it
  should (table above); do not use the covariance as a safety margin.
- **Not every track is a person.** One in six in the corridor and one in eight in the office are something else; the
  camera label is more reliable (92 % and 96 %) but needs the person to pass in front. Tracks inherit the robot's own
  position error, and a lost robot cannot track at all.
- **The camera is only tested on 3D models**, which glide without moving their legs, in good light. YOLOX-s was trained on
  photographs, but its score on real footage from the robot has not been measured here.
- **The detector runs on the CPU**, at 2–4 images per second next to the simulator. OpenCV from Ubuntu has no CUDA; for
  more speed, plug in a detector that uses the GPU.
- **Not a safety function.** Contacts with people still happen, rarely. Prediction assumes constant speed and direction,
  so somebody who turns around next to the robot is noticed too late, and the robot does not follow social rules such as
  which side to pass on. A real robot needs its own certified stop.
- **Prediction needs the tracker.** It is off by default (`tracking:=true`), and what is not tracked is only an obstacle.
- **Few runs.** Three for the corridor (B, C) and for the hall, one for every other cell, always with the A2 unless noted;
  prediction was not measured with the Go2 and AS2.
- **Markers do not always help.** With a rich LiDAR map (office) AMCL alone was about as good; the marker map
  is only as good as the pose used to survey it (15–24 cm mean error here).
- **Sparse markers are not trusted.** In the warehouse few markers were seen often enough to be used, so the
  wrong-aisle start is not recovered there.

## Project structure

```
quadruped-nav-ros2/
├── docker/                      # Dockerfile, run.sh (GPU/X11, per-run isolation), build.sh (colcon)
├── scripts/                     # fetch_unitree_models.sh, fetch_perception_models.sh: pinned downloads, not committed
├── src/
│   ├── qnav_interfaces/         # MarkerObservation(Array), Landmark(Array), TrackedObject(Array),
│   │                            #   PersonDetection(Array), StartRoute, ListRoutes
│   ├── qnav_description/        # robots.yaml (sensor mounts + provenance), urdf_builder.py (real / sim)
│   ├── qnav_sim/                # worlds + markers generator, floor-plan maps, sim launch, odom_drift, leg_animator,
│   │                            #   pedestrians, truth_viz
│   ├── qnav_perception/         # cloud_self_filter, aruco_detector (+ pure cloud_ops / aruco_core), person_detector,
│   │                            #   detectors.py (how to plug a network in), yolox.py, hog.py
│   ├── qnav_localization/       # filters.py (KF, EKF, consensus), landmark_map, pose_fusion
│   ├── qnav_tracking/           # ml_ransac.py (tracker), scan_geometry.py (detection, scan filter), vision.py (camera +
│   │                            #   LiDAR), metrics.py, node
│   ├── qnav_prediction/         # Nav2 plugins in C++: costmap layer and MPPI critic that use where people will be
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
11. M. S. Bahraini, A. B. Rad, M. Bozorg. *SLAM in Dynamic Environments: A Deep Learning Approach for Moving Object Tracking Using ML-RANSAC Algorithm*. Sensors 19(17), 3699, 2019. https://doi.org/10.3390/s19173699
12. K. Bernardin, R. Stiefelhagen. *Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics*. EURASIP Journal on Image and Video Processing, 2008 — MOTA and MOTP.
13. Z. Ge, S. Liu, F. Wang, Z. Li, J. Sun. *YOLOX: Exceeding YOLO Series in 2021*. arXiv:2107.08430 — the default person detector (Apache-2.0). https://github.com/Megvii-BaseDetection/YOLOX
14. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context*. ECCV 2014 — the images YOLOX was trained on.
15. N. Dalal, B. Triggs. *Histograms of Oriented Gradients for Human Detection*. CVPR 2005 — the detector without a network.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The Unitree robot descriptions fetched by `scripts/fetch_unitree_models.sh` keep
their own BSD-3-Clause license. `scripts/fetch_perception_models.sh` fetches YOLOX-s (Apache-2.0) and two 3D people from
Gazebo Fuel (CC0 1.0); media credits in [docs/media/CREDITS.md](docs/media/CREDITS.md).
