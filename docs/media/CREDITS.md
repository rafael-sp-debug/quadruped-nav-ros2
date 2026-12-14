# Media credits

All images and videos in this folder are original renders produced from this repository:

- Simulation views are Gazebo (Fortress) renders of the worlds in `src/qnav_sim/worlds`.
- Map / navigation views are RViz 2 screen captures of the stack running in that simulation.
- Robot models (Go2, A2, AS2) are the official Unitree models from `unitree_ros` (BSD-3-Clause), fetched by
  `scripts/fetch_unitree_models.sh`.
- ArUco markers are generated from the OpenCV `DICT_4X4_50` dictionary (BSD-3-Clause / Apache-2.0).

How each file is produced (all inside the simulation image):

| File | Script |
|---|---|
| `mapping_office.mp4` (4x speed), `mapping_office_final.png` | `ROBOT=a2 WORLD=office CHASE_ARGS='--side 0 --back 1.8 --height-above 2.7' tools/docs/record_clip.sh mapside`, then `tools/docs/make_media.sh mapside a2 office` |
| `navigation_office.mp4` (2x speed), `rviz_navigation.png` | `tools/docs/record_clip.sh navigation`, then `tools/docs/make_media.sh` |
| `go2_office.mp4`, `a2_warehouse.mp4`, `as2_corridor.mp4` (2x speed), `demo.gif` | `ROBOT=<robot> WORLD=<world> ROUTE=<route> CHASE_ARGS='--side 0 --back 1.8 --height-above 2.7' tools/docs/record_clip.sh walk` (3.1 m for the warehouse shelves), then `tools/docs/make_media.sh walk <robot> <world> "<title>"`; the GIF is a 9 s cut of `go2_office.mp4` |
| `aruco_view.png` | `tools/docs/record_aruco.py` |
| `robots_office.png` | `tools/docs/record_robots.py` |

Landmark dots and uncertainty ellipses in the clips are drawn 10x larger than the real markers by
`tools/docs/record_overlay.py` so they are visible at map scale; the colours and values are those of the stack.

In the walking clips the legs are animated by `leg_animator` (a kinematic trot, see the README); the Gazebo chase
camera is aimed with the simulator's true robot pose, which nothing in the stack reads.
