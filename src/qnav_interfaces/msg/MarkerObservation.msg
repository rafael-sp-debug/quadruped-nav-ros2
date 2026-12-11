# One ArUco marker seen by a camera.
int32 id
float32 size                                   # marker side length used for the pose (m)
geometry_msgs/PoseWithCovariance pose          # marker pose in header.frame_id (camera optical frame)
float32 distance                               # camera to marker centre (m)
float32 view_angle                             # angle between the camera ray and the marker normal (rad)
float32 reprojection_error                     # mean corner reprojection error (px)
