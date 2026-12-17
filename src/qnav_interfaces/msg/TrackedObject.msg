# One object followed by the moving-object tracker, in the frame of the array header (map).
int32 id                                       # stable while the track lives; never reused in a run
geometry_msgs/Point position                   # m (z = 0)
geometry_msgs/Vector3 velocity                 # m/s (z = 0)
float64[16] covariance                         # 4x4 row-major over (x, y, vx, vy)
float64 extent                                 # m, size of the last associated cluster
bool confirmed                                 # seen in enough consecutive scans, and seen recently, to be trusted
bool moving                                    # confirmed and faster than the tracker's moving_speed
uint32 hits                                    # associated detections so far
float64 age                                    # s since the track was created
float64 since_update                           # s since the last associated detection
float64 person_probability                     # 0..1, from the camera; 0.5 = the camera has said nothing yet
bool person                                    # the camera has confirmed that this object is a person
