# A marker's estimated pose on the map, from a Kalman filter over all its sightings.
int32 id
float64 x
float64 y
float64 z
float64 yaw
float64[16] covariance                         # 4x4 row-major over (x, y, z, yaw)
uint32 observations
bool fixed                                     # true: surveyed / frozen, not updated any more
