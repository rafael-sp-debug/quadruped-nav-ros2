# People in one camera image. Published for every processed image, also when there is nobody in it: an empty list is
# evidence too (the LiDAR object in view is not a person).
std_msgs/Header header                         # stamp of the image, optical frame of the camera
uint32 image_width                             # px
uint32 image_height                            # px
float64[9] k                                   # camera matrix of the image, row-major
float64[] d                                    # lens distortion (plumb_bob)
PersonDetection[] people
