# ROS 2 Humble + Nav2 + slam_toolbox + Gazebo Fortress + RViz, for simulation and development.
FROM osrf/ros:humble-desktop-full

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-ros-gz \
      ros-humble-navigation2 ros-humble-nav2-bringup \
      ros-humble-slam-toolbox \
      ros-humble-pointcloud-to-laserscan \
      ros-humble-rmw-cyclonedds-cpp \
      ros-humble-xacro ros-humble-tf-transformations \
      python3-opencv python3-scipy python3-matplotlib python3-pytest python3-colcon-common-extensions \
      xvfb ffmpeg mesa-utils \
    && rm -rf /var/lib/apt/lists/*

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    QT_X11_NO_MITSHM=1
WORKDIR /ws
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash" >> /root/.bashrc
