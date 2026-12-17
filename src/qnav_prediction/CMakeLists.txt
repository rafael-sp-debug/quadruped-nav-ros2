cmake_minimum_required(VERSION 3.8)
project(qnav_prediction)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)      # the critic runs for every candidate trajectory, 10 times per second
endif()
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(pluginlib REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_mppi_controller REQUIRED)
find_package(qnav_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(xtensor REQUIRED)

# two libraries: the planner does not have to load the controller's dependencies
add_library(qnav_people_critic SHARED src/people_critic.cpp)
target_include_directories(qnav_people_critic PUBLIC include)
ament_target_dependencies(qnav_people_critic rclcpp pluginlib nav2_costmap_2d nav2_mppi_controller qnav_interfaces tf2_ros)
target_link_libraries(qnav_people_critic xtensor)

add_library(qnav_people_layer SHARED src/people_layer.cpp)
target_include_directories(qnav_people_layer PUBLIC include)
ament_target_dependencies(qnav_people_layer rclcpp pluginlib nav2_costmap_2d qnav_interfaces tf2_ros)

install(TARGETS qnav_people_critic qnav_people_layer LIBRARY DESTINATION lib)
install(FILES critics.xml layers.xml DESTINATION share/${PROJECT_NAME})
pluginlib_export_plugin_description_file(nav2_mppi_controller critics.xml)
pluginlib_export_plugin_description_file(nav2_costmap_2d layers.xml)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_prediction test/test_prediction.cpp)
  target_include_directories(test_prediction PRIVATE include)
endif()
ament_package()
