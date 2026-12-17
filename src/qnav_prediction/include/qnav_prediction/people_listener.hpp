// The walking people of /tracking/objects, in whatever frame a plugin works in.
#pragma once

#include <mutex>
#include <string>
#include <vector>

#include "qnav_interfaces/msg/tracked_object_array.hpp"
#include "qnav_prediction/prediction.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2/utils.h"
#include "tf2_ros/buffer.h"

namespace qnav_prediction
{

class PeopleListener
{
public:
  template<typename NodeT>
  void subscribe(NodeT node, const std::string & topic, double max_age)
  {
    max_age_ = max_age;
    clock_ = node->get_clock();
    logger_ = node->get_logger();
    sub_ = node->template create_subscription<qnav_interfaces::msg::TrackedObjectArray>(
      topic, rclcpp::QoS(5), [this](qnav_interfaces::msg::TrackedObjectArray::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        last_ = msg;
      });
  }

  /// Objects that move, with their positions brought forward to now. Empty when the tracker is off or has gone silent:
  /// the LiDAR obstacles in the costmap are still there, so the robot falls back to plain obstacle avoidance.
  std::vector<Walker> walkers(const tf2_ros::Buffer & tf, const std::string & frame)
  {
    qnav_interfaces::msg::TrackedObjectArray::ConstSharedPtr msg;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      msg = last_;
    }
    std::vector<Walker> out;
    if (!msg) {return out;}
    const double age = (clock_->now() - rclcpp::Time(msg->header.stamp, clock_->get_clock_type())).seconds();
    if (age > max_age_ || age < -max_age_) {return out;}
    float x = 0, y = 0, c = 1, s = 0;
    if (frame != msg->header.frame_id) {
      try {
        const auto t = tf.lookupTransform(frame, msg->header.frame_id, tf2::TimePointZero).transform;
        const double yaw = tf2::getYaw(t.rotation);
        x = t.translation.x; y = t.translation.y; c = std::cos(yaw); s = std::sin(yaw);
      } catch (const tf2::TransformException & e) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "people ignored, no transform: %s", e.what());
        return out;
      }
    }
    const float late = static_cast<float>(std::max(age, 0.0));
    for (const auto & o : msg->objects) {
      if (!o.confirmed || !o.moving) {continue;}
      const float vx = o.velocity.x, vy = o.velocity.y;
      const float px = o.position.x + vx * late, py = o.position.y + vy * late;
      out.push_back({x + c * px - s * py, y + s * px + c * py, c * vx - s * vy, s * vx + c * vy});
    }
    return out;
  }

private:
  std::mutex mutex_;
  qnav_interfaces::msg::TrackedObjectArray::ConstSharedPtr last_;
  rclcpp::Subscription<qnav_interfaces::msg::TrackedObjectArray>::SharedPtr sub_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_{rclcpp::get_logger("people")};
  double max_age_{0.5};
};

}  // namespace qnav_prediction
