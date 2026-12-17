// Costmap layer for the planner: places where the robot would meet a walking person cost more, so the new route goes
// around them. It only adds cost and forgets everything at each update; what the LiDAR sees is left alone.
#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "qnav_prediction/people_listener.hpp"

namespace qnav_prediction
{

class PeopleLayer : public nav2_costmap_2d::Layer
{
public:
  void onInitialize() override
  {
    auto node = node_.lock();
    if (!node) {throw std::runtime_error("PeopleLayer: the costmap node is gone");}
    declareParameter("enabled", rclcpp::ParameterValue(true));
    declareParameter("topic", rclcpp::ParameterValue(std::string("/tracking/objects")));
    declareParameter("max_age", rclcpp::ParameterValue(0.5));
    declareParameter("horizon", rclcpp::ParameterValue(5.0));
    declareParameter("cruise_speed", rclcpp::ParameterValue(0.7));
    declareParameter("tolerance", rclcpp::ParameterValue(1.5));
    declareParameter("reach", rclcpp::ParameterValue(0.8));
    declareParameter("max_cost", rclcpp::ParameterValue(200.0));
    const auto number = [&](const char * key) {return static_cast<float>(node->get_parameter(name_ + "." + key).as_double());};
    enabled_ = node->get_parameter(name_ + ".enabled").as_bool();
    settings_.horizon = number("horizon");
    settings_.cruise_speed = std::max(number("cruise_speed"), 0.05f);
    settings_.tolerance = std::max(number("tolerance"), 0.1f);
    settings_.reach = number("reach");
    settings_.max_cost = std::clamp(number("max_cost"), 0.0f, 252.0f);
    people_.subscribe(node, node->get_parameter(name_ + ".topic").as_string(), number("max_age"));
    current_ = true;
    RCLCPP_INFO(logger_, "PeopleLayer %s", enabled_ ? "on" : "off");
  }

  void reset() override {meetings_.clear();}
  bool isClearable() override {return false;}

  void updateBounds(
    double robot_x, double robot_y, double, double * min_x, double * min_y, double * max_x, double * max_y) override
  {
    if (!enabled_) {return;}
    grow(min_x, min_y, max_x, max_y);      // the old discs, so that the layers below repaint them
    meetings_ = meetings(robot_x, robot_y, people_.walkers(*tf_, layered_costmap_->getGlobalFrameID()), settings_);
    grow(min_x, min_y, max_x, max_y);
  }

  void updateCosts(nav2_costmap_2d::Costmap2D & grid, int min_i, int min_j, int max_i, int max_j) override
  {
    if (!enabled_) {return;}
    for (const auto & m : meetings_) {
      int ci, cj;
      grid.worldToMapNoBounds(m.x, m.y, ci, cj);
      const int r = static_cast<int>(std::ceil(settings_.reach / grid.getResolution()));
      for (int j = std::max(min_j, cj - r); j < std::min(max_j, cj + r + 1); ++j) {
        for (int i = std::max(min_i, ci - r); i < std::min(max_i, ci + r + 1); ++i) {
          const float d = std::hypot(i - ci, j - cj) * grid.getResolution();
          const auto cost = static_cast<unsigned char>(cost_at(m, d, settings_.reach));
          const auto old = grid.getCost(i, j);
          if (old != nav2_costmap_2d::NO_INFORMATION && cost > old) {grid.setCost(i, j, cost);}
        }
      }
    }
  }

private:
  void grow(double * min_x, double * min_y, double * max_x, double * max_y) const
  {
    const double r = settings_.reach + 0.1;
    for (const auto & m : meetings_) {
      *min_x = std::min(*min_x, m.x - r);
      *min_y = std::min(*min_y, m.y - r);
      *max_x = std::max(*max_x, m.x + r);
      *max_y = std::max(*max_y, m.y + r);
    }
  }

  LayerSettings settings_;
  PeopleListener people_;
  std::vector<Meeting> meetings_;
};

}  // namespace qnav_prediction

PLUGINLIB_EXPORT_CLASS(qnav_prediction::PeopleLayer, nav2_costmap_2d::Layer)
