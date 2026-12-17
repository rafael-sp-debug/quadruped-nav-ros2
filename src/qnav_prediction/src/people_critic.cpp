// MPPI critic: rejects trajectories that would touch somebody, and prefers those that leave them room.
#include <string>
#include <vector>

#include "nav2_mppi_controller/critic_function.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "qnav_prediction/people_listener.hpp"
#include "xtensor/xview.hpp"

namespace mppi::critics
{

class PeopleCritic : public CriticFunction
{
public:
  void initialize() override
  {
    auto get = parameters_handler_->getParamGetter(name_);
    get(settings_.body_radius, "body_radius", 0.25f);
    get(settings_.comfort, "comfort_distance", 0.5f);
    get(settings_.spread, "spread", 0.1f);
    get(settings_.memory, "memory", 2.0f);
    get(settings_.collision_weight, "collision_weight", 200.0f);
    get(settings_.comfort_weight, "comfort_weight", 30.0f);
    std::string topic;
    double max_age;
    get(topic, "topic", std::string("/tracking/objects"), ParameterType::Static);
    get(max_age, "max_age", 0.5, ParameterType::Static);
    people_.subscribe(parent_.lock(), topic, max_age);
    RCLCPP_INFO(logger_, "PeopleCritic %s, people from %s", enabled_ ? "on" : "off", topic.c_str());
  }

  void score(CriticData & data) override
  {
    if (!enabled_) {return;}
    const auto walkers = people_.walkers(*costmap_ros_->getTfBuffer(), costmap_ros_->getGlobalFrameID());
    if (walkers.empty()) {return;}
    const auto footprint = costmap_ros_->getRobotFootprint();
    if (footprint.empty()) {return;}
    qnav_prediction::Box box{1e3f, -1e3f, 1e3f, -1e3f};
    for (const auto & p : footprint) {
      box.x_min = std::min<float>(box.x_min, p.x);
      box.x_max = std::max<float>(box.x_max, p.x);
      box.y_min = std::min<float>(box.y_min, p.y);
      box.y_max = std::max<float>(box.y_max, p.y);
    }
    const auto & t = data.trajectories;
    const std::size_t steps = t.x.shape(1);
    for (std::size_t i = 0; i < t.x.shape(0); ++i) {
      data.costs(i) += qnav_prediction::trajectory_cost(
        [&](std::size_t j) {return t.x(i, j);}, [&](std::size_t j) {return t.y(i, j);},
        [&](std::size_t j) {return t.yaws(i, j);}, steps, data.model_dt, 0.0f, box, walkers, settings_);
    }
  }

private:
  qnav_prediction::CriticSettings settings_;
  qnav_prediction::PeopleListener people_;
};

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::PeopleCritic, mppi::critics::CriticFunction)
