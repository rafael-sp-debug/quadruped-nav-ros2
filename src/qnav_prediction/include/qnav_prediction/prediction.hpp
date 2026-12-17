// Where a walking person will be, and how close the robot would come to them. No ROS in here, so it can be tested alone.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace qnav_prediction
{

/// Somebody who walks: position now and velocity, in the frame of whoever uses it.
struct Walker
{
  float x, y, vx, vy;
};

/// Axis-aligned rectangle around the robot's footprint, in the robot's own frame.
struct Box
{
  float x_min, x_max, y_min, y_max;
};

/// Distance from a point to the robot standing at (x, y) with heading (c, s) = (cos, sin); 0 inside the robot.
inline float gap_to_robot(const Box & b, float x, float y, float c, float s, float px, float py)
{
  const float dx = px - x, dy = py - y;
  const float u = c * dx + s * dy, v = -s * dx + c * dy;
  const float ox = std::max({b.x_min - u, u - b.x_max, 0.0f});
  const float oy = std::max({b.y_min - v, v - b.y_max, 0.0f});
  return std::sqrt(ox * ox + oy * oy);
}

struct CriticSettings
{
  float body_radius = 0.25f;        // m, a person seen from above
  float comfort = 0.5f;             // m, room the robot should leave beyond the body
  float spread = 0.1f;              // m/s, people do not walk perfectly straight: extra room per second ahead
  float memory = 2.0f;              // s, how fast trust in the prediction fades (e-folding)
  float collision_weight = 200.0f;  // for touching somebody
  float comfort_weight = 30.0f;     // for being closer than comfort
};

/// Cost of one trajectory (n poses, the first one dt after now). `late` is the age of the walkers' positions in s.
/// Each pose is compared with where everybody is at that same instant, so walking behind somebody who has already
/// crossed is free and stepping in front of them is not.
template<typename X, typename Y, typename Yaw>
float trajectory_cost(
  const X & xs, const Y & ys, const Yaw & yaws, std::size_t n, float dt, float late, const Box & box,
  const std::vector<Walker> & walkers, const CriticSettings & p)
{
  float worst = 0.0f, close = 0.0f;
  for (std::size_t j = 0; j < n; ++j) {
    const float ahead = static_cast<float>(j + 1) * dt;
    const float trust = std::exp(-ahead / p.memory);
    const float x = xs(j), y = ys(j), c = std::cos(yaws(j)), s = std::sin(yaws(j));
    for (const auto & w : walkers) {
      const float gap = gap_to_robot(box, x, y, c, s, w.x + w.vx * (ahead + late), w.y + w.vy * (ahead + late)) -
        p.body_radius;
      const float room = p.comfort + p.spread * ahead;
      if (gap >= room) {continue;}
      if (gap <= 0.0f) {worst = std::max(worst, trust);}
      const float lack = 1.0f - std::max(gap, 0.0f) / room;
      close += trust * lack * lack;
    }
  }
  return p.collision_weight * worst + p.comfort_weight * close / static_cast<float>(std::max<std::size_t>(n, 1));
}

struct LayerSettings
{
  float horizon = 5.0f;        // s ahead
  float step = 0.2f;           // s between predicted positions
  float cruise_speed = 0.7f;   // m/s, how fast the robot usually walks
  float tolerance = 1.5f;      // s, they meet if both reach the place within this time of each other
  float reach = 0.8f;          // m, radius of the expensive disc around a meeting place
  float max_cost = 200.0f;     // below 253: expensive, never forbidden, so a doorway cannot be closed by a guess
};

/// A place the robot and a person would reach at about the same time, and how costly it is (0..max_cost).
struct Meeting
{
  float x, y, cost;
};

inline std::vector<Meeting> meetings(
  float robot_x, float robot_y, const std::vector<Walker> & walkers, const LayerSettings & p)
{
  std::vector<Meeting> out;
  for (const auto & w : walkers) {
    for (float t = 0.0f; t <= p.horizon + 1e-4f; t += p.step) {
      const float x = w.x + w.vx * t, y = w.y + w.vy * t;
      const float arrival = std::hypot(x - robot_x, y - robot_y) / p.cruise_speed;
      const float share = 1.0f - std::fabs(arrival - t) / p.tolerance;
      if (share > 0.0f) {out.push_back({x, y, p.max_cost * std::min(1.0f, 1.5f * share)});}
    }
  }
  return out;
}

/// Cost of a cell at distance d from a meeting place: full up to half the reach, then down to nothing.
inline float cost_at(const Meeting & m, float d, float reach)
{
  return d >= reach ? 0.0f : m.cost * std::min(1.0f, 2.0f * (1.0f - d / reach));
}

}  // namespace qnav_prediction
