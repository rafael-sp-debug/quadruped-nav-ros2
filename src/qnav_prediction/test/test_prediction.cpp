#include <gtest/gtest.h>

#include "qnav_prediction/prediction.hpp"

using namespace qnav_prediction;

namespace
{
const Box ROBOT{-0.49f, 0.39f, -0.23f, 0.23f};

// cost of walking straight along +x from the origin at `speed`, 3 s ahead
float straight(float speed, const std::vector<Walker> & people, const CriticSettings & p = {})
{
  return trajectory_cost(
    [&](std::size_t j) {return speed * 0.1f * (j + 1);}, [](std::size_t) {return 0.0f;},
    [](std::size_t) {return 0.0f;}, 30, 0.1f, 0.0f, ROBOT, people, p);
}
}  // namespace

TEST(Gap, is_measured_to_the_rotated_body)
{
  EXPECT_FLOAT_EQ(gap_to_robot(ROBOT, 0, 0, 1, 0, 1.39f, 0), 1.0f);
  EXPECT_FLOAT_EQ(gap_to_robot(ROBOT, 0, 0, 1, 0, 0.1f, 0.1f), 0.0f);
  EXPECT_NEAR(gap_to_robot(ROBOT, 0, 0, 0, 1, 1.23f, 0), 1.0f, 1e-5);      // turned 90 degrees: its side faces +x
}

TEST(Critic, stopping_beats_walking_into_somebody_who_crosses)
{
  const std::vector<Walker> crossing{{1.6f, -2.0f, 0.0f, 1.0f}};           // at (1.6, 0) two seconds from now
  EXPECT_GT(straight(0.8f, crossing), 10 * straight(0.0f, crossing) + 10);
}

TEST(Critic, passing_behind_somebody_is_cheaper_than_meeting_them)
{
  // now right in front, but gone when the robot gets there; a picture of the present would call this a collision
  const std::vector<Walker> leaving{{1.4f, 0.0f, 0.0f, 1.2f}};
  const std::vector<Walker> standing{{1.4f, 0.0f, 0.0f, 0.0f}};
  EXPECT_LT(straight(0.8f, leaving), 0.1f * straight(0.8f, standing));
}

TEST(Critic, sooner_is_worse_and_far_is_free)
{
  EXPECT_GT(straight(0.8f, {{1.0f, 0, 0, 0}}), straight(0.8f, {{2.4f, 0, 0, 0}}));
  EXPECT_FLOAT_EQ(straight(0.8f, {{0.0f, 5.0f, 0, 0}}), 0.0f);
  EXPECT_FLOAT_EQ(straight(0.8f, {}), 0.0f);
}

TEST(Layer, marks_only_where_both_arrive_together)
{
  const LayerSettings p;
  const auto near = [](const std::vector<Meeting> & all, float x, float y) {
      float best = 0;
      for (const auto & m : all) {best = std::max(best, cost_at(m, std::hypot(m.x - x, m.y - y), 0.8f));}
      return best;
    };
  // crosses the robot's line at (2.1, 0) after 3 s, when the robot is there too
  EXPECT_FLOAT_EQ(near(meetings(0, 0, {{2.1f, -3.0f, 0, 1}}, p), 2.1f, 0), p.max_cost);
  // crosses it at (4.9, 0) after 1 s, the robot needs 7 s: no reason to go around
  EXPECT_FLOAT_EQ(near(meetings(0, 0, {{4.9f, -1.0f, 0, 1}}, p), 4.9f, 0), 0.0f);
}

TEST(Layer, cost_fades_with_distance_and_never_forbids)
{
  const Meeting m{0, 0, 200};
  EXPECT_FLOAT_EQ(cost_at(m, 0.3f, 0.8f), 200.0f);
  EXPECT_FLOAT_EQ(cost_at(m, 0.6f, 0.8f), 100.0f);
  EXPECT_FLOAT_EQ(cost_at(m, 0.8f, 0.8f), 0.0f);
  EXPECT_LT(LayerSettings{}.max_cost, 253.0f);
}
