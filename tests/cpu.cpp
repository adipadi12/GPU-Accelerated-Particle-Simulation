#include "flux/simulation.hpp"

#include <gtest/gtest.h>

#include <array>
#include <limits>

using namespace flux;

TEST(Initialization, SameSeedProducesSameState) {
    const auto first = initialize(256, {});
    const auto second = initialize(256, {});
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].position.x, second[i].position.x);
        EXPECT_EQ(first[i].position.y, second[i].position.y);
        EXPECT_EQ(first[i].position.z, second[i].position.z);
        EXPECT_EQ(first[i].velocity.x, second[i].velocity.x);
        EXPECT_EQ(first[i].velocity.y, second[i].velocity.y);
        EXPECT_EQ(first[i].velocity.z, second[i].velocity.z);
        EXPECT_EQ(first[i].mass, second[i].mass);
        EXPECT_GT(first[i].mass, 0.0f);
    }
    EXPECT_NE(first.front().position.x, initialize(1, {}, 43).front().position.x);
}

TEST(Cpu, SemiImplicitEulerUsesUpdatedVelocity) {
    auto simulation = make_cpu();
    std::array<Particle, 1> state{};
    simulation->reset(state);
    Parameters cfg;
    cfg.dt = 0.25f;
    cfg.gravity = {0, -4, 0};
    simulation->step(cfg);
    simulation->read(state);
    EXPECT_FLOAT_EQ(state[0].acceleration.y, -4.0f);
    EXPECT_FLOAT_EQ(state[0].velocity.y, -1.0f);
    EXPECT_FLOAT_EQ(state[0].position.y, -0.25f);
}

TEST(Cpu, PointForceChangesSignAndScalesWithMass) {
    auto simulation = make_cpu();
    std::array<Particle, 2> state{};
    state[1].mass = 2;
    Parameters cfg;
    cfg.gravity = {};
    cfg.attractor = {1, 0, 0};
    cfg.strength = 3;
    simulation->reset(state);
    simulation->step(cfg);
    auto attracted = state;
    simulation->read(attracted);
    EXPECT_GT(attracted[0].acceleration.x, 0.0f);
    EXPECT_FLOAT_EQ(attracted[0].acceleration.x, 2 * attracted[1].acceleration.x);
    cfg.strength *= -1;
    simulation->reset(state);
    simulation->step(cfg);
    simulation->read(state);
    EXPECT_FLOAT_EQ(state[0].acceleration.x, -attracted[0].acceleration.x);
}

TEST(Cpu, CornerCollisionReflectsBothAxes) {
    auto simulation = make_cpu();
    std::array state{Particle{{9.75f, -9.75f, 0}, {2, -3, 4}, {}, 1}};
    Parameters cfg;
    cfg.dt = 0.5f;
    cfg.gravity = {};
    cfg.restitution = 0.5f;
    simulation->reset(state);
    simulation->step(cfg);
    simulation->read(state);
    EXPECT_FLOAT_EQ(state[0].position.x, 10);
    EXPECT_FLOAT_EQ(state[0].position.y, -10);
    EXPECT_FLOAT_EQ(state[0].position.z, 2);
    EXPECT_FLOAT_EQ(state[0].velocity.x, -1);
    EXPECT_FLOAT_EQ(state[0].velocity.y, 1.5f);
    EXPECT_FLOAT_EQ(state[0].velocity.z, 4);
}

TEST(Cpu, RejectsInvalidInputAndSupportsEmptyState) {
    auto simulation = make_cpu();
    simulation->reset({});
    simulation->step({});
    simulation->read({});
    std::array<Particle, 1> state{};
    EXPECT_THROW(simulation->read(state), std::invalid_argument);
    state[0].mass = 0;
    EXPECT_THROW(simulation->reset(state), std::invalid_argument);
    Parameters cfg;
    cfg.dt = 0;
    EXPECT_THROW(simulation->step(cfg), std::invalid_argument);
    cfg.dt = 0.01f;
    cfg.gravity.x = std::numeric_limits<float>::infinity();
    EXPECT_THROW(initialize(1, cfg), std::invalid_argument);
}

TEST(Grid, MatchesBruteForceAcrossCellAndBoxFaces) {
    auto grid = make_cpu();
    auto brute = make_cpu(NeighborSearch::brute_force);
    Parameters cfg;
    cfg.gravity = {};
    cfg.interaction_radius = 0.5f;
    cfg.interaction_strength = 5.0f;
    auto expected = initialize(211, cfg);
    expected[0].position = {-0.1f, 0, 0};
    expected[1].position = {0.1f, 0, 0};
    expected[2].position = {10.0f, 10.0f, 10.0f};
    expected[3].position = {9.9f, 10.0f, 10.0f};
    expected[4].position = {-10.0f, -10.0f, -10.0f};
    expected[5].position = {-9.9f, -10.0f, -10.0f};
    auto actual = expected;
    grid->reset(expected);
    brute->reset(expected);
    for (int i = 0; i < 3; ++i) {
        grid->step(cfg);
        brute->step(cfg);
    }
    grid->read(actual);
    brute->read(expected);
    EXPECT_LT(actual[0].acceleration.x, 0);
    EXPECT_GT(actual[1].acceleration.x, 0);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_NEAR(actual[i].acceleration.x, expected[i].acceleration.x, 1e-5);
        EXPECT_NEAR(actual[i].acceleration.y, expected[i].acceleration.y, 1e-5);
        EXPECT_NEAR(actual[i].acceleration.z, expected[i].acceleration.z, 1e-5);
    }
}

TEST(Grid, BruteForceRejectsLargeWorkloads) {
    auto brute = make_cpu(NeighborSearch::brute_force);
    Parameters cfg;
    cfg.interaction_radius = 0.5f;
    cfg.interaction_strength = 1.0f;
    brute->reset(initialize(4097, cfg));
    EXPECT_THROW(brute->step(cfg), std::invalid_argument);
}
