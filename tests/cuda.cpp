#include "flux/cuda.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

using namespace flux;

namespace {

void compare_vector(Vec3 expected, Vec3 actual) {
    const auto tolerance = [](float value) { return 2e-5f + 2e-5f * std::abs(value); };
    EXPECT_NEAR(expected.x, actual.x, tolerance(expected.x));
    EXPECT_NEAR(expected.y, actual.y, tolerance(expected.y));
    EXPECT_NEAR(expected.z, actual.z, tolerance(expected.z));
}

} // namespace

class LayoutComparison : public testing::TestWithParam<Layout> {};

TEST_P(LayoutComparison, MatchesCpuForPartialBlockAndBoundaries) {
    if (!cuda_available()) GTEST_SKIP() << "CUDA device unavailable";
    auto cpu = make_cpu();
    auto gpu = make_cuda(256, GetParam());
    Parameters cfg;
    cfg.attractor = {1, -2, 3};
    cfg.strength = 8;
    auto expected = initialize(1031, cfg);
    expected[0].position = {9.98f, -9.99f, 0.0f};
    expected[0].velocity = {5.0f, -4.0f, 0.0f};
    auto actual = expected;
    cpu->reset(expected);
    gpu->reset(actual);
    for (int step = 0; step < 40; ++step) {
        if (step == 20) cfg.strength = -cfg.strength;
        cpu->step(cfg);
        auto timing = gpu->step(cfg);
        EXPECT_GE(timing.kernel_ms, 0);
        EXPECT_GE(timing.device_bytes, expected.size() * sizeof(Particle));
    }
    cpu->read(expected);
    gpu->read(actual);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        compare_vector(expected[i].position, actual[i].position);
        compare_vector(expected[i].velocity, actual[i].velocity);
        compare_vector(expected[i].acceleration, actual[i].acceleration);
        EXPECT_EQ(expected[i].mass, actual[i].mass);
    }
}

INSTANTIATE_TEST_SUITE_P(Cuda, LayoutComparison,
                         testing::Values(Layout::packed, Layout::aligned, Layout::soa));

TEST(Cuda, ChecksInvalidInputsAndHandlesEmptyState) {
    if (!cuda_available()) GTEST_SKIP() << "CUDA device unavailable";
    EXPECT_THROW(make_cuda(0), std::invalid_argument);
    auto gpu = make_cuda();
    gpu->reset({});
    EXPECT_EQ(gpu->step({}).device_bytes, 0);
    gpu->read({});
    auto state = initialize(1, {});
    EXPECT_THROW(gpu->read(state), std::invalid_argument);
    state[0].mass = -1;
    EXPECT_THROW(gpu->reset(state), std::invalid_argument);
}

class GridComparison : public testing::TestWithParam<GridOrder> {};

TEST_P(GridComparison, SpatialGridMatchesBruteForce) {
    if (!cuda_available()) GTEST_SKIP() << "CUDA device unavailable";
    auto cpu = make_cpu(NeighborSearch::brute_force);
    auto gpu = make_cuda(128, Layout::soa, GetParam());
    Parameters cfg;
    cfg.interaction_radius = 0.7f;
    cfg.interaction_strength = 3.0f;
    auto expected = initialize(1027, cfg);
    expected[0].position = {-0.1f, 0.1f, 0.2f};
    expected[1].position = {0.2f, -0.1f, -0.2f};
    auto actual = expected;
    cpu->reset(expected);
    gpu->reset(expected);
    for (int step = 0; step < 5; ++step) {
        // Rebuild the grid with a new dimension after allocation and use.
        if (step == 2) cfg.interaction_radius = 1.5f;
        cpu->step(cfg);
        gpu->step(cfg);
    }
    cpu->read(expected);
    gpu->read(actual);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        compare_vector(expected[i].position, actual[i].position);
        compare_vector(expected[i].velocity, actual[i].velocity);
        compare_vector(expected[i].acceleration, actual[i].acceleration);
        EXPECT_EQ(expected[i].mass, actual[i].mass);
    }
}

INSTANTIATE_TEST_SUITE_P(Cuda, GridComparison,
                         testing::Values(GridOrder::indexed, GridOrder::contiguous));
