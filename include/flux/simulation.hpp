#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace flux {

struct Vec3 {
    float x{}, y{}, z{};
};

struct Particle {
    Vec3 position;
    Vec3 velocity;
    Vec3 acceleration;
    float mass{1.0f};
};

struct Parameters {
    Vec3 gravity{0.0f, -1.5f, 0.0f};
    Vec3 attractor{};
    float strength{};
    float softening{0.5f};
    float half_extent{10.0f};
    float restitution{0.8f};
    float dt{1.0f / 120.0f};
    float interaction_radius{};
    float interaction_strength{};
};

struct StepMetrics {
    double kernel_ms{};
    std::size_t device_bytes{};
};

class Simulation {
public:
    virtual ~Simulation() = default;
    virtual double reset(std::span<const Particle> initial) = 0;
    virtual StepMetrics step(const Parameters& parameters) = 0;
    virtual double read(std::span<Particle> destination) = 0;
};

inline constexpr std::uint32_t default_seed = 42;

std::vector<Particle> initialize(std::size_t count, const Parameters& parameters,
                                 std::uint32_t seed = default_seed);
void validate(const Parameters& parameters);
void validate(std::span<const Particle> particles);
enum class NeighborSearch { grid, brute_force };
std::unique_ptr<Simulation> make_cpu(NeighborSearch search = NeighborSearch::grid);

} // namespace flux
