#include "flux/grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace flux {
namespace {

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

class CpuSimulation final : public Simulation {
    std::vector<Particle> particles_;
    std::vector<Vec3> positions_;
    std::vector<int> offsets_, slots_, cursor_;
    NeighborSearch search_;

    void build_grid(const grid::Spec& cells) {
        offsets_.assign(cells.count() + 1, 0);
        for (auto position : positions_) {
            ++offsets_[cells.key(cells.cell(position)) + 1];
        }
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
        cursor_ = offsets_;
        slots_.resize(positions_.size());
        for (std::size_t i = 0; i < positions_.size(); ++i) {
            const int key = cells.key(cells.cell(positions_[i]));
            slots_[cursor_[key]++] = static_cast<int>(i);
        }
    }

public:
    explicit CpuSimulation(NeighborSearch search) : search_(search) {}

    double reset(std::span<const Particle> initial) override {
        validate(initial);
        particles_.assign(initial.begin(), initial.end());
        return 0;
    }

    StepMetrics step(const Parameters& parameters) override {
        validate(parameters);
        using namespace physics;
        if (parameters.interaction_radius == 0 || parameters.interaction_strength == 0 ||
            particles_.empty()) {
            for (auto& p : particles_) {
                integrate(p, external_acceleration(p, parameters), parameters);
            }
            return {};
        }

        if (search_ == NeighborSearch::brute_force && particles_.size() > 4096) {
            throw std::invalid_argument("brute force supports up to 4096 particles");
        }
        if (particles_.size() > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("grid particle count exceeds supported range");
        }
        positions_.resize(particles_.size());
        std::ranges::transform(particles_, positions_.begin(), &Particle::position);
        if (search_ == NeighborSearch::brute_force) {
            const float inverse_radius = 1.0f / parameters.interaction_radius;
            for (auto& p : particles_) {
                Vec3 acceleration = external_acceleration(p, parameters);
                const float strength_per_mass = parameters.interaction_strength / p.mass;
                for (auto position : positions_) {
                    acceleration = acceleration + grid::pair_acceleration(
                        p.position, position, strength_per_mass, inverse_radius);
                }
                integrate(p, acceleration, parameters);
            }
        } else {
            const auto cells = grid::spec(parameters);
            build_grid(cells);
            for (auto& p : particles_) {
                const auto acceleration = external_acceleration(p, parameters) +
                    grid::neighbors(positions_.data(), offsets_.data(), slots_.data(),
                                    cells, p, parameters);
                integrate(p, acceleration, parameters);
            }
        }
        return {};
    }

    double read(std::span<Particle> destination) override {
        if (destination.size() != particles_.size()) {
            throw std::invalid_argument("read requires one destination per particle");
        }
        std::ranges::copy(particles_, destination.begin());
        return 0;
    }
};

} // namespace

void validate(const Parameters& p) {
    const std::array scalars{p.strength, p.softening, p.half_extent, p.restitution,
                             p.dt, p.interaction_radius, p.interaction_strength};
    if (!finite(p.gravity) || !finite(p.attractor) ||
        !std::ranges::all_of(scalars, [](float v) { return std::isfinite(v); }) ||
        p.softening < 1.0e-6f || p.half_extent <= 0.0f || p.dt <= 0.0f ||
        p.restitution < 0.0f || p.restitution > 1.0f || p.interaction_radius < 0.0f ||
        (p.interaction_radius > 0.0f && p.interaction_radius < 1.0e-6f) ||
        p.interaction_strength < 0.0f) {
        throw std::invalid_argument("invalid simulation parameters");
    }
}

void validate(std::span<const Particle> particles) {
    for (const auto& p : particles) {
        if (!finite(p.position) || !finite(p.velocity) || !finite(p.acceleration) ||
            !std::isfinite(p.mass) || p.mass <= 0.0f) {
            throw std::invalid_argument("particle state must be finite with positive mass");
        }
    }
}

std::vector<Particle> initialize(std::size_t count, const Parameters& parameters,
                                 std::uint32_t seed) {
    validate(parameters);
    std::mt19937 random(seed);
    auto unit = [&] { return static_cast<float>(random() >> 8) * 0x1p-24f; };
    auto centered = [&](float extent) { return (2.0f * unit() - 1.0f) * extent; };
    const float extent = parameters.half_extent * 0.8f;
    std::vector<Particle> particles(count);
    for (auto& p : particles) {
        p.position = {centered(extent), centered(extent), centered(extent)};
        p.velocity = {centered(0.5f), centered(0.5f), centered(0.5f)};
        p.mass = 0.5f + unit();
    }
    return particles;
}

std::unique_ptr<Simulation> make_cpu(NeighborSearch search) {
    return std::make_unique<CpuSimulation>(search);
}

} // namespace flux
