#pragma once

#include "flux/physics.hpp"

#ifdef __CUDACC__
#define FLUX_HD __host__ __device__
#else
#define FLUX_HD
#endif

namespace flux::grid {

struct Cell {
    int x, y, z;
};

struct Spec {
    int side;
    float half_extent;

    int count() const { return side * side * side; }

    FLUX_HD int axis(float position) const {
        const float normalized = 0.5f * (position / half_extent) + 0.5f;
        // Clamp out-of-box inputs and keep invalid numeric state away from index conversion.
        if (!(normalized > 0.0f)) return 0;
        if (normalized >= 1.0f) return side - 1;
        const int index = static_cast<int>(normalized * side);
        return index < side ? index : side - 1;
    }

    FLUX_HD Cell cell(Vec3 p) const { return {axis(p.x), axis(p.y), axis(p.z)}; }
    FLUX_HD int key(Cell c) const { return (c.z * side + c.y) * side + c.x; }
    FLUX_HD int lower(int c) const { return c > 0 ? c - 1 : 0; }
    FLUX_HD int upper(int c) const { return c + 1 < side ? c + 1 : side - 1; }
};

inline Spec spec(const Parameters& cfg) {
    // Cap dense-grid allocation. Larger cells preserve the adjacent-cell guarantee.
    constexpr int max_side = 128;
    const double ratio = (2.0 * cfg.half_extent) / cfg.interaction_radius;
    const int side = ratio >= max_side ? max_side : ratio < 1 ? 1 : static_cast<int>(ratio);
    return {side, cfg.half_extent};
}

FLUX_HD inline Vec3 pair_acceleration(Vec3 self, Vec3 other, float strength_per_mass,
                                      float inverse_radius) {
    using namespace physics;
    const Vec3 delta = self - other;
    const float fraction2 = dot(delta * inverse_radius, delta * inverse_radius);
    if (fraction2 >= 1.0f) {
        return {};
    }
    // The repulsion is zero at coincidence and falls smoothly to zero at the cutoff.
    return (delta * inverse_radius) * (strength_per_mass * (1.0f - fraction2));
}

template<bool Indexed = true>
FLUX_HD inline Vec3 neighbors(const Vec3* positions, const int* offsets, const int* indices,
                              const Spec& grid, Particle p, const Parameters& cfg) {
    using namespace physics;
    const Cell c = grid.cell(p.position);
    const float inverse_radius = 1.0f / cfg.interaction_radius;
    const float strength_per_mass = cfg.interaction_strength / p.mass;
    Vec3 acc{};
    for (int z = grid.lower(c.z); z <= grid.upper(c.z); ++z) {
        for (int y = grid.lower(c.y); y <= grid.upper(c.y); ++y) {
            for (int x = grid.lower(c.x); x <= grid.upper(c.x); ++x) {
                const auto key = grid.key({x, y, z});
                for (int slot = offsets[key]; slot < offsets[key + 1]; ++slot) {
                    acc = acc + pair_acceleration(p.position, positions[Indexed ? indices[slot] : slot],
                                                  strength_per_mass, inverse_radius);
                }
            }
        }
    }
    return acc;
}

} // namespace flux::grid
#undef FLUX_HD
