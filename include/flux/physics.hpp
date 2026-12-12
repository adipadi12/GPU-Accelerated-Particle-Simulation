#pragma once

#include "flux/simulation.hpp"

#include <cmath>

#ifdef __CUDACC__
#define FLUX_HD __host__ __device__
#else
#define FLUX_HD
#endif

namespace flux::physics {

FLUX_HD inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

FLUX_HD inline Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

FLUX_HD inline Vec3 operator*(Vec3 v, float scale) {
    return {v.x * scale, v.y * scale, v.z * scale};
}

FLUX_HD inline float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

FLUX_HD inline Vec3 external_acceleration(const Particle& p, const Parameters& cfg) {
    if (cfg.strength == 0.0f) {
        return cfg.gravity;
    }
    const Vec3 delta = cfg.attractor - p.position;
    const float r2 = dot(delta, delta) + cfg.softening * cfg.softening;
    const float scale = (cfg.strength / p.mass) / (r2 * sqrtf(r2));
    return cfg.gravity + delta * scale;
}

FLUX_HD inline void collide(float& x, float& velocity, const Parameters& cfg) {
    if (x <= -cfg.half_extent) {
        x = -cfg.half_extent;
        if (velocity < 0.0f) {
            velocity *= -cfg.restitution;
        }
    } else if (x >= cfg.half_extent) {
        x = cfg.half_extent;
        if (velocity > 0.0f) {
            velocity *= -cfg.restitution;
        }
    }
}

FLUX_HD inline void integrate(Particle& p, Vec3 acceleration, const Parameters& cfg) {
    p.acceleration = acceleration;
    p.velocity = p.velocity + acceleration * cfg.dt;
    p.position = p.position + p.velocity * cfg.dt;
    collide(p.position.x, p.velocity.x, cfg);
    collide(p.position.y, p.velocity.y, cfg);
    collide(p.position.z, p.velocity.z, cfg);
}

} // namespace flux::physics
#undef FLUX_HD
