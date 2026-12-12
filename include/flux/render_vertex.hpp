#pragma once

#include "flux/simulation.hpp"

namespace flux {

struct Vertex {
    Vec3 position;
    float speed_squared;
};

static_assert(sizeof(Vertex) == 16);

} // namespace flux
