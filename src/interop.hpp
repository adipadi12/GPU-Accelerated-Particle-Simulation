#pragma once

#include "flux/cuda.hpp"

struct cudaGraphicsResource;

namespace flux {

bool interop_available();

class Interop {
public:
    explicit Interop(unsigned gl_buffer);
    ~Interop();
    Interop(const Interop&) = delete;
    Interop& operator=(const Interop&) = delete;

    StepMetrics write(CudaBackend& simulation, std::size_t count,
                      const Parameters* advance = nullptr);

private:
    cudaGraphicsResource* resource_{};
};

} // namespace flux
