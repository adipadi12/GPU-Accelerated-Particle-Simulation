#include "interop.hpp"
#include "cuda_resources.cuh"

#include <cuda_gl_interop.h>

namespace flux {

bool interop_available() {
    unsigned count{};
    int devices[16]{};
    int current{};
    if (cudaGetDevice(&current) != cudaSuccess ||
        cudaGLGetDevices(&count, devices, 16, cudaGLDeviceListAll) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    for (unsigned i = 0; i < count && i < 16; ++i) {
        if (devices[i] == current) return true;
    }
    return false;
}

Interop::Interop(unsigned gl_buffer) {
    gpu::check(cudaGraphicsGLRegisterBuffer(&resource_, gl_buffer, cudaGraphicsRegisterFlagsWriteDiscard),
               "register OpenGL vertex buffer");
}

Interop::~Interop() {
    cudaGraphicsUnregisterResource(resource_);
}

StepMetrics Interop::write(CudaBackend& simulation, std::size_t count, const Parameters* advance) {
    const auto stream = simulation.stream();
    gpu::check(cudaGraphicsMapResources(1, &resource_, stream), "map OpenGL vertex buffer");
    StepMetrics result;
    try {
        void* mapped{};
        std::size_t bytes{};
        gpu::check(cudaGraphicsResourceGetMappedPointer(&mapped, &bytes, resource_),
                   "get mapped OpenGL vertex pointer");
        if (bytes != count * sizeof(Vertex)) {
            throw std::runtime_error("mapped OpenGL vertex buffer has an unexpected size");
        }
        auto* vertices = static_cast<Vertex*>(mapped);
        if (advance) {
            result = simulation.step_and_pack(*advance, vertices, count);
        } else {
            simulation.pack_vertices(vertices, count);
        }
    } catch (...) {
        cudaGraphicsUnmapResources(1, &resource_, stream);
        throw;
    }
    gpu::check(cudaGraphicsUnmapResources(1, &resource_, stream), "unmap OpenGL vertex buffer");
    return result;
}

} // namespace flux
