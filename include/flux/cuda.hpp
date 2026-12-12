#pragma once

#include "flux/render_vertex.hpp"

#include <cuda_runtime_api.h>

namespace flux {

enum class Layout { packed, aligned, soa };
enum class GridOrder { indexed, contiguous };
enum class Kernel { independent, grid_update, fused };

struct LaunchInfo {
    int registers_per_thread{};
    std::size_t static_shared_bytes{};
    std::size_t local_bytes_per_thread{};
    int blocks_per_sm{};
    int resident_warps_per_sm{};
    int max_warps_per_sm{};
};

bool cuda_available() noexcept;
class CudaBackend : public Simulation {
public:
    virtual cudaStream_t stream() const = 0;
    virtual LaunchInfo launch_info(Kernel kernel) const = 0;
    virtual void pack_vertices(Vertex* device_vertices, std::size_t count) = 0;
    virtual StepMetrics step_and_pack(const Parameters& parameters,
                                      Vertex* device_vertices, std::size_t count) = 0;
};

std::unique_ptr<CudaBackend> make_cuda(unsigned block_size = 256, Layout layout = Layout::packed,
                                       GridOrder grid_order = GridOrder::contiguous);

} // namespace flux
