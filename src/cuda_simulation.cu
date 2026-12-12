#include "flux/cuda.hpp"
#include "flux/physics.hpp"
#include "cuda_storage.cuh"
#include "cuda_grid.cuh"

#include <limits>

namespace flux {
namespace {

using gpu::check;

template<bool Pack, class View>
__global__ void step_independent(View particles, std::size_t count, Parameters cfg, Vertex* vertices) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        Particle p = particles.load(i);
        physics::integrate(p, physics::external_acceleration(p, cfg), cfg);
        particles.store(i, p);
        if constexpr (Pack) {
            vertices[i] = {p.position, physics::dot(p.velocity, p.velocity)};
        }
    }
}

template<class View>
__global__ void pack_vertices_kernel(View particles, Vertex* vertices, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto p = particles.load(i);
        vertices[i] = {p.position, physics::dot(p.velocity, p.velocity)};
    }
}

template<class Storage>
class CudaSimulation final : public CudaBackend {
public:
    CudaSimulation(unsigned block_size, GridOrder grid_order)
        : block_size_(block_size), grid_order_(grid_order) {}

    double reset(std::span<const Particle> initial) override {
        validate(initial);
        if (initial.size() > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("CUDA particle count exceeds supported range");
        }
        Storage candidate(initial.size());
        const double ms = candidate.upload(initial, copier());
        particles_ = std::move(candidate);
        count_ = initial.size();
        if (initial.empty()) grid_ = {};
        return ms;
    }

    StepMetrics step(const Parameters& cfg) override {
        validate(cfg);
        const auto count = count_;
        if (count == 0) {
            return {};
        }
        const auto blocks = static_cast<unsigned>((count + block_size_ - 1) / block_size_);
        if (cfg.interaction_radius > 0 && cfg.interaction_strength > 0) {
            const auto cells = grid::spec(cfg);
            const bool indexed = grid_order_ == GridOrder::indexed;
            grid_.reserve(count, cells.count(), indexed, stream_);
            check(cudaEventRecord(start_, stream_), "record grid step start");
            if (indexed) {
                grid_.step<true>(particles_.view(), count, cells, cfg, blocks, block_size_, stream_);
            } else {
                grid_.step<false>(particles_.view(), count, cells, cfg, blocks, block_size_, stream_);
            }
        } else {
            check(cudaEventRecord(start_, stream_), "record kernel start");
            step_independent<false><<<blocks, block_size_, 0, stream_>>>(
                particles_.view(), count, cfg, nullptr);
            check(cudaGetLastError(), "launch step_independent");
        }
        return {elapsed(), particles_.bytes() + grid_.bytes()};
    }

    double read(std::span<Particle> destination) override {
        if (destination.size() != count_) {
            throw std::invalid_argument("read requires one destination per particle");
        }
        return particles_.download(destination, copier());
    }

    cudaStream_t stream() const override { return stream_; }

    LaunchInfo launch_info(Kernel kernel) const override {
        using View = decltype(particles_.view());
        switch (kernel) {
            case Kernel::independent: return describe(step_independent<false, View>);
            case Kernel::grid_update:
                return grid_order_ == GridOrder::indexed ? describe(gpu::step_grid<true, View>) :
                    describe(gpu::step_grid<false, View>);
            case Kernel::fused: return describe(step_independent<true, View>);
        }
        throw std::invalid_argument("unknown CUDA kernel");
    }

    void pack_vertices(Vertex* vertices, std::size_t count) override {
        if (count != count_) throw std::invalid_argument("CUDA render buffer size mismatch");
        if (count == 0) return;
        const auto blocks = static_cast<unsigned>((count + block_size_ - 1) / block_size_);
        pack_vertices_kernel<<<blocks, block_size_, 0, stream_>>>(particles_.view(), vertices, count);
        check(cudaGetLastError(), "launch CUDA vertex packing");
    }

    StepMetrics step_and_pack(const Parameters& cfg, Vertex* vertices, std::size_t count) override {
        validate(cfg);
        if (count != count_) throw std::invalid_argument("CUDA render buffer size mismatch");
        if (count == 0) return {};
        if (cfg.interaction_radius > 0 && cfg.interaction_strength > 0) {
            throw std::invalid_argument("fused vertex packing requires independent particles");
        }
        const auto blocks = static_cast<unsigned>((count + block_size_ - 1) / block_size_);
        check(cudaEventRecord(start_, stream_), "record fused step start");
        step_independent<true><<<blocks, block_size_, 0, stream_>>>(particles_.view(), count, cfg, vertices);
        check(cudaGetLastError(), "launch fused CUDA step");
        return {elapsed(), particles_.bytes() + grid_.bytes()};
    }

private:
    LaunchInfo describe(auto kernel) const {
        cudaFuncAttributes attributes{};
        int blocks{}, device{}, warp_size{}, max_threads{};
        check(cudaFuncGetAttributes(&attributes, kernel), "get CUDA kernel resources");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, block_size_, 0),
              "estimate CUDA kernel occupancy");
        check(cudaGetDevice(&device), "get CUDA device");
        check(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, device), "get CUDA warp size");
        check(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, device),
              "get CUDA SM thread limit");
        const auto threads = static_cast<int>(block_size_);
        const int warps_per_block = (threads + warp_size - 1) / warp_size;
        return {attributes.numRegs, attributes.sharedSizeBytes, attributes.localSizeBytes,
                blocks, blocks * warps_per_block, max_threads / warp_size};
    }

    auto copier() {
        return [this](void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
            return copy(dst, src, bytes, kind);
        };
    }

    double copy(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind) {
        if (bytes == 0) {
            return 0;
        }
        check(cudaEventRecord(start_, stream_), "record transfer start");
        check(cudaMemcpyAsync(destination, source, bytes, kind, stream_), "transfer particle state");
        return elapsed();
    }

    double elapsed() {
        check(cudaEventRecord(stop_, stream_), "record CUDA stop");
        check(cudaEventSynchronize(stop_), "complete CUDA work");
        float ms{};
        check(cudaEventElapsedTime(&ms, start_, stop_), "measure CUDA work");
        return ms;
    }

    unsigned block_size_;
    GridOrder grid_order_;
    gpu::Stream stream_;
    gpu::Event start_, stop_;
    Storage particles_;
    gpu::GridStorage grid_;
    std::size_t count_{};
};

} // namespace

bool cuda_available() noexcept {
    int count{};
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::unique_ptr<CudaBackend> make_cuda(unsigned block_size, Layout layout, GridOrder grid_order) {
    int device{};
    int maximum{};
    check(cudaGetDevice(&device), "get CUDA device");
    check(cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxThreadsPerBlock, device),
          "get maximum CUDA block size");
    if (block_size == 0 || block_size > static_cast<unsigned>(maximum)) {
        throw std::invalid_argument("CUDA block size is outside the device limit");
    }
    switch (layout) {
        case Layout::packed:
            return std::make_unique<CudaSimulation<gpu::AosStorage<Particle>>>(block_size, grid_order);
        case Layout::aligned:
            return std::make_unique<CudaSimulation<gpu::AosStorage<gpu::AlignedParticle>>>(block_size, grid_order);
        case Layout::soa:
            return std::make_unique<CudaSimulation<gpu::SoaStorage>>(block_size, grid_order);
    }
    throw std::invalid_argument("unknown CUDA layout");
}

} // namespace flux
