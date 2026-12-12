#pragma once

#include "cuda_resources.cuh"
#include "flux/grid.hpp"

#include <cub/device/device_scan.cuh>

namespace flux::gpu {

template<bool Indexed, class View>
__global__ void grid_histogram(View particles, Vec3* positions, int* counts,
                               std::size_t n, grid::Spec cells) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const Vec3 p = particles.position(i);
        if constexpr (Indexed) positions[i] = p;
        atomicAdd(&counts[cells.key(cells.cell(p))], 1);
    }
}

template<bool Indexed, class View>
__global__ void grid_scatter(View particles, Vec3* positions, const int* offsets, int* cursor,
                             int* indices, std::size_t n, grid::Spec cells) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const Vec3 position = Indexed ? positions[i] : particles.position(i);
        const int key = cells.key(cells.cell(position));
        const int slot = offsets[key] + atomicAdd(&cursor[key], 1);
        if constexpr (Indexed) {
            indices[slot] = static_cast<int>(i);
        } else {
            positions[slot] = position;
        }
    }
}

template<bool Indexed, class View>
__global__ void step_grid(View particles, const Vec3* positions, const int* offsets,
                          const int* indices, std::size_t n, grid::Spec cells, Parameters cfg) {
    using namespace physics;
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        Particle p = particles.load(i);
        const auto acc = external_acceleration(p, cfg) +
            grid::neighbors<Indexed>(positions, offsets, indices, cells, p, cfg);
        integrate(p, acc, cfg);
        particles.store(i, p);
    }
}

class GridStorage {
public:
    void reserve(std::size_t n, int cells, bool indexed, cudaStream_t stream) {
        if (positions_.size() != n) {
            auto positions = Buffer<Vec3>(n);
            auto indices = Buffer<int>(indexed ? n : 0);
            positions_ = std::move(positions);
            indices_ = std::move(indices);
        }
        const int entries = cells + 1;
        if (counts_.size() != static_cast<std::size_t>(entries)) {
            auto counts = Buffer<int>(entries);
            auto offsets = Buffer<int>(entries);
            std::size_t scratch_bytes{};
            check(cub::DeviceScan::ExclusiveSum(nullptr, scratch_bytes, counts.get(),
                                                offsets.get(), entries, stream), "size grid scan");
            scratch_ = Buffer<std::byte>(scratch_bytes);
            counts_ = std::move(counts);
            offsets_ = std::move(offsets);
        }
    }

    template<bool Indexed>
    void step(auto particles, std::size_t n, grid::Spec cells, const Parameters& cfg,
              unsigned blocks, unsigned block_size, cudaStream_t stream) {
        check(cudaMemsetAsync(counts_.get(), 0, counts_.bytes(), stream), "clear grid histogram");
        grid_histogram<Indexed><<<blocks, block_size, 0, stream>>>(
            particles, positions_.get(), counts_.get(), n, cells);
        check(cudaGetLastError(), "launch grid histogram");
        std::size_t scratch_bytes = scratch_.size();
        check(cub::DeviceScan::ExclusiveSum(scratch_.get(), scratch_bytes, counts_.get(),
                                            offsets_.get(), cells.count() + 1, stream), "scan grid");
        check(cudaMemsetAsync(counts_.get(), 0, counts_.bytes(), stream), "clear grid cursors");
        grid_scatter<Indexed><<<blocks, block_size, 0, stream>>>(
            particles, positions_.get(), offsets_.get(), counts_.get(), indices_.get(), n, cells);
        check(cudaGetLastError(), "launch grid scatter");
        step_grid<Indexed><<<blocks, block_size, 0, stream>>>(
            particles, positions_.get(), offsets_.get(), indices_.get(), n, cells, cfg);
        check(cudaGetLastError(), "launch grid interaction step");
    }

    std::size_t bytes() const {
        return positions_.bytes() + indices_.bytes() + counts_.bytes() +
               offsets_.bytes() + scratch_.bytes();
    }

private:
    Buffer<Vec3> positions_;
    Buffer<int> counts_, offsets_, indices_;
    Buffer<std::byte> scratch_;
};

} // namespace flux::gpu
