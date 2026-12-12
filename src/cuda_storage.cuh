#pragma once

#include "cuda_resources.cuh"
#include "flux/simulation.hpp"

#include <type_traits>
#include <vector>

namespace flux::gpu {

struct alignas(16) AlignedParticle {
    Particle particle;
};

static_assert(sizeof(Particle) == 40 && sizeof(AlignedParticle) == 48);

template<class Record>
struct AosView {
    Record* data;

    __device__ Particle& at(std::size_t i) const {
        if constexpr (std::is_same_v<Record, Particle>) {
            return data[i];
        } else {
            return data[i].particle;
        }
    }

    __device__ Particle load(std::size_t i) const { return at(i); }
    __device__ Vec3 position(std::size_t i) const { return at(i).position; }
    __device__ void store(std::size_t i, Particle p) const { at(i) = p; }
};

template<class Record>
class AosStorage {
public:
    explicit AosStorage(std::size_t count = 0) : buffer_(count) {}

    std::size_t bytes() const { return buffer_.bytes(); }
    AosView<Record> view() const { return {buffer_.get()}; }

    double upload(std::span<const Particle> source, auto&& copy) {
        if constexpr (std::is_same_v<Record, Particle>) {
            return copy(buffer_.get(), source.data(), bytes(), cudaMemcpyHostToDevice);
        } else {
            staging_.resize(source.size());
            for (std::size_t i = 0; i < source.size(); ++i) staging_[i].particle = source[i];
            return copy(buffer_.get(), staging_.data(), bytes(), cudaMemcpyHostToDevice);
        }
    }

    double download(std::span<Particle> target, auto&& copy) {
        if constexpr (std::is_same_v<Record, Particle>) {
            return copy(target.data(), buffer_.get(), bytes(), cudaMemcpyDeviceToHost);
        } else {
            const double ms = copy(staging_.data(), buffer_.get(), bytes(), cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < target.size(); ++i) target[i] = staging_[i].particle;
            return ms;
        }
    }

private:
    Buffer<Record> buffer_;
    std::vector<Record> staging_;
};

struct SoaView {
    float* data;
    std::size_t pitch;
    static constexpr std::size_t components = 10;

    __host__ __device__ float& at(std::size_t component, std::size_t i) const {
        return data[component * pitch + i];
    }

    __host__ __device__ Vec3 position(std::size_t i) const {
        return {at(0, i), at(1, i), at(2, i)};
    }

    __host__ __device__ Particle load(std::size_t i) const {
        return {position(i), {at(3, i), at(4, i), at(5, i)},
                {at(6, i), at(7, i), at(8, i)}, at(9, i)};
    }

    __host__ __device__ void store(std::size_t i, Particle p) const {
        at(0, i) = p.position.x; at(1, i) = p.position.y; at(2, i) = p.position.z;
        at(3, i) = p.velocity.x; at(4, i) = p.velocity.y; at(5, i) = p.velocity.z;
        at(6, i) = p.acceleration.x; at(7, i) = p.acceleration.y; at(8, i) = p.acceleration.z;
        at(9, i) = p.mass;
    }
};

class SoaStorage {
public:
    explicit SoaStorage(std::size_t count = 0)
        : pitch_((count + 31) / 32 * 32), buffer_(pitch_ * SoaView::components),
          staging_(buffer_.size()) {}

    std::size_t bytes() const { return buffer_.bytes(); }
    SoaView view() const { return {buffer_.get(), pitch_}; }

    double upload(std::span<const Particle> source, auto&& copy) {
        const SoaView host{staging_.data(), pitch_};
        for (std::size_t i = 0; i < source.size(); ++i) host.store(i, source[i]);
        return copy(buffer_.get(), staging_.data(), bytes(), cudaMemcpyHostToDevice);
    }

    double download(std::span<Particle> target, auto&& copy) {
        const double ms = copy(staging_.data(), buffer_.get(), bytes(), cudaMemcpyDeviceToHost);
        const SoaView host{staging_.data(), pitch_};
        for (std::size_t i = 0; i < target.size(); ++i) target[i] = host.load(i);
        return ms;
    }

private:
    std::size_t pitch_;
    Buffer<float> buffer_;
    std::vector<float> staging_;
};

} // namespace flux::gpu
