#pragma once

#include "renderer.hpp"

#ifdef FLUX_HAS_CUDA
#include "interop.hpp"
#endif

#include <stdexcept>

namespace flux {

enum class FrameMode { cpu, staged, interop, fused };

class FrameParticles {
public:
    explicit FrameParticles(Renderer& renderer) : renderer_(renderer) {}

    void reset(FrameMode mode, std::size_t count, const Parameters& cfg) {
#ifdef FLUX_HAS_CUDA
        interop_.reset();
#endif
        auto initial = initialize(count, cfg);
        if (mode == FrameMode::cpu) {
            simulation_ = make_cpu();
        } else {
#ifdef FLUX_HAS_CUDA
            // Both CUDA presentation paths use the same backend and work per step.
            simulation_ = make_cuda(256, Layout::packed);
#else
            throw std::runtime_error("Flux was built without CUDA");
#endif
        }
        simulation_->reset(initial);
        renderer_.resize(count);
        count_ = count;
        host_ = std::vector<Particle>{};
#ifdef FLUX_HAS_CUDA
        if (mode == FrameMode::interop || mode == FrameMode::fused) {
            interop_ = std::make_unique<Interop>(renderer_.buffer());
            return;
        }
#endif
        host_ = std::move(initial);
    }

    StepMetrics step(const Parameters& cfg) { return simulation_->step(cfg); }

    void upload() {
#ifdef FLUX_HAS_CUDA
        if (interop_) {
            interop_->write(static_cast<CudaBackend&>(*simulation_), count_);
            return;
        }
#endif
        simulation_->read(host_);
        renderer_.upload(host_);
    }

    StepMetrics fused_step(const Parameters& cfg) {
#ifdef FLUX_HAS_CUDA
        if (interop_) {
            return interop_->write(static_cast<CudaBackend&>(*simulation_), count_, &cfg);
        }
#else
        static_cast<void>(cfg);
#endif
        throw std::logic_error("fused step requires a registered OpenGL buffer");
    }

    Simulation& simulation() { return *simulation_; }

private:
    Renderer& renderer_;
    std::size_t count_{};
    std::unique_ptr<Simulation> simulation_;
    std::vector<Particle> host_;
#ifdef FLUX_HAS_CUDA
    // Registration must end before the owner reallocates or deletes the GL buffer.
    std::unique_ptr<Interop> interop_;
#endif
};

} // namespace flux
