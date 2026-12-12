#include "flux/simulation.hpp"
#include "measurement.hpp"
#ifdef FLUX_HAS_CUDA
#include "flux/cuda.hpp"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using flux::measurement::Clock;
using flux::measurement::percentile;
using flux::measurement::Range;
using flux::Parameters;

#ifdef FLUX_HAS_CUDA
constexpr std::array<std::string_view, 3> layout_names{"aos", "aligned", "soa"};
constexpr std::array layouts{flux::Layout::packed, flux::Layout::aligned, flux::Layout::soa};
constexpr std::array<unsigned, 4> block_sizes{64, 128, 256, 512};

void launch_report(std::ostream& out) {
    if (!flux::cuda_available()) throw std::runtime_error("CUDA backend unavailable");
    out << "layout,kernel,block,registers_per_thread,static_shared_bytes,local_bytes_per_thread,"
           "blocks_per_sm,resident_warps_per_sm,max_warps_per_sm,theoretical_occupancy_pct\n"
        << std::fixed << std::setprecision(2);
    for (std::size_t i = 0; i < layouts.size(); ++i) {
        for (const auto block : block_sizes) {
            const auto contiguous = flux::make_cuda(block, layouts[i], flux::GridOrder::contiguous);
            const auto indexed = flux::make_cuda(block, layouts[i], flux::GridOrder::indexed);
            const auto row = [&](std::string_view name, const flux::LaunchInfo& info) {
                out << layout_names[i] << ',' << name << ',' << block << ','
                    << info.registers_per_thread << ',' << info.static_shared_bytes << ','
                    << info.local_bytes_per_thread << ',' << info.blocks_per_sm << ','
                    << info.resident_warps_per_sm << ',' << info.max_warps_per_sm << ','
                    << 100.0 * info.resident_warps_per_sm / info.max_warps_per_sm << '\n';
            };
            row("independent", contiguous->launch_info(flux::Kernel::independent));
            row("fused", contiguous->launch_info(flux::Kernel::fused));
            row("grid-indexed", indexed->launch_info(flux::Kernel::grid_update));
            row("grid-contiguous", contiguous->launch_info(flux::Kernel::grid_update));
        }
    }
    out.flush();
    if (!out) throw std::runtime_error("could not write launch report");
}
#endif

struct Options {
    std::vector<unsigned> counts{10000, 100000, 500000, 1000000};
    unsigned warmup{20}, repeats{100}, block{256};
    bool resident{}, cpu_only{}, gpu_only{}, sweep{}, grid{}, brute{};
    std::string layout{"aos"};
    std::string grid_order{"contiguous"};
    std::string output;
};

unsigned number(std::string_view s) {
    unsigned result{};
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), result);
    if (error != std::errc{} || end != s.data() + s.size() || result == 0) {
        throw std::invalid_argument("expected a positive integer for " + std::string(s));
    }
    return result;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--grid" || flag == "--brute") {
            options.grid = true;
            options.brute = flag == "--brute" || options.brute;
            continue;
        }
        if (flag == "--sweep") {
            options.sweep = true;
            continue;
        }
        if (flag == "--resident") {
            options.resident = true;
            continue;
        }
        if (flag == "--cpu-only" || flag == "--gpu-only") {
            options.cpu_only |= flag == "--cpu-only";
            options.gpu_only |= flag == "--gpu-only";
            continue;
        }
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value = argv[++i];
        if (flag == "--count") options.counts = {number(value)};
        else if (flag == "--warmup") options.warmup = number(value);
        else if (flag == "--repeats") options.repeats = number(value);
        else if (flag == "--block") options.block = number(value);
        else if (flag == "--layout") options.layout = value;
        else if (flag == "--grid-order") options.grid_order = value;
        else if (flag == "--output") options.output = value;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    if (options.cpu_only && options.gpu_only) {
        throw std::invalid_argument("choose at most one backend filter");
    }
    if (options.layout != "aos" && options.layout != "aligned" && options.layout != "soa") {
        throw std::invalid_argument("layout must be aos, aligned or soa");
    }
    if (options.grid_order != "indexed" && options.grid_order != "contiguous") {
        throw std::invalid_argument("grid order must be indexed or contiguous");
    }
    if (options.brute && (!options.cpu_only || options.counts.size() != 1 || options.counts[0] > 4096)) {
        throw std::invalid_argument("--brute requires --cpu-only and --count of at most 4096");
    }
    return options;
}

struct Result {
    std::vector<double> step, kernel, read, total, upload, download;
    std::size_t bytes{};
};

Result benchmark(flux::Simulation& sim, std::span<const flux::Particle> initial,
                 const Parameters& cfg, const Options& options) {
    Result result;
    result.upload.reserve(5);
    std::vector<flux::Particle> output(initial.size());
    sim.reset(initial);
    for (unsigned i = 0; i < options.warmup; ++i) {
        sim.step(cfg);
        if (!options.resident) sim.read(output);
    }
    // Every backend starts its measured series from the same seeded state.
    for (int i = 0; i < 5; ++i) {
        result.upload.push_back(sim.reset(initial));
    }

    const Range samples("Flux benchmark samples");
    for (unsigned i = 0; i < options.repeats; ++i) {
        const auto begin = Clock::now();
        const auto metrics = sim.step(cfg);
        const auto after_step = Clock::now();
        const double copy_ms = options.resident ? 0.0 : sim.read(output);
        const auto after_read = Clock::now();
        result.step.push_back(std::chrono::duration<double, std::milli>(after_step - begin).count());
        result.read.push_back(std::chrono::duration<double, std::milli>(after_read - after_step).count());
        result.total.push_back(std::chrono::duration<double, std::milli>(after_read - begin).count());
        result.kernel.push_back(metrics.kernel_ms);
        result.download.push_back(copy_ms);
        result.bytes = std::max(result.bytes, metrics.device_bytes);
    }
    return result;
}

void row(std::ostream& out, unsigned count, std::string_view backend, unsigned block,
         const Options& opt, const Result& result, const Result* reference) {
    const double step = percentile(result.step, 0.5);
    const double kernel = percentile(result.kernel, 0.5);
    const double total = percentile(result.total, 0.5);
    out << count << ',' << backend << ',' << block << ',' << (opt.resident ? "resident" : "readback")
        << ',' << opt.warmup << ',' << opt.repeats
        << ',' << step << ',' << percentile(result.step, 0.95)
        << ',' << kernel << ',' << percentile(result.kernel, 0.95)
        << ',' << percentile(result.upload, 0.5)
        << ',' << percentile(result.download, 0.5)
        << ',' << percentile(result.read, 0.5)
        << ',' << total << ',' << percentile(result.total, 0.95)
        << ',' << count * 1000.0 / total << ',' << result.bytes << ',';
    if (reference && kernel > 0) out << percentile(reference->step, 0.5) / kernel;
    out << ',';
    if (reference) out << percentile(reference->total, 0.5) / total;
    out << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "flux_bench [--count N] [--warmup N] [--repeats N] [--block N] "
                         "[--resident] [--cpu-only|--gpu-only] [--layout aos|aligned|soa] [--sweep] [--grid|--brute] [--grid-order indexed|contiguous] [--output FILE]\nflux_bench --launch-info\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--launch-info") {
#ifdef FLUX_HAS_CUDA
            launch_report(std::cout);
            return 0;
#else
            throw std::runtime_error("CUDA backend unavailable");
#endif
        }
        const auto opt = parse(argc, argv);
        std::ofstream file;
        if (!opt.output.empty()) {
            file.open(opt.output);
            if (!file) throw std::runtime_error("could not open " + opt.output);
        }
        std::ostream& out = opt.output.empty() ? std::cout : file;
        out << std::fixed << std::setprecision(6)
            << "count,backend,block,mode,warmup,repeats,step_median_ms,step_p95_ms,"
               "kernel_median_ms,kernel_p95_ms,h2d_median_ms,d2h_median_ms,read_median_ms,"
               "total_median_ms,total_p95_ms,particles_per_second,device_bytes,kernel_speedup,total_speedup\n";
        Parameters cfg;
        cfg.strength = 8;
        if (opt.grid) {
            cfg.interaction_radius = 0.32f;
            cfg.interaction_strength = 2.0f;
        }
        bool gpu_ready = false;
#ifdef FLUX_HAS_CUDA
        gpu_ready = !opt.cpu_only && flux::cuda_available();
#endif
        if (opt.gpu_only && !gpu_ready) throw std::runtime_error("CUDA backend unavailable");
        if (!opt.cpu_only && !gpu_ready) std::cerr << "CUDA unavailable. Running CPU benchmarks.\n";
        for (auto count : opt.counts) {
            const auto initial = flux::initialize(count, cfg);
            Result cpu;
            if (!opt.gpu_only) {
                auto simulation = flux::make_cpu(opt.brute ? flux::NeighborSearch::brute_force : flux::NeighborSearch::grid);
                cpu = benchmark(*simulation, initial, cfg, opt);
                row(out, count, opt.brute ? "cpu-brute" : opt.grid ? "cpu-grid" : "cpu", 0, opt, cpu, nullptr);
            }
#ifdef FLUX_HAS_CUDA
            if (gpu_ready) {
                const std::span<const unsigned> blocks = opt.sweep ? std::span<const unsigned>(block_sizes) :
                    std::span<const unsigned>(&opt.block, 1);
                const auto grid_order = opt.grid_order == "indexed" ? flux::GridOrder::indexed :
                    flux::GridOrder::contiguous;
                const std::string grid_suffix = !opt.grid ? "" :
                    opt.grid_order == "indexed" ? "-grid" : "-grid-contiguous";
                for (std::size_t i = 0; i < layouts.size(); ++i) {
                    if (!opt.sweep && opt.layout != layout_names[i]) continue;
                    for (auto block : blocks) {
                        auto simulation = flux::make_cuda(block, layouts[i], grid_order);
                        const auto gpu = benchmark(*simulation, initial, cfg, opt);
                        row(out, count, std::string(layout_names[i]) + grid_suffix,
                            block, opt, gpu, opt.gpu_only ? nullptr : &cpu);
                    }
                }
            }
#endif
        }
        out.flush();
        if (!out) throw std::runtime_error("could not write benchmark results");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "flux_bench: " << error.what() << '\n';
        return 1;
    }
}
