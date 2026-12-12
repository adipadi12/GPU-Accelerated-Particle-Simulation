# Flux performance report

Measurements were collected on 11 December 2026 on the CachyOS development machine, with a Ryzen 7 7700X and RTX 3060 driving the desktop. The build used GCC 16.2.1, CUDA 13.4.92, C++20, `sm_86`, and CMake Release settings. CPU simulation was single-threaded. Desktop activity and GPU clocks were left at their defaults. Results describe this machine and these workloads. See [the environment inventory](../ARCHITECTURE.md#development-machine).

## Independent updates and transfers

The first CPU-only probe took 0.747 ms at the lower median and 0.761 ms at p95 for 100,000 particles after 20 warm-up steps. Five initial CPU tests passed. The viewer then drew a 100,000-particle workload on NVIDIA OpenGL with no reported errors.

The original CUDA baseline used packed AoS at 256 threads per block. Both backends used seed 42, gravity `(0, -1.5, 0)`, point strength 8 at the origin, step `1/120` s, half-extent 10, and independent updates. Each timed series had 20 warm-up steps and 100 measured steps. The timed initial state was reset after warm-up. The end-to-end step includes a full state readback for both backends.

| Particles | CPU step median | CUDA kernel median | CPU step + read | CUDA step + read | Kernel speedup | Step + read speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.074 ms | 0.012 ms | 0.079 ms | 0.058 ms | 6.18× | 1.37× |
| 100,000 | 0.747 ms | 0.076 ms | 0.805 ms | 0.305 ms | 9.80× | 2.64× |
| 500,000 | 3.735 ms | 0.294 ms | 4.560 ms | 1.210 ms | 12.69× | 3.77× |
| 1,000,000 | 7.619 ms | 0.638 ms | 9.759 ms | 2.473 ms | 11.94× | 3.95× |

The million-particle AoS baseline used 40 MB of device particle storage and processed about 404 million particle steps per second including readback. Nsight Systems measured 0.635 ms for the median kernel and 1.786 ms for the median 40 MB D2H transfer, about 22.4 GB/s of effective transfer bandwidth. In the trace, transfer calls on pageable memory also spent substantial time on the host, and the event wait marked host completion. CUDA API and GPU activity durations can overlap. See [baseline benchmark](../benchmarks/baseline.csv), [kernel trace export](../benchmarks/nsys-baseline-cuda_gpu_kern_sum.csv), and [memory trace export](../benchmarks/nsys-baseline-cuda_gpu_mem_time_sum.csv).

![Baseline comparison and resident layouts](plots/simulation.png)

## Layout and block-size sweep

At one million particles and 256 threads per block, the resident kernel medians were 0.392 ms packed AoS, 0.437 ms aligned AoS, and 0.208 ms SoA. Packed AoS reached 0.313 ms at 64 threads, while SoA stayed near 0.208 ms across the block-size sweep. The layout sweep and the original baseline were collected separately and should be compared within each run.

SoA puts a warp's accesses to one component next to each other in memory. Aligning AoS records increased stride and storage from 40 MB to 48 MB, with no kernel improvement for the tested independent workload. With readback at 256 threads, the packed, aligned, and SoA end-to-end medians were 2.532, 5.801, and 5.150 ms, respectively. Aligned and SoA paths also convert to the canonical CPU particle layout after transfer. The device code's access pattern and the caller's required output format both matter. See [resident sweep](../benchmarks/layout-resident.csv) and [readback sweep](../benchmarks/layout-readback.csv).

![Block-size results](plots/block-size.png)

## Spatial interactions

With a radius of 0.32 and repulsion strength 2, the 2,048-particle CPU grid step took 0.187 ms. CPU brute force took 4.867 ms on the same case. The CPU grid and both CUDA grid variants were checked against the small brute-force oracle. At the larger counts, the CPU benchmark used its grid backend. See [small grid](../benchmarks/grid-small.csv), [small brute force](../benchmarks/brute-small.csv), and [CPU and GPU grid sweep](../benchmarks/grid.csv).

In the original indexed grid trace at one million particles, `step_grid` accounted for 99.5% of the CUDA kernel time. Its median was 83.556 ms. Scatter and histogram medians were 0.341 and 0.088 ms. This pointed to neighbor lookup as the first optimization target. The contiguous variant groups positions by cell and makes the neighbor loop read them directly. It removes one dependent index load per candidate, and the device workspace falls by four bytes per particle. In the contiguous trace, the neighbor kernel median fell to 24.185 ms and scatter rose to 0.515 ms. See [indexed grid trace](../benchmarks/nsys-grid-cuda_gpu_kern_sum.csv) and [contiguous grid trace](../benchmarks/nsys-grid-contiguous-cuda_gpu_kern_sum.csv).

| Particles | Indexed GPU step | Contiguous GPU step |
|---:|---:|---:|
| 10,000 | 0.042 ms | 0.041 ms |
| 100,000 | 0.349 ms | 0.259 ms |
| 500,000 | 22.548 ms | 5.109 ms |
| 1,000,000 | 83.955 ms | 25.322 ms |

The gain at one million particles was 3.32×, with 57.91 MB falling to 53.91 MB of tracked CUDA allocations. This was a fixed-volume test, so density and the number of candidate pairs rose with particle count. Even with the improvement the million-particle interaction step remains over a 16.67 ms frame budget. See [indexed timings](../benchmarks/grid-indexed-gpu.csv) and [contiguous timings](../benchmarks/grid-contiguous-gpu.csv).

![Spatial grid step times](plots/grid.png)

## Rendering and interoperability

At 1,280 × 800 with a fixed camera and 2.5-pixel points, the render benchmark ran 20 warm-up frames and 100 measured frames for each mode and count. It synchronously read a GPU timer query for the particle draw. The frame time includes stepping, presentation work, clear, draw, and the timer wait. The benchmark uses a hidden window and excludes ImGui and buffer swaps. Its FPS is the reciprocal of median frame time.

| One million particles | Median draw | Median frame | Frame p95 | Median-based FPS |
|---|---:|---:|---:|---:|
| CPU | 0.710 ms | 15.021 ms | 19.475 ms | 67 |
| CUDA host staging | 0.755 ms | 6.427 ms | 8.873 ms | 156 |
| CUDA–GL interop | 0.709 ms | 1.812 ms | 2.291 ms | 552 |
| Fused interop | 0.707 ms | 1.556 ms | 2.140 ms | 643 |

The staged and interop runs used the same packed AoS backend. Interop eliminated the bulk state readback and CPU vertex pack and reduced median frame time 3.55× relative to staging at one million particles. Fusing the independent update with vertex packing removed the standalone pack launch and reduced the million-particle median by another 14%. At 10,000 and 100,000 particles fused and separate interop were close, with the separate path slightly faster. Host presentation time in the separate interop path measures submission. The completed frame includes the enqueued vertex work. See [render benchmark](../benchmarks/render.csv), [kernel trace](../benchmarks/nsys-render-cuda_gpu_kern_sum.csv), and [transfer trace](../benchmarks/nsys-render-cuda_gpu_mem_time_sum.csv).

![Render path comparison](plots/render.png)

## Counter access and optimization limits

Nsight Systems 2026.5.2.448 collected CUDA API, kernel, copy, and OpenGL activity, including NVTX ranges. Its GPU metrics query reported insufficient privileges. Nsight Compute 2026.4.1.0 reported `ERR_NVGPUCTRPERM` on metric discovery and collection. The driver reports `RmProfilingAdminOnly: 1` and its profiling capability nodes are readable only by root on this host. Achieved occupancy, hardware memory throughput, active-lane efficiency, and memory stall counters remain unmeasured. NVIDIA documents administrative and per-user access options. [NVIDIA GPU profiling permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)

The benchmark's `--launch-info` mode queries the compiled kernels with `cudaFuncGetAttributes` and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the active device. It estimates theoretical occupancy from resident blocks and warps per SM. At 256 threads per block, the packed and SoA independent kernels both had a theoretical limit of 48 of 48 warps per SM, with 27 and 40 registers per thread, respectively. The SoA indexed and contiguous neighbor kernels both had a limit of 40 of 48 warps per SM. Packed AoS reached its fastest resident median at 64 threads even though the theoretical limit was 32 of 48 resident warps, versus 48 of 48 at 256 threads. The estimates describe resource capacity. The timings show how the launches performed in this workload. [CUDA launch-resource CSV](../benchmarks/launch-occupancy.csv)

Grid query cost motivated contiguous storage first. Shared memory tiling would require blocks to reuse common cell data, plus explicit coordination and capacity management. The current implementation leaves that as an experiment. The backend queues work on one nonblocking stream, uses pageable host state and waits for completion at its synchronous interface. Extra CUDA streams or pinned buffers would target a different throughput workload with independent transfers and work to overlap. The interop path addresses the observed display transfer bottleneck directly through shared buffer ownership.

## Reproduce the measurements

```bash
result=build/results
mkdir -p "$result"
./build/flux_bench --output "$result/baseline.csv"
./build/flux_bench --sweep --resident --output "$result/layout-resident.csv"
./build/flux_bench --launch-info > "$result/launch-occupancy.csv"
./build/flux_bench --sweep --output "$result/layout-readback.csv"
./build/flux_bench --grid --grid-order indexed --layout soa --resident --warmup 12 --repeats 30 --output "$result/grid.csv"
./build/flux_bench --grid --grid-order indexed --count 2048 --resident --output "$result/grid-small.csv"
./build/flux_bench --brute --cpu-only --count 2048 --resident --output "$result/brute-small.csv"
./build/flux_bench --gpu-only --grid --grid-order indexed --layout soa --resident --warmup 12 --repeats 50 --output "$result/grid-indexed-gpu.csv"
./build/flux_bench --gpu-only --grid --grid-order contiguous --layout soa --resident --warmup 12 --repeats 50 --output "$result/grid-contiguous-gpu.csv"
./build/flux --render-bench "$result/render.csv"
python scripts/plot_benchmarks.py --input "$result" --output "$result/plots"
```

The original packed kernel is represented by the current packed independent path. Numeric differences between runs can reflect clock, load and compiler variation.

| Headless columns | Measurement |
|---|---|
| `step_*` | Host wall time of the backend step call |
| `kernel_*` | CUDA event time across the simulation work. Grid steps include histogram, scan, scatter and neighbor integration |
| `h2d_median_ms` | Median of five explicit reset uploads measured by CUDA events |
| `d2h_median_ms`, `read_median_ms` | CUDA transfer event time and wall time for reading into host format, respectively |
| `total_*`, `particles_per_second` | Host wall time including the configured readback, and count divided by median total time |
| `device_bytes` | Tracked particle and grid allocations, including SoA padding and CUB scan scratch. Render CSV adds VBO bytes and excludes context and driver overhead |
| `kernel_speedup`, `total_speedup` | CPU step divided by CUDA event time, and CPU total divided by CUDA total, respectively |

## Profile and verify

```bash
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o build/flux-independent \
  ./build/flux_bench --gpu-only --count 1000000 --warmup 10 --repeats 30
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum build/flux-independent.nsys-rep

nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o build/flux-grid \
  ./build/flux_bench --gpu-only --grid --grid-order indexed --layout soa --count 1000000 --warmup 5 --repeats 12 --resident
nsys profile --trace=cuda,nvtx,opengl --sample=none --cpuctxsw=none -o build/flux-render \
  ./build/flux --render-bench build/render-profile.csv

ncu --list-sections
ncu --query-metrics
nsys profile --gpu-metrics-devices=help
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
  --section WarpStateStats --section SourceCounters \
  --kernel-name regex:step_independent --launch-skip 20 --launch-count 3 -o build/flux-kernel \
  ./build/flux_bench --gpu-only --count 1000000 --layout soa --resident --repeats 3
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
  --section WarpStateStats --section SourceCounters \
  --kernel-name regex:step_grid --launch-skip 5 --launch-count 3 -o build/flux-grid-kernel \
  ./build/flux_bench --gpu-only --count 1000000 --grid --layout soa --resident --warmup 5 --repeats 3
ncu --import build/flux-kernel.ncu-rep --page raw --csv > build/flux-kernel-counters.csv
ncu --import build/flux-grid-kernel.ncu-rep --page raw --csv > build/flux-grid-counters.csv

ctest --test-dir build --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/flux_cuda_tests
compute-sanitizer --tool initcheck --error-exitcode 99 ./build/flux_cuda_tests
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/flux --smoke-fused
```

Display the Nsight Systems timeline to inspect transfer and kernel ordering and host event waits. On a counter-enabled machine, compare achieved with theoretical occupancy in the Occupancy section, inspect memory throughput in SpeedOfLight and MemoryWorkloadAnalysis, and inspect stalls and active threads by source in WarpStateStats and SourceCounters. The named sections are available in the tested Nsight Compute release. Query metric names on the actual device before building metric-specific commands.

Compute Sanitizer memcheck and initcheck reported zero errors on the CUDA tests. Memcheck also reported zero errors on the fused viewer smoke run. All four viewer paths compared VBO readback against the corresponding backend state across pause, reset to a different particle count, and a grid interaction step. The independent CPU tests passed in a separate AddressSanitizer and UndefinedBehaviorSanitizer build.
