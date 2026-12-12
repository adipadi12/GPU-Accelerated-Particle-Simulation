# Flux

Flux is a C++20 particle simulation with a deterministic CPU reference, CUDA backends, and an interactive OpenGL viewer. Use the viewer to examine a run, the headless benchmark to compare implementations, and the CPU reference to verify numerical results.

On the RTX 3060, one million independent particles took **0.638 ms** in the original CUDA kernel and **2.473 ms** for the CUDA step plus host readback. The equivalent CPU path took **9.759 ms** including host readback. For bounded-radius interactions, the contiguous grid reduced the million-particle GPU step from **83.96 ms to 25.32 ms** in a separate comparison. The timing boundaries and full distributions are in the [performance report](docs/PERFORMANCE.md).

![CPU and CUDA simulation benchmarks](docs/plots/simulation.png)

## Requirements

- Linux, CMake 3.25 or newer, and a C++20 compiler. The verified build used CachyOS, GCC 16.2, CMake 4.4.5, and Ninja.
- For CUDA, an NVIDIA CUDA-capable GPU, a compatible driver, and a toolkit and host compiler that support CUDA C++20. The verified pairing was RTX 3060 (SM 8.6), driver 615.78.08, and CUDA 13.4.92. Set `CMAKE_CUDA_ARCHITECTURES` for another GPU.
- For the viewer, an OpenGL 3.3 core context, GLFW 3.3+, GLM, Python with Jinja2 for GLAD generation, and a graphical session. CUDA–OpenGL interoperability needs the OpenGL context on the active CUDA GPU. The viewer also offers host staging where the CUDA device and OpenGL context cannot share buffers.
- Configure fetches pinned snapshots of GLAD and ImGui. The tests use system GoogleTest when available and fetch a pinned release otherwise. Plotting requires Matplotlib. Profiling uses Nsight Systems and Nsight Compute as separate tools. Compute Sanitizer is part of the CUDA Toolkit on the tested system.

## Build and run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
ctest --test-dir build --output-on-failure
./build/flux
```

For a nondefault toolkit or CUDA-compatible host compiler, pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` or `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++` at first configure. The project builds its CPU targets if CMake cannot find a CUDA compiler. Use `-DFLUX_VIEWER=OFF` for a headless build and `-DFLUX_CUDA=OFF` to disable CUDA explicitly.

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLUX_VIEWER=OFF -DFLUX_CUDA=OFF
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
./build-cpu/flux_bench --cpu-only --count 100000
```

## Demo

1. Start at 100,000 particles in CPU mode. Right-drag to orbit and scroll to zoom. Particle color encodes speed from blue at zero to gold at five units per second or above.
2. Left-drag in the viewport to place the point force on the camera-facing plane through the origin. Positive strength attracts and negative strength repels. Set gravity Y close to zero to isolate the point force.
3. Pause, adjust the time step, and reset to replay the seeded state. The viewer takes one fixed simulation step per unpaused frame, so wall-clock playback rate changes with frame rate. Changing particle count or execution mode resets to the selected seed and settings.
4. Compare CUDA host staging and OpenGL interop at 500,000 or one million particles. The frame graph includes rendering and swap timing. The step graph follows the simulation call and includes vertex packing in the fused mode.
5. Enable a neighbor radius and force to explore particle interactions. A zero radius or strength selects independent updates. Fused interop uses the regular interop path while neighbor interactions are active.

The smoke options pause, resize, reset, and enable grid interactions in a hidden window and compare the OpenGL vertices against the backend state.

```bash
./build/flux --smoke
./build/flux --smoke-staged
./build/flux --smoke-interop
./build/flux --smoke-fused
```

## Benchmarks and profiling

```bash
mkdir -p build/results
./build/flux_bench --output build/results/baseline.csv
./build/flux_bench --sweep --resident --output build/results/layout-resident.csv
./build/flux_bench --launch-info > build/results/launch-occupancy.csv
./build/flux_bench --sweep --output build/results/layout-readback.csv
./build/flux_bench --grid --grid-order indexed --layout soa --resident --warmup 12 --repeats 30 --output build/results/grid.csv
./build/flux --render-bench build/results/render.csv
python scripts/plot_benchmarks.py
```

The plot script defaults to the checked-in measurement CSVs. For a full fresh set of commands, column definitions, Nsight capture commands, and Compute Sanitizer invocations, see the [performance report](docs/PERFORMANCE.md).

## Project guide

| Start here | Contents |
|---|---|
| [Architecture](ARCHITECTURE.md) | Backend boundaries, update pipeline, grid complexity, and GPU memory diagrams |
| [Milestones](PLAN.md) | Implementation order and verification |
| [Learning guide](LEARNING.md) | GPU, numerical, and graphics concepts explained through Flux code |
| [Interview practice](INTERVIEW.md) | Questions and answers grounded in the implementation and measurements |
| [Benchmark data](benchmarks/) | Actual headless and render measurements, plus Nsight Systems exports |
