<h1 align="center">Flux</h1>

<p align="center">
  <strong>Interactive 3D particle simulation in C++20, CUDA and OpenGL</strong><br>
  <a href="#inside-a-frame">Engineering</a> ·
  <a href="docs/PERFORMANCE.md">Performance report</a> ·
  <a href="#run-flux">Build and run</a> ·
  <a href="ARCHITECTURE.md">Architecture</a>
</p>

<p align="center">
  <img src="docs/media/flux.gif" width="100%" alt="A sheet of blue particles gathers around a point force and erupts in a gold plume when the force reverses."><br>
  <em>100,000 particles in the CUDA viewer. Blue marks slow particles, gold marks speeds of 5 units/s or more.</em>
</p>

Flux lets you move a force through a particle cloud, change how nearby particles interact, and switch between CPU and GPU execution. The same seeded simulation powers an interactive viewer, a headless benchmark and a CPU reference for checking CUDA results.

## Inside a frame

At **one million particles**, drawing the points took **0.707–0.755 ms** across all four modes. The biggest difference was how the simulation got its data to OpenGL.

| Execution path | Median frame | 95th percentile |
|:---|---:|---:|
| Single-threaded CPU | 15.021 ms | 19.475 ms |
| CUDA with host staging | 6.427 ms | 8.873 ms |
| CUDA writing to an OpenGL buffer | 1.812 ms | 2.291 ms |
| **CUDA with fused update and vertex output** | **1.556 ms** | **2.140 ms** |

[Render measurements](benchmarks/render.csv) · RTX 3060 and Ryzen 7 7700X · 1280 × 800 · 20 warm-up frames and 100 samples per mode. This benchmark uses independent particles and includes the GPU timer wait. It excludes the UI and buffer swap.

### Removing the round trip

An [Nsight Systems trace](benchmarks/nsys-baseline-cuda_gpu_mem_time_sum.csv) put the median cost of copying 40 MB of particle state back to the CPU at **1.786 ms**. The [update kernel](benchmarks/nsys-baseline-cuda_gpu_kern_sum.csv) took **0.635 ms** in that trace.

[CUDA–OpenGL interop](src/interop.cpp) lets CUDA write directly to the renderer's vertex buffer. The [fused kernel](src/cuda_simulation.cu) updates each particle and writes its position and squared speed in one pass. The [vertex shader](src/renderer.cpp) computes speed for the color scale. The fused path delivered a **4.13× speedup** over CUDA host staging in the frame benchmark.

### Making neighbor searches cheaper

With short-range repulsion enabled, the [original neighbor kernel](benchmarks/nsys-grid-cuda_gpu_kern_sum.csv) accounted for **99.5%** of CUDA kernel time. The [revised grid](src/cuda_grid.cuh) stores positions together by cell so each candidate lookup skips a dependent index load.

At one million particles, the median GPU step fell from [83.955 ms](benchmarks/grid-indexed-gpu.csv) to [25.322 ms](benchmarks/grid-contiguous-gpu.csv), a **3.32× speedup**. This denser workload still exceeds the 16.67 ms budget for 60 FPS before drawing. The [performance report](docs/PERFORMANCE.md) breaks down the cost by particle count, memory layout and block size.

## Explore the viewer

[![Flux running one million particles in CUDA fused interop mode with live frame and step graphs](docs/media/viewer.jpg)](docs/media/viewer.jpg)

**Try the force reversal.** Start with 100,000 particles and a time step of 0.025 s. Set point force to zero and gravity Y to −15. Once the particles settle, set gravity to zero, left-drag the force near the floor, then sweep point force from +25 to −25. The GIF uses a scripted camera and force change with the controls hidden.

- **Right-drag** to orbit and **scroll** to zoom. Left-drag places the force on the camera-facing plane through the origin.
- **Pause** to inspect a frame or **Reset** to replay the seeded initial state. Flux takes one fixed step per unpaused frame.
- **Set neighbor radius to 0.32 and neighbor force to 2** to enable local repulsion. With interactions active, fused mode uses regular interop. Set either value to zero to return to independent updates.
- **Switch execution modes** to compare the live graphs. Frame time includes rendering and swap. Step time includes vertex output in fused mode. Changing mode or count resets the simulation.

## Run Flux

- Linux, CMake 3.25 or newer, Ninja and a C++20 compiler. The verified build used CachyOS, GCC 16.2, CMake 4.4.5, and Ninja.
- For CUDA, an NVIDIA CUDA-capable GPU, a compatible driver, and a toolkit and host compiler that support CUDA C++20. The verified pairing was RTX 3060 (SM 8.6), driver 615.78.08, and CUDA 13.4.92. Set `CMAKE_CUDA_ARCHITECTURES` for another GPU.
- For the viewer, an OpenGL 3.3 core context, GLFW 3.3+, GLM, Python with Jinja2 for GLAD generation, and a graphical session. CUDA–OpenGL interoperability needs the OpenGL context on the active CUDA GPU. The viewer also offers host staging where the CUDA device and OpenGL context cannot share buffers.
- Configure fetches pinned snapshots of GLAD and ImGui. The tests use system GoogleTest when available and fetch a pinned release otherwise. Plotting requires Matplotlib. Profiling uses Nsight Systems and Nsight Compute as separate tools. Compute Sanitizer is part of the CUDA Toolkit on the tested system.

### CUDA viewer

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
ctest --test-dir build --output-on-failure
./build/flux
```

The example targets the RTX 3060. For a nondefault toolkit or CUDA-compatible host compiler, pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` or `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++` at first configure. The project builds its CPU targets if CMake cannot find a CUDA compiler. Use `-DFLUX_VIEWER=OFF` for a headless build and `-DFLUX_CUDA=OFF` to disable CUDA explicitly.

### Headless CPU build

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLUX_VIEWER=OFF -DFLUX_CUDA=OFF
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
./build-cpu/flux_bench --cpu-only --count 100000
```

## Check correctness

The [CPU tests](tests/cpu.cpp) exercise the reference implementation. The [CUDA tests](tests/cuda.cpp) compare particle layouts against the CPU and check both grid variants against brute force on small inputs. This makes it possible to catch a wrong neighbor lookup even when the animation looks plausible.

The smoke options pause, resize, reset, and enable grid interactions in a hidden window and compare the OpenGL vertices against the backend state.

```bash
./build/flux --smoke
# Requires CUDA
./build/flux --smoke-staged
# Requires CUDA and OpenGL on the same GPU
./build/flux --smoke-interop
./build/flux --smoke-fused
```

<details>
<summary>Reproduce benchmarks and profiling runs</summary>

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

</details>

## Project guide

| Start here | Contents |
|---|---|
| [Architecture](ARCHITECTURE.md) | Backend boundaries, update pipeline, grid complexity, and GPU memory diagrams |
| [Milestones](PLAN.md) | Implementation order and verification |
| [Learning guide](LEARNING.md) | GPU, numerical, and graphics concepts explained through Flux code |
| [Benchmark data](benchmarks/) | Actual headless and render measurements, plus Nsight Systems exports |

[MIT License](LICENSE)
