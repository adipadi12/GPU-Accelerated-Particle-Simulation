# Flux implementation plan

| Order | Milestone | Verification | Status |
|---:|---|---|---|
| 1 | CPU storage, deterministic initialization, forces and integration | Seed, force, integration, wall and invalid-input tests | Complete |
| 2 | GLFW/OpenGL point viewer, orbit camera and ImGui controls | Draw a deterministic CPU workload and exercise viewer startup | Complete |
| 3 | CUDA AoS kernel, transfers, timing and error handling | Run a CUDA workload on the RTX 3060 | Complete |
| 4 | Compare CPU and GPU state | Check position, velocity, acceleration and mass within documented tolerances | Complete |
| 5 | Headless benchmark and plotting | Warm up, record repeated timings at four counts and plot CSV | Complete |
| 6 | Layout, alignment and block size experiments | Compare packed AoS, padded AoS and SoA under the same workload | Complete |
| 7 | Brute-force reference and uniform grid | Check grid results against brute force and measure scaling | Complete |
| 8 | CUDA–OpenGL interoperability | Compare host staging with VBO map, pack and unmap | Complete |
| 9 | Profile and optimize | Inspect available profiler metrics, then measure candidate changes | Timeline, optimization, and theoretical occupancy complete. Hardware counter capture blocked by driver permissions. |
| 10 | Document implementation and results | Review README, learning notes, interview notes and performance report | Complete |

Record validation and collected measurements in [the performance report](docs/PERFORMANCE.md). Run the CPU test suite without CUDA or a window system as a separate build configuration.

## Verification record

- CPU reference and OpenGL viewer brought up before CUDA. The CPU-only build was also checked with AddressSanitizer and UndefinedBehaviorSanitizer.
- CUDA matched the CPU for packed AoS, aligned AoS and SoA. Both CUDA grid variants matched the small CPU brute-force reference.
- Collected independent, block-size, interaction and rendering CSVs on the RTX 3060. Verified CPU, staged CUDA, separate interop, and fused interop using VBO readback during pause, resize, and grid fallback.
- Used Nsight Systems to isolate transfer and neighbor work. Compared fused vertex writes and contiguous cell positions against the original paths. Nsight Compute hardware counters require permission on this machine. The trace summaries and reproduction commands are in the [performance report](docs/PERFORMANCE.md).
