# Learning Flux

## Start with one particle

Read [the CPU tests](tests/cpu.cpp) and [the integration code](include/flux/physics.hpp) together. Semi-implicit Euler computes the new velocity first, then uses that velocity to advance position. With zero initial velocity, gravity `-4` and a step of `0.25`, velocity becomes `-1` and position moves `-0.25`. The wall code clamps a crossing coordinate and reflects only an outward velocity. Gravity is already an acceleration. The softened point force divides by mass.

[The initializer](src/simulation.cpp) draws from `std::mt19937`. It explicitly maps the upper 24 random bits into a float. That keeps the sequence independent of how a standard library implements `uniform_real_distribution`.

## CPU execution, GPU execution, and SMs

The CPU reference walks particles on one host thread. The GPU version gives one particle to each CUDA thread. Look for `step_independent` in [the CUDA backend](src/cuda_simulation.cu). A launch specifies a grid of blocks. The hardware schedules blocks onto streaming multiprocessors, or SMs. An SM holds several resident blocks and switches among runnable warps to keep its execution units busy. The global index combines the block index, block size, and lane's thread index within the block. The bounds check matters when the count leaves a partial block.

An NVIDIA warp is a group of 32 threads. CUDA uses single instruction, multiple threads (SIMT). Threads maintain individual state while hardware issues instructions for the warp. If some lanes bounce off a wall and others do not, a branch can execute different instruction paths with some lanes masked. In `step_grid`, different cell populations and cutoff outcomes can leave lanes idle while other lanes finish their neighbor loops.

## Memory hierarchy and coalescing

Registers hold private per-thread values such as the particle loaded into the update kernel. Shared memory is explicitly managed on-chip storage for threads in a block. It pays off when the block reuses enough data to cover load and synchronization costs. L1 and L2 caches retain recent memory traffic automatically. Global memory is the GPU's larger device memory and holds Flux's particle arrays, grid arrays, and render vertices. Divergent loads can still hit caches, but caches do not guarantee efficient transactions.

Open [CUDA storage](src/cuda_storage.cuh) and compare the three layouts. In packed AoS, adjacent lanes reading `position.x` access addresses 40 bytes apart. In aligned AoS, that stride is 48 bytes. In SoA, adjacent lanes read successive floats, so a warp can coalesce those accesses into fewer memory sectors. Reading many fields from each record can allow useful cache reuse in AoS. Converting SoA to the canonical host format adds work outside the kernel. See [the measured comparison](docs/PERFORMANCE.md).

## Occupancy and synchronization

Occupancy describes how many warps are resident on an SM relative to its hardware limit. Block size, registers, shared memory and architectural limits affect it. High occupancy gives schedulers more opportunities to hide latency. It does not directly report execution efficiency. Flux's 64, 128, 256 and 512-thread launches make block size an experiment you can repeat with `flux_bench --sweep --resident`.

A block barrier such as `__syncthreads()` coordinates threads in one block. It cannot make all blocks reach the same point. Flux's [grid stage](src/cuda_grid.cuh) splits the histogram, scan, scatter, and update across kernel launches on a single stream. A CUDA stream orders enqueued commands. Independent streams can permit overlap when data dependencies, pinned memory and the hardware allow it. Flux uses a nonblocking stream relative to the legacy default stream, with events for timing and explicit host waits where the backend returns completed results.

## Atomics and neighbors

Without an atomic, two threads incrementing the same counter could overwrite each other's updates. The grid histogram uses `atomicAdd` to count particles per cell. Scatter uses the previous value returned by `atomicAdd` to reserve a distinct cell slot. Busy cells can create contention. The timed indexed grid spent far more time on neighbor lookup than on its atomics. The contiguous grid specifically improves access to cell positions during lookup.

A thread visits up to 27 cells and ignores candidates outside the radius. Freezing neighbor positions prevents one thread from observing other threads' partially updated state. Notice how the CUDA implementation scatters a copy of the positions, then integrates each particle into its own original index.

## Floating-point comparisons

The CPU and GPU can round operations differently, including when a fused multiply-add performs one rounding for two arithmetic operations. Changing the order of neighbor accumulation can also change the result. [The CUDA tests](tests/cuda.cpp) use an absolute tolerance of `2e-5` plus a relative tolerance of `2e-5 * abs(expected)` for state coordinates, and exact mass checks. These are regression tolerances for short controlled trajectories. Over longer runs, stiff forces and differing wall-crossing times can lead to diverging trajectories. Try reducing the fixed step to resolve faster motion. Wall projection is a discrete collision approximation and drops overshoot.

## OpenGL buffers and interoperability

A vertex buffer object, or VBO, stores data that the vertex shader reads. A vertex array object remembers the buffer and attribute interpretation. In [the renderer](src/renderer.cpp), each vertex holds position and squared speed. The vertex shader computes speed for the color mapping, while the fragment shader clips each point sprite to a circle.

[The interop implementation](src/interop.cpp) registers the VBO with CUDA. A CUDA map makes the buffer available for CUDA writes and orders them after earlier OpenGL usage. CUDA uses the current mapped pointer, then unmaps before OpenGL draws. Registration outlives one frame, but the mapped pointer is only valid inside that map interval. Compare the separate vertex pack with `step_independent<true>`, which writes the vertex while the updated state is still in registers.
