# Flux interview practice

### Why is the independent CUDA kernel free of particle write races?

The linear index computed from the block and thread IDs assigns one particle to one thread. Each thread reads and writes that particle. The final partial block exits out-of-range lanes. Interactions add shared reads, so Flux builds an immutable position snapshot before integration.

### Why choose semi-implicit Euler?

It is a small fixed-step reference that uses updated velocity to advance position. It needs one force evaluation per particle per step and handles simple dynamics well at small steps. It has first-order accuracy and wall clamping discards overshoot, so there is a physical accuracy limit even when the CPU and GPU agree.

### When did SoA help, and when was AoS better?

At one million independent particles, the resident SoA kernel ran in about 0.208 ms at 256 threads per block. Packed AoS was faster for a full step followed by host-format readback, where it could copy straight into the destination. Aligned AoS had a larger record stride and did not produce a timing win in the one-million-particle sweep.

### What is the complexity of the grid?

The grid costs `O(N + C + K)` for `N` particles, `C` cells and `K` inspected candidate pairs. The nearby-cell guarantee follows from choosing cells at least as wide as the interaction radius or using a single cell for the whole domain. A dense cluster can make K grow quadratically. For brute force that cost applies even to evenly dispersed particles.

### How did profiling change the grid implementation?

Nsight Systems attributed 99.5% of the indexed grid's CUDA kernel time to neighbor lookup at one million particles. The contiguous variant scatters positions directly into cell ranges and removes the index lookup in the search loop. On this workload it reduced median GPU step time from 83.96 ms to 25.32 ms and device storage by four bytes per particle.

### Why are the grid results tolerance-tested?

CUDA atomics allocate unique slots but do not guarantee the insertion order. Floating-point summation depends on that order, and the CPU and GPU can also round intermediate expressions differently. Flux combines an absolute and a relative tolerance and checks mass exactly.

### How do streams, events and ownership work together?

Kernels, transfers, and interop map and unmap operations are ordered on the same stream. Events delimit GPU timing and provide a host completion point for the synchronous simulation interface. Before the graphics draw, unmap returns access to OpenGL. Resizing requires unregistering first, and the mapped CUDA pointer is never cached across frames.

### Why did the speedup change when you measured the entire workload?

At a million particles the initial CUDA kernel speedup was 11.94×. Including the host-format state read on each backend reduced the speedup to 3.95×. The original 40 MB device-to-host copy alone took about 1.786 ms in Nsight Systems, longer than the kernel. Compare measurements with the same work and timing boundaries.

### What did fusing vertex packing buy?

The fused kernel reuses the updated particle already in registers and replaces the separate pack launch. It reduced median frames from 1.812 ms to 1.556 ms at one million particles. Small counts showed no meaningful gain in this measurement. The separate path is still used for grid interactions.

### How does the C++ code manage resource ownership?

GPU memory, streams, events, the GL buffer, and the registration use RAII. The backend owns simulation state and accepts spans for transfers. Creating a candidate device allocation before replacing the old state keeps a failed reset from discarding the previous simulation state. The registration is destroyed before its VBO is resized or deleted. The shared simulation interface contains no CUDA or OpenGL types.

### What would you measure before adding shared memory or multiple streams?

For the grid search, check repeated reads of cell ranges, actual memory throughput and warp stall reasons. Tiling would require agreeing on shared cells across threads and could raise register or shared-memory pressure. For streams, find independent work, check device and copy engine overlap in Nsight Systems, and account for buffer ownership or pinned-memory costs. Use paired timings of the same workload to verify the outcome. The tested system's hardware-counter permissions limited the detailed Nsight Compute measurements.
