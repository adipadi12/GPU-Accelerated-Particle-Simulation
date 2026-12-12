# Flux architecture

```mermaid
flowchart LR
    App[GLFW and ImGui] --> Sim[Simulation interface]
    Bench[Headless benchmark] --> Sim
    Sim --> CPU[CPU reference]
    Sim --> GPU[CUDA backend]
    CPU --> Grid[Spatial partitioning]
    GPU --> Grid
    CPU --> Host[Host particles]
    GPU --> Device[Device particles]
    Host --> GL[OpenGL renderer]
    Device -->|Host staging| Host
    Device -->|Mapped vertex buffer| GL
```

The simulation interface accepts ordinary C++ particle data and parameters. It owns its state, executes one fixed step per call, and exposes explicit state transfer. The renderer owns the GLFW context, shaders and vertex buffer. CUDA–OpenGL registration belongs at the application boundary and is scoped to the lifetime of the OpenGL buffer.

Each particle stores position, velocity, acceleration and positive mass. The model applies uniform gravitational acceleration and a softened point force, then semi-implicit Euler: update velocity, advance position with the new velocity, and project onto the box with restitution along crossing axes. A physical point force is divided by the particle's mass. Acceleration records the force calculation at the start of the most recent step. The initializer uses a fixed seed and a specified conversion from PRNG bits to floats.

The independent update is the baseline for layout and launch experiments. Interactions use a bounded repulsive force and a frozen view of positions so all particles see the same step. The CPU brute-force path is the small-system oracle. The spatial grid uses cells at least as wide as the interaction radius, so only the current cell and its 26 neighbors are needed. Parallel steps write only to their own output indices.

Particles and parameters use single precision. A fixed step makes experiments repeatable. Smaller steps help resolve stiff forces and wall crossings. The box response clamps overshoot and cannot resolve multiple impacts within a step.

## Development machine

| Component | Observed |
|---|---|
| OS | CachyOS Linux, kernel 7.3.1-1-cachyos |
| CPU and RAM | Ryzen 7 7700X, 16 logical CPUs, 30 GiB usable |
| GPU | GeForce RTX 3060, 12,288 MiB, compute capability 8.6 |
| Driver | NVIDIA 615.78.08 |
| Toolkit | CUDA 13.4.92 at /opt/cuda |
| Build | GCC 16.2.1, CMake 4.4.5, Ninja 1.13.2 |
| Graphics | NVIDIA OpenGL 4.6 over GLX on the RTX 3060 |

A C++20 CUDA probe built with GCC 16, targeted `sm_86`, and executed on the GPU. Use C++20 and default CUDA architecture 86, with `CMAKE_CUDA_ARCHITECTURES` available for other GPUs. CachyOS is the tested environment for Flux. NVIDIA lists its own validated distributions and compiler ranges in the [CUDA 13.4 Linux installation guide](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-installation-guide-linux/index.html).

## GPU storage

Packed AoS uses one 40-byte C++ record per particle. Aligned AoS gives each record a 16-byte alignment and a 48-byte stride. SoA uses ten contiguous arrays in a single CUDA allocation. Each lane accesses the same component as adjacent lanes at adjacent addresses. The pitch rounds the particle count up to a multiple of 32 floats so each component begins on a 128-byte boundary. The viewer uses a separate 16-byte vertex with three position components and a squared speed.

```mermaid
flowchart TB
    subgraph packed["Packed AoS · 40 bytes per record"]
        direction LR
        P0["Particle 0 · position | velocity | acceleration | mass"] --- P1["Particle 1 · same fields"]
    end
    subgraph aligned["Aligned AoS · 48 bytes per record"]
        direction LR
        A0["Particle 0 · 40 bytes of fields | 8 bytes padding"] --- A1["Particle 1 · same fields | padding"]
    end
    subgraph soa["SoA · component stride rounded to 32 floats"]
        direction LR
        S0["pos.x · x₀ x₁ x₂ … pad"] --- S1["pos.y · y₀ y₁ y₂ … pad"]
        S1 --- S2["pos.z · z₀ z₁ z₂ … pad"]
        S2 --- S3["6 velocity/acceleration arrays"]
        S3 --- S4["mass · m₀ m₁ m₂ … pad"]
    end
    subgraph vertex["OpenGL VBO · 16 bytes per vertex"]
        direction LR
        V0["Particle 0 · x | y | z | speed²"] --- V1["Particle 1 · same fields"]
    end
```

## Interaction pipeline

```mermaid
flowchart LR
    subgraph stream["One ordered CUDA stream"]
        direction LR
        Hist["Histogram cell counts"] --> Scan["Exclusive prefix sum"]
        Scan --> Scatter["Scatter by cell"]
        Scatter --> Search["Visit adjacent cells and filter by radius"]
        Search --> Update["Integrate into each thread's own particle"]
    end
    State["Particle state"] --> Hist
    State --> Scatter
    Update --> State
```

Each cell has an integer ID. The grid uses up to 128 cells per axis and clamps positions on or beyond the box edges. Its side length is based on the floor of box width divided by interaction radius. Multi-cell grids therefore have cells at least as wide as the radius. When the radius exceeds the box width, one cell covers the domain.

The histogram uses an atomic increment per particle. CUB scans the counts into offsets, where `offsets[c + 1] - offsets[c]` is the number of particles in cell `c`. Scatter atomically reserves a write slot in that cell. Counts are reused as per-cell cursors after the scan. Each slot is written once. The default CUDA grid scatters immutable positions into consecutive cell ranges. The indexed variant scatters particle IDs and reads position snapshots through them.

```mermaid
flowchart LR
    Offsets["Offsets · 0 | 3 | 3 | 5"] --> B0["Cell 0 · slots 0–2"]
    Offsets --> B1["Cell 1 · empty"]
    Offsets --> B2["Cell 2 · slots 3–4"]
    B0 --> Indexed["Indexed · 3 particle IDs → 3 position loads"]
    B0 --> Contiguous["Contiguous · 3 consecutive positions"]
```

The scan and scatter kernels finish in stream order before neighbor lookup. The neighbor stage reads the snapshot and writes only its own particle's state, avoiding races over positions while integration proceeds. Atomic scatter can change accumulation order across launches, so CUDA grid checks use tolerances.

For `N` particles, `C` cells, and `K` candidate pairs inspected across all particles, the grid uses `O(N + C + K)` time. At bounded density, `K` scales with `N`. At fixed volume, increasing particle count raises density, and a single crowded cell can produce quadratic work. CPU brute force uses `O(N²)` work and is capped at 4,096 particles. GPU scratch uses `12N` bytes for contiguous snapshot positions, or `16N` for indexed positions plus IDs, along with `8(C + 1)` bytes for counts and offsets and CUB's scan scratch. The particle state itself costs 40 or 48 bytes per particle, with up to 31 padded elements per SoA component.

## CUDA–OpenGL handoff

The GUI owns the GL context and VBO. A CUDA registration lives until the buffer is resized or retired. Map transfers use of the buffer to CUDA. CUDA obtains a fresh pointer, writes vertices, and unmaps on the same stream. After unmap, GL may draw the buffer. The graphics calls guarantee ordering across the APIs. The stream orders device operations within CUDA. In fused mode, independent particle updates and VBO writes happen in one kernel.

In staging mode, the simulation copies host-format particle state back over PCIe. The CPU packs positions and squared speeds and uploads a separate vertex array to OpenGL. The GL timer query in the frame benchmark is read synchronously for each sample, so the measured frame includes completed GPU drawing.
