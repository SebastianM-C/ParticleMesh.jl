+++
id = "WP-119"
status = "active"
goals = ["A0", "A7"]
depends_on = ["WP-086", "WP-107"]
adds_dependencies = []
+++
# WP-119: the 3D reverse pass without a garbage collection for every tape

Release the tape and the adjoint buffers of the KernelAbstractions fork's reverse rule as soon as the reverse kernel that reads them is launched, and copy host checkpoints through pinned memory, so that a reverse pass that fills the GPU's memory no longer runs a full garbage collection to find room for its next tape. It works when the gradient of the trapped 3D case keeps its agreement with `Dual{Float32,4}`, and the reverse pass on the RTX 5090 is timed before and after, with its seconds in collections and in checkpoint copies.

Left: the release of the tape and the adjoint buffers belongs in the fork's reverse rule; so far it is an override in `scripts/enzyme/probes/reverse_memory.jl`. The host checkpoints are page-locked in the engine, and `reports/wp-119-reverse-memory.md` has the times of both.
