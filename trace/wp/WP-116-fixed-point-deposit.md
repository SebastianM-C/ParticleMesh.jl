+++
id = "WP-116"
status = "active"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-097", "WP-106", "WP-115"]
adds_dependencies = []
+++
# WP-116: a deterministic flux deposit by integer atomics, without patches and without a sort every step

Add every particle's flux values to the nodes as 64-bit integers with relaxed atomics, on a power-of-two scale that a bound over the particles keeps from overflowing, so that the sums have the same bits in any order of the particles, and neither per-bin patches nor a sort in every step is needed. It works when the deposit is bitwise the same across reruns, launch shapes, stale sorts and particle orders, agrees with the per-bin `Reference()` to roundoff for Float32, Float64 and duals, and the whole 2D and 3D steps with it are timed on a GPU against both modes.

Left: the prototype and its measurements are in `scripts/fast3d/fixed.jl` and `reports/wp-116-fixed-point-deposit.md`; whether the engine takes it, and under which mode's name (A4 describes the reference mode as sort-based), is the owner's decision.
