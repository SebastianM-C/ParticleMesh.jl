+++
id = "WP-116"
status = "done"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-097", "WP-106", "WP-115"]
adds_dependencies = []
+++
# WP-116: a deterministic flux deposit by integer atomics, without patches and without a sort every step

Add every particle's flux values to the nodes as 64-bit integers with relaxed atomics, on a power-of-two scale that a bound over the particles keeps from overflowing, so that the sums have the same bits in any order of the particles, and neither per-bin patches nor a sort in every step is needed. It works when the deposit is bitwise the same across reruns, launch shapes, stale sorts and particle orders, agrees with the per-bin `Reference()` to roundoff for Float32, Float64 and duals, and the whole 2D and 3D steps with it are timed on a GPU against both modes.

Outcome: the engine's `Reference()` flux deposit, in place of the per-bin patches, and a step that sorts one time in four in both modes (`sort_every`): T-1310, T-1393, T-1492 and T-1494 to T-1499; the prototype's measurements and the engine's are in `reports/wp-116-fixed-point-deposit.md`.
