+++
id = "WP-110"
status = "done"
goals = ["A2", "A7", "A8"]
depends_on = ["WP-077", "WP-080", "WP-097"]
adds_dependencies = []
+++
# WP-110: one flux pullback over N

Replace the three per-N flux pullback kernels by one kernel over `N` built on the `Along` and `Across` parts of the one forward flux (WP-097). It works when the flux pullback's chain-rule tests against duals and Enzyme's reverse pass through the flux rule hold at `N = 1`, 2 and 3 in every element type, with the forward flux's digests unchanged.

Outcome: one kernel, `flux_pullback_kernel!` in `lib/ParticleMeshCore/src/pullbacks.jl`, contracts the adjoint once per term of each component (`flux_terms`) on all axes but one, so each derivative is a dot product; its tests are T-1062, T-1110, T-1430 to T-1432 and T-1066 on CUDA, and on one CPU thread it runs the 3D pullback in half the time of the per-N kernels and the 2D one 6 to 21 % faster.
