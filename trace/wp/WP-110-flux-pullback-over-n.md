+++
id = "WP-110"
status = "active"
goals = ["A2", "A7", "A8"]
depends_on = ["WP-077", "WP-080", "WP-097"]
adds_dependencies = []
+++
# WP-110: one flux pullback over N

Replace the three per-N flux pullback kernels by one kernel over `N` built on the `Along` and `Across` parts of the one forward flux (WP-097). It works when the flux pullback's chain-rule tests against duals and Enzyme's reverse pass through the flux rule hold at `N = 1`, 2 and 3 in every element type, with the forward flux's digests unchanged.

Left: this pull request.
