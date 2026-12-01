+++
id = "WP-115"
status = "active"
goals = ["A2", "A4"]
depends_on = ["WP-097", "WP-106"]
adds_dependencies = []
+++
# WP-115: Reference()'s flux patches summed per tile in shared memory

Sum the `Reference()` flux deposit's per-bin patches per tile of bins in a workgroup's shared memory, one partial per node and tile, and then per node over the tiles, each sum in a fixed order, so that the patches no longer go through DRAM (420 B per particle-step at eight particles per cell on an RTX 5090, about 2000 B at one, `scripts/fast3d/counters.jl`). It works when the deposit stays bitwise the same across reruns, thread counts and launch shapes, agrees with the per-bin path and with `Fast()` to roundoff, conserves charge, and the 3D step's deposit is timed on an RTX 5090 against both.
