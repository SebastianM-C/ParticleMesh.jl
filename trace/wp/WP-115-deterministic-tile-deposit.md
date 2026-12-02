+++
id = "WP-115"
status = "done"
goals = ["A2", "A4"]
depends_on = ["WP-097", "WP-106"]
adds_dependencies = []
+++
# WP-115: Reference()'s flux patches summed per tile in shared memory

Sum the `Reference()` flux deposit's per-bin patches per tile of bins in a workgroup's shared memory, one partial per node and tile, and then per node over the tiles, each sum in a fixed order, so that the patches no longer go through DRAM (420 B per particle-step at eight particles per cell on an RTX 5090, about 2000 B at one, `scripts/fast3d/counters.jl`). It works when the deposit stays bitwise the same across reruns, thread counts and launch shapes, agrees with the per-bin path and with `Fast()` to roundoff, conserves charge, and the 3D step's deposit is timed on an RTX 5090 against both. Outcome: a prototype (`scripts/fast3d/tiles.jl`), bitwise on rerun and within 3.4 eps of Reference, took 0.69 of Reference's deposit time at one particle per cell in Float32 on an RTX 5090, the same at eight, and more in Float64, where its shared memory doubles. Its occupancy, limited by that shared memory, slows the particle loop, so it was not moved into the engine (`reports/wp-115-tile-deposit.md`).
