+++
id = "WP-106"
status = "active"
goals = ["A2", "A4"]
depends_on = ["WP-042", "WP-097"]
adds_dependencies = []
+++
# WP-106: Fast() without the adds of structural zeros, and with a sort period

Fast()'s atomic flux leaves out the adds of values that are zero by construction (a particle that crosses no node boundary of its stencil along an axis), and `EMNumerics(; fast_sort)` sorts its species by cell every so many steps (#550). It works when the flux is the hand sum of all its values bit for bit on one thread, a run with the period is the run sorted by hand, Gauss's law holds, and the 3D step at one and eight particles per cell is timed on an RTX 5090 against Reference().

Left: the RTX 5090 timing of the step with the period and without the skip (`scripts/fast3d/fast3d.jl`).
