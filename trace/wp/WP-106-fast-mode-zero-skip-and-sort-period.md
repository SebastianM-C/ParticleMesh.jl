+++
id = "WP-106"
status = "done"
goals = ["A2", "A4"]
depends_on = ["WP-042", "WP-097"]
adds_dependencies = []
+++
# WP-106: Fast() without the adds of structural zeros, and with a sort period

Fast()'s atomic flux leaves out the adds of values that are zero by construction (a particle that crosses no node boundary of its stencil along an axis), and `EMNumerics(; sort_every)` sorts its species by cell every so many steps (#550). It works when the flux is the hand sum of all its values bit for bit on one thread, a run with the period is the run sorted by hand, Gauss's law holds, and the 3D step at one and eight particles per cell is timed on an RTX 5090 against Reference().
Outcome: T-1390 to T-1395, and the RTX 5090 timing in the pull request's description (`scripts/fast3d/fast3d.jl`): the skip makes the 3D Fast step 1.4 to 1.9 times faster, and with a sort every 5 steps Fast beats Reference at eight particles per cell too (1.2 times; 4.5 to 4.7 times at one per cell), which the prototype on the kernels before WP-097 did not reach (1.4 to 1.9 times slower than Reference there, cause not isolated).
