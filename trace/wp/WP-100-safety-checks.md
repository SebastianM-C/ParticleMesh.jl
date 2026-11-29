+++
id = "WP-100"
status = "done"
goals = ["A2", "A4", "A7", "A10"]
depends_on = ["WP-041", "WP-063", "WP-071", "WP-097"]
adds_dependencies = []
+++
# WP-100: switchable safety checks

The preconditions that the engine's and the module's kernels already read the data for (a sorted segment in the Reference current, a particle within one cell of its old cell, the resort's reach, an ionization rate law within its maximum) are flagged on the device and read on the host after a run or after every step, and the problem's host-side inputs (the recorder's box, a laser's place, edge and aperture) are checked when a state is built. It works when each check catches a broken precondition in a test, a run within them keeps its bits with the checks on and off, and the step costs the same within the timing's noise.

Outcome: the flags are `ParticleMeshCore.PRECONDITIONS` and `EMNumerics(; checks = :run | :step | :off)`, tested in T-1350 to T-1358; a broken resort also leaves an unsorted segment, which the Reference current flags in the same step.
