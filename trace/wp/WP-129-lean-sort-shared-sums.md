+++
id = "WP-129"
status = "active"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-106", "WP-116"]
adds_dependencies = []
+++
# WP-129: a sort that moves only what the push needs, and one set of current sums for all species

Let the step sort before its push, by the cell each particle is about to reach, so that it moves the alive particles without their old positions, and let all species of a state add into one set of integer sums that becomes the current once. It works when the particles and fields of a run do not depend on the sort, bit for bit, with a window, ionization, tiles and in reverse mode, when the shared sums have the bits of one species with all the particles, and when whole steps of the 3D pulse case are timed on a GPU against the step before.

Left: the digests and tests on CUDA, and the timing of whole 3D steps, plain and with 4 partials, against `main`.
