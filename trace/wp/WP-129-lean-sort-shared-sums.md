+++
id = "WP-129"
status = "done"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-106", "WP-116"]
adds_dependencies = []
+++
# WP-129: a sort that moves only what the push needs, and one set of current sums for all species

Let the step sort before its push, by the cell each particle is about to reach, so that it moves the alive particles without their old positions, and let all species of a state add into one set of integer sums that becomes the current once. It works when the particles and fields of a run do not depend on the sort, bit for bit, with a window, ionization, tiles and in reverse mode, when the shared sums have the bits of one species with all the particles, and when whole steps of the 3D pulse case are timed on a GPU against the step before.

Outcome: T-1630 to T-1638; whole runs of the 3D pulse case are 1.06 times faster on an RTX PRO 6000, plain and with 4 partials (`reports/wp-129-lean-sort.md`). One scale for all species has two costs: the bits stay independent of the sort only while the slots of all species together stay between the same two powers of two, and a species 10⁴ times lighter than the heaviest or more loses digits in Float32 (`EMNumerics`, `sort_every`).
