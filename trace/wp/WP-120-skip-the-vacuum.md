+++
id = "WP-120"
status = "active"
goals = ["A2", "A3", "A4", "A7"]
depends_on = ["WP-028", "WP-074"]
adds_dependencies = []
+++
# WP-120: no particles for the plasma profile's vacuum

The moving window's loader, at the start and in every refill, leaves the slots of the profile's vacuum free, where a particle's weight is zero with all its derivatives and it would be pushed and deposited for nothing. It works when the other particles are those of the static quiet start bit for bit, when a laser-driven run gives the same fields with the vacuum's particles put back by hand, and when the trapped cases' objective and gradient do not change while their steps get faster.

Left: the timing of the trapped 3D case on a GPU, before and after.
