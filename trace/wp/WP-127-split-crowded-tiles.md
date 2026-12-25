+++
id = "WP-127"
status = "done"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-122"]
adds_dependencies = []
+++
# WP-127: crowded tiles over several workgroups, and a tile deposit without register spills

Split a tile that holds many particles over several workgroups, since one workgroup per tile keeps the card waiting where the electrons that ionization frees gather, and form a particle's values without the loads from the stack that slowed both flux kernels with partials. It works when the flux by tiles keeps the bits of the default on the CPU backend and agrees with it to roundoff on a GPU, also with a whole species in one tile, and whole trapped 2D and 3D steps, plain and with 4 partials, are timed against the default and against the tiles of WP-122.

Outcome: a workgroup takes at most 512 slots, half of them from one tile, and lists its live particles: T-1610 to T-1615. On an RTX PRO 6000 whole trapped steps with tiles are 1.07 to 1.35 times faster than before, and tiles no longer lose in the small 2D case; on an RTX 4080 SUPER they are 1.06 to 1.13 times faster than the default (`reports/wp-127-crowded-tiles.md`).
