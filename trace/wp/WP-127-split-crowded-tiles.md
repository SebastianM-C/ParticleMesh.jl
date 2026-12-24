+++
id = "WP-127"
status = "active"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-122"]
adds_dependencies = []
+++
# WP-127: crowded tiles over several workgroups, and a tile deposit without register spills

Split a tile that holds many particles over several workgroups, since one workgroup per tile keeps the card waiting where the electrons that ionization frees gather, and form a particle's values without the loads from the stack that slowed both flux kernels with partials. It works when the flux by tiles keeps the bits of the default on the CPU backend and agrees with it to roundoff on a GPU, also with a whole species in one tile, and whole trapped 2D and 3D steps, plain and with 4 partials, are timed against the default and against the tiles of WP-122.

Left: the timings on a GPU, whose CUDA tests and digests go with them (the pull request of this package).
