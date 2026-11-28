+++
id = "WP-094"
status = "active"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-065", "WP-067", "WP-079"]
adds_dependencies = []
+++
# WP-094: the grid, particle, pusher and shape studies of the trapped-beam case, reviewed

The drivers of the grid-resolution, particles-per-cell, element-type, pusher and particle-shape studies of WP-065's case (`scripts/resolution/`, `scripts/pushers/born_orbits.jl`) on `main`, with a report that holds their recorded runs, the standing choices they support (the grid, the particles per cell, Float32, Boris, the quadratic shape with the compensated gather) and what they leave open. It is done when an independent numerics review has checked the report's numbers against the run data and its conclusions against the numbers, each finding is answered in the report, and the report's table is the one its tool prints from the committed summary of the runs.
