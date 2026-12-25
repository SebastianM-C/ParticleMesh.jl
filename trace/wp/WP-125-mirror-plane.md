+++
id = "WP-125"
status = "active"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-026", "WP-059", "WP-084", "WP-087"]
adds_dependencies = []
+++
# WP-125: half the box for a pulse that is symmetric about a plane

Simulate only the half of a box on one side of the plane through the laser's axis and polarization, with a mirror plane there, so that a 3D run of a pulse without the wavefront modes odd across it takes about half the time and memory, gradients included. It works when the half box is the whole box to roundoff in fields, currents and particles in 2D and 3D, with every solver, filter, mode, ionization and the moving window, for Float32, Float64 and duals, when runs without the plane keep their bits, and when whole runs of the 3D pulse case, plain and with duals, are timed on a GPU against the whole box.

Left: the timings on a GPU.
