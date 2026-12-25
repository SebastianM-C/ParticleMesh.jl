+++
id = "WP-125"
status = "done"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-026", "WP-059", "WP-084", "WP-087"]
adds_dependencies = []
+++
# WP-125: half the box for a pulse that is symmetric about a plane

Simulate only the half of a box on one side of the plane through the laser's axis and polarization, with a mirror plane there, so that a 3D run of a pulse without the wavefront modes odd across it takes about half the time and memory, gradients included. It works when the half box is the whole box to roundoff in fields, currents and particles in 2D and 3D, with every solver, filter, mode, ionization and the moving window, for Float32, Float64 and duals, when runs without the plane keep their bits, and when whole runs of the 3D pulse case, plain and with duals, are timed on a GPU against the whole box.

Outcome: `:mirror` as the lower edge of a transverse axis, and `mirror=1` in `scripts/optim/pulse3d_opt.jl` for the nine of its fourteen parameters that keep the symmetry: T-1590 to T-1599. On an RTX PRO 6000 a whole run of the 3D pulse case is 1.61 to 1.62 times faster on half the box, 1.71 times with duals of four parameters, in half the memory; J moves by 0.01 to 0.05 % and the partials by at most 0.06 % (`reports/wp-125-mirror-plane-3d.md`).
