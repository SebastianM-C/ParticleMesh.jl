# The 3D pulse-shape case of WP-087, which lives in Wakefields (lib/Wakefields/cases/pulse-3d.toml,
# built by lib/Wakefields/src/pulses.jl): the 3D trapped-beam case (trapped3d_case.jl, WP-084) with
# the plasma and the laser energy fixed and the pulse's shape free (the focus, eleven Zernike modes,
# the GDD and the TOD). The scripts that include this file get the case's names and the packages
# they use with it.
isdefined(@__MODULE__, :budget3) || include(joinpath(@__DIR__, "trapped3d_case.jl"))
using ParticleMeshElectromagnetic: tabulate, launched_energy
using ParticleMeshElectromagnetic.PulseShapes: radial_node, zernike
using Wakefields: Wakefields, PULSE_3D_CASE, PCASE3, PULSE3_MODE_BOUND, PULSE3_BOX, pulse3_nparams, pulse3_shape, spherical_balance, PULSE3_BALANCE,
                  focal_fwhm3, pulse3_na, pulse3_unit, pulse3_a0, check_pulse3_time, pulse3_ahead, PULSE3_TAIL, pulse3_problem, pulse3_start, pulse3_state,
                  pulse3_objective, launched_share3, strehl3, pulse3_even
