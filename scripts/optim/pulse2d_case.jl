# The 2D pulse-shape case of WP-087, which lives in Wakefields (lib/Wakefields/cases/pulse-2d.toml,
# built by lib/Wakefields/src/pulses.jl): WP-065's trapped-electron case with the plasma and the
# laser energy fixed and the pulse's shape free (the focus, the Legendre modes P₃ and P₄, the GDD
# and the TOD). The scripts that include this file get the case's names.
isdefined(@__MODULE__, :TCASE) || include(joinpath(@__DIR__, "trapped2d_case.jl"))
using Wakefields: PULSE_CASE, PCASE, PULSE_BOX, pulse_shape, focal_fwhm, pulse_na, pulse_a0, check_pulse_time, pulse_problem, pulse_state,
                  pulse_objective, launched_fraction, strehl, beam_quality
