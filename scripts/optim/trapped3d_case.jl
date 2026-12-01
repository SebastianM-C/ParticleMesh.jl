# The trapped-beam case of WP-065 in 3D (WP-084), which lives in Wakefields
# (lib/Wakefields/cases/trapped-3d.toml, built by lib/Wakefields/src/cases3d.jl): WP-064's
# ionization-injection case at a fixed laser energy, with the first bucket's trapped electrons as
# the objective J, on a 3D box. The scripts that include this file get the case's names and the
# packages they use with it.
isdefined(@__MODULE__, :TCASE) || include(joinpath(@__DIR__, "trapped2d_case.jl"))
using ParticleMeshElectromagnetic: CompensatedGather, Yee, ionization_electrons
using ParticleMeshElectromagnetic.ParticleMeshCore: cellsize
using Wakefields: TRAPPED_3D_CASE, pulse_energy3, budget3, a0_for_energy3, trapped3d_capacity, trapped3d_problem, trapped3d_numerics,
                  trapped3d_start, trapped_parts3, trapped_energy3
