"""
    Wakefields

The laser-wakefield user layer of ParticleMesh (WP-092), on top of `ParticleMeshElectromagnetic`.
The engine and the module work in normalized units with the laser frequency ω₀ as reference (A1);
this package holds what is not normalized and what every LWFA study needs around a run.

It holds the unit layer of the field ionization: the ionization energies of an element
(Mendeleev.jl's table) and their conversion to the normalized numbers of the module's
`ADKLevel` and `TongLinLevel` for a laser of a given vacuum wavelength ([`adk_level`](@ref),
[`tong_lin_level`](@ref), with [`adk_numbers`](@ref) and [`tong_lin_numbers`](@ref) under them),
and what a run's manifest keeps of that data ([`atomic_record`](@ref)).

A case is one value, an [`LWFACase`](@ref), read from a versioned TOML file ([`read_case`](@ref);
the package's own are under `cases/`, [`case_file`](@ref)), and built into the module's
`EMProblem` and `EMNumerics` by their methods for a case.

The package holds the 2D optimization cases of WP-064 and WP-065: their files (`BORN_CASE`,
`TRAPPED_CASE`, and as flat named tuples `BCASE`, `TCASE`), their problems and numerics ([`born_problem`](@ref),
[`trapped_problem`](@ref)), the fixed laser energy ([`pulse_energy`](@ref),
[`a0_for_energy`](@ref)), and their objectives and tables ([`born_energy`](@ref),
[`trapped_energy`](@ref), [`born_summary`](@ref), [`trapped_summary`](@ref)), and WP-084's 3D
trapped case (`TRAPPED_3D_CASE`, [`trapped3d_problem`](@ref), [`trapped3d_numerics`](@ref),
[`trapped3d_start`](@ref), the round pulse's energy [`pulse_energy3`](@ref) and its objective
[`trapped_energy3`](@ref)), and the pulse-shape cases of WP-087 on both (`PULSE_CASE`,
`PULSE_3D_CASE`, [`pulse_problem`](@ref), [`pulse3_problem`](@ref) and their objectives). The published beam
metric √Q·E/ΔE of the same electrons is [`beam_quality`](@ref) (WP-118).

It holds the two earlier 2D cases without a dopant: WP-045's (`WAKE_CASE`, [`wake_problem`](@ref)),
whose objective is the wake's amplitude, read at one time ([`wake_amplitude`](@ref)) or over a
slab of the plasma at any time ([`slab_amplitude`](@ref), WP-051, with the 1D cold-fluid wake
[`wake1d`](@ref) it is compared with), and WP-052's (`WITNESS_CASE`, [`witness_problem`](@ref)),
whose objective is the energy gain of a witness bunch at a fixed laser energy
([`witness_gain`](@ref), [`gain_at_centers`](@ref)).

For the cases also run in Smilei and PIConGPU, it holds the numbers every part of their
comparison derives from a case ([`crosscode_layout`](@ref), [`ionization_layout`](@ref)) and the
read-outs of a ParticleMesh state in their common format ([`pm_output`](@ref),
[`pm_ion_output`](@ref), [`electron_measures`](@ref)); the other codes' decks and readers stay
in `scripts/lwfa`.

The package uses only names that `ParticleMeshElectromagnetic` makes public, and adds no method to
another package's function for another package's types.
"""
module Wakefields

using TOML: TOML
using SpecialFunctions: gamma
using Mendeleev: Mendeleev, chem_elements
using Unitful: @u_str, ustrip
using ForwardDiff: ForwardDiff
using KernelAbstractions: CPU
using ParticleMeshCore
using ParticleMeshCore: ALIVE
using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: level_as, ionization_frame, witness_frame, zernike_odd
using ParticleMeshElectromagnetic.PulseShapes: radial_node, zernike

export FINE_STRUCTURE, ELECTRON_REST_ENERGY_EV, HC_EV_M
export ionization_energies, ionization_energy, nuclear_charge, atomic_record, photon_energy, field_unit_au
export adk_numbers, adk_level, tong_lin_alpha, tong_lin_numbers, tong_lin_level
export LWFACase, read_case, case_file
export born_problem, born_numerics, born_start, born_state, born_energy, born_objective, born_summary
export beam_quality, spectrum_quality
public QUALITY_RESOLUTION, FWHM_OVER_EQUIVALENT, slot_counted, counted_electrons
export smooth_rise, back_band_end, plasma_peak_energy, plasma_fast_weight, plasma_fast_energy
export pulse_energy, a0_for_energy, trapped_point, trapped_capacity
export trapped_problem, trapped_state, trapped_parts, trapped_energy, trapped_objective, trapped_summary
export pulse_energy3, a0_for_energy3, trapped3d_capacity, trapped3d_problem, trapped3d_numerics, trapped3d_start, trapped_parts3, trapped_energy3
public BORN_CASE, TRAPPED_CASE, case_with, parse_case, upgrade_case, crosscode_grid, case_levels, case_gather, CASE_LAWS, CASE_GATHERS
public TONG_LIN, BCASE, TCASE, TRAPPED_BOX, budget, start_of, run_to_end, check_fade, check_rise, check_from
public slot_energy, slot_trapped, species_trapped, TRAPPED_3D_CASE, budget3
export pulse_shape, pulse_a0, pulse_problem, pulse_state, pulse_objective, pulse3_shape, pulse3_a0, pulse3_problem, pulse3_start, pulse3_state, pulse3_objective
public PULSE_CASE, PULSE_3D_CASE, PCASE, PULSE_BOX, PCASE3, PULSE3_BOX, PULSE3_MODE_BOUND, PULSE3_BALANCE, pulse_na, pulse3_na, pulse3_nparams, pulse3_even, pulse3_unit
export wake_problem, wake_amplitude, slab_amplitude, wake1d, wake1d_dispersive
export witness_problem, witness_state, witness_gain, gain_at_centers
public WAKE_CASE, WAKE_BOX, wake_state, axis_Ex, wake_observe, SlabWindow, SLAB_WINDOWS, WAKE_CONVERGED, golden_max
public WITNESS_CASE, WITNESS_BOX, lattice_x
export crosscode_layout, ionization_layout, pm_output, pm_ion_output, electron_measures
public output_steps, PM_FRONT_FREE, pm_window_back, running_envelope, envelope_halfwidth, spectrum_edges, pm_spectrum, ekin_histogram, pm_particles
public focal_fwhm, focal_fwhm3, spherical_balance, check_pulse_time, check_pulse3_time, pulse3_ahead, PULSE3_TAIL, BoundedEnvelope, launched_fraction, launched_share3, strehl, strehl3

include("atomic.jl")
include("case.jl")
include("cases2d.jl")
include("cases3d.jl")
include("pulses.jl")
include("readouts.jl")
include("wake.jl")
include("slab.jl")
include("witness.jl")
include("quality.jl")

end
