"""
The methods of `CrossCode.LWFA` on Wakefields' cases: the Smilei namelists and PIConGPU decks of
the LWFA and ionization cases and the readers of their output (`lwfa.jl`, `picongpu.jl`,
`ionization.jl`).
"""
module CrossCodeWakefieldsExt

using CrossCode.LWFA
import CrossCode.LWFA: smilei_window_back, spectrum_region, smilei_laser, smilei_strip,
                       smilei_namelist, smilei_region_spectrum, summarize_smilei, picongpu_layout,
                       picongpu_window_back, picongpu_density, picongpu_parameters,
                       picongpu_param_files, picongpu_electrons, summarize_picongpu,
                       smilei_ion_laser, smilei_bins, smilei_ion_namelist, smilei_objectives,
                       pm_window_shifts, summarize_smilei_ion, picongpu_ion_lab,
                       picongpu_ion_param_files, picongpu_ion_3d!, picongpu_ion_arguments,
                       prepare_picongpu_ion, picongpu_ion_particles, summarize_picongpu_ion
using CrossCode: PIConGPUDeck
using CrossCode.PIConGPUDeck: reference_units
using Wakefields: Wakefields, read_case, parse_case, crosscode_layout as derived, ionization_layout as ion_derived, output_steps,
                  PM_FRONT_FREE, pm_window_back, running_envelope, envelope_halfwidth, spectrum_edges,
                  smooth_rise, electron_measures
using HDF5
using JSON

include("lwfa.jl")
include("picongpu.jl")
include("ionization.jl")

end
