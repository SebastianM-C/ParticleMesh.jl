# The suite without its testsets: the setup and the problems, runs and digests the test files share,
# and the Reference digest families. runtests.jl includes it first, and so does the digest driver
# (scripts/digest/digest.jl), which prints every family on a chosen backend to compare two trees.

using Test

include("setup.jl")          # engine test setup, fd_scan, tolerances, case files
include(joinpath(CORE_TEST, "digest.jl"))   # `bits`, `fnv_digest`
include("em_helpers.jl")
using LinearModes: Observables, Theory   # the case files' observables and their linear theory
using .Observables: damping_from_peaks, growth_from_window
using .Theory: landau_root, two_stream_cold_growth, landau_rate_relativistic, weibel_cold_growth, weibel_dispersion
include("determinism_cases.jl")
include("yee_nd_cases.jl")     # WP-022: grids, random fields and digests of yee_nd.jl
include("em2d_cases.jl")       # WP-024: the 2D problems and digests of em2d.jl
include("antenna_cases.jl")    # WP-026: the antenna's runs and their analysis
include("filter_cases.jl")     # WP-029: the filtered runs of filter.jl
include("boundaries_cases.jl") # WP-027: the open boundary's runs and the layer's discrete theory
include("pml_cases.jl")        # WP-034: the PML's runs and its discrete theory
include("window_cases.jl")     # WP-028: the moving window's problems
include("pml_back_cases.jl")   # WP-034: the back-edge PML's problems and runs, after window_cases.jl
include("pml_current_cases.jl") # WP-105: the PML's current and its α at the outer face, after pml_back_cases.jl and boundaries_cases.jl
include("ionization_cases.jl") # WP-059: the field ionization's problems, after em2d_cases.jl
include("m4_cases.jl")         # WP-079: the M4 solver's discrete theory and the M4 step's digests, after yee_nd_cases.jl
include("em3d_cases.jl")       # WP-042: the 3D problems and digests of em3d_step.jl, after em2d_cases.jl and window_cases.jl
include("gather_cases.jl")     # WP-067, WP-076: the compensated gather's states and sampled modes, gather.jl's and em3d_gather.jl's
include("nd_features_cases.jl") # WP-093: the filtered and resorted 3D runs of nd_features.jl, after em3d_cases.jl

"""
The Reference digest families of this suite: each `f(; be)` returns tuples that end in a
`state_digest` (em_helpers.jl), one per run, which the tests hold across reruns and launch shapes.
The digest driver (scripts/digest/digest.jl) prints them all; T-1411 checks that every `*_digests`
function of the cases files is here.
"""
const DIGEST_FAMILIES = (determinism_digests, yee_nd_digests, em2d_digests, em2d_step_digests, filter_digests, open_step_digests,
                         pml_step_digests, window_digests, back_digests, ion_digests, m4_digests, em3d_step_digests, open3d_step_digests,
                         antenna3d_step_digests, window3d_step_digests, ion3d_digests, m4_3d_digests, zernike_digests, features3d_digests)
