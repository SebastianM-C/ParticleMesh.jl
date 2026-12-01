# The suite without its testsets: the setup and the computations the test files share, and the
# Reference digest families. runtests.jl includes it first, and so does the digest driver
# (scripts/digest/digest.jl), which prints every family on a chosen backend to compare two trees.

using Test

include("setup.jl")          # ParticleMeshCore, the backend, the A8 matrix, tolerances, comparisons
include("helpers.jl")
include("digest.jl")
include("engine_cases.jl")
include("flux_cases.jl")
include("n1_cases.jl")
include("engine2d_cases.jl")
include("flux2d_cases.jl")
include("recorded_2d.jl")     # WP-037: the 2D Reference digests recorded on a commit (T-266, T-303)
include("spectral_cases.jl")
include("momenta_cases.jl")
include("engine3d_cases.jl")  # WP-042: the 3D grids, species, loads and digests of engine3d.jl
include("flux3d_cases.jl")    # WP-042: the 3D flux cases and digests of flux3d.jl and gpu.jl
include("recorded_3d.jl")     # WP-042: the solve digests at N = 1 and 2 and the 3D engine digests recorded on a commit (T-312, T-875)

"""
The Reference digest families of this suite: each `f(be)` returns lines `kind|type|case|launch
shape|digest` that the tests hold across reruns and launch shapes (and to recorded bits, where a
file records them). `CPU_DIGEST_FAMILIES` take no backend (they run on the suite's CPU `backend`).
The digest driver (scripts/digest/digest.jl) prints them all; T-1410 checks that every
`*_digests` function of the cases files is here.
"""
const DIGEST_FAMILIES = (thread_digests, flux_digests, engine2d_digests, flux2d_digests, momenta_digests, engine3d_digests, flux3d_digests)
const CPU_DIGEST_FAMILIES = (n1_digests, spectral_digests)
