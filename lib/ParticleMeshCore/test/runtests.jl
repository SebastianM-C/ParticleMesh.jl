using Test

include("setup.jl")          # ParticleMeshCore, the backend, the A8 matrix, tolerances, comparisons
include("helpers.jl")
include("digest.jl")
include("engine_cases.jl")
include("flux_cases.jl")
include("n1_digests.jl")
include("engine2d_cases.jl")
include("flux2d_cases.jl")
include("recorded_2d.jl")     # WP-037: the 2D Reference digests recorded on a commit (T-266, T-303)
include("spectral_cases.jl")
include("momenta_cases.jl")
include("engine3d_cases.jl")  # WP-042: the 3D grids, species, loads and digests of engine3d.jl and the thread-count workers
include("flux3d_cases.jl")    # WP-042: the 3D flux cases and digests of flux3d.jl, gpu.jl and the thread-count workers
include("recorded_3d.jl")     # WP-042: the solve digests at N = 1 and 2 and the 3D engine digests recorded on a commit (T-312, T-875)
include("workers.jl")         # the thread-count worker runs and the helpers that read them
include("groups.jl")          # the CI test groups (PM_TEST_GROUP)

# The suite's files in their order. CI runs them in the groups of groups.toml, in parallel jobs (groups.jl).
const TEST_FILES = [
    "transfers.jl",
    "particles.jl",
    "density_at.jl",    # T-520, T-521: where load_quiet! evaluates the density (#226)
    "allocations.jl",
    "determinism.jl",
    "engine.jl",
    "flux.jl",
    "engine2d.jl",
    "flux2d.jl",        # WP-020: T-300 to T-309, the flux deposition at N = 2
    "resort.jl",        # WP-041: T-850, T-851, the sort from the order of the last sort
    "bins.jl",          # WP-041: T-860 to T-864, nearest-node bins (after resort.jl, whose helpers it uses)
    "swap.jl",          # WP-041: T-920 to T-924, the gather into swapped spare arrays (after resort.jl, whose helpers it uses)
    "spectral.jl",      # WP-021: T-310 to T-316, the periodic solve
    "momenta.jl",       # WP-033: T-530 to T-536, T-538, the momentum distributions (after engine.jl, whose worker it reads)
    "engine3d.jl",      # WP-042: T-870 to T-875, the engine at N = 3 outside the flux deposition
    "flux3d.jl",        # WP-042: T-940 to T-945 and T-947 to T-949, the flux deposition at N = 3
    "flux_n.jl",        # WP-097: T-1310 to T-1315, T-1317 and T-1318, the one flux deposition over N (after flux2d.jl and flux3d.jl, whose helpers it uses)
    "fast_flux.jl",     # WP-106: T-1390, T-1391, the Fast flux leaves out the adds of exact zeros (after flux_n.jl, whose helpers it uses)
    "pullbacks.jl",     # WP-077: T-1060 to T-1064, the pullbacks of the transfers and the sort, and Enzyme through their rules; WP-080: T-1110, T-1111 at N = 3
    "transposes.jl",    # WP-069: T-980, deposit! as the transpose of gather! for every bins choice
    "flux_gather.jl",   # WP-071: T-1000 to T-1003, the flux gather, the transpose of deposit_flux!
    "input_checks.jl",  # T-340 to T-342, T-344, T-345: input checks, the Float32 draw, the Fast() fallback sort (#194, #195, #196, #201)
    "launch.jl",        # T-500, T-501: a fixed workgroupsize a kernel cannot take is refused by name (#297); T-502, the tuned one (#375)
    "switch.jl",        # WP-013: T-199, the GPU switch
    "gpu.jl",           # WP-013: the GPU testsets, or one line saying why they do not run
    "qa.jl",            # T-370, T-371: Aqua and JET
]
@testset "ParticleMeshCore" begin
    try
        include_test_files(@__MODULE__, @__DIR__, TEST_FILES)
    finally
        println("\nMeasured err/(eps(T)·scale) per test (compare with tolerances.toml):")
        for id in sort(collect(keys(MEASURED)))
            println("  ", id, ": ", join(("$k = $(round(v, sigdigits = 3))" for (k, v) in sort(collect(MEASURED[id]))), ", "))
        end
    end
end
