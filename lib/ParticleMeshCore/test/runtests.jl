include("cases.jl")          # the setup, the shared computations and the digest families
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
    "mirror.jl",        # WP-125: T-1590 to T-1592, the mirror plane of an axis (after flux2d.jl, whose helpers it uses)
    "resort.jl",        # WP-041: T-850, T-851, the sort from the order of the last sort
    "bins.jl",          # WP-041: T-860 to T-864, nearest-node bins (after resort.jl, whose helpers it uses)
    "swap.jl",          # WP-041: T-920 to T-924, the gather into swapped spare arrays (after resort.jl, whose helpers it uses)
    "spectral.jl",      # WP-021: T-310 to T-316, the periodic solve
    "momenta.jl",       # WP-033: T-530 to T-536, T-538, the momentum distributions
    "engine3d.jl",      # WP-042: T-870 to T-875, the engine at N = 3 outside the flux deposition
    "flux3d.jl",        # WP-042: T-940 to T-945 and T-947 to T-949, the flux deposition at N = 3
    "flux_n.jl",        # WP-097: T-1310, T-1313 to T-1315, T-1317 and T-1318, the one flux deposition over N, and WP-127: T-1610, the frame of its weights (after flux2d.jl and flux3d.jl, whose helpers it uses)
    "integer_sums.jl",  # WP-116: T-1494 to T-1499, the integer sums of the Reference flux (after flux_n.jl, whose helpers it uses)
    "flux_tiles.jl",    # WP-122, WP-127: T-1560 to T-1564, T-1611, T-1612, T-1614 and T-1615, the Reference flux tile by tile (after integer_sums.jl, whose helpers it uses)
    "fast_flux.jl",     # WP-106, WP-116: T-1390, T-1391, the adds the flux kernel leaves out (after flux_n.jl, whose helpers it uses)
    "checks.jl",        # WP-100, WP-116: T-1350 to T-1353 and T-1491, the precondition flags (after flux_n.jl, whose helpers it uses)
    "pullbacks.jl",     # WP-077: T-1060 to T-1064, the pullbacks of the transfers and the sort, and Enzyme through their rules; WP-080: T-1110, T-1111 at N = 3; WP-110: T-1430 to T-1432, the one flux pullback over N; WP-132: T-1662, Enzyme through the gather at one particle
    "transposes.jl",    # WP-069: T-980, deposit! as the transpose of gather! for every bins choice
    "flux_gather.jl",   # WP-071: T-1000 to T-1003, the flux gather, the transpose of deposit_flux!
    "input_checks.jl",  # T-340 to T-342, T-344, T-345: input checks, the Float32 draw, the Fast() fallback sort (#194, #195, #196, #201)
    "launch.jl",        # T-500, T-501: a fixed workgroupsize a kernel cannot take is refused by name (#297); T-502, the tuned one (#375); T-1420, the N = 1 methods hand it on (WP-109)
    "switch.jl",        # WP-013: T-199, the GPU switch
    "gpu.jl",           # WP-013: the GPU testsets, or one line saying why they do not run
    "digests.jl",       # WP-108: T-1410, the digest families the driver prints (scripts/digest/digest.jl)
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
