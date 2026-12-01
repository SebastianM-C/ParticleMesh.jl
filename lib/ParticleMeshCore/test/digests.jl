# WP-108: the engine's digest families and the digest driver (scripts/digest/digest.jl), T-1410. The
# driver prints every family of cases.jl's `DIGEST_FAMILIES` and `CPU_DIGEST_FAMILIES`, so a family
# left out of the lists is a family no comparison between two trees sees.

@testset "T-1410 every digest family of the engine's cases files is in DIGEST_FAMILIES or CPU_DIGEST_FAMILIES once [A4, WP-108]" begin
    fams = (DIGEST_FAMILIES..., CPU_DIGEST_FAMILIES...)
    @test allunique(fams)
    @test Set(filter(f -> endswith(string(nameof(f)), "_digests"), collect(fams))) == Set(cases_digest_functions(@__MODULE__, @__DIR__))
    @test all(f -> hasmethod(f, Tuple{typeof(CPU())}), DIGEST_FAMILIES)
    @test all(f -> hasmethod(f, Tuple{}), CPU_DIGEST_FAMILIES)
end
