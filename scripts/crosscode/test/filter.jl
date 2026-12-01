# The ParticleMesh driver under the matched binomial current filter (WP-038); the generators' part
# is CrossCode's test, the filtered Gauss check LinearModes'. Included by runtests.jl.
using Random: Xoshiro

# ParticleMesh's cross-code driver includes the electromagnetic module: a module of its own.
module PMFilter
include(joinpath(dirname(dirname(@__DIR__)), "em2d", "crosscode.jl"))
end

@testset "T-554 the ParticleMesh driver keeps the filtered Gauss law per mode, over all its steps [A2, A7, WP-038]" begin
    for name in ("landau-oblique-2d-filter1", "landau-oblique-2d-filter2")
        case = PMFilter.load_case(name)
        case["time"]["t_end"] = 1.2                      # 41 steps, outputs every 10: the last chunk is short
        sim = PMFilter.simulate(case, case["numerics"]["random_seed"]; ppc = (2, 2))
        @test sim.nsteps == 41 && sim.passes == case["numerics"]["filter_passes"]
        @test sim.gauss.t ≈ [0; 10:10:40; 41] .* sim.dt     # snapshots at t = 0, after each chunk and at the end
        results, _, _ = PMFilter.observe(case, sim)
        g = results["filtered_gauss"]
        @test g["passes"] == sim.passes && g["within_tolerance"] && g["measured"] < 1e-12
        @test all(>(1e-2), values(g["deviation_other_pass_counts"]))
        @test g["outputs"] == 6 && g["t"] ≈ 41 * sim.dt
        # a last snapshot that returns to the first ρ is skipped, and `t` is that of the output measured
        S = sim.gauss.snaps
        back = merge(sim, (; gauss = (; t = [sim.gauss.t; sim.gauss.t[end] + sim.dt], snaps = [S; [S[1]]])))
        gb = PMFilter.observe_filtered_gauss(case["observables"]["filtered_gauss"], back)
        @test gb["t"] ≈ g["t"] && gb["measured"] == g["measured"] && gb["outputs"] == 7
        # no change of ρ at all is a clear error, not a BoundsError
        flat = merge(sim, (; gauss = (; t = sim.gauss.t, snaps = fill(S[1], length(S)))))
        @test_throws ErrorException PMFilter.observe_filtered_gauss(case["observables"]["filtered_gauss"], flat)
    end
end
