# Tests of the cross-code scripts: julia +1.13 --project=scripts scripts/crosscode/test/runtests.jl
# The generators and readers are tested with CrossCode (lib/CrossCode/test), the theory and the
# fits with LinearModes (lib/LinearModes/test); these are the tests of what scripts/crosscode adds:
# the container recipes, the ParticleMesh column, the analysis of finished runs, the post hoc
# checks, the resolution scans and the committed records.
using Test
using HDF5
using TOML
using SHA: sha256

const CC = dirname(@__DIR__)
using CrossCode: SmileiDeck, SmileiRead, PIConGPUDeck, PIConGPURead
using .SmileiDeck, .SmileiRead
using LinearModes: Theory, Observables, Ensemble
using .Theory, .Observables, .Ensemble
using RunManifests
using Random: Xoshiro, randn, rand
using Statistics: mean, std, var

@testset "T-013 container recipe is pinned [WP-003]" begin
    recipe = read(joinpath(CC, "containers", "smilei.Containerfile"), String)
    froms = [l for l in split(recipe, '\n') if startswith(strip(l), "FROM")]
    @test !isempty(froms)
    @test all(l -> occursin(r"@sha256:[0-9a-f]{64}\b", l), froms)
    tag = match(r"ARG SMILEI_TAG=(\S+)", recipe)
    commit = match(r"ARG SMILEI_COMMIT=(\S+)", recipe)
    @test tag !== nothing && occursin(r"^v\d+(\.\d+)*$", tag.captures[1])
    @test commit !== nothing && occursin(r"^[0-9a-f]{40}$", commit.captures[1])
    # fetched at the tag and checked against the commit; no branch names
    @test occursin("--branch \"\${SMILEI_TAG}\"", recipe)
    @test occursin("rev-parse HEAD)\" = \"\${SMILEI_COMMIT}\"", recipe)
    @test !occursin(r"\b(master|main|develop)\b", recipe)
end

@testset "T-253 the PIConGPU recipe is pinned [A6, WP-017]" begin
    recipe = read(joinpath(CC, "containers", "picongpu.Containerfile"), String)
    froms = [l for l in split(recipe, '\n') if startswith(strip(l), "FROM")]
    @test !isempty(froms)
    @test all(l -> occursin(r"@sha256:[0-9a-f]{64}\b", l), froms)
    # every source fetched by git is cloned at a tag and checked against a full commit id
    for name in ("PICONGPU", "OPENPMD")
        tag = match(Regex("ARG $(name)_TAG=(\\S+)"), recipe)
        commit = match(Regex("ARG $(name)_COMMIT=(\\S+)"), recipe)
        @test tag !== nothing && occursin(r"^v?\d+(\.\d+)+$", tag.captures[1])
        @test commit !== nothing && occursin(r"^[0-9a-f]{40}$", commit.captures[1])
        @test occursin("--branch \"\${$(name)_TAG}\"", recipe)
        @test occursin("rev-parse HEAD)\" = \"\${$(name)_COMMIT}\"", recipe)
    end
    @test count("git clone", recipe) == 2
    @test !occursin(r"\b(master|main|develop)\b", recipe)
    # the CUDA series is fixed and checked against the installed nvcc
    series = match(r"ARG CUDA_SERIES=(\d+)-(\d+)\n", recipe)
    release = match(r"ARG CUDA_RELEASE=(\d+)\.(\d+)\n", recipe)
    @test series !== nothing && release !== nothing && series.captures == release.captures
    @test occursin("grep -q \"release \${CUDA_RELEASE}\"", recipe)
    @test isfile(joinpath(CC, "containers", "picongpu", "pm-versions.sh"))
end

# WP-012: seed ensembles, the ParticleMesh column through the case files, analysis repairs.

# The ParticleMesh column (scripts/em1d/crosscode.jl, through the electromagnetic module), in a
# module of its own so that its includes of the cross-code modules do not clash with the ones above.
module PMCross
include(joinpath(dirname(dirname(@__DIR__)), "em1d", "crosscode.jl"))
end

bits(x) = reinterpret(UInt64, Array(x))

@testset "T-182 a seed means one ParticleMesh load and one set of observables [A4, WP-012]" begin
    case = PMCross.load_case("landau")
    small = deepcopy(case)                             # the case at 64 particles per cell and 2/ω₀
    small["species"][1]["particles_per_cell"] = 64
    small["time"]["t_end"] = 2.0
    s1, s2 = PMCross.case_seeds(case)[1:2]
    a = only(PMCross.build(small; seed = s1)[1].species)
    b = only(PMCross.build(small; seed = s1)[1].species)
    c = only(PMCross.build(small; seed = s2)[1].species)
    @test Array(a.count) == Array(b.count) == [64 * 64]
    @test Array(a.cell[1]) == Array(b.cell[1])
    @test bits(a.offset[1]) == bits(b.offset[1]) && bits(a.w) == bits(b.w)
    @test all(d -> bits(a.u[d]) == bits(b.u[d]), 1:3)
    # another seed: the same lattice positions and weights (seed-independent), other velocities;
    # the module draws the thermal spread along x only for these edge cases, so u_y = u_z = 0
    @test Array(a.cell[1]) == Array(c.cell[1]) && bits(a.offset[1]) == bits(c.offset[1]) && bits(a.w) == bits(c.w)
    ua, uc = Array(a.u[1]), Array(c.u[1])
    @test count(ua .!= uc) == length(ua)
    @test abs(std(uc) / std(ua) - 1) < 0.05            # both Maxwellian at v_th, 4096 draws
    @test all(d -> all(iszero, Array(c.u[d])), 2:3)
    # the default seed of a seeded case is its first one
    @test bits(only(PMCross.build(small)[1].species).u[1]) == bits(a.u[1])
    # rerun through the run path: bitwise identical series and identical observables; another seed differs
    r1 = PMCross.simulate(small; seed = s1)
    r2 = PMCross.simulate(small; seed = s1)
    r3 = PMCross.simulate(small; seed = s2)
    @test bits(r1.U) == bits(r2.U)
    @test reinterpret(UInt64, r1.C) == reinterpret(UInt64, r2.C)
    @test isequal(PMCross.observe(small, r1.tU, r1.U, r1.tC, abs2.(r1.C))[2], PMCross.observe(small, r2.tU, r2.U, r2.tC, abs2.(r2.C))[2])
    @test bits(r3.U) != bits(r1.U)
    @test length(r1.tC) == length(1:small["diagnostics"]["fields_every"]:r1.nsteps)
end

@testset "T-188 the ParticleMesh mode fit runs on the field cadence [A5, WP-012]" begin
    # two-stream dumps fields every 32 steps and scalars every 4: each fit must use its own times
    ts = PMCross.load_case("two-stream")
    small = deepcopy(ts)
    for s in small["species"]
        s["mobile"] && (s["particles_per_cell"] = 100)
    end
    sim = PMCross.simulate(small)
    @test length(sim.tC) == length(sim.C) && length(sim.tU) == length(sim.U)
    @test sim.tC[2] - sim.tC[1] ≈ 32 * small["time"]["dt"] rtol = 1e-12
    @test_throws ErrorException PMCross.observe(small, sim.tU, sim.U, sim.tU, abs2.(sim.C))
    r, res = PMCross.observe(small, sim.tU, sim.U, sim.tC, abs2.(sim.C))
    @test res["measured_from_mode_points"] >= 5
    @test res["measured_from_mode"] ≈ res["measured"] rtol = 0.05     # two estimates of one growth rate
end

@testset "T-1501 a run of the 1D driver: its directory holds the case, the manifest, the series and each figure with its numbers [A5, WP-092]" begin
    mktempdir() do top
        src = TOML.parsefile(PMCross.load_case("two-stream")["_path"])
        for s in src["species"]
            s["mobile"] && (s["particles_per_cell"] = 100)
        end
        file = joinpath(top, "small.toml")
        open(io -> TOML.print(io, src), file, "w")
        dir = cd(() -> PMCross.run_case("small.toml"; dir = joinpath(top, "run")), top)           # a path, here a relative one
        @test dir == joinpath(top, "run") && read(joinpath(dir, "case.toml")) == read(file)
        m = read_manifest(dir)
        @test m["script"] == joinpath("scripts", "em1d", "crosscode.jl") && m["parameters"]["case"] == "two-stream"
        @test PMCross.JSON.parsefile(joinpath(dir, "series.json"))["t"][1] == 0
        plots = joinpath(dir, "plots")
        @test sort(readdir(plots)) == sort([n * e for n in ("field-energy", "mode-amplitude", "energy-conservation") for e in (".json", ".png")])
        # two pixels per unit of the 800 × 500 figure; a PNG holds its width and height, big-endian, from byte 17
        @test ntoh.(reinterpret(UInt32, read(joinpath(plots, "field-energy.png"))[17:24])) == [1600, 1000]
        @test PMCross.JSON.parsefile(joinpath(plots, "field-energy.json"))["measured"] == PMCross.JSON.parsefile(joinpath(dir, "observables.json"))["measured"]
        d = joinpath(top, "a", "b")                    # `save_plot` makes the directory and returns the PNG's path
        @test PMCross.save_plot(d, "f", PMCross.Figure(size = (100, 50)), Dict("x" => 1)) == joinpath(d, "f.png")
        @test PMCross.JSON.parsefile(joinpath(d, "f.json")) == Dict("x" => 1)
    end
end

# ---------------------------------------------------------------------------------------------
# WP-019: case schema 2, the 2D Smilei generator and reader, the 2D theory and the 2D mode fit.
# ---------------------------------------------------------------------------------------------

using SHA: sha256

include(joinpath(@__DIR__, "seeds.jl"))
include(joinpath(@__DIR__, "convergence.jl"))
include(joinpath(@__DIR__, "gpu.jl"))
include(joinpath(@__DIR__, "filter.jl"))

include(joinpath(@__DIR__, "pm_ensemble.jl"))
include(joinpath(@__DIR__, "lowdisp.jl"))
