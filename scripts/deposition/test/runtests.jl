# Tests of the deposition study's prototypes (scripts/deposition/README.md), on the CPU backend:
#   julia +1.13 --project=scripts scripts/deposition/test/runtests.jl
# They run check.jl's checks, one testset per element type: the study's sorts give the engine's
# arrays, segments and permutation bit for bit, every deposit variant holds discrete continuity
# and agrees with the engine's Reference deposit_flux! to roundoff (at N = 2 the 2D deposit, at
# N = 3 the 3D one by cells and by nearest-node bins), and the variants that claim the engine's
# bits or bits independent of the launch have them. Then the coloured tiles' passes (T-1303) and
# summary.jl's ratios on synthetic runs (T-1304). Last, the two prototypes of scripts/fast3d:
# WP-115's tile deposit (tiles.jl, T-1480) and WP-116's fixed-point deposit (fixed.jl, T-1490).
using Test
include(joinpath(@__DIR__, "..", "check.jl"))
VERBOSE[] = false

const IDS = Dict(Float32 => "T-1300", Float64 => "T-1301", Dual{Nothing,Float32,3} => "T-1302")

for (T, tol) in TOLERANCES
    label = T <: Dual ? "Dual{Float32,3}" : string(T)
    @testset "$(IDS[T]) the deposition study's sorts and deposits against the engine and continuity, $label, N = 2 and 3 [WP-096, A2, A4, A8]" begin
        checks = check_all(T, tol)
        @test length(checks) >= 70
        @test any(c -> occursin("engine Reference, by node bins", c[1]) && occursin("N = 3", c[1]), checks)
        for (name, value, bound) in checks
            @testset "$name" begin
                @test value <= bound
            end
        end
    end
end

@testset "T-1303 coloured tiles: the passes cover every tile once, and the tiles of one pass write disjoint nodes [WP-096, A4]" begin
    shape = PMC.Quadratic
    for N in (2, 3), st in (ntuple(_ -> PMC.Node(), N), ntuple(_ -> PMC.Center(), N)), S in (5, 8), m in (5, 6, 7, 13)
        r = map(x -> PMC.flux_reach(shape, x), st)
        S >= maximum(x -> x[2] - x[1], r) || continue                    # deposit_coloured! refuses a smaller S
        nt = ntuple(_ -> m, N)                                           # m tiles per axis, odd and even
        seen = Dict{NTuple{N,Int32},Int}()
        for (colour, range) in colour_passes(nt)
            tiles = [colour_tile(Tuple(I), colour) for I in CartesianIndices(range)]
            foreach(t -> seen[t] = get(seen, t, 0) + 1, tiles)
            # the nodes a tile writes on axis d: its cells (t - 1)S + 1 … tS widened by the flux's reach
            span(t, d) = ((t[d] - 1) * S + 1 + r[d][1]):(t[d] * S + r[d][2])
            disjoint = all(Iterators.product(tiles, tiles)) do (a, b)
                a == b || any(d -> isempty(intersect(span(a, d), span(b, d))), 1:N)
            end
            @test disjoint
        end
        @test sort(collect(keys(seen))) == sort(vec([Int32.(Tuple(I)) for I in CartesianIndices(nt)]))
        @test all(==(1), values(seen))
    end
end

include(joinpath(@__DIR__, "..", "summary.jl"))

@testset "T-1304 summary.jl: a claim is a/b of two rows of one run, min: the least of its rows, never rows of two runs [WP-096]" begin
    mktempdir() do root
        row(T, ms) = Dict("size" => "S", "cells" => [224, 64], "ppc" => [2, 2], "T" => T, "ms" => ms)
        runs = [("deposition-bench2d-cpu-20261117T010101",
                 [row("Float32", Dict("tiles S = 2" => 3.0, "tiles S = 4" => 1.5, "engine: patch + reduce" => 2.0)),
                  row("Dual{Float32,2}", Dict("tiles S = 2" => 8.0, "engine: patch + reduce" => 4.0, "patch, one component per launch" => 1.0))]),
                ("deposition-bench2d-cpu-20261128T010101",
                 [row("Float32", Dict("tiles S = 2" => 9.0))])]                 # no engine row: T2 is not formed across runs
        dirs = map(runs) do (name, rows)
            d = mkpath(joinpath(root, name))
            open(io -> JSON.print(io, Dict("gpu" => nothing, "cpu" => "a CPU", "threads" => 4, "rows" => rows)), joinpath(d, "bench2d.json"), "w")
            d
        end
        rs = ratios(reduce(vcat, map(load_runs, dirs)))
        t2 = filter(r -> r.id == "T2", rs)
        @test length(t2) == 2 && all(r -> run_date(r.run) == "2026-11-17", t2)
        @test only(r.ratio for r in t2 if r.T == "Float32") == 1.5 / 2.0          # the least of the tiles over the engine
        @test only(r.ratio for r in t2 if r.T == "Dual{Float32,2}") == 8.0 / 4.0
        @test only(r.ratio for r in rs if r.id == "C2") == 4.0 / 1.0
        @test only(r.ratio for r in rs if r.id == "T2b" && r.T == "Dual{Float32,2}") == 8.0 / 1.0     # the least patch, the prototype's
        @test isempty(filter(r -> r.id in ("C2e", "R", "K", "A3"), rs))
        table = compact(rs)
        @test occursin("| T2 | 2026-11-17 | a CPU, 4 threads | floats | 0.75 |", table)
        @test occursin("| T2 | 2026-11-17 | a CPU, 4 threads | duals | 2.0 |", table)
        @test !occursin("2026-11-28", table)
    end
end

module TileDeposit
include(joinpath(@__DIR__, "..", "..", "fast3d", "tiles.jl"))
end

@testset "T-1480 tile deposit prototype: within 100 eps of Reference, bitwise on rerun, by bin as per node [WP-115, A4]" begin
    cases = TileDeposit.check_cases()
    @test length(cases) == 9
    for c in cases
        @testset "$(c.name)" begin
            @test c.d < c.bound
            @test c.rerun
            @test c.as_per_node
        end
    end
end

module FixedDeposit
include(joinpath(@__DIR__, "..", "..", "fast3d", "fixed.jl"))
end

@testset "T-1490 fixed-point deposit prototype: within roundoff of Reference, its integer sums the same bits in any order [WP-116, A2, A4, A8]" begin
    cases = FixedDeposit.check_cases()
    @test length(cases) == 6
    @test any(c -> c.fullest > 32, cases)     # `bin_kernel!`'s second chunk of 32
    for c in cases
        @testset "$(c.name)" begin
            @test c.fast54 < 100 * eps(c.V)
            @test c.fixed < FixedDeposit.tolerance(c.V, c.L)
            @test c.bound
            @test c.as_bin
            @test c.rerun
            @test c.split
            @test c.stale
            @test c.dead
            @test c.permuted
        end
    end
end
