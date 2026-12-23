# Test of the deposition study's table (scripts/deposition/README.md):
#   julia +1.13 --project=scripts scripts/deposition/test/runtests.jl
using Test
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
