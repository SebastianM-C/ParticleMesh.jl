# Tests of WP-104's analysis of long-horizon gradients: horizon2d_report.jl on synthetic batches.
# Included by scripts/optim/test/runtests.jl; on its own:
#   julia +1.13 --project=scripts -e 'using Test; include("scripts/optim/test/horizon2d.jl")'
module Horizon2DTest
using Test
using JSON
include(joinpath(@__DIR__, "..", "horizon2d.jl"))
include(joinpath(@__DIR__, "..", "horizon2d_report.jl"))

"A dual run's row with the tangent fields the analysis reads, for one direction `name`."
row(name, t, J, dJ) = Dict{String,Any}("t" => t, "J" => J, "dJ" => [dJ], "n_trapped" => 0, "ux_$name" => [1.0, 2.0, 3.0],
                                       "x_$name" => [1.0, 2.0, 3.0], "Ex_$name" => 1.0, "Ey_$name" => 1.0)

@testset "T-1371 the analysis finds the largest agreeing step, none while J is zero, and averages the carrier phase over distinct half-cycle phases only [WP-104]" begin
    # One direction with scale θ = 2, read at t = 100 (J = 0, nothing trapped), 200 and 300. The
    # differences at 2^-12 and 2^-9 agree with the dual (exactly and within 5 %); the one at 2^-6 is
    # twice the dual at t = 300 and equal to it at t = 200.
    θ, ts, Js, dJs = 2.0, [100.0, 200.0, 300.0], [0.0, 1.0, 2.0], [0.0, 0.5, 1.0]
    runs = Dict{String,Any}("dual-q2" => Dict{String,Any}("config" => "q2", "dir_names" => ["delay"], "scales" => [θ],
                                                          "rows" => [row("delay", t, J, d) for (t, J, d) in zip(ts, Js, dJs)]))
    factor = Dict(6 => [1.0, 1.0, 2.0], 9 => [1.0, 1.0, 1.05], 12 => [1.0, 1.0, 1.0])
    for k in (6, 9, 12)
        h = θ * 2.0^-k
        slope_ = dJs .* factor[k]                          # the central difference's dJ/dθ at each t
        for (sgn, tag) in ((1, "p"), (-1, "m"))
            runs["fd-q2-delay-$k-$tag"] = Dict{String,Any}("power" => k, "h" => h,
                                                         "rows" => [Dict{String,Any}("t" => t, "J" => J + sgn * h * s) for (t, J, s) in zip(ts, Js, slope_)])
        end
    end
    a = analyse(runs)["q2"]["delay"]
    @test a["dual"] ≈ θ .* dJs
    @test a["fd"]["9"][3] ≈ 1.05 * θ * dJs[3]
    @test a["agree_from_power"] == [nothing, 6, 9]

    # The remedies: K = 4 carrier phases over a full cycle, J(φ + π) = J(φ), and a cloud of 3 delays
    # on which J is linear in the delay, so its regression slope is exact.
    dir = mktempdir()
    s = X0[4]
    Jφ(φ) = 1.0 + 0.3 * cos(2φ)
    write_run(name, d) = open(io -> JSON.print(io, d), joinpath(dir, name * ".json"), "w")
    for k in 1:4
        φ = 2π * (k - 0.5) / 4
        x = copy(X0); x[6] = φ
        write_run("pavg-dual-$k", Dict("k" => k, "x" => x, "rows" => [Dict("t" => 300.0, "J" => Jφ(φ), "dJ" => [0.1 * k, 0.01 * k])]))
        for p in (6, 9), (tag, sgn) in (("p", 1), ("m", -1))
            write_run("pavg-fd-$p-$tag-$k", Dict("k" => k, "h" => s * 2.0^-p, "rows" => [Dict("t" => 300.0, "J" => Jφ(φ) + sgn * s * 2.0^-p * 0.002)]))
        end
    end
    for p in (6, 9), (k, z) in enumerate((-1.0, 0.0, 1.0))
        x = copy(X0); x[4] += s * 2.0^-p * z
        write_run("cloud-$p-$k", Dict("k" => k, "x" => x, "rows" => [Dict("t" => 300.0, "J" => 1.0 + 0.004 * (x[4] - X0[4]), "dJ" => [0.5 * z, 0.0])]))
    end
    r = remedy_analysis(dir)
    @test r["K"] == 2 && r["K_cloud"] == 3                   # the phases from π on repeat the first two
    @test r["half_cycle_repeat"] < 1e-14                     # cos(2φ) repeats to round-off
    row300 = only(r["rows"])
    @test row300["pavg_envelope"][1] ≈ (0.1 + 0.2) / 2 * s     # the mean over phases 1 and 2 only
    @test row300["pavg_delay"][1] ≈ (0.11 + 0.22) / 2 * s
    @test row300["pavg_fd_6"][1] ≈ 0.002 * s && row300["pavg_fd_6"][2] < 1e-12
    @test row300["cloud_6_regression"] ≈ 0.004 * s && row300["cloud_9_regression"] ≈ 0.004 * s
    @test row300["cloud_6_dual"][1] ≈ 0 atol = 1e-12
    rm(dir; recursive = true)
end
end
