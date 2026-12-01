# Tests of WP-104's long-horizon gradient study: the driver's jobs and seeding, and
# horizon2d_report.jl's analysis on synthetic batches.
# Included by scripts/optim/test/runtests.jl; on its own:
#   julia +1.13 --project=scripts -e 'using Test; include("scripts/optim/test/horizon2d.jl")'
module Horizon2DTest
using Test
using JSON
using ForwardDiff: ForwardDiff
using TOML
include(joinpath(@__DIR__, "..", "horizon2d.jl"))
include(joinpath(@__DIR__, "..", "horizon2d_report.jl"))

"A dual run's row for directions `names`, with tangent statistics the analysis reads (90th percentile `p90`)."
row(names, t, J, dJ; p90 = 2.0) = merge(Dict{String,Any}("t" => t, "J" => J, "dJ" => dJ, "n_trapped" => 0),
                                       Dict{String,Any}(k => v for n in names for (k, v) in ("ux_$n" => [1.0, p90, 3.0], "x_$n" => [1.0, 2.0, 3.0],
                                                                                         "Ex_$n" => 1.0, "Ey_$n" => 1.0)))

"Plain runs at ±h around `Js` whose central difference is `slopes` (dJ/dθ) at each read time."
fd_pair(k, h, ts, Js, slopes) = Dict("fd-q2-delay-$k-$tag" => Dict{String,Any}("power" => k, "h" => h,
                                         "rows" => [Dict{String,Any}("t" => t, "J" => J + sgn * h * s) for (t, J, s) in zip(ts, Js, slopes)])
                                     for (sgn, tag) in ((1, "p"), (-1, "m")))

@testset "T-1371 the driver seeds each direction and builds its ladders and remedies; the analysis finds the largest agreeing step, none before anything is trapped, and averages the carrier phase over distinct half-cycle phases [WP-104]" begin
    # The seeding: partial j of parameter i is component i of direction j, and delay = envelope + phase.
    dirs = ["delay", "phase", "envelope", "density"]
    a = seeded(X0, dirs, Float64)
    @test ForwardDiff.value.(a) == X0
    @test [ForwardDiff.partials(a[i], j) for i in 1:6, j in 1:4] == hcat([DIRECTIONS[d].v for d in dirs]...)
    @test DIRECTIONS["delay"].v == DIRECTIONS["envelope"].v .+ DIRECTIONS["phase"].v
    # each direction's scale is its own parameter at X0, and the delay's for the delay's two parts
    @test [DIRECTIONS[d].s for d in ("duration", "waist", "focus", "delay", "density", "phase", "envelope")] == X0[[1, 2, 3, 4, 5, 4, 4]]
    # two particle counts (the dopant's a quarter of the electrons'), each with the quadratic (`nothing`) and the linear shape
    @test [(CONFIGS[c].ppc, CONFIGS[c].ion_ppc, CONFIGS[c].shape) for c in ("q2", "q4", "l2", "l4", "q2d", "q4p")] ==
          [((2, 2), (1, 1), nothing), ((4, 4), (2, 2), nothing), ((2, 2), (1, 1), Linear), ((4, 4), (2, 2), Linear),
           ((2, 2), (2, 2), nothing), ((4, 4), (1, 1), nothing)]
    # the time shifts: the whole run, the window's start alone and the delay alone, by M steps
    sj = symmetry_jobs(; config = "q2", M = 3, from = 250.0, t_end = 300.0, ppl = 16, ny = 1, every = 10.0, float = 64, backend = "cpu")
    @test Dict(j["id"] => (j["delay_shift"], j["window_shift"], j["read_shift"]) for j in sj) ==
          Dict("sym-base" => (0, 0, 0), "sym-both" => (3, 3, 3), "sym-window-p" => (0, 3, 0), "sym-window-m" => (0, -3, 0),
               "sym-delay-p" => (3, 0, 0), "sym-delay-m" => (-3, 0, 0))
    @test all(j -> j["x"] == X0 && isempty(j["dirs"]) && j["every_step_from"] == 250 && j["t_end"] == 302, sj)
    @test seeded(X0, String[], Float32) == Float32.(X0) && eltype(seeded(X0, dirs, Float32)) <: ForwardDiff.Dual{Nothing,Float32}

    # The ladder: one dual run per configuration and a pair per direction and step, at X0 ± θ·2^-k·v.
    jobs = batch_jobs(; configs = ["q2", "q4"], dirs = ["delay", "density"], powers = [6, 9], ppl = 16, ny = 1, t_end = 300.0, every = 10.0,
                      float = 64, backend = "cpu")
    @test length(jobs) == 2 * (1 + 2 * 2 * 2)
    j = only(filter(j -> j["id"] == job_id("fd", "q4", "density", 9, "m"), jobs))
    @test j["h"] == DIRECTIONS["density"].s * 2.0^-9 && j["x"] ≈ X0 .- j["h"] .* DIRECTIONS["density"].v
    # The remedies: K phases over half a cycle, and K stratified delays at phase 0 for each width.
    rj = remedy_jobs(; K = 4, config = "q2", ppl = 16, ny = 1, t_end = 300.0, every = 10.0, float = 64, backend = "cpu")
    φs = [j["x"][6] for j in rj if j["group"] == "pavg"]
    @test φs ≈ π .* ((1:4) .- 0.5) ./ 4
    # around each phase a plain pair at delay ± X0[4]·2^-p, p = 6 and 9
    fdj = [j for j in rj if j["group"] == "pavg-fd" && j["k"] == 2]
    @test sort([(j["power"], j["sign"]) for j in fdj]) == [(6, -1), (6, 1), (9, -1), (9, 1)]
    @test all(j -> j["h"] == X0[4] * 2.0^-j["power"] && j["x"][4] == X0[4] + j["sign"] * j["h"] && j["x"][6] == φs[2], fdj)
    cl = [j for j in rj if startswith(j["id"], "cloud-6-")]
    @test [j["x"][4] - X0[4] for j in cl] ≈ X0[4] * 2.0^-6 .* normal_points(4) && all(j -> j["x"][6] == 0, cl)

    # The analysis. One direction with scale θ = 2, read at t = 100 (J = 0), 150 (J = 1e-9, below
    # J_TRAPPED of the largest J), 200, 250 and 300, with steps 2^-6, 2^-9 and 2^-12. The factor of
    # each difference over the dual at each time sets the agreeing step:
    #   t = 200: all agree                                   → 2^-6
    #   t = 250: 2^-12 off by 50 %, the larger ones agree     → none (the smallest step decides)
    #   t = 300: 1.105 at 2^-9 (off by 0.105 of the dual, 0.095 of itself), 1.3 at 2^-6 → 2^-12
    ts, Js, dJs = [100.0, 150.0, 200.0, 250.0, 300.0], [0.0, 1e-9, 1.0, 1.5, 2.0], [0.0, 1e-9, 0.5, 0.75, 1.0]
    factor = Dict(6 => [1, 1, 1, 1, 1.3], 9 => [1, 1, 1, 1, 1.105], 12 => [1, 1, 1, 1.5, 1])
    θ = 2.0
    runs = Dict{String,Any}("dual-q2" => Dict{String,Any}("config" => "q2", "dir_names" => ["delay"], "scales" => [θ],
                                                          "rows" => [row(["delay"], t, J, [d]; p90 = exp(0.02t)) for (t, J, d) in zip(ts, Js, dJs)]))
    for k in (6, 9, 12)
        merge!(runs, fd_pair(k, θ * 2.0^-k, ts, Js, dJs .* factor[k]))
    end
    r = analyse(runs)["q2"]["delay"]
    @test r["dual"] ≈ θ .* dJs
    @test r["fd"]["9"][5] ≈ 1.105 * θ * dJs[5]
    @test r["agree_from_power"] == [nothing, nothing, 6, nothing, 12]
    @test r["tangents"]["ux_p90"] ≈ exp.(0.02 .* ts) && r["tangents"]["rate_ux_p90"] ≈ 0.02
    @test growth_rate([1.0, 2.0], [1.0, 2.0]) === nothing             # fewer than three points

    # The ladder batches of the first box run recorded the directions as indices into x and no scales.
    old = Dict{String,Any}("dual-q2" => Dict{String,Any}("config" => "q2", "dir_names" => ["delay"], "dirs" => [4], "x" => X0[1:5],
                                                         "rows" => [row(["delay"], t, J, [d]) for (t, J, d) in zip(ts, Js, dJs)]))
    merge!(old, fd_pair(12, X0[4] * 2.0^-12, ts, Js, dJs))
    @test analyse(old)["q2"]["delay"]["dual"] ≈ X0[4] .* dJs

    # The summary's measures: the delay dual's error after t0, and the tangents' growth.
    ladders = Dict("q2" => Dict{String,Any}("t" => ts, "delay" => Dict{String,Any}("dual" => [0, 0, 1, 2, 3.0], "fd" => Dict("6" => [0, 0, 1, 0, 0.0]),
                                                                                    "tangents" => Dict("ux_p90" => [1, 1, 2, 4, 6.0]))))
    @test delay_dual_rms(ladders) == ["q2" => sqrt((4 + 9) / 2)]           # from t = 235: the reads at 250 and 300
    @test tangent_growth(ladders) == (lo = 3.0, hi = 3.0)
    @test mean_se([1.0, 2.0, 3.0, 4.0]) == (2.5, sqrt(5 / 3 / 4))
    @test delay_dual_rms(ladders; t1 = 270) == ["q2" => 2.0]           # the read at 250 alone
    # J grows by 0.5 per 50 from t = 200 to 300, so −θ·dJ/dt is −0.54 at t = 250 and 300; the
    # differences at 2^-6 sit 0.04 above it at t = 250 and 0.1 below it at t = 300
    ladders["q2"]["J"] = [0, 0, 1, 1.5, 2.0]
    ladders["q2"]["delay"]["fd"]["6"] = [0, 0, -0.54, -0.50, -0.64]
    g220 = only(delay_time_gap(ladders; t0 = 220))
    @test g220[1] == "q2" && g220[2] ≈ 0.1
    @test only(delay_time_gap(ladders))[2] ≈ 0.1                           # GAP_FROM = 220
    @test only(delay_time_gap(ladders; t0 = 200))[2] ≈ 0.27                # at t = 200, −θ·1.5/100 = −0.81

    # The remedies: K = 4 carrier phases over a full cycle with J(φ + π) = J(φ), so only two are
    # distinct, and a cloud of 3 delays on which J is linear in the delay.
    dir = mktempdir()
    s = X0[4]
    Jφ(φ) = 1.0 + 0.3 * sin(2φ)                                       # 1.3 and 0.7 at π/4 and 3π/4
    write_run(name, d) = open(io -> JSON.print(io, d), joinpath(dir, name * ".json"), "w")
    for k in 1:4
        φ = 2π * (k - 0.5) / 4
        x = copy(X0); x[6] = φ
        kk = (k - 1) % 2 + 1                                          # the duals repeat too
        write_run("pavg-dual-$k", Dict("k" => k, "x" => x, "rows" => [Dict("t" => 300.0, "J" => Jφ(φ), "dJ" => [0.1 * kk, 0.01 * kk])]))
        for (p, sl) in ((6, 0.002), (9, 0.003)), (tag, sgn) in (("p", 1), ("m", -1))
            write_run("pavg-fd-$p-$tag-$k", Dict("k" => k, "h" => s * 2.0^-p, "rows" => [Dict("t" => 300.0, "J" => Jφ(φ) + sgn * s * 2.0^-p * sl * kk)]))
        end
    end
    for p in (6, 9), (k, z) in enumerate((-1.0, 0.0, 1.0))
        x = copy(X0); x[4] += s * 2.0^-p * z
        write_run("cloud-$p-$k", Dict("k" => k, "x" => x, "rows" => [Dict("t" => 300.0, "J" => 1.0 + 0.004 * (x[4] - X0[4]), "dJ" => [0.5 * z + 0.1, 0.2])]))
    end
    rm_ = remedy_analysis(dir)
    @test rm_["K"] == 2 && rm_["K_cloud"] == 3
    @test rm_["half_cycle_repeat"] < 1e-14
    sw = phase_swing(rm_)
    @test sw.n == 2 && sw.lo ≈ -0.3 && sw.hi ≈ 0.3
    r3 = only(rm_["rows"])
    @test r3["J_mean"][1] ≈ 1.0
    same(a, b) = all(isapprox.(a, b))
    @test same(r3["pavg_envelope"], mean_se([0.1, 0.2] .* s))
    @test same(r3["pavg_delay"], mean_se([0.11, 0.22] .* s)) && r3["pavg_delay"][2] > 0
    @test same(r3["pavg_fd_6"], mean_se([0.002, 0.004] .* s)) && same(r3["pavg_fd_9"], mean_se([0.003, 0.006] .* s))
    @test r3["cloud_6_regression"] ≈ 0.004 * s && r3["cloud_9_regression"] ≈ 0.004 * s
    @test r3["cloud_6_dual"][1] ≈ 0.3 * s && r3["cloud_6_dual"][2] ≈ mean_se([-0.2, 0.3, 0.8] .* s)[2]
    # a remedy batch whose phases have no partner π later reports no repeat
    rm(joinpath(dir, "pavg-dual-3.json")); rm(joinpath(dir, "pavg-dual-4.json"))
    @test remedy_analysis(dir)["half_cycle_repeat"] === nothing
    rm(dir; recursive = true)

    # A symmetry batch whose runs obey the time shift exactly, J(t) = exp(t/100) on steps of 0.5,
    # but for the window shifts, which move J by 1e-9 of its largest value.
    sd = mktempdir()
    f(k) = exp(k * 0.5 / 100)
    put_sym(id, ks, J) = open(io -> JSON.print(io, Dict("M" => 2, "dt" => 0.5, "rows" => [Dict("step" => k, "t" => k * 0.5, "J" => J(k)) for k in ks])),
                              joinpath(sd, id * ".json"), "w")
    put_sym("sym-base", 500:600, f)
    put_sym("sym-both", 502:602, k -> f(k - 2))
    put_sym("sym-window-p", 500:600, k -> f(k) + 1e-9 * f(600))
    put_sym("sym-window-m", 500:600, k -> f(k) - 1e-9 * f(600))
    put_sym("sym-delay-p", 500:600, k -> f(k - 2))
    put_sym("sym-delay-m", 500:600, k -> f(k + 2))
    sy = symmetry_analysis(sd)
    @test sy["both_max"] == 0 && sy["delay_max"] == 0 && isapprox(sy["window_max"], 1e-9; rtol = 1e-5) && sy["shift"] == 1.0 && sy["from"] == 250
    @test sy["t"] == (502:598) .* 0.5 && sy["slope_max"] < 1e-12
    @test sy["slope_time"][1] ≈ -X0[4] * (f(504) - f(500)) / 2 && sy["slope_fd"] ≈ sy["slope_time"]
    rm(sd; recursive = true)

    # WP-087's optimum: per knob the dual in units of the knob's scale against each step's central difference.
    run = mktempdir()
    for (p, Jp, Jm) in ((5, 0.31, 0.29), (7, 0.302, 0.299))
        c = mkpath(joinpath(run, "check-p$p"))
        open(io -> println(io, "power = $p"), joinpath(c, "check.toml"), "w")
        put(name, d) = open(io -> JSON.print(io, d), joinpath(c, name * ".json"), "w")
        put("best-f64-grad", Dict("J" => 0.3, "gradient" => [5.0, 2.0]))
        h = 0.25 * 2.0^-p                                                # knob 2's scale is 0.25
        put("best-fd-gdd-p", Dict("J" => Jp, "h" => h, "direction" => 2))
        put("best-fd-gdd-m", Dict("J" => Jm, "h" => h, "direction" => 2))
    end
    # A second case, Tong–Lin at 4×4 and 2×2, with its run with duals in one directory (its records
    # carrying the knobs' names and scales) and its differences in another.
    c = mkpath(joinpath(run, "check-p5-tong-lin-ppc4-ion2"))
    open(io -> TOML.print(io, Dict("power" => 5, "law" => "tong-lin", "ppc" => [4, 4], "ion_ppc" => [2, 2])), joinpath(c, "check.toml"), "w")
    open(io -> JSON.print(io, Dict("J" => 0.25, "gradient" => [1.0, 4.0], "names" => ["focus", "gdd"], "scale" => [80.0, 0.25])), joinpath(c, "best-f64-grad.json"), "w")
    c = mkpath(joinpath(run, "check-p7-tong-lin-ppc4-ion2"))
    open(io -> TOML.print(io, Dict("power" => 7, "law" => "tong-lin", "ppc" => [4, 4], "ion_ppc" => [2, 2])), joinpath(c, "check.toml"), "w")
    for (tag, J) in (("p", 0.2502), ("m", 0.2498))
        open(io -> JSON.print(io, Dict("J" => J, "h" => 0.25 * 2.0^-7, "direction" => 2)), joinpath(c, "best-fd-gdd-$tag.json"), "w")
    end
    @test pulse_cases(run) == [(law = "adk", ppc = 2, ion_ppc = 1), (law = "tong-lin", ppc = 4, ion_ppc = 2)]
    ps = pulse_steps(run)
    @test ps["J"] == 0.3 && ps["gdd"]["dual"] ≈ 0.5 && sort(collect(keys(ps["gdd"]["steps"]))) == ["5", "7"]
    @test ps["gdd"]["steps"]["5"] ≈ 0.02 / (2 * 2.0^-5) && ps["gdd"]["steps"]["7"] ≈ 0.003 / (2 * 2.0^-7)
    tl = pulse_steps(run; case = (law = "tong-lin", ppc = 4, ion_ppc = 2))
    @test tl["J"] == 0.25 && tl["focus"]["dual"] ≈ 80 && tl["gdd"]["dual"] ≈ 1 && collect(keys(tl["gdd"]["steps"])) == ["7"] && tl["gdd"]["steps"]["7"] ≈ 0.0004 / (2 * 2.0^-7)
    @test isempty(pulse_steps(run; point = "reference"))
    main_pulse_steps(run, run)
    md = read(joinpath(run, "pulse-steps.md"), String)
    @test occursin("| gdd | 0.5 | 0.32 | 0.192 |", md) && occursin("| gdd | 1.0 | 0.0256 |", md) && occursin("| focus | 80.0 | none |", md)
    @test occursin("Tong–Lin, 4×4 plasma and 2×2 dopant particles per cell", md)
    # With two cases the file opens with the overview: per case J and each knob's dual (difference at 2^-7).
    @test startswith(md, "Every case at WP-087's 2D best point") && occursin("| case | J | focus | gdd |", md)
    @test occursin("| ADK, 2×2 and 1×1 | 0.3 | none | 0.5 (0.192) |", md) && occursin("| Tong–Lin, 4×4 and 2×2 | 0.25 | 80.0 (none) | 1.0 (0.0256) |", md)
    fs = JSON.parsefile(joinpath(run, "pulse-cases.json"))
    @test isfile(joinpath(run, "pulse-cases.png")) && fs["cases"] == ["ADK, 2×2 and 1×1", "Tong–Lin, 4×4 and 2×2"]
    @test fs["points"]["best"]["gdd"]["dual"] ≈ [0.5, 1.0] && fs["points"]["best"]["gdd"]["differences"]["7"] ≈ [0.192, 0.0256]
    @test fs["points"]["best"]["gdd"]["differences"]["5"][2] === nothing && fs["points"]["best"]["focus"]["dual"][1] === nothing
    @test JSON.parsefile(joinpath(run, "pulse-steps.json"))["tong-lin-ppc4-ion2"]["best"]["J"] == 0.25
    rm(run; recursive = true)
end
end
