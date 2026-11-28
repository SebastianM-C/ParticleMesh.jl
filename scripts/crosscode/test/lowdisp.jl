# Tests of the field solver dispersion study (scripts/lowdisp/lowdisp.jl, WP-095), included by runtests.jl.
module LowDispTests

using Test, SHA, JSON, HDF5
using ParticleMeshElectromagnetic: m4_wavenumber, CompensatedGather, Yee, M4
include(joinpath(dirname(dirname(@__DIR__)), "lowdisp", "lowdisp.jl"))
using .LowDisp
const LD = LowDisp
const REPORT = joinpath(dirname(dirname(dirname(@__DIR__))), "reports", "wp-095-field-solver-dispersion")

@testset "T-1290 the dispersion relations of Smilei's 2D Yee, M4 and Lehe stencils [A2, WP-095]" begin
    dx = 2π / 32
    dy = 2dx
    dty = 0.95 / sqrt(1 / dx^2 + 1 / dy^2)
    # consistency: each Faraday difference is D⁺ at long wavelength, α + 2β + 3δ = 1 along each axis
    for s in ("Yee", "M4", "Lehe"), dt in (dty, 0.92dx)
        c = coeffs(s, dx, dy, dt)
        @test c.ax + 2c.bxy + 3c.dlx ≈ 1 atol = 1e-15
        @test c.ay + 2c.byx + 3c.dly ≈ 1 atol = 1e-15
    end
    # M4's coefficients are lib/ParticleMeshElectromagnetic/src/m4.jl's, and Smilei's form of its
    # relation is that file's closed form Σ_d A_d sin²(k_dΔ_d/2)/Δ_d²
    c = coeffs("M4", dx, dy, dty)
    @test c.dlx ≈ ((dty / dx)^2 - 1) / 12 rtol = 1e-14
    @test c.dly ≈ ((dty / dy)^2 - 1) / 12 rtol = 1e-14
    @test c.bxy ≈ (dty / dy)^2 / 12 rtol = 1e-14
    for (kx, ky) in ((0.3, 0.0), (2.1, 1.3), (π / dx, π / dy), (7.7, 0.4))
        Ax = 1 - 2c.dlx * (1 - cos(kx * dx)) - 2c.bxy * (1 - cos(ky * dy))
        Ay = 1 - 2c.dly * (1 - cos(ky * dy)) - 2c.byx * (1 - cos(kx * dx))
        @test rhs("M4", dx, dy, dty, kx, ky) ≈ 4Ax * sin(kx * dx / 2)^2 / dx^2 + 4Ay * sin(ky * dy / 2)^2 / dy^2 rtol = 1e-13
        @test rhs("Yee", dx, dy, dty, kx, ky) ≈ 4sin(kx * dx / 2)^2 / dx^2 + 4sin(ky * dy / 2)^2 / dy^2 rtol = 1e-14
    end
    # the engine's M4 wavenumber of ω₀ is the k at which this relation gives ω = 1
    @test omega("M4", dx, dy, dty, m4_wavenumber(dty, dx)) ≈ 1 rtol = 1e-13
    # Courant limits: Yee's is 1/√(1 + Δx²/Δy²) in units of Δx, M4's the same (m4.jl); Lehe's δ_x
    # puts its Nyquist mode along x at sin²(πΔt/2Δx), marginal at Δt = Δx, and its interior stays
    # stable on these cells over 0.85Δx to 1.2Δx
    yee_limit = 1 / sqrt(1 + (dx / dy)^2)
    @test stability("Yee", dx, dy, 0.999yee_limit * dx) ≤ 1
    @test stability("Yee", dx, dy, 1.001yee_limit * dx) > 1
    @test stability_limit("Yee", dx, dy; n = 101) ≈ yee_limit atol = 2e-5
    @test stability_limit("M4", dx, dy; n = 101) ≈ yee_limit atol = 2e-5
    # Lehe's transverse coefficients put the corner mode at the x-Nyquist value (Lehe et al. 2013);
    # β_xy and β_yx swapped would not
    for r in (0.85, 0.92, 1.0)
        @test rhs("Lehe", dx, dy, r * dx, π / dx, π / dy) * (r * dx)^2 / 4 ≈ sin(π * r / 2)^2 rtol = 1e-12
    end
    for r in (0.85, 0.92, 0.95, 1.0, 1.05, 1.2)
        @test rhs("Lehe", dx, dy, r * dx, π / dx, 0.0) * (r * dx)^2 / 4 ≈ sin(π * r / 2)^2 rtol = 1e-12
        @test stability("Lehe", dx, dy, r * dx; n = 101) ≤ 1 + 1e-12
    end
    # Yee is second order: 1 − v_g → k²(Δx² − Δt²)/8 along x; M4 is fourth order
    for ppl in (64, 128, 256)
        h = 2π / ppl
        dt = 0.95 / sqrt(1 / h^2 + 1 / (2h)^2)
        @test (1 - velocities("Yee", h, 2h, dt).vg) / ((h^2 - dt^2) / 8) ≈ 1 rtol = 3 * (h)^2
    end
    e32, e64 = abs(LD.m4_error(32, 2)), abs(LD.m4_error(64, 2))
    @test e32 < 1e-4
    @test 13 < e32 / e64 < 19
    @test LD.yee_error(32, 2).err / LD.yee_error(64, 2).err ≈ 4 rtol = 0.02
    # M4 and Lehe are free of dispersion along x at c Δt = Δx (Yee's along-x relation then holds
    # at the magic step); Yee is not, at its own limit
    for k in (0.5, 1.0, 3.0, 10.0)
        @test omega("M4", dx, dy, dx, k) ≈ k rtol = 1e-12
        @test omega("Lehe", dx, dy, dx, k) ≈ k rtol = 1e-12
    end
    @test 1 - velocities("Yee", dx, dy, dty).vg > 1e-3
    # Lehe's interior is stable over the whole scan, which stability_limit reports as its upper end
    @test stability_limit("Lehe", dx, dy) == 1.2
    # the time steps yee_error and m4_error state: 0.95 of the 2D and the 3D Courant limit
    for ppl in (64, 128, 256)
        h = 2π / ppl
        dt3 = 0.95 / sqrt(1 / h^2 + 2 / (2h)^2)
        y3 = LD.yee_error(ppl, 2, 3)
        @test y3.dt_over_dx ≈ 0.95 / sqrt(1.5) rtol = 1e-14
        @test y3.err / ((h^2 - dt3^2) / 8) ≈ 1 rtol = 3h^2
    end
    @test LD.m4_error(32, 2) == 1 - velocities("M4", dx, dy, dty).vg
end

@testset "T-1291 the run measures on closed forms: J, the probe's zeros and slopes [A7, WP-095]" begin
    @test smooth_rise(12.0, 12.0, 24.0) == 0 && smooth_rise(24.0, 12.0, 24.0) == 1 && smooth_rise(18.0, 12.0, 24.0) == 0.5
    @test smooth_rise(15.0, 12.0, 24.0) ≈ 0.25^3 * (10 - 15 * 0.25 + 6 * 0.25^2)
    # three electrons, window back at 100: fully counted, a quarter counted, outside the fade
    P = Dict("x" => [130.0, 118.0, 105.0], "px" => [6.0, 4.0, 8.0], "py" => [1.0, 0.0, 0.0], "pz" => [0.0, 0.5, 0.0],
             "w" => [2.0, 4.0, 1.0])
    g = sqrt.(1 .+ P["px"] .^ 2 .+ P["py"] .^ 2 .+ P["pz"] .^ 2)
    o = objective(P, 100.0)
    @test o["J"] ≈ 2 * (g[1] - 1) + 4 * 0.25 * (g[2] - 1) rtol = 1e-14
    @test o["weight_trapped"] ≈ 2 + 4 * 0.25 rtol = 1e-14
    @test o["mean_energy"] ≈ o["J"] / 3 rtol = 1e-14
    @test o["n_trapped"] == 2 && o["n"] == 3 && o["weight"] == 7 && o["ux_max"] == 8
    @test o["neff"] ≈ o["J"]^2 / ((2 * (g[1] - 1))^2 + (4 * 0.25 * (g[2] - 1))^2) rtol = 1e-14
    @test objective(nothing, 0.0)["J"] == 0
    # ParticleMesh's window back moves by whole cells from t = 108 (5.65 cells is 5)
    @test LD.pm_back(100.0, 0.2) == 0 && LD.pm_back(108.0 + 1.03, 0.2) ≈ 1.0 && LD.pm_back(108.0 + 1.13, 0.2) ≈ 1.0
    # the zeros of sin on a grid are at multiples of π, to second order in the spacing
    x = collect(0.05:0.1:20.0)
    @test LD.crossings(x, sin.(x)) ≈ [π, 2π, 3π, 4π, 5π, 6π] atol = 2e-3
    # numpy's convolve(a, ones(4)/4, "same")
    @test LD.running4([4.0, 8.0, 12.0, 16.0, 20.0]) ≈ [3.0, 6.0, 10.0, 14.0, 12.0]
    @test LD.line_fit([1.0, 2.0, 4.0], [3.0, 5.0, 9.0]) == (2.0, 1.0)
    @test LD.interp([0.0, 1.0, 3.0], [0.0, 2.0, 6.0], 2.0) ≈ 4.0
    # a bucket zero at lab x = (1 − ε)t − 80 in ParticleMesh's moving window: the fit gives ε,
    # and the zero interpolated to t = 297 is the window x there
    ε, dx = 1.7e-3, 0.19634954084936207
    series = [Dict{String,Any}("t" => t, "pm_back" => LD.pm_back(t, dx),
                               "Ex_zeros" => [45.0, -80 + (1 - ε) * t - LD.pm_back(t, dx), -140 + (1 - ε) * t - LD.pm_back(t, dx)])
              for t in 140.0:2.5:300.0]
    inband = [e for e in series if 20 < e["Ex_zeros"][2] < 34]
    @test length(inband) ≥ 5
    @test LD.wake_fit(series) ≈ ε rtol = 1e-9
    @test LD.zero_at(series) ≈ -80 + (1 - ε) * 297 - LD.pm_back(297.0, dx) atol = (1 - ε) * 2.5 + dx
end

# The namelists of runs/lowdisp-smilei-1: the SHA-256 of three of the namelist.py files on that
# branch (lowdisp-vac-r32x2-M4-yee, lowdisp-pl-r32x2-M4-yee-s0, lowdisp-pl-r16x1-Lehe-0.92-s0, as
# their published.toml in reports/wp-095-field-solver-dispersion/runs/ lists them), with a0scale,
# ionppc and seed as their meta.json.
const RECORDED = (("8672ed60ab65a31e7258ca3057f22c14065348d8a69a87f07914fdb56c62006c", (32, 2, "M4", "yee"), (vacuum = true,)),
                  ("c6fdb522aba6a771e3555b335e83173ee90c4d120d3a6df37449bd2c1bc15b8a", (32, 2, "M4", "yee"),
                   (a0scale = 0.996983880858132, ionppc = (16, 8), seed = 0)),
                  ("2df390ab147f555e5005356982a9954635603cf5abf67f34289acdb5278b5448", (16, 1, "Lehe", "0.92"),
                   (a0scale = 0.9811837061020828, ionppc = (32, 16), seed = 0)))

@testset "T-1292 the namelist generator writes the recorded runs' namelists [A1, A5, WP-095]" begin
    # Python's repr of floats, as the recorded namelists print them
    @test pyrepr(1e-5) == "1e-05" && pyrepr(0.0001) == "0.0001" && pyrepr(0.5) == "0.5" && pyrepr(108.0) == "108.0"
    @test pyrepr(1.0e9) == "1000000000.0" && pyrepr(1e16) == "1e+16" && pyrepr(-2.5e-7) == "-2.5e-07"
    @test pyrepr(2354564459136066.0) == "2354564459136066.0" && pyrepr(2.354564459136066e15 + 0.5) == "2354564459136066.5"
    @test pyrepr(0.01 * 0.072) == "0.0007199999999999999"
    # the grid of λ₀/32 with doubled rows, by hand: Δx = 2π/32, Δy = π/8, 448 × 256 cells,
    # Δt = 0.95/√(1/Δx² + 1/Δy²) = 0.95Δx/√1.25, steps ⌈300/Δt⌉
    d = derived(32, 2, "yee")
    @test d.dx == 2π / 32 && d.dy == π / 8 && d.nx == 448 && d.ny == 256
    @test d.dt ≈ 0.95 * (2π / 32) / sqrt(1.25) rtol = 1e-15
    @test d.nsteps == 1799 == ceil(Int, 300 / d.dt)
    @test derived(16, 1, "0.92").dt == 0.92 * 2π / 16
    for (h, (ppl, ny, solver, dt), kw) in RECORDED
        s, meta = namelist(ppl, ny, solver, dt; kw...)
        @test bytes2hex(sha256(s)) == h
        # the meta.json the runs were summarized from
        d = derived(ppl, ny, dt)
        @test meta["dt"] == d.dt && meta["dx"] == d.dx && meta["dy"] == d.dy && meta["vacuum"] == get(kw, :vacuum, false)
        @test meta["ppl"] == ppl && meta["nyfac"] == ny && meta["solver"] == solver && meta["dtmode"] == dt
        haskey(kw, :a0scale) && @test meta["a0scale"] == kw.a0scale && meta["ionppc"] == collect(kw.ionppc) && meta["seed"] == kw.seed
    end
    @test_throws ArgumentError namelist(32, 2, "Spectral", "yee")
end

@testset "T-1293 the report's tables are what lowdisp.jl prints from the committed results [A7, WP-095]" begin
    res = JSON.parsefile(joinpath(REPORT, "results.json"))
    report = read(REPORT * ".md", String)
    t = tables(res)
    @test occursin(t, report)
    # the numbers the summary and the results' preamble quote: the converged J, the solver's share
    # of J at λ₀/32 and λ₀/16 in Smilei, ParticleMesh's J over its λ₀/128 run with the compensated gather
    mean_J(c, g) = sum(r["J"] for r in LD.plasma_rows(res, c, g)) / length(LD.plasma_rows(res, c, g))
    R = LD.reference_J(res)
    @test R ≈ (mean_J("Yee-yee", "r96x4") + mean_J("M4-yee", "r96x4")) / 2
    @test round(100R; digits = 3) == 5.833
    @test round((mean_J("M4-yee", "r32x2") - mean_J("Yee-yee", "r32x2")) / R; digits = 3) == 0.025
    @test round((mean_J("M4-yee", "r16x1") - mean_J("Yee-yee", "r16x1")) / R; digits = 2) == 0.12
    pm(d) = res["pm_solver"][d]["J"] / res["pm"]["plain-r128x4"]["J"]
    @test round.((pm("lowdisp-pm-r32x2-Yee"), pm("lowdisp-pm-r32x2-M4"), pm("lowdisp-pm-r16x1-M4")); digits = 3) == (0.984, 1.046, 1.155)
    # the summary's other numbers: Yee's laser error at λ₀/32 in 2D and 3D, the spectrum's mean k²,
    # Smilei's J over ParticleMesh's at λ₀/32, the CPU reruns against the GPU campaign
    r32(label) = only(r for r in res["regimes"][label] if r["ppl"] == 32)
    @test r32("2D, Δy = 2Δx")["yee"] == LD.yee_error(32, 2).err
    @test round(1e3 * r32("2D, Δy = 2Δx")["yee"]; digits = 2) == 1.35
    @test round(1e3 * r32("3D, Δy = Δz = 2Δx")["yee"]; digits = 2) == 1.93
    k2 = [v["k2_spectral"] for v in values(res["vacuum"])]
    @test round(sum(k2) / length(k2); digits = 2) == 1.06
    @test round(mean_J("Yee-yee", "r32x2") / res["pm"]["plain-r32x2"]["J"]; digits = 2) == 2.36
    @test round(mean_J("Yee-yee", "r32x2") / res["pm"]["compensated-r32x2"]["J"]; digits = 2) == 2.12
    @test round(mean_J("Yee-yee", "r32x2") / res["pm"]["plain-r32x2"]["J"] * 0.4386 - 1; digits = 3) == 0.037   # WP-081's 2.28 is 1/0.4386
    @test round.((mean_J("Yee-yee", "r32x2") / R, mean_J("M4-yee", "r32x2") / R); digits = 3) == (0.947, 0.972)
    @test length(LD.plasma_rows(res, "Yee-yee", "r32x2")) == length(LD.plasma_rows(res, "M4-yee", "r32x2")) == 5
    @test round(LD.stat(LD.plasma_rows(res, "M4-yee", "r32x2"), "J")[2] / mean_J("M4-yee", "r32x2"); digits = 3) == 0.014
    # every plasma run launches the λ₀/64 M4 run's energy: a₀ scaled by √(U_ref/U) of its own vacuum run
    calref = res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]["calibration"]
    for (_, p) in res["plasma"]
        k = "lowdisp-vac-$(p["grid"])-$(p["config"])"
        cal = haskey(res["vacuum"], k) ? res["vacuum"][k]["calibration"] : res["checks"][k * "-check"]["calibration"]
        @test p["a0scale"] ≈ sqrt(calref / cal) rtol = 1e-8
    end
    # the k = ω₀ relation's shortfall against the spectral one, about 6 % for Yee and 5 to 6 % for Lehe
    for (k, v) in res["vacuum"]
        occursin("M4", k) && continue
        f = 1 - (res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]["vg_theory"] - v["vg_theory"]) / (res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]["vg_spectral"] - v["vg_spectral"])
        @test (occursin("Yee", k) ? 0.055 : 0.045) < f < (occursin("Yee", k) ? 0.065 : 0.06)
    end
    # Float32 reproduces Float64 to 1.0·10⁻⁶
    f32 = [abs(p["J"] / res["pm_solver"][replace(d, "-Float32" => "")]["J"] - 1) for (d, p) in res["pm_solver"] if p["float"] == "Float32"]
    @test length(f32) == 5 && round(maximum(f32); sigdigits = 2) == 1.0e-6
    pairs = (("lowdisp-pm-r16x1-Yee", "compensated-r16x1"), ("lowdisp-pm-r32x2-Yee", "compensated-r32x2"),
             ("lowdisp-pm-r48x3-Yee", "compensated-r48x3"), ("lowdisp-pm-r32x2-Yee-plain", "plain-r32x2"))
    @test maximum(abs(res["pm_solver"][d]["J"] / res["pm"][k]["J"] - 1) for (d, k) in pairs) < 6e-15
    # the relations as collected: the limits on these cells, the theory curves on Δy = 2Δx
    @test res["stability"]["Yee"] ≈ 1 / sqrt(1.25) atol = 2e-5
    @test res["stability"]["M4"] ≈ 1 / sqrt(1.25) atol = 2e-5
    @test res["stability"]["Lehe"] == 1.2
    h = 2π / 32
    @test only(p for p in res["theory"]["Yee"] if p["ppl"] == 32)["one_minus_vg"] ≈ 1 - velocities("Yee", h, 2h, 0.95 / sqrt(1 / h^2 + 1 / (2h)^2)).vg rtol = 1e-12
    @test res["pm_solver"]["lowdisp-pm-r32x2-M4"]["dt_over_dx"] ≈ 0.95 / sqrt(1.25) rtol = 1e-3
end

@testset "T-1294 the vacuum runs move as the stencils' relations say, within the slopes' spread [A7, WP-095]" begin
    res = JSON.parsefile(joinpath(REPORT, "results.json"))
    ref = res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]
    n = 0
    for (k, v) in res["vacuum"]
        k == "lowdisp-vac-r64x4-M4-yee" && continue
        dv, spread = LD.slope_difference(v, ref)
        @test dv ≈ v["dv"] && spread ≈ v["dv_spread"]
        # the relation averaged over the pulse's spectrum, within 1.5 times the spread
        @test abs(dv - (ref["vg_spectral"] - v["vg_spectral"])) ≤ 1.5spread
        n += 1
    end
    @test n == 17
    # the relation at k = ω₀ alone misses Yee's coarsest run by more than twice its spread
    v = res["vacuum"]["lowdisp-vac-r16x1-Yee-yee"]
    @test abs(v["dv"] - (ref["vg_theory"] - v["vg_theory"])) > 2v["dv_spread"]
    # the review's checks with Silver–Müller edges whose fields did not grow: 32 of 34 within 1.5
    # spreads, the other two M4 on square cells and Lehe on 2.5:1 cells
    checks = [(k, v) for (k, v) in res["checks"] if v["stable"] && v["boundaries"] == "Silver–Müller" && v["dv_spread"] > 1e-12]
    out = sort([k for (k, v) in checks if abs(v["dv"] - (ref["vg_spectral"] - v["vg_spectral"])) > 1.5v["dv_spread"]])
    @test length(checks) == 34
    @test out == ["lowdisp-vac-r32x4-M4-yee-check", "lowdisp-vac-r40x2-Lehe-yee-check"]
    @test [round(abs(res["checks"][k]["dv"] - (ref["vg_spectral"] - res["checks"][k]["vg_spectral"])) / res["checks"][k]["dv_spread"]; digits = 2) for k in out] == [2.05, 3.55]
    # every M4 run but the reference lags its relation: by 0.04 to 0.9·10⁻⁴, 0.5·10⁻⁴ on average
    m4 = [v["dv"] - (ref["vg_spectral"] - v["vg_spectral"]) for (k, v) in vcat(collect(res["vacuum"]), checks)
          if occursin("-M4-", k) && !occursin("r64x4-M4-yee", k)]
    @test length(m4) == 12 && all(>(0), m4)
    @test (round(1e4 * minimum(m4); digits = 2), round(1e4 * maximum(m4); digits = 1), round(1e4 * sum(m4) / 12; digits = 1)) == (0.04, 0.9, 0.5)
    # the reference's own rerun reproduces it
    @test res["checks"]["lowdisp-vac-r64x4-M4-yee-check"]["v"] ≈ ref["v"] rtol = 1e-7
end

@testset "T-1298 Smilei's Lehe diverges a few percent above Yee's Courant limit on every cell shape [A2, WP-095]" begin
    res = JSON.parsefile(joinpath(REPORT, "results.json"))
    on = LD.lehe_onset(res)
    @test sort([(o["ppl"], round(o["dy_over_dx"]; digits = 2)) for o in on]) == [(16, 2.0), (24, 1.5), (32, 1.0), (32, 2.0), (64, 2.0)]
    for o in on
        # bracketed between 3 % and 8 % above Yee's limit, well below Lehe's interior limit
        @test 1.02 < o["stable"] / o["yee_limit"] < o["diverges"] / o["yee_limit"] < 1.09
        @test o["diverges"] < 0.8 * o["lehe_limit"]
        @test o["yee_limit"] ≈ 1 / sqrt(1 + 1 / o["dy_over_dx"]^2) rtol = 1e-4
    end
    @test round.([o["lehe_limit"] for o in sort(on; by = o -> o["dy_over_dx"])][[1, 2, 3]]; digits = 2) == [1.0, 1.3, 1.54]
    # every diverging Lehe run grows from the first x columns; other edges do not remove it at 0.95Δx
    for (k, v) in res["checks"]
        v["solver"] == "Lehe" && !v["stable"] && @test v["peak_x_column"] <= 1
    end
    for e in ("allpml", "xpml", "ypml", "yperiodic")
        @test !res["checks"]["lowdisp-vac-r32x2-Lehe-0.95-$e-check"]["stable"]
    end
    # Yee and M4 diverge just past their computed limit, 0.894 on 2:1 cells and 0.707 on square ones
    st(k) = res["checks"]["lowdisp-vac-$k-check"]["stable"]
    @test st("r32x2-Yee-0.89") && st("r32x2-M4-0.89") && !st("r32x2-Yee-0.895") && !st("r32x2-M4-0.895")
    @test st("r32x4-Yee-0.70") && !st("r32x4-Yee-0.72")
end

# A small Smilei run directory written by hand: meta.json, container.txt, an axis probe
# (Probes0.h5: `positions` and one (points × [Ex, Ey, Bz, Rho]) dataset per output, with the
# window's shift as `x_moved`), a field dump at t = 100 (Fields0.h5) and, for a plasma run, the
# tracked particles at the last step. E_y is a pulse on a carrier of wavenumber 1, split Gaussian
# (σ₁ behind its peak, σ₂ ahead), its peak at lab x = 50 + v t + a (t − 150)²; E_x is a line through
# lab x = (t − 108) + 27 + 0.01 (t − 297), so the bucket zero moves in the window at a known rate.
const SYN = (dt = 0.07, dx = 0.1, dy = 0.2, h = 0.05, σ1 = 6.0, σ2 = 4.0, v = 0.998, a = 2e-5, E0 = 0.1, nx = 20, ny = 10,
             steps = 2162:36:4286)
syn_shift(t) = SYN.dx * floor(max(0.0, t - 100) / SYN.dx)
syn_x() = collect(0.0:SYN.h:180.0)
syn_zero(t) = (t - 108) + 27 + 0.01 * (t - 297)
function syn_fields(t)
    x, xm = syn_x(), syn_shift(t)
    c = 50 + SYN.v * t + SYN.a * (t - 150)^2 - xm
    Ey = [exp(-(q - c)^2 / (2 * (q < c ? SYN.σ1 : SYN.σ2)^2)) * cos(q + xm) for q in x]
    return x .+ xm .- syn_zero(t), Ey
end

function synthetic_run(dir; vacuum)
    mkpath(dir)
    meta = Dict{String,Any}("dt" => SYN.dt, "dx" => SYN.dx, "dy" => SYN.dy, "solver" => "Yee", "vacuum" => vacuum)
    open(io -> JSON.print(io, meta), joinpath(dir, "meta.json"), "w")
    write(joinpath(dir, "container.txt"), "run, 42 s\n")
    x = syn_x()
    h5open(joinpath(dir, "Probes0.h5"), "w") do f
        f["positions"] = permutedims(hcat(x, fill(3.0, length(x))))
        for s in SYN.steps
            Ex, Ey = syn_fields(s * SYN.dt)
            f[lpad(s, 10, '0')] = hcat(Ex, Ey, zeros(length(x)), zeros(length(x)))
            attributes(f[lpad(s, 10, '0')])["x_moved"] = syn_shift(s * SYN.dt)
        end
    end
    h5open(f -> (f["data/0000001429/Ey"] = fill(SYN.E0, SYN.nx, SYN.ny)), joinpath(dir, "Fields0.h5"), "w")
    vacuum && return dir
    # at the last step t = 300.02 ParticleMesh's window back is 1920 cells of 0.1 (one Δt earlier,
    # 1919); one electron of each species sits in J's fade, so a back off by a cell changes J
    s = last(SYN.steps)
    for (file, sp, xw, px) in (("TrackParticlesDisordered_born.h5", "born", [30.0, 18.0, 5.0], [6.0, 4.5, 8.0]),
                               ("TrackParticlesDisordered_electron.h5", "electron", [26.0, 15.0], [7.0, 9.0]))
        h5open(joinpath(dir, file), "w") do f
            g = "data/$(lpad(s, 10, '0'))/particles/$sp"
            f["$g/position/x"] = xw .+ 192.0
            f["$g/position/y"] = zeros(length(xw))
            f["$g/momentum/x"] = px
            f["$g/momentum/y"] = fill(0.5, length(xw))
            f["$g/momentum/z"] = fill(0.25, length(xw))
            f["$g/weight"] = fill(2.0, length(xw))
        end
    end
    return dir
end

@testset "T-1295 a run's measures from its output files, on a run written by hand [A7, WP-095]" begin
    mktempdir() do tmp
        vac = synthetic_run(joinpath(tmp, "vac"); vacuum = true)
        meta = JSON.parsefile(joinpath(vac, "meta.json"))
        series = LD.probe_series(joinpath(vac, "Probes0.h5"), meta)
        @test length(series) == length(SYN.steps)
        for e in series
            # the output's time is its step times Δt, the centroid E_y²'s in lab x
            t = e["step"] * SYN.dt
            @test e["t"] == t && e["x_moved"] == syn_shift(t)
            x, Ey = syn_x(), syn_fields(t)[2]
            @test e["centroid_lab"] ≈ sum((x .+ syn_shift(t)) .* Ey .^ 2) / sum(Ey .^ 2) rtol = 1e-13
            # E_x's zero in ParticleMesh's window x; the 4-point running mean puts a line's zero
            # half a probe spacing ahead
            @test e["pm_back"] == LD.pm_back(t, SYN.dx)
            @test e["Ex_zeros"] ≈ [syn_zero(t) - LD.pm_back(t, SYN.dx) + SYN.h / 2] rtol = 1e-12
        end
        # the bucket zero at t = 297, interpolated between the outputs either side, and its lab velocity
        i = findlast(e -> e["t"] <= 297, series)
        (t0, t1) = (series[i]["t"], series[i+1]["t"])
        z(t) = syn_zero(t) - LD.pm_back(t, SYN.dx) + SYN.h / 2
        @test LD.zero_at(series) ≈ z(t0) + (297 - t0) / (t1 - t0) * (z(t1) - z(t0)) rtol = 1e-12
        @test LD.wake_fit(series) ≈ -0.01 rtol = 1e-9
        s = LD.summarize(vac)
        t = [e["t"] for e in series]
        k = 150 .<= t .<= 290
        @test s["v"] ≈ LD.line_fit(t[k], [e["centroid_lab"] for e in series[k]])[1] rtol = 1e-14
        @test abs(s["v"] - LD.line_fit(t, [e["centroid_lab"] for e in series])[1]) > 1e-4
        @test s["seconds"] == 42
        # the field energy ½ΣE_y²ΔxΔy over the case's πa₀²wτ/8
        @test s["calibration"] ≈ 0.5 * SYN.E0^2 * SYN.nx * SYN.ny * SYN.dx * SYN.dy / (π * 1.9^2 * 10 * 6 / 8) rtol = 1e-12
        # a carrier of wavenumber 1 under a wide envelope: the spectrum's mean k² is near 1, and
        # Yee's 1 − v_g, near k²(Δx² − Δt²)/8, follows it
        @test abs(s["spectral"].k2 - 1) < 0.05
        @test 1 - s["spectral"].vg ≈ (1 - velocities("Yee", SYN.dx, SYN.dy, SYN.dt).vg) * s["spectral"].k2 rtol = 5e-3

        pl = synthetic_run(joinpath(tmp, "pl"); vacuum = false)
        s = LD.summarize(pl)
        @test s["t_end"] == last(SYN.steps) * SYN.dt
        @test s["pm_back"] ≈ 192.0 rtol = 1e-14
        P(xw, px) = Dict("x" => xw .+ 192.0, "px" => px, "py" => fill(0.5, length(xw)), "pz" => fill(0.25, length(xw)), "w" => fill(2.0, length(xw)))
        Jb = objective(P([30.0, 18.0, 5.0], [6.0, 4.5, 8.0]), 192.0)["J"]
        Je = objective(P([26.0, 15.0], [7.0, 9.0]), 192.0)["J"]
        @test s["J_born"] ≈ Jb rtol = 1e-14
        @test s["J_plasma"] ≈ Je rtol = 1e-14
        @test s["J"] ≈ Jb + Je rtol = 1e-14
        @test s["zback"] == LD.zero_at(s["series"])
        @test s["wake"] ≈ -0.01 rtol = 1e-9
    end
end

# Every number of the committed results.json, recomputed from the runs' outputs where they are in
# scripts/runs/ (`scripts/rundata/run-data.sh fetch` of each published.toml under the report's
# runs/, and runs/gridppc-gpu's two tarballs unpacked into scripts/runs/gridppc-gpu/{plain,cg}).
function same(a, b; path = "")
    if a isa AbstractDict
        b isa AbstractDict && Set(keys(a)) == Set(keys(b)) || return [path * " keys"]
        return reduce(vcat, [same(a[k], b[k]; path = path * "/" * k) for k in keys(a) if k != "seconds"]; init = String[])
    elseif a isa AbstractVector
        b isa AbstractVector && length(a) == length(b) || return [path * " length"]
        return reduce(vcat, [same(a[i], b[i]; path = "$path[$i]") for i in eachindex(a)]; init = String[])
    elseif a isa Real && b isa Real
        return isapprox(a, b; rtol = 1e-9, atol = 1e-300) ? String[] : ["$path: $a ≠ $b"]
    else
        return isequal(a, b) ? String[] : ["$path: $a ≠ $b"]
    end
end

@testset "T-1296 results.json is what lowdisp.jl recomputes from the run data [A7, WP-095]" begin
    runs = joinpath(dirname(REPORT), "..", "scripts", "runs")
    names = filter(d -> isdir(joinpath(REPORT, "runs", d)), readdir(joinpath(REPORT, "runs")))
    have = isdir(joinpath(runs, "gridppc-gpu", "cg")) && all(d -> isdir(joinpath(runs, d)), names)
    if have
        res = JSON.parse(JSON.json(LD.collect_results(runs, joinpath(runs, "gridppc-gpu"))))
        diff = same(JSON.parsefile(joinpath(REPORT, "results.json")), res)
        isempty(diff) || println(join(first(diff, 20), "\n"))
        @test isempty(diff)
    else
        println("T-1296 skipped: the run data of reports/wp-095-field-solver-dispersion/runs is not in scripts/runs/")
    end
end

# pm_solver.jl's numerics: born_numerics's (Reference mode, its absorbers) with the solver and the
# gather the run names
module PMSolver
include(joinpath(dirname(dirname(@__DIR__)), "lowdisp", "pm_solver.jl"))
end

@testset "T-1297 pm_solver.jl runs the case's numerics with the solver and the gather it names [A2, WP-095]" begin
    for (solver, gather) in (("Yee", "compensated"), ("M4", "compensated"), ("M4", "plain")), (ppl, ny) in ((16, 1), (32, 2), (64, 4))
        num = PMSolver.numerics(ppl, ny, solver, gather)
        ref = PMSolver.born_numerics(ppl, ny; gather = gather == "compensated" ? CompensatedGather(; k = 1) : nothing)
        @test num.solver isa (solver == "M4" ? M4 : Yee)
        @test num.mode == ref.mode && num.absorber.cells == ref.absorber.cells && num.back_absorber.cells == ref.back_absorber.cells
        @test gather == "plain" ? num.gather === nothing === ref.gather : num.gather.k == ref.gather.k == 1
    end
    @test_throws ErrorException PMSolver.numerics(32, 2, "Lehe", "plain")
    @test_throws ErrorException PMSolver.numerics(32, 2, "Yee", "galerkin")
end

end # module
