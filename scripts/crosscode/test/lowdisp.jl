# Tests of the field solver dispersion study (scripts/lowdisp/lowdisp.jl, WP-095), included by runtests.jl.
module LowDispTests

using Test, SHA, JSON
using ParticleMeshElectromagnetic: m4_wavenumber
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
    @test objective(nothing, 0.0)["J"] == 0
    # ParticleMesh's window back moves by whole cells from t = 108
    @test LD.pm_back(100.0, 0.2) == 0 && LD.pm_back(108.0 + 1.03, 0.2) ≈ 1.0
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
end

end # module
