# Tests of LinearModes, the linear theory of the cross-code cases and the fits that measure it:
#   julia +1.13 --project=lib/LinearModes -e 'using Pkg; Pkg.test()'
using Test
using TOML
using Random: Xoshiro, randn, rand
using Statistics: mean, std, var
using LinearModes: LinearModes, Theory, Observables, Ensemble
using .Theory, .Observables, .Ensemble

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
"A case file of scripts/crosscode/cases/, parsed: the theory values the cases record."
load_case(name) = TOML.parsefile(joinpath(REPO, "scripts", "crosscode", "cases", name * ".toml"))

# Narrowband noise like the thermal Langmuir fluctuations of a PIC run: K complex sinusoids with
# random frequencies in [1, 2) ω_p, random phases and Gaussian amplitudes, mean energy σ².
function narrowband_noise(rng, t, σ; K = 24)
    ωk = 1 .+ rand(rng, K)
    φ = 2π .* rand(rng, K)
    a = randn(rng, ComplexF64, K) .* (σ / sqrt(K))
    return [sum(a .* cis.(ωk .* ti .+ φ)) for ti in t]
end

@testset "T-160 linear-theory values of the 1D cases [A5, WP-003]" begin
    landau = load_case("landau")
    obs = landau["observables"]["damping_rate"]
    e = landau["species"][1]
    kλ = (2π / landau["grid"]["length"]) * e["thermal_velocity"] / sqrt(e["density"])
    @test kλ ≈ 0.5 rtol = 1e-14
    ω = landau_root(kλ)
    @test abs(Theory.landau_dispersion(ω, kλ)) < 1e-12
    @test -imag(ω) ≈ obs["theory"] rtol = 1e-12
    @test real(ω) ≈ obs["theory_frequency"] rtol = 1e-12
    # toward small k: close to the Bohm–Gross frequency √(1 + 3k²λ²), weakly damped
    ω_small = landau_root(0.2)
    @test abs(Theory.landau_dispersion(ω_small, 0.2)) < 1e-10
    @test real(ω_small) ≈ sqrt(1 + 3 * 0.2^2) rtol = 1e-2
    @test 0 < -imag(ω_small) < 1e-3 * -imag(ω)

    ts = load_case("two-stream")
    obs = ts["observables"]["growth_rate"]
    b = ts["species"][2]
    v0 = b["drift"]
    kv0 = (2π / ts["grid"]["length"]) * v0 / sqrt(2b["density"])
    @test kv0 ≈ sqrt(3 / 8) rtol = 1e-14
    @test two_stream_cold_growth(kv0) ≈ obs["theory_nonrelativistic"] rtol = 1e-12
    @test obs["theory_nonrelativistic"] ≈ 1 / (2sqrt(2)) rtol = 1e-12
    @test two_stream_cold_growth(kv0; gamma0 = 1 / sqrt(1 - v0^2)) ≈ obs["theory"] rtol = 1e-12
    # the γ returned solves the dispersion relation: ω = iγ
    γ = obs["theory"]; γ0 = 1 / sqrt(1 - v0^2)
    D = 1 - (1 / (2γ0^3)) * (1 / (im * γ - kv0)^2 + 1 / (im * γ + kv0)^2)
    @test abs(D) < 1e-12
    @test two_stream_cold_growth(1.5) == 0
end

@testset "T-161 rate fits recover known rates on synthetic signals [WP-003]" begin
    γ, ω = 0.15, 1.4
    t = collect(0:0.01:30)
    U = exp.(-2γ .* t) .* cos.(ω .* t) .^ 2 .+ 1e-9
    r = damping_from_peaks(t, U; fit_start = 1.0, floor_factor = 10.0)
    @test r.gamma ≈ γ rtol = 1e-3
    @test r.omega ≈ ω rtol = 1e-2
    @test all(>(10 * r.floor), r.U_fit)

    g = 0.35
    U2 = @. min(1e-8 * exp(2g * t), 1e-2) * (1 + 1e-3 * sin(7t))
    r2 = growth_from_window(t, U2; window = (1e-3, 3e-2))
    @test r2.gamma ≈ g rtol = 1e-2
    @test all(u -> 1e-3 * r2.U_max <= u <= 3e-2 * r2.U_max, r2.U_fit)
    # a later nonlinear bounce higher than the first saturation does not move the window
    sat = 10.0
    U3 = @. ifelse(t < sat, 1e-8 * exp(2g * t),
        1e-8 * exp(2g * sat) * (0.6 + 0.4 * cos(1.5 * (t - sat))) * (1 + 0.08 * (t - sat)))
    @test argmax(U3) > findfirst(>(sat + 4), t)          # the global maximum is a later bounce
    r3 = growth_from_window(t, U3; window = (1e-3, 3e-2))
    @test r3.t_max ≈ sat atol = 0.5
    @test r3.gamma ≈ g rtol = 1e-2
    # a first local maximum below 10 % of the global maximum (a noise wiggle) is skipped: the anchor
    # falls through to the next maximum
    U4 = @. 0.05 * exp(-((t - 5) / 0.5)^2) + exp(-((t - 20) / 3)^2) + 1e-6
    @test any(i -> isapprox(t[i], 5; atol = 0.02), local_maxima(U4))    # the early wiggle is a local maximum ...
    @test U4[findfirst(>=(4.9), t)] < 0.1 * maximum(U4)                  # ... below the threshold
    r4 = growth_from_window(t, U4; window = (1e-3, 3e-2))
    @test r4.t_max ≈ 20 atol = 0.05
    @test r4.U_max ≈ maximum(U4)

    f = [3cos(2π * 2 * j / 16 + 0.3) + 0.5 for j in 0:16]   # 16 points plus the periodic duplicate
    @test mode_amplitude(reshape(f, :, 1), 2)[1] ≈ 3 rtol = 1e-12
end

@testset "T-180 ensemble fit recovers a damping rate; the floor falls as 1/M [A5, A7, WP-012]" begin
    γ, ω = 0.1534, 1.4157
    t = collect(0:0.0373:50)
    signal = exp.(-γ .* t) .* cos.(ω .* t) .* cis(0.4)    # a standing wave's mode coefficient
    # without noise the ensemble of identical seeds is the signal itself
    e0 = ensemble_damping(t, [signal, signal, signal]; fit_start = 3.0, floor_factor = 10.0)
    @test e0.ok
    @test e0.gamma ≈ γ rtol = 1e-3
    # 60 realizations of M = 8 seeds with independent noise, σ² = 3e-3 of the initial energy:
    # the jackknife standard error over seeds covers the error like a standard error should
    # (about 68 % within 1σ), and no realization is off by more than 4σ
    M, R, σ = 8, 60, sqrt(3e-3)
    pulls = Float64[]
    for r in 1:R
        rng = Xoshiro(1000r + M)
        e = ensemble_damping(t, [signal .+ narrowband_noise(rng, t, σ) for _ in 1:M]; fit_start = 3.0, floor_factor = 10.0)
        @test e.ok && e.M == M && length(e.used) >= 3
        @test isfinite(e.jackknife.stderr) && e.jackknife.stderr > 0
        push!(pulls, (e.gamma - γ) / e.jackknife.stderr)
    end
    @test mean(abs.(pulls) .<= 1) >= 0.5
    @test maximum(abs, pulls) <= 4
    # the stderr is the jackknife's, √((M−1)/M Σ (γ₋ₛ − γ̄₋)²) over the leave-one-out fits (Efron),
    # which the coverage check above cannot tell from a slightly larger one
    rng = Xoshiro(7)
    cs = [signal .+ narrowband_noise(rng, t, σ) for _ in 1:M]
    e = ensemble_damping(t, cs; fit_start = 3.0, floor_factor = 10.0)
    loo = e.jackknife.gamma
    @test length(loo) == M && all(isfinite, loo) && !allequal(loo)
    @test loo[2] == ensemble_damping(t, cs[[1; 3:M]]; fit_start = 3.0, floor_factor = 10.0).gamma
    @test e.jackknife.stderr ≈ sqrt((M - 1) / M * sum(abs2, loo .- mean(loo))) rtol = 1e-14
    # on the runs' own time grid (t ≤ 25, fields every 4 steps) and noise (per seed 2.5e-3 of the
    # initial energy), where the floor window still holds signal: the jackknife still covers. The
    # whole initial amplitude is modal here, so the signal-to-noise ratio is about twice the runs'
    # (their non-modal part has phase-mixed away by fit_start); a coverage check, not a calibration.
    tr = collect(0:4*0.0093266:25)
    sr = exp.(-γ .* tr) .* cos.(ω .* tr)
    pr = Float64[]
    for r in 1:R
        rng = Xoshiro(4242r)
        e = ensemble_damping(tr, [sr .+ narrowband_noise(rng, tr, sqrt(2.5e-3)) for _ in 1:M]; fit_start = 3.0, floor_factor = 10.0)
        e.ok && isfinite(e.jackknife.stderr) && push!(pr, (e.gamma - γ) / e.jackknife.stderr)
    end
    @test length(pr) >= R - 2
    @test mean(abs.(pr) .<= 1) >= 0.5
    @test mean(abs.(pr) .<= 2) >= 0.85
    # the fitted floor (median of the last 20 % of |⟨Ê⟩|²) at M seeds against one seed, on a grid
    # long enough (t ≤ 50) for the floor window to hold noise only: the ratio is M within three
    # standard errors from the spread over realizations
    for Mk in (4, 16)
        f1, fM = Float64[], Float64[]
        for r in 1:R
            rng = Xoshiro(7919r + Mk)
            cs = [signal .+ narrowband_noise(rng, t, σ) for _ in 1:Mk]
            push!(fM, ensemble_damping(t, cs; fit_start = 3.0, floor_factor = 10.0).floor)
            push!(f1, ensemble_damping(t, cs[1:1]; fit_start = 3.0, floor_factor = 10.0).floor)
        end
        ratio = mean(f1) / mean(fM)
        δ = ratio * sqrt(var(f1) / (R * mean(f1)^2) + var(fM) / (R * mean(fM)^2))
        @test abs(ratio - Mk) <= 3δ
        @test δ < Mk / 4                                   # the check has power
    end
    # the complex coefficient keeps the phase that mode_amplitude drops
    f = [3cos(2π * j / 16 + 0.3) for j in 0:16]
    c = only(mode_coefficient(reshape(f, :, 1), 1))
    @test abs(c) ≈ 3 rtol = 1e-12
    @test angle(c) ≈ 0.3 rtol = 1e-12
    @test abs(c) ≈ only(mode_amplitude(reshape(f, :, 1), 1)) rtol = 1e-14
end

@testset "T-183 seed aggregation: mean and spread, refusal of a failed seed [A7, WP-012]" begin
    rng = Xoshiro(183)
    μ, σ, M = 0.15, 0.02, 400
    fits = [(; gamma = μ + σ * randn(rng), ok = true, reason = "") for _ in 1:M]
    a = aggregate_seeds(1:M, fits)
    @test a.M == M
    @test abs(a.mean - μ) <= 3σ / sqrt(M)
    @test abs(a.std - σ) <= 3σ / sqrt(2(M - 1))          # standard error of a sample std
    @test a.stderr ≈ a.std / sqrt(M)
    # one failed seed refuses the whole aggregation and is named
    bad = copy(fits)
    bad[7] = (; gamma = NaN, ok = false, reason = "fewer than three maxima in the ensemble fit")
    err = try
        aggregate_seeds(101:100+M, bad); nothing
    catch e
        e
    end
    @test err isa SeedRefused
    @test err.seeds == [107]
    @test occursin("seed 107", sprint(showerror, err))
    # damping_from_peaks results (no `ok` field) fail when γ is NaN: a pure-noise series
    t = collect(0:0.05:25)
    noisy = abs2.(narrowband_noise(Xoshiro(1), t, 1.0))
    r = damping_from_peaks(t, noisy; fit_start = 3.0, floor_factor = 10.0)
    @test !isfinite(r.gamma)
    @test_throws SeedRefused aggregate_seeds([1, 2], [r, (; gamma = 0.1, t_fit = [1.0, 2.0, 3.0])])
end

@testset "T-186 a fit with too few points is refused, not reported [A5, WP-012]" begin
    t = collect(0:0.24:40)                                 # two-stream field dumps every 32 steps
    g = 0.35
    U = @. min(1e-8 * exp(2g * t), 1e-2)
    r = growth_from_window(t, U; window = (1e-3, 3e-2))
    c = checked_fit(r; min_points = 5)
    @test c.usable && c.gamma == r.gamma && c.points == length(r.t_fit)
    @test c.points >= 5
    # a window that the cadence crosses in four samples
    tc = collect(0:1.6:40)
    rc = growth_from_window(tc, @. min(1e-8 * exp(2g * tc), 1e-2); window = (1e-3, 3e-2))
    cc = checked_fit(rc; min_points = 5)
    @test !cc.usable && cc.gamma === nothing && cc.points < 5
    @test occursin("points", cc.flag)
    # a failed fit (NaN) is refused too
    @test !checked_fit((; gamma = NaN, gamma_stderr = NaN, t_fit = Float64[])).usable
end

@testset "T-187 the seed scatter measures the noise of the mean without the signal [A5, WP-012]" begin
    t = collect(0:0.0373:50)
    signal = 0.3 .* exp.(-0.02 .* t) .* cos.(1.4 .* t)        # a large coherent part that must not enter
    M, R, σ = 8, 40, sqrt(3e-3)
    est = Float64[]
    for r in 1:R
        rng = Xoshiro(31r)
        cs = [signal .+ narrowband_noise(rng, t, σ) for _ in 1:M]
        sc = seed_scatter(cs, eachindex(t))
        push!(est, sc.noise_of_mean)
        @test sc.noise_per_seed ≈ M * sc.noise_of_mean
    end
    # the noise of each seed has mean energy σ² (over amplitudes and phases), so that of the mean is σ²/M
    @test abs(mean(est) / (σ^2 / M) - 1) <= 3 * std(est) / sqrt(R) / (σ^2 / M) + 0.05
    # noise shared by all seeds cancels in the scatter like the signal: the scatter is no independence test
    shared = narrowband_noise(Xoshiro(5), t, σ)
    @test seed_scatter([signal .+ shared for _ in 1:M], eachindex(t)).noise_of_mean ≈ 0 atol = 1e-30
end
include("relativistic.jl")
include("weibel.jl")
include("filter.jl")
include("package.jl")
