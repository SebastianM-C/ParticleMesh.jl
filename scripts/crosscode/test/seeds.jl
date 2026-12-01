# Tests of the oblique seed extension (WP-025): the case and the post hoc checks (the run scripts
# are CrossCode's test, the relativistic theory LinearModes'). Included by runtests.jl.

const REPORTS = normpath(joinpath(CC, "..", "..", "reports"))

@testset "T-390 the 32-seed oblique case extends WP-017's four-seed case by seeds alone [A5, A7, WP-025]" begin
    c = load_case("landau-oblique-2d")
    old = TOML.parsefile(joinpath(REPORTS, "crosscode-picongpu", "smilei-landau-oblique-2d-bc8fd6af", "case.toml"))
    seeds, oldseeds = case_seeds(c), collect(Int, old["numerics"]["seeds"])
    @test oldseeds == [20261031, 20262031, 20263031, 20264031]
    @test length(seeds) == 32 && allunique(seeds)
    @test seeds[1:4] == oldseeds                       # WP-017's seeds stay in the ensemble, first
    @test minimum(diff(sort(seeds))) > prod(SmileiDeck.smilei_parameters(c).number_of_patches)
    # apart from the seed list, the case is the one WP-017's runs used: grid, time, numerics,
    # species, diagnostics and every observable, the ensemble rule included
    strip_seeds(x) = (y = delete!(copy(x), "_path"); y["numerics"] = delete!(copy(y["numerics"]), "seeds"); y)
    @test strip_seeds(c) == strip_seeds(old)
    @test c["observables"]["damping_rate_mode_ensemble"] == old["observables"]["damping_rate_mode_ensemble"]
    # the generators run every seed: one namelist per seed in Smilei, one entry per seed in PIConGPU
    p = PIConGPUDeck.picongpu_parameters(c)
    @test p.seeds == seeds
    @test count(s -> occursin("random_seed = $s,", namelist(c; seed = s)), seeds) == 32
end

include(joinpath(CC, "subensembles.jl"))
include(joinpath(CC, "landau_relativistic.jl"))
using .Theory: landau_root, landau_rate_relativistic, thermal_load
using JSON
using Random: Xoshiro

@testset "T-392 sub-ensembles are the ensemble rule on disjoint groups of seeds [A7, WP-025]" begin
    # Synthetic seed coefficients: a damped standing wave plus independent noise per seed, on
    # the oblique case's dump grid; run b damps faster than run a.
    c = load_case("landau-oblique-2d")
    dt = c["time"]["dt"] * c["diagnostics"]["fields_every"]
    t = collect(0:dt:c["time"]["t_end"])
    rng = Xoshiro(392)
    wave(γ) = 3e-4 .* exp.(-γ .* t) .* cos.(1.4 .* t)
    noisy(γ) = [wave(γ) .+ 2e-6 .* complex.(randn(rng, length(t)), randn(rng, length(t))) for _ in 1:8]
    ca, cb = noisy(0.15), noisy(0.17)
    o = c["observables"]["damping_rate_mode_ensemble"]
    mktempdir() do root
        dirs = map(("a", "b"), (ca, cb)) do n, cs
            d = mkpath(joinpath(root, n))
            cp(c["_path"], joinpath(d, "case.toml"))
            open(io -> JSON.print(io, Dict("t" => t, "seeds" => collect(1:8), "re" => [real.(x) for x in cs],
                "im" => [imag.(x) for x in cs])), joinpath(d, "seed-coefficients.json"), "w")
            d
        end
        tt, ss, cc = seed_coefficients(dirs[1])
        @test tt == t && ss == 1:8 && cc == ca                       # the coefficients round-trip exactly
        r = subensembles(dirs..., joinpath(root, "out"))
        rule(cs) = ensemble_damping(t, cs; fit_start = o["fit_start"], floor_factor = o["floor_factor"])
        @test r["g4"]["groups"] == 2 && r["g8"]["groups"] == 1
        @test r["g4"]["a"]["fits"][2]["gamma"] == rule(ca[5:8]).gamma   # group 2 holds seeds 5 to 8
        @test r["g4"]["a"]["fits"][1]["indices"] == 1:4
        @test r["g8"]["b"]["fits"][1]["gamma"] == rule(cb).gamma
        @test r["g8"]["difference_b_minus_a"][1] == rule(cb).gamma - rule(ca).gamma
        @test r["g4"]["a"]["sd_gamma"] ≈ abs(rule(ca[1:4]).gamma - rule(ca[5:8]).gamma) / sqrt(2)
        for (cs, γ) in ((ca, 0.15), (cb, 0.17))         # the rule sees each rate within 3 jackknife errors
            e = rule(cs)
            @test abs(e.gamma - γ) < 3 * e.jackknife.stderr
        end
        # the window of all the maxima the rule took is the rule's own fit
        fm = r["first_maxima"]["a"]
        na = length(rule(ca).used)
        @test r["first_maxima"]["rule_maxima"] == [na, length(rule(cb).used)]
        @test only(x for x in fm if x["maxima"] == na)["gamma"] ≈ rule(ca).gamma rtol = 1e-12
        @test length(fm) == max(na, length(rule(cb).used)) - 2
        @test first(fm)["maxima"] == 3
        @test all(c -> c["difference_b_minus_a"] == r["first_maxima"]["b"][c["maxima"] - 2]["gamma"] - fm[c["maxima"] - 2]["gamma"],
                  r["first_maxima"]["common"])
        # the group mean of the jackknife errors is the mean over the groups
        g4 = r["g4"]["a"]
        @test g4["mean_jackknife_stderr"] ≈ mean(f["jackknife_stderr"] for f in g4["fits"]) rtol = 1e-14
        # resampling: every bootstrap sample and every leave-one-out fit counted once
        rs = r["resampling"]["a"]
        @test sum(values(rs["bootstrap_maxima_used"])) == rs["bootstrap_samples"]
        @test sum(values(rs["jackknife_maxima_used"])) == 8
        @test rs["valid_splits"] == rs["random_splits"] && rs["gamma"] == rule(ca).gamma
        @test r["resampling"]["bootstrap_difference_sd"] ≈ hypot(rs["bootstrap_gamma_sd"], r["resampling"]["b"]["bootstrap_gamma_sd"])
        @test isfile(joinpath(root, "out", "subensembles.png")) && isfile(joinpath(root, "out", "subensembles.json"))
    end
end

@testset "T-393 the fixed-window jackknife is the rule's when every leave-one-out fit takes the same maxima [A7, WP-025]" begin
    c = load_case("landau-oblique-2d")
    dt = c["time"]["dt"] * c["diagnostics"]["fields_every"]
    t = collect(0:dt:c["time"]["t_end"])
    # noise-free seeds that differ in their rate: one stop for every subset, a non-zero jackknife
    cs = [complex.(3e-4 .* exp.(-(0.15 + 0.002 * (j - 4.5)) .* t) .* cos.(1.4 .* t)) for j in 1:8]
    e = ensemble_damping(t, cs; fit_start = 3.0, floor_factor = 10.0)
    loo = [damping_from_peaks(t, ensemble_energy(cs[setdiff(1:8, j)]); fit_start = 3.0, floor_factor = 10.0).used for j in 1:8]
    @test all(==(e.used), loo)                         # the condition: one stop for all leave-one-out fits
    w = first_maxima_fits(t, cs, e.used)
    @test w[end]["maxima"] == length(e.used)
    @test w[end]["gamma"] == e.gamma
    @test w[end]["jackknife_stderr"] ≈ e.jackknife.stderr rtol = 1e-12
    @test e.jackknife.stderr > 1e-4                    # not the trivial 0 = 0
end

# Two parsed JSON records equal up to floating-point summation order: numbers to `rtol`, all
# else exactly (another CPU may sum in another order, so the last bits may differ).
json_close(a::AbstractDict, b::AbstractDict; rtol) = Set(keys(a)) == Set(keys(b)) && all(json_close(a[k], b[k]; rtol) for k in keys(a))
json_close(a::AbstractVector, b::AbstractVector; rtol) = length(a) == length(b) && all(json_close(x, y; rtol) for (x, y) in zip(a, b))
json_close(a::Real, b::Real; rtol) = a isa AbstractFloat || b isa AbstractFloat ? isapprox(a, b; rtol) : a == b
json_close(a, b; rtol) = a == b

@testset "T-395 the committed 32-seed records are what their code computes from the committed coefficients [A4, A7, WP-025]" begin
    R = joinpath(REPORTS, "crosscode-picongpu")
    runs = [joinpath(R, "smilei-landau-oblique-2d-431f4192"), joinpath(R, "picongpu-landau-oblique-2d-fp64-431f4192")]
    c = load_case("landau-oblique-2d")
    o = c["observables"]["damping_rate_mode_ensemble"]
    for r in runs
        t, s, cs = seed_coefficients(r)
        @test s == case_seeds(c)                       # the case's seeds, in its order
        e = ensemble_damping(t, cs; fit_start = o["fit_start"], floor_factor = o["floor_factor"])
        ob = JSON.parsefile(joinpath(r, "observables.json"))
        @test e.gamma ≈ ob["measured"] rtol = 1e-12
        @test e.jackknife.stderr ≈ ob["measured_stderr"] rtol = 1e-12
        @test length(e.used) == ob["maxima_used"]
    end
    mktempdir() do out
        # the sub-ensembles and the theory comparison regenerate (bit for bit on the machine that
        # wrote them; to 1e-12 elsewhere, where the summation order may differ)
        r = subensembles(runs..., joinpath(out, "sub"))
        @test json_close(JSON.parsefile(joinpath(out, "sub", "subensembles.json")),
                         JSON.parsefile(joinpath(R, "subensembles-landau-oblique-2d-431f4192", "subensembles.json")); rtol = 1e-12)
        compare_theory(runs, joinpath(out, "th"))
        @test json_close(JSON.parsefile(joinpath(out, "th", "landau-relativistic.json")),
                         JSON.parsefile(joinpath(R, "landau-relativistic-431f4192", "landau-relativistic.json")); rtol = 1e-12)
        @test !json_close(Dict("a" => [1.0, 2.0]), Dict("a" => [1.0, 2.0 + 1e-9]); rtol = 1e-12)   # the helper still sees a real change
        @test !json_close(Dict("a" => 1), Dict("b" => 1); rtol = 1e-12)
        # the guards: other seeds, another case
        mkpath(joinpath(out, "b2"))
        cp(joinpath(runs[2], "case.toml"), joinpath(out, "b2", "case.toml"))
        t, s, cs = seed_coefficients(runs[2])
        write_seed_coefficients(joinpath(out, "b2"), t, reverse(s), cs; observable = "x")
        @test_throws ErrorException subensembles(runs[1], joinpath(out, "b2"), joinpath(out, "x"))
        write(joinpath(out, "b2", "case.toml"), replace(read(joinpath(runs[2], "case.toml"), String), "floor_factor = 10.0" => "floor_factor = 11.0"; count = 1))
        write_seed_coefficients(joinpath(out, "b2"), t, s, cs; observable = "x")
        @test_throws ErrorException subensembles(runs[1], joinpath(out, "b2"), joinpath(out, "x"))
        # the coefficients round-trip exactly, real and imaginary parts in place
        w = [complex.(randn(Xoshiro(395), 5), randn(Xoshiro(396), 5)) for _ in 1:3]
        write_seed_coefficients(out, collect(0.0:4.0), [1, 2, 3], w; observable = "x")
        @test seed_coefficients(out) == (collect(0.0:4.0), [1, 2, 3], w)
    end
end

include(joinpath(CC, "seed_count.jl"))
include(joinpath(CC, "ensemble_report.jl"))
using .EnsembleReport: EnsembleReport

@testset "T-396 the seed-count design and the plot labels [A7, WP-025]" begin
    four = joinpath(REPORTS, "crosscode-picongpu", "smilei-landau-oblique-2d-bc8fd6af")
    # calibrate's M: the per-seed noise is the run's whatever M is; M = the run's own is the default
    a, b = calibrate(four; R = 40, M = 16), calibrate(four; R = 40)
    @test a["noise_per_seed"] == b["noise_per_seed"] && a["M"] == 16 && b["M"] == 4
    @test calibrate(four; R = 40, M = 4)["gammas"] == b["gammas"]
    @test 0.3 < a["sd_gamma"] / b["sd_gamma"] < 0.75   # about 1/2 for four times the seeds
    # difference_spread: root sum of squares per M, the jackknife scaled as √(M₀/M)
    mktempdir() do d
        ra, rb = mkpath(joinpath(d, "a")), mkpath(joinpath(d, "b"))
        for (r, jk) in ((ra, 0.006), (rb, 0.008))
            open(io -> JSON.print(io, Dict("measured_stderr" => jk, "M" => 4)), joinpath(r, "observables.json"), "w")
        end
        res = [Dict{String,Any}("run" => n, "M" => M, "sd_gamma" => sd / sqrt(M)) for (n, sd) in (("a", 3.0), ("b", 4.0)) for M in (4, 16)]
        ds = difference_spread(res, [ra, rb], [4, 16])
        @test ds["sd_difference_synthetic"] ≈ [2.5, 1.25]
        @test ds["sd_difference_measured_jackknife_scaled"] ≈ [0.01, 0.005]
        @test_throws ErrorException difference_spread(res, [ra, ra], [4, 16])
    end
    # the 2D ensemble's label names its projection; 1D keeps Ex
    @test EnsembleReport.signal_label(load_case("landau-oblique-2d")) == ("Ê", "(E·k̂) of mode [2, 1]")
    @test EnsembleReport.signal_label(load_case("landau")) == ("Ê₁", "Ex")
end
