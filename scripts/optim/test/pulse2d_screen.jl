# Tests of WP-099's screening of the 2D pulse-shape box: pulse2d_screen.jl and its report. Included
# by scripts/optim/test/runtests.jl after WP-087's tests; on its own:
#   julia +1.13 --project=scripts -e 'using Test; include("scripts/optim/test/pulse2d_screen.jl")'
using Test
using ForwardDiff: ForwardDiff
isdefined(@__MODULE__, :sobol_points) || include(joinpath(@__DIR__, "..", "pulse2d_screen.jl"))
isdefined(@__MODULE__, :screen_report) || include(joinpath(@__DIR__, "..", "pulse2d_screen_report.jl"))

"WP-087's case at λ₀/8 read at t = 190 (as T-1183's `pulse_small`), as one record of `pulse_run_point`."
screen_small(x; kw...) = pulse_run_point(x; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, read = (; rise = (0.5, 3.0), fade = BCASE.fade), kw...)

@testset "T-1340 the Sobol design over the pulse's box: inside it, the same on every machine, extensible, and stratified in each parameter [WP-099]" begin
    pts = sobol_points(32)
    @test length(pts) == 32 && pts[1] == PULSE_BOX.lo
    @test pts[2] == (PULSE_BOX.lo .+ PULSE_BOX.hi) ./ 2                  # the sequence's second point is the centre
    @test all(p -> all(PULSE_BOX.lo .<= p .< PULSE_BOX.hi), pts)
    @test sobol_points(16) == pts[1:16] && sobol_points(32) == pts
    # a (t, 5, 5)-net: each parameter's projection of the first 32 points puts one point into each of 32 bins
    u = sobol_unit(32)
    @test pts == [PULSE_BOX.lo .+ v .* (PULSE_BOX.hi .- PULSE_BOX.lo) for v in u]
    @test u[2] == fill(0.5, 5) && u[3] == [0.75, 0.25, 0.25, 0.25, 0.75]     # Joe and Kuo's direction numbers, as Sobol.jl 1.5 has them
    for i in 1:5
        @test sort([floor(Int, 32 * v[i]) for v in u]) == 0:31
    end
    @test length(unique(pts)) == 32
    @test_throws ArgumentError sobol_points(0)
end

@testset "T-1341 the active subspace's estimator reproduces closed forms: a ridge function's rank-one matrix and two orthogonal ridges' eigenvalues, in the box's unit coordinates [WP-099]" begin
    # the unit coordinates and the gradient's chain rule
    @test unit_coords(PULSE_BOX.lo) == fill(-1.0, 5)
    @test unit_coords(PULSE_BOX.hi) ≈ fill(1.0, 5) rtol = 1e-15
    c = [0.3, -2.0, 1.5, 0.07, 0.01]
    Jx(x) = sum(c .* x) + 0.5 * x[1] * x[4]
    x = [90.0, 0.1, -0.2, 3.0, 5.0]
    xu(u) = PULSE_BOX.lo .+ (u .+ 1) .* box_halfwidth()
    @test unit_gradient(ForwardDiff.gradient(Jx, x)) ≈ ForwardDiff.gradient(u -> Jx(xu(u)), unit_coords(x)) rtol = 1e-14
    # a ridge function J = sin(aᵀu): ∇J = cos(aᵀu)·a, so C = mean(cos²)·aaᵀ, of rank one
    a = [0.5, -1.0, 2.0, 0.25, 0.0]
    U = [2 .* v .- 1 for v in sobol_unit(64)]
    G = reduce(vcat, (cos(dot(a, u)) .* a)' for u in U)
    s = active_subspace(G)
    @test s.λ[1] ≈ mean(cos(dot(a, u))^2 for u in U) * sum(abs2, a) rtol = 1e-13
    @test all(s.λ[2:end] .< 1e-14 * s.λ[1])
    @test s.W[:, 1] ≈ a ./ norm(a) rtol = 1e-12                              # signed with its largest component positive
    @test s.W' * s.W ≈ Matrix(1.0LinearAlgebra.I, 5, 5) atol = 1e-13
    bs = bootstrap_subspace(G; B = 200)
    @test bs.dist[1] < 1e-10 && bs.dist_hi[1] < 1e-10                      # every resample sees the same one direction
    @test bootstrap_subspace(G; B = 200).lo == bs.lo                         # the same resamples on every call
    @test all(bs.lo .<= bs.λ .* (1 + 1e-12) .+ 1e-30) && all(bs.λ .<= bs.hi .* (1 + 1e-12) .+ 1e-30)
    # two orthogonal ridges J = (aᵀu)²/2 + bᵀu over a sample symmetric under u → −u: eigenvalues mean((aᵀu)²)·|a|² and |b|²
    b = [2.0, 1.0, 0.0, 0.0, 3.0]
    b .-= dot(a, b) / dot(a, a) .* a
    Us = [U; [-u for u in U]]
    G2 = reduce(vcat, (dot(a, u) .* a .+ b)' for u in Us)
    s2 = active_subspace(G2)
    λa = mean(dot(a, u)^2 for u in Us) * sum(abs2, a)
    @test sort(s2.λ[1:2]; rev = true) ≈ sort([λa, sum(abs2, b)]; rev = true) rtol = 1e-12
    @test all(s2.λ[3:end] .< 1e-13 * s2.λ[1])
    k = λa > sum(abs2, b) ? (1, 2) : (2, 1)
    @test abs(dot(s2.W[:, k[1]], a)) ≈ norm(a) rtol = 1e-12
    @test abs(dot(s2.W[:, k[2]], b)) ≈ norm(b) rtol = 1e-12
    # the distance of two spans: zero for the same span in another basis, one for orthogonal spans
    W = s2.W
    R = [cos(0.4) -sin(0.4); sin(0.4) cos(0.4)]
    @test subspace_distance(W, [W[:, 1:2] * R W[:, 3:end]], 2) < 1e-14
    @test subspace_distance(W, W[:, [3, 4, 1, 2, 5]], 2) ≈ 1 rtol = 1e-12
    # the resamples: M draws with replacement from all M rows, each row drawn about once per resample
    M = 40
    draws = reduce(vcat, (bootstrap_indices(M, b) for b in 1:500))
    @test length(bootstrap_indices(M, 7)) == M && extrema(draws) == (1, M)
    counts = [count(==(i), draws) for i in 1:M] ./ 500
    @test all(0.8 .< counts .< 1.2) && bootstrap_indices(M, 3) != bootstrap_indices(M, 4)
    # on samples with a spread, the intervals have a width and the distances are the medians of the resamples' own
    Gn = reduce(vcat, ([2 * uniform01(5, j, i) - 1 for i in 1:5] .* [3.0, 2.0, 1.0, 0.5, 0.25])' for j in 1:M)
    bn = bootstrap_subspace(Gn; B = 300)
    @test all(bn.lo .< bn.λ .< bn.hi)
    @test bn.λs[1, :] == active_subspace(Gn[bootstrap_indices(M, 1), :]).λ
    @test bn.ds[2, 1] ≈ subspace_distance(active_subspace(Gn).W, active_subspace(Gn[bootstrap_indices(M, 2), :]).W, 1) rtol = 1e-14
    @test bn.dist == [quantile(bn.ds[:, k], 0.5) for k in 1:4] && all(0 .< bn.dist .< bn.dist_hi)
end

@testset "T-1342 the vacuum peak of a pupil beam: defocus and tilt move it by their exact amounts, the implicit derivatives match differences, and P₄ at WP-087's optima puts it past the focus [WP-087, WP-099]" begin
    b0 = pulse_shape(collect(PCASE.x0)).profile
    ξ0, y0 = beam_peak(b0)
    @test abs(ξ0) < 1e-9 && abs(y0) < 1e-9                                  # the unaberrated focus
    na = b0.na
    for a2 in (0.02, -0.05)
        b = with_aberrations(b0, (0.0, a2))
        p = peak_derivatives(b)
        @test p.ξ ≈ 6π * a2 / na^2 rtol = 1e-9
        @test abs(p.y) < 1e-9  # defocus: U(ξ, y) = U₀(ξ − 6πa₂/na², y), PupilBeam's docstring
        @test p.dξ[2] ≈ 6π / na^2 rtol = 1e-7
        @test abs(p.dy[2]) < 1e-7 * 6π / na^2
    end
    # far from the focus, where Newton's method from (0, 0) does not reach: the grid's sample finds the peak
    for (a1, a2) in ((-0.4, 0.3), (0.4, -0.3))
        ξp, yp = beam_peak(with_aberrations(b0, (a1, a2)))
        @test ξp ≈ 6π * a2 / na^2 rtol = 1e-9
        @test yp ≈ 2π * a1 / na rtol = 1e-9
    end
    pt = peak_derivatives(with_aberrations(b0, (0.03, 0.0)))
    @test pt.y ≈ 2π * 0.03 / na rtol = 1e-9
    @test pt.dy[1] ≈ 2π / na rtol = 1e-7  # tilt: the focus moves by 2πa₁/na along y
    # P₃ and P₄ at a point like WP-087's best optimum: the implicit derivatives against central differences of the peak
    x = [110.0, -0.006, -0.118, 10.5, -30.0]
    b = pulse_shape(x).profile
    p = peak_derivatives(b)
    @test 20 < p.ξ < 25                                                     # WP-087's report: the vacuum peak 20.5 to 24 past the nominal focus
    for n in 3:4
        h = 1e-5
        ab(s) = ntuple(m -> m == n ? b.aberrations[m] + s : b.aberrations[m], length(b.aberrations))
        @test p.dξ[n] ≈ (beam_peak(with_aberrations(b, ab(h)))[1] - beam_peak(with_aberrations(b, ab(-h)))[1]) / 2h rtol = 1e-5
    end
    # the five parameters' peak gradient: one for the focus, the modes', none for the spectral phase
    q = peak_gradient(x)
    @test q.gradient[1] == 1 && q.gradient[4:5] == [0.0, 0.0] && q.gradient[2:3] == [p.dξ[3], p.dξ[4]]
    @test q.xpeak ≈ 110 + p.ξ rtol = 1e-14
    @test q.ypeak == p.y
    @test peak_gradient([100.0; x[2:end]]).xpeak ≈ q.xpeak - 10 rtol = 1e-12
    @test q.gradient[3] < 0                                                 # negative P₄ moves the peak further along x
    # a J that depends on the modes only through the peak: the share predicts its derivatives exactly
    g = 0.7 .* q.gradient .+ [0.0, 0.0, 0.0, 0.2, -0.1]
    @test focus_share(g, q.gradient; mode = 3).predicted ≈ g[3] rtol = 1e-14
    f = focus_share([0.5, 0.2, -0.3, 0.1, 0.0], [1.0, 2.0, -150.0, 0.0, 0.0]; mode = 3)
    @test f.actual == -0.3 && f.predicted == -75.0
    @test focus_share([0.5, 0.2, -0.3, 0.1, 0.0], [1.0, 2.0, -150.0, 0.0, 0.0]; mode = 2) == (; actual = 0.2, predicted = 1.0)
end

@testset "T-1343 the carrier phase as a sixth dual: dJ/dφ matches central differences, the five gradients do not change, and at P₃ = 0 J repeats with period π [A3, A7, WP-099]" begin
    x = random_start(1)
    φ = 0.9
    rec = screen_small(x; grad = true, phase = φ)
    r5 = screen_small(x; grad = true, phase = nothing)
    @test rec["phase"] == φ && length(rec["gradient"]) == 5
    @test rec["J"] > 1e-3 && rec["J"] != r5["J"]                              # the phase moves J
    h = 2.0^-18
    Jp, Jm = screen_small(x; grad = false, phase = φ + h)["J"], screen_small(x; grad = false, phase = φ - h)["J"]
    @test rec["dphase"] ≈ (Jp - Jm) / 2h rtol = 1e-5
    @test abs(rec["dphase"]) > 1e-2 * rec["J"]
    # the gradient in the five parameters at φ = 0 is the five-direction run's
    r0 = screen_small(x; grad = true, phase = 0.0)
    @test r0["J"] ≈ r5["J"] rtol = 1e-12
    @test r0["gradient"] ≈ r5["gradient"] rtol = 1e-12
    @test screen_small(x; grad = false, phase = φ)["J"] ≈ rec["J"] rtol = 1e-12
    # the mirror y → −y maps φ to φ + π at P₃ = 0
    xs = [x[1], 0.0, x[3], x[4], x[5]]
    @test screen_small(xs; grad = false, phase = φ)["J"] ≈ screen_small(xs; grad = false, phase = φ + π)["J"] rtol = 1e-12
    # the phase does not change a₀, and the problem carries it
    @test pulse_problem(x; ppl = 8, phase = φ).lasers[1].phase == φ && pulse_problem(x; ppl = 8).lasers[1].phase == 0
    @test pulse_problem(x; ppl = 8, phase = φ).lasers[1].a0 == pulse_problem(x; ppl = 8).lasers[1].a0
    # the jobs
    @test phase_grid(8) ≈ (0:7) .* (π / 4) rtol = 1e-15
    @test phase_grid(8)[1] == 0
    jobs = phase_jobs(["reference" => collect(PCASE.x0), "r1" => x], 8)
    @test length(jobs) == 16 && jobs[1] == ("reference-phase0", collect(PCASE.x0), 0.0) && jobs[16][1] == "r1-phase7" && jobs[16][2] == x
    # the entry points hand each point and phase to the run with duals, at the run's numerics
    calls = []
    stub(y; kw...) = (push!(calls, (y, Dict(kw))); Dict{String,Any}("J" => 1.0, "gradient" => zeros(5), "seconds" => 0.0, "dphase" => 0.0))
    o = merge(Dict{String,Any}(string(k) => v for (k, v) in pairs(SCREEN_DEFAULTS)), Dict{String,Any}("n" => 4, "backend" => "cpu", "ppl" => 8, "ny" => 1))
    d = main_sobol(mktempdir(), o; run = stub)
    @test [c[1] for c in calls] == sobol_points(4) && all(c -> c[2][:grad] && c[2][:ppl] == 8 && c[2][:ny] == 1, calls)
    @test TOML.parsefile(joinpath(d, "manifest.toml"))["parameters"]["n"] == 4 && length(readdir(joinpath(d, "points"))) == 4
    main_sobol(d, o; run = stub)
    @test length(calls) == 4                                                 # the store's records are not run again
    empty!(calls)
    opt = mktempdir()
    for (k, n) in enumerate(("r1", "r2"))
        mkpath(joinpath(opt, n))
        open(io -> JSON.print(io, Dict("free" => random_start(k))), joinpath(opt, n, "result.json"), "w")
    end
    d = main_phase(mktempdir(), merge(o, Dict{String,Any}("phases" => 4, "from" => opt)); run = stub)
    @test [(c[1], c[2][:phase]) for c in calls] == [(y, φk) for (_, y, φk) in phase_jobs(phase_points(opt), 4)]
    @test all(c -> c[2][:grad], calls) && length(readdir(joinpath(d, "phase"))) == 12
    @test JSON.parsefile(joinpath(d, "phase", "r2-phase3.json"))["id"] == "r2-phase3"
end

@testset "T-1344 the screening report's tables and figures from records, with the trigonometric interpolant exact on low harmonics [WP-099]" begin
    # the interpolant and its derivative at the nodes are exact for harmonics below n/2
    φ = phase_grid(8)
    J = 1 .+ 0.3 .* cos.(φ) .+ 0.1 .* sin.(2 .* φ) .- 0.05 .* cos.(3 .* φ)
    @test trig_derivative(J) ≈ -0.3 .* sin.(φ) .+ 0.2 .* cos.(2 .* φ) .+ 0.15 .* sin.(3 .* φ) rtol = 1e-12
    ψ = [0.1, 1.3, 4.0]
    @test trig_interp(J, ψ) ≈ 1 .+ 0.3 .* cos.(ψ) .+ 0.1 .* sin.(2 .* ψ) .- 0.05 .* cos.(3 .* ψ) rtol = 1e-12
    @test trig_interp(J, φ) ≈ J rtol = 1e-13
    Jn = J .+ 0.02 .* cos.(4 .* φ)                                             # the Nyquist harmonic: weight 1/n, no slope at the nodes
    @test trig_interp(Jn, ψ) ≈ trig_interp(J, ψ) .+ 0.02 .* cos.(4 .* ψ) rtol = 1e-12
    @test trig_derivative(Jn) ≈ trig_derivative(J) rtol = 1e-12
    @test projected_gradient(PULSE_BOX.hi, [1.0, 0.0, 0.0, 0.0, 0.0]) == 0                       # pushing out of the box at a bound
    @test projected_gradient(PULSE_BOX.hi, [-1.0, 0.0, 0.0, 0.0, 0.0]) == PULSE_BOX.scale[1]
    @test projected_gradient(PULSE_BOX.lo, [-1.0, 0.0, 0.0, 0.0, 0.0]) == 0
    @test projected_gradient(PULSE_BOX.lo, [1.0, 0.0, 0.0, 0.0, 0.0]) == PULSE_BOX.scale[1]
    @test projected_gradient(collect(PCASE.x0), [0.001, 1.0, 0.5, 0.0, 0.0]) == 0.25        # the largest component in z, not their sum
    # fake runs: a ridge objective over the box, WP-087's store and two starts, and the phase runs
    a = [1.0, 0.2, -0.5, 0.1, 0.0]
    Jr(x) = 1 + 0.1 * sin(dot(a, unit_coords(x)))
    gr(x) = 0.1 * cos(dot(a, unit_coords(x))) .* a ./ box_halfwidth()
    fake(x) = Dict{String,Any}("J" => Jr(x), "gradient" => gr(x), "free" => x, "a0" => 1.68, "strehl" => 0.9, "launched_interior" => 0.99,
                               "launched_box" => 0.995, "envelope_duration" => 6.5, "dark_weight" => 0.0, "seconds" => 1.0)
    opt = mktempdir()
    store = PointStore(joinpath(opt, "points"); run = fake)
    record!(store, collect(PCASE.x0))
    for (k, n) in enumerate(("r1", "r2"))
        optimize_start(store, random_start(k), joinpath(opt, n); maxiters = 3, pgtol = 1e-12, coords = BoxCoords(PULSE_BOX))
    end
    sob = mktempdir()
    open(io -> TOML.print(io, Dict("commit" => "abc", "parameters" => Dict("n" => 16, "ppl" => 8, "ny" => 1, "float" => 64, "backend" => "cpu", "gather" => "plain"))),
         joinpath(sob, "manifest.toml"), "w")
    sstore = PointStore(joinpath(sob, "points"); run = fake)
    foreach(x -> record!(sstore, x), sobol_points(16))
    @test [r["J"] for r in sobol_records(sob)] == Jr.(sobol_points(16))
    ph = mktempdir()
    mkpath(joinpath(ph, "phase"))
    open(io -> TOML.print(io, Dict("parameters" => Dict("phases" => 8, "ppl" => 8, "ny" => 1, "float" => 64, "backend" => "cpu"))), joinpath(ph, "manifest.toml"), "w")
    pts = phase_points(opt)
    @test first.(pts) == ["reference", "r1", "r2"]
    for (id, x, φk) in phase_jobs(pts, 8)
        r = fake(x)
        m = id == "reference-phase$(round(Int, φk / (π / 4)))" ? 2 : 1       # the reference has the period π, the starts 2π
        r["J"] *= 1 + 0.2 * cos(m * φk)
        r["dphase"] = -0.2m * Jr(x) * sin(m * φk)
        r["phase"], r["id"] = φk, id
        open(io -> JSON.print(io, r), joinpath(ph, "phase", id * ".json"), "w")
    end
    out = mktempdir()
    screen_report(out, opt, sob, ph)
    for f in ("screen_subspace.png", "screen_subspace.json", "screen_phase.png", "screen_phase.json", "tables.md")
        @test isfile(joinpath(out, f))
    end
    t = read(joinpath(out, "tables.md"), String)
    @test occursin("Active subspace of J, Sobol design (16 samples)", t) && occursin("Active subspace of ln J, both", t)
    @test occursin("| reference |", t) && occursin("| r2 |", t)
    mm = match(r"largest \|J\(φ_k \+ π\) − J\(φ_k\)\|/J\(φ_k\) over k = ([^ ]+)\.\n", t)
    @test mm !== nothing && parse(Float64, mm[1]) < 1e-14                   # the fake reference repeats with period π
    @test occursin("| reference | P₄ | ", t)                                  # the focus share at the named points
    @test occursin("Active subspace of J, both ($(16 + length(readdir(joinpath(opt, "points")))) samples)", t)
    @test occursin(r"\| Sobol design \| all \| P₄ \| 16 \| 1\d\d", t)        # P₄ moves the peak by about 180 per wave
    @test occursin("| optimizer points with J ≥ 0.15 | ln J |", t)
    # the phase table: mean, minimum, maximum over the phases and the gains against the reference's mean and maximum
    row = split(only(filter(l -> startswith(l, "| r1 | ") && !occursin("P₄", l) && !occursin("P₃", l), split(t, "\n"))), " | ")
    J1, J0 = Jr(pts[2][2]), Jr(collect(PCASE.x0))
    @test parse(Float64, row[5]) ≈ J1 rtol = 1e-3
    @test parse(Float64, row[6]) ≈ 0.8J1 rtol = 1e-3
    @test parse(Float64, row[7]) ≈ 1.2J1 rtol = 1e-3
    @test parse(Float64, row[8]) ≈ J1 / J0 rtol = 5e-3
    @test parse(Float64, row[9]) ≈ 0.8J1 / (1.2J0) rtol = 5e-3
    side = JSON.parsefile(joinpath(out, "screen_subspace.json"))
    λ = side["sets"]["Sobol design"]["J"]["lambda"]
    @test all(λ[2:end] .< 1e-14 * λ[1])                                      # the ridge's one direction
    @test side["sets"]["Sobol design"]["J"]["W"][1] ≈ a ./ norm(a) rtol = 1e-10
    Us = unit_coords.(sobol_points(16))
    @test side["sets"]["Sobol design"]["lnJ"]["lambda"][1] ≈ mean((0.1 * cos(dot(a, u)) / (1 + 0.1 * sin(dot(a, u))))^2 for u in Us) * sum(abs2, a) rtol = 1e-10
    @test side["summary1"]["Sobol design"]["t"] ≈ [dot(a ./ norm(a), u) for u in Us] rtol = 1e-10
    p2 = JSON.parsefile(joinpath(out, "screen_phase.json"))
    @test p2["points"]["r1"]["dinterp"] ≈ p2["points"]["r1"]["dJdphi"] rtol = 1e-10   # a low harmonic, exact for 8 phases
    @test p2["points"]["reference"]["dinterp"] ≈ p2["points"]["reference"]["dJdphi"] rtol = 1e-10
end
