# The Bayesian optimizer on analytic objectives.
using CaseOptimization: bayesopt, latin_hypercube, reach, runs, uniform01, fit_gp, gp_nll, gram, posterior, propose, expected_improvement, θbounds

@testset "T-620 the Latin hypercube puts one point in each stratum and repeats bit for bit [WP-048]" begin
    for (n, d, seed) in ((5, 2, 1), (17, 3, 42))
        P = latin_hypercube(n, d, seed)
        @test length(P) == n && all(p -> length(p) == d && all(0 .<= p .< 1), P)
        for j in 1:d
            @test sort([floor(Int, p[j] * n) for p in P]) == 0:(n - 1)
        end
        @test latin_hypercube(n, d, seed) == P
        d > 1 && @test length(unique([sortperm([p[j] for p in P]) for j in 1:d])) == d   # each coordinate has its own order
        @test latin_hypercube(n, d, seed + 1) != P
        # inside its stratum a point sits at a uniform of its own coordinate's stream
        @test all(mod(P[i][j] * n, 1) ≈ uniform01(seed, d + j, i) for i in 1:n, j in 1:d)
    end
end

@testset "T-621 the GP interpolates its data, fits a known length scale, and EI vanishes at the data [WP-048]" begin
    # A smooth 1D function sampled densely: the posterior mean reproduces the samples, the posterior
    # standard deviation is small there, and the fitted length scale is of the order of the
    # function's scale (sin(2πx/0.5) varies on 0.5/2π ≈ 0.08 … 0.5, so the bracket 0.03 to 1).
    X = [[x] for x in range(0, 1; length = 15)]
    y = [sin(4π * x[1]) for x in X]
    fit = fit_gp(X, y)
    C = cholesky(Symmetric(gram(X, fit.θ)))
    α = C \ y
    for (x, yi) in zip(X, y)
        μ, s = posterior(x, X, fit.θ, C, α)
        @test μ ≈ yi atol = 1e-2
        @test s < 0.05
    end
    @test 0.03 < exp(fit.θ[1]) < 1.0
    # The fit improves on every one of its fixed starts, and a good warm start is never lost.
    for ℓ in (0.1, 0.3, 1.0)
        @test fit.nll < gp_nll([log(ℓ); 0.0; log(1e-4)], X, y)
    end
    @test fit_gp(X, y; starts = [fit.θ]).nll <= fit.nll
    @test fit_gp(X[1:4], y[1:4]; starts = [fit.θ]).nll <= gp_nll(clamp.(fit.θ, θbounds(1)...), X[1:4], y[1:4])
    @test all(θbounds(1)[1] .<= fit.θ .<= θbounds(1)[2])
    # A start that reaches a better optimum than the fixed starts is the fit; one that reaches a
    # worse optimum does not replace the best.
    noise(seed, n) = (v = [uniform01(seed, 2, i) for i in 1:n]; m = sum(v) / n; (v .- m) ./ sqrt(sum(abs2, v .- m) / (n - 1)))
    X6, y6 = [[uniform01(6, 1, i)] for i in 1:6], noise(6, 6)
    @test fit_gp(X6, y6; starts = [[log(5.0), log(100.0), log(0.01)]]).nll < fit_gp(X6, y6).nll - 1
    X8, y8 = [[uniform01(2, 1, i)] for i in 1:8], noise(2, 8)
    @test fit_gp(X8, y8; starts = [[log(5.0), log(0.01), log(0.1)]]).nll == fit_gp(X8, y8).nll
    μ, s = posterior([0.53], X, fit.θ, C, α)
    @test μ ≈ sin(4π * 0.53) atol = 0.05
    # Expected improvement is non-negative, ≈ 0 where the mean is far below the best with small spread,
    # and equals the mean's excess when the spread vanishes above the best.
    @test expected_improvement(-3.0, 1e-3, 0.0, 0.0) ≈ 0 atol = 1e-12
    @test expected_improvement(0.5, 1e-9, 0.0, 0.0) ≈ 0.5
    @test expected_improvement(0.0, 1.0, 0.0, 0.0) ≈ 1 / sqrt(2π)
    @test expected_improvement(0.5, 1e-9, 0.0, 0.1) ≈ 0.4                         # the margin ξ lowers it
    # Far from the data the posterior is the prior: mean 0 and the signal's standard deviation, without the noise.
    @test all(posterior([1e3], X, [log(0.1), log(4.0), log(0.1)], C, α) .≈ (0.0, 2.0))
    # Its ForwardDiff gradient matches central differences.
    f(u) = expected_improvement(posterior(u, X, fit.θ, C, α)..., maximum(y) - 0.3, 0.01)
    g = ForwardDiff.gradient(f, [0.37])
    h = 1e-6
    @test g[1] ≈ (f([0.37 + h]) - f([0.37 - h])) / 2h rtol = 1e-5
end

# The Branin function on [−5, 10] × [0, 15]; its minimum 0.397887… is reached at three points.
branin(x) = (x[2] - 5.1 / (4π^2) * x[1]^2 + 5 / π * x[1] - 6)^2 + 10 * (1 - 1 / (8π)) * cos(x[1]) + 10
const BRANIN_MIN = 5 / (4π)   # = 0.3978873577…

@testset "T-622 Bayesian optimization reaches the Branin minimum within 40 evaluations from every seed tried and repeats bit for bit [WP-048, WP-058]" begin
    gaps = Float64[]
    for seed in 1:6
        r = bayesopt(x -> -branin(x), [-5.0, 0.0], [10.0, 15.0]; budget = 40, seed)
        @test length(r.y) == 40
        push!(gaps, -r.best_y - BRANIN_MIN)
        @test -r.best_y - BRANIN_MIN < 2e-4          # measured 1.2e-6 to 5e-5; Branin spans about 300 on the box. With ξ = 0.01, seeds 1 to 10 gave 0.006 to 0.13
        seed == 1 && @test bayesopt(x -> -branin(x), [-5.0, 0.0], [10.0, 15.0]; budget = 12, seed).y == r.y[1:12]
    end
    # each proposal's fit: the values so far, standardized, from the fixed starts and the previous fit
    r = bayesopt(x -> -branin(x), [-5.0, 0.0], [10.0, 15.0]; budget = 12, seed = 1)
    U = [(x .- [-5.0, 0.0]) ./ 15.0 for x in r.x]
    for k in 1:7
        y = r.y[1:4 + k]
        m = sum(y) / length(y)
        ys = (y .- m) ./ sqrt(sum(abs2, y .- m) / (length(y) - 1))
        @test r.θ[k] ≈ fit_gp(U[1:4 + k], ys; starts = k == 1 ? Vector{Float64}[] : [r.θ[k - 1]]).θ rtol = 1e-6
    end
    # a constant objective has no spread to standardize by; the initial design has 2n + 1 points by default
    flat = bayesopt(x -> 1.0, [0.0], [1.0]; budget = 5)
    @test length(flat.x) == 5 && all(x -> 0 <= x[1] <= 1, flat.x) && flat.x[1:3] == latin_hypercube(3, 1, 1) && length(flat.θ) == 2
    println("Branin gaps after 40 evaluations, seeds 1 to 6: ", gaps)
    # As a solver of Optimization.jl (WP-058): on a case problem it searches the box in scaled
    # coordinates with one plain run per evaluation, and its callback sees every point with J there.
    box = (lo = [-5.0, 0.0], hi = [10.0, 15.0], scale = [5.0, 5.0])
    prob = case_problem((x1, x2) -> -branin([x1, x2]), box, box.lo)
    rec = Record(prob, BayesianEI())
    sol = solve(prob, BayesianEI(; seed = 1); maxiters = 12, callback = rec)
    direct = bayesopt(z -> -branin(z .* box.scale), prob.lb, prob.ub; budget = 12, seed = 1)
    @test !rec.negated && rec.objective == direct.y == sol.original.y
    @test rec.u == direct.x && all(u -> all(prob.lb .<= u .<= prob.ub), rec.u)
    @test sol.u == direct.best_x && sol.objective == direct.best_y == maximum(rec.objective)
    @test sol.retcode == ReturnCode.MaxIters && sol.stats.fevals == 12 && sol.stats.time > 0
    @test runs(prob.p.timer, "plain run").n == 12 && runs(prob.p.timer, "run with duals").n == 0
    # A minimization gives the same points, with the problem's own objective in the record.
    pmin = OptimizationProblem(OptimizationFunction((z, p) -> branin(z .* box.scale)), copy(prob.lb); lb = prob.lb, ub = prob.ub)
    rmin = Record(pmin, BayesianEI())
    smin = solve(pmin, BayesianEI(; seed = 1); maxiters = 12, callback = rmin)
    @test rmin.u == rec.u && rmin.objective == .-rec.objective && smin.objective == -sol.objective == minimum(rmin.objective)
    # The other settings reach the search, the callback can stop it, and it refuses to run without
    # bounds or a budget.
    @test solve(prob, BayesianEI(; seed = 2); maxiters = 12).original.y != direct.y
    @test solve(prob, BayesianEI(; seed = 1, n_init = 7); maxiters = 12).original.x[1:7] == [prob.lb .+ u .* (prob.ub .- prob.lb) for u in latin_hypercube(7, 2, 1)]
    @test solve(prob, BayesianEI(; seed = 1, ξ = 0.5); maxiters = 12).original.y != direct.y
    @test solve(prob, BayesianEI(); maxiters = 12).original.y == direct.y          # the default seed is bayesopt's
    # One candidate and no refinement: the sixth point is that candidate.
    one = solve(prob, BayesianEI(; ncand = 1, nrefine = 0); maxiters = 6)
    @test one.original.x[6] == prob.lb .+ [uniform01(1, 1005, j) for j in 1:2] .* (prob.ub .- prob.lb)
    @test one.original.x == bayesopt(z -> -branin(z .* box.scale), prob.lb, prob.ub; budget = 6, ncand = 1, nrefine = 0).x
    @test solve(prob, BayesianEI(; ncand = 1, nrefine = 1); maxiters = 6).original.x[6] != one.original.x[6]
    @test sol.stats.iterations == 12
    # The evaluation at which the callback stops the search counts: in the proposals, in the
    # initial design, and as the only one.
    halt = solve(prob, BayesianEI(; seed = 1); maxiters = 12, callback = (state, args...) -> state.iter == 8)
    @test halt.retcode == ReturnCode.Terminated && halt.original.y == direct.y[1:8]
    @test halt.stats.fevals == halt.stats.iterations == 8
    @test length(halt.original.θ) == length(halt.original.ei) == 3 && halt.original.θ == direct.θ[1:3]
    early = solve(prob, BayesianEI(); maxiters = 12, callback = (state, args...) -> state.iter == 3)
    @test early.retcode == ReturnCode.Terminated && early.original.y == direct.y[1:3] && isempty(early.original.θ)
    first1 = solve(prob, BayesianEI(); maxiters = 12, callback = (state, args...) -> true)
    @test first1.retcode == ReturnCode.Terminated && first1.original.y == direct.y[1:1] && first1.objective == direct.y[1]
    # A budget below the initial design spends the budget.
    short = solve(prob, BayesianEI(); maxiters = 3)
    @test short.stats.fevals == 3 && short.original.y == direct.y[1:3] && short.retcode == ReturnCode.MaxIters
    @test_throws ArgumentError solve(prob, BayesianEI())
    @test_throws ArgumentError solve(prob, BayesianEI(; n_init = 0); maxiters = 5)
    @test_throws ArgumentError bayesopt(x -> -branin(x), [-5.0, 0.0], [10.0, 15.0]; budget = 0)
    @test_throws OptimizationBase.IncompatibleOptimizerError solve(OptimizationProblem(OptimizationFunction((z, p) -> sum(z)), [0.0, 0.0]), BayesianEI(); maxiters = 5)
end

@testset "T-623 the proposal depends on the seed, never repeats an evaluated point, and reach counts calls [WP-048]" begin
    X = [[x] for x in (0.1, 0.4, 0.45, 0.9)]
    y = [-(x[1] - 0.42)^2 for x in X]
    y = (y .- sum(y) / 4) ./ 0.05
    θ = fit_gp(X, y).θ
    u2, _ = propose(X, y, θ, 2, 4; nrefine = 0)
    u3, _ = propose(X, y, θ, 3, 4; nrefine = 0)
    @test u2 != u3                                           # the candidates follow the seed
    # One candidate: without refinement it is the proposal, a refinement from it improves on it,
    # and more refinements than candidates are cut to the candidates.
    u0, v0 = propose(X, y, θ, 2, 4; ncand = 1, nrefine = 0)
    u1, v1 = propose(X, y, θ, 2, 4; ncand = 1, nrefine = 1)
    @test u0 == [uniform01(2, 1004, 1)]
    C = cholesky(Symmetric(gram(X, θ)))
    @test v0 ≈ expected_improvement(posterior(u0, X, θ, C, C \ y)..., maximum(y), 0.0)      # over the best value, which is not the last
    @test v1 > v0 && u1 != u0
    @test propose(X, y, θ, 2, 4; ncand = 3, nrefine = 5)[2] >= v1
    # With ξ ≪ 0 expected improvement follows the posterior mean, whose maximum is the best data
    # point of a symmetric sample: the refinement converges onto it and the guard must turn it away.
    Xs = [[x] for x in (0.1, 0.3, 0.5, 0.7, 0.9)]
    ys = [-(x[1] - 0.5)^2 for x in Xs]
    ys = (ys .- sum(ys) / 5) ./ 0.05
    us, _ = propose(Xs, ys, fit_gp(Xs, ys).θ, 1, 5; ξ = -10.0)
    @test minimum(xi -> abs(us[1] - xi[1]), Xs) > 1e-6
    # reach: the first index within ε·|J*|, and the time up to and including it.
    @test reach([0.5, 0.9, 0.99, 1.0], [1.0, 2.0, 3.0, 4.0], 1.0, 0.05) == (; calls = 3, seconds = 3.0)
    @test reach([0.5, 0.9, 0.99, 1.0], [1.0, 2.0, 3.0, 4.0], 1.0, 0.0) == (; calls = 4, seconds = 4.0)
    @test reach([0.5, 0.9], [1.0, 2.0], 1.0, 0.05) === nothing
    @test reach([8.0, 9.6], [1.0, 2.0], 10.0, 0.05) == (; calls = 2, seconds = 2.0)      # ε is relative to |J*|
    @test reach([-2.0, -1.04], [1.0, 2.0], -1.0, 0.05) == (; calls = 2, seconds = 2.0)
end
