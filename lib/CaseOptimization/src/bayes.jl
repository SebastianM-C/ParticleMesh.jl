# WP-048: a Bayesian-optimization baseline for the WP-045 problem. A Gaussian process with a
# Matérn-5/2 kernel (one length scale per parameter) on the unit box, hyperparameters by maximum
# marginal likelihood, and expected improvement as the acquisition. Written out here rather than
# taken from a package: it is short, Julia has no maintained Bayesian optimizer to take instead, and
# every choice is visible. It is a solver of Optimization.jl (WP-058): `solve(prob, BayesianEI();
# maxiters = 30, callback)` takes the same problem and the same callback as any other solver, and
# its inner optimizations (the hyperparameters, the acquisition) are Optimization.jl problems too,
# solved by L-BFGS-B, the first with the likelihood's closed-form gradient and the second with
# ForwardDiff. For more than a few parameters (WP-123) it has the length-scale prior of Hvarfner,
# Hellsten and Nardi (arXiv:2402.02229), candidates around the best point, and a start.

# Counter-based uniforms in [0, 1) (splitmix64 of seed and counter), so a run is reproducible
# bit for bit without a random-number state.
function splitmix64(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
uniform01(seed, stream, i) = (splitmix64(splitmix64(UInt64(seed)) ⊻ splitmix64(UInt64(stream) << 32 + UInt64(i))) >> 11) * 2.0^-53

"""
    latin_hypercube(n, d, seed) -> Vector{Vector{Float64}}

`n` points in the unit box with exactly one point in each of the `n` strata of every coordinate.
"""
function latin_hypercube(n, d, seed)
    cols = map(1:d) do j
        perm = sortperm([uniform01(seed, j, i) for i in 1:n])
        [(perm[i] - 1 + uniform01(seed, d + j, i)) / n for i in 1:n]
    end
    return [[cols[j][i] for j in 1:d] for i in 1:n]
end

# The kernel. θ = (log ℓ₁, …, log ℓ_d, log σ_f², log σ_n²). The tiny shift under the square root keeps
# the derivative finite at r = 0 without changing a value at Float64 precision.
function matern52(x, y, θ)
    d = length(x)
    return matern52(x, y, exp.(-2 .* view(θ, 1:d)), exp(θ[d + 1]))
end

"The kernel from the inverse squares `w` of the length scales and the signal variance `σf2`."
function matern52(x, y, w, σf2)
    r2 = zero(promote_type(eltype(x), eltype(y), eltype(w)))
    @inbounds @simd for i in eachindex(x, y, w)
        r2 += w[i] * (x[i] - y[i])^2
    end
    s5 = sqrt(5.0) * sqrt(r2 + 1e-30)
    return σf2 * (1 + s5 + 5r2 / 3) * exp(-s5)
end

function gram(X, θ)
    n, d = length(X), length(X[1])
    w, σf2 = exp.(-2 .* view(θ, 1:d)), exp(θ[d + 1])
    K = Matrix{promote_type(eltype(X[1]), eltype(θ))}(undef, n, n)
    for j in 1:n, i in 1:j
        K[i, j] = K[j, i] = matern52(X[i], X[j], w, σf2)
    end
    return K + (exp(θ[end]) + 1e-10) * I
end

"The negative log marginal likelihood of standardized data `y` at points `X` (zero prior mean)."
function gp_nll(θ, X, y)
    C = cholesky(Symmetric(gram(X, θ)))
    α = C \ y
    return dot(y, α) / 2 + sum(log, diag(C.U)) + length(y) * log(2π) / 2
end

"""
    gp_nll_gradient!(G, θ, X, y) -> G

The gradient of [`gp_nll`](@ref) in θ: ½ tr((K⁻¹ − αα')·∂K/∂θ_i) with α = K⁻¹y.
"""
function gp_nll_gradient!(G, θ, X, y)
    n, d = length(X), length(X[1])
    C = cholesky(Symmetric(gram(X, θ)))
    α = C \ y
    W = inv(C)
    σf2 = exp(θ[d + 1])
    iℓ2 = exp.(-2 .* view(θ, 1:d))
    q = zeros(d)
    fill!(G, 0)
    for j in 1:n
        for i in 1:(j - 1)                                  # each pair once: the two halves of the trace are equal
            w = W[i, j] - α[i] * α[j]
            q .= iℓ2 .* (X[i] .- X[j]) .^ 2
            r2 = sum(q)
            s5 = sqrt(5 * r2)
            e = w * σf2 * exp(-s5)
            c = e * 5 / 3 * (1 + s5)
            for k in 1:d
                G[k] += c * q[k]
            end
            G[d + 1] += e * (1 + s5 + 5r2 / 3)
        end
        w = W[j, j] - α[j]^2
        G[d + 1] += w * σf2 / 2
        G[d + 2] += w * exp(θ[d + 2]) / 2
    end
    return G
end

"""
    θbounds(d; prior = :none) -> (lo, hi)

Bounds of θ in standardized units: length scales 0.02 to 5 box widths, signal variance 0.01 to 100,
noise variance 1e-8 to 1e-1. With `prior = :dimension` the length scales go up to 1000 box widths,
where the prior and not the bound limits them, and the signal variance is held at 1.
"""
function θbounds(d; prior = :none)
    prior === :none && return [fill(log(0.02), d); log(0.01); log(1e-8)], [fill(log(5.0), d); log(100.0); log(1e-1)]
    prior === :dimension && return [fill(log(0.02), d); 0.0; log(1e-8)], [fill(log(1000.0), d); 0.0; log(1e-1)]
    throw(ArgumentError("the prior is :none or :dimension, got :$prior"))
end

"""
The mean and the standard deviation of log ℓ under `prior = :dimension`, √2 + log(d)/2 and √3
(Hvarfner, Hellsten and Nardi, arXiv:2402.02229): a length scale grows with √d as the distance
between points of the box does, so the model does not get more complex with more parameters.
"""
ℓprior(d) = (sqrt(2.0) + log(d) / 2, sqrt(3.0))

"""
    fit_gp(X, y; starts, prior = :none) -> (; θ, nll)

Maximum marginal likelihood over θ in `θbounds`, by L-BFGS-B from a few
fixed starts (and `starts`, such as the previous fit; L-BFGS-B moves a start into the bounds). The
best of the fits is kept. A θ whose Gram matrix is not positive definite counts as an infinite
negative log likelihood. With `prior = :dimension` the log-normal prior [`ℓprior`](@ref) of every
length scale is added (maximum a posteriori; its density in ℓ), and `nll` holds both.
"""
function fit_gp(X, y; starts = Vector{Float64}[], prior = :none)
    d = length(X[1])
    lo, hi = θbounds(d; prior)
    m, s = ℓprior(d)
    ℓs = prior === :none ? (0.1, 0.3, 1.0) : (0.3, 1.0, exp(m - s^2))      # the last is the prior's mode
    fixed = [[fill(log(ℓ), d); 0.0; log(1e-4)] for ℓ in ℓs]
    penalty(θ) = prior === :none ? 0.0 : sum((θ[i] - m)^2 / 2s^2 + θ[i] for i in 1:d)
    function nll(θ, _)
        try
            return gp_nll(θ, X, y) + penalty(θ)
        catch err
            err isa LinearAlgebra.PosDefException || rethrow()
            return Inf
        end
    end
    function gradient!(G, θ, _)
        gp_nll_gradient!(G, θ, X, y)
        prior === :none || (G[1:d] .+= (θ[1:d] .- m) ./ s^2 .+ 1)
        return G
    end
    f = OptimizationFunction(nll; grad = gradient!)
    best = (; θ = fixed[1], nll = Inf)
    for θ0 in [fixed; starts]
        sol = solve(OptimizationProblem(f, θ0; lb = lo, ub = hi), LBFGSB(); maxiters = 60, reltol = 1e-5)
        sol.objective < best.nll && (best = (; θ = sol.u, nll = sol.objective))
    end
    return best
end

"The GP posterior at `x`: mean and standard deviation, from the factor `C` and weights `α = C \\ y`."
function posterior(x, X, θ, C, α)
    k = [matern52(x, xi, θ) for xi in X]
    μ = dot(k, α)
    v = C.L \ k
    s2 = exp(θ[length(x) + 1]) - dot(v, v)
    return μ, sqrt(max(s2, 1e-18))
end

normcdf(z) = erfc(-z / sqrt(2.0)) / 2
normpdf(z) = exp(-z^2 / 2) / sqrt(2π)

"Expected improvement over `ybest` (maximization) with exploration margin `ξ` (standardized units; ξ = 0.01, a common default, stalls this optimizer near 10⁻⁴ relative to the optimum in WP-048, so the default is 0)."
function expected_improvement(μ, s, ybest, ξ)
    δ = μ - ybest - ξ
    z = δ / s
    return δ * normcdf(z) + s * normpdf(z)
end

"""
    log_expected_improvement(μ, s, ybest, ξ)

The logarithm of [`expected_improvement`](@ref), which stays finite and keeps its slope where the
improvement itself underflows (as in LogEI, Ament et al., arXiv:2310.20708). Below z = −1 it is
log s + log φ(z) + log(1 + z·Φ(z)/φ(z)), the ratio from the scaled complementary error function,
and where that difference cancels, its limit 1/z².
"""
function log_expected_improvement(μ, s, ybest, ξ)
    z = (μ - ybest - ξ) / s
    z > -1 && return log(s) + log(z * normcdf(z) + normpdf(z))
    tail = z > -1e4 ? log1p(z * sqrt(π / 2) * erfcx(-z / sqrt(2.0))) : -2log(-z)
    return log(s) - z^2 / 2 - log(2π) / 2 + tail
end

"""
    propose(X, y, θ, seed, iter; ξ, ncand, nrefine, nlocal, apart) -> (u, ei)

The next point in the unit box and its expected improvement: the improvement's logarithm on `ncand`
counter-based candidates, then L-BFGS-B with ForwardDiff gradients from the `nrefine` best of them.
The last `nlocal` of the candidates are normal samples about the best point so far, moved into the
box, with a standard deviation between 10⁻³ and 10⁻¹ of the box each (uniform in its logarithm):
in many dimensions no uniform sample is near it. Points within `apart` of an evaluated one, in the unit
box, are not taken: a candidate moved into the box can be the best point itself when that lies in a corner.
"""
function propose(X, y, θ, seed, iter; ξ = 0.0, ncand = 2048, nrefine = 5, nlocal = 0, apart = 1e-6)
    0 <= nlocal <= ncand || throw(ArgumentError("nlocal is 0 to ncand = $ncand, got $nlocal"))
    d = length(X[1])
    C = cholesky(Symmetric(gram(X, θ)))
    α = C \ y
    ybest = maximum(y)
    logei(u, _ = nothing) = log_expected_improvement(posterior(u, X, θ, C, α)..., ybest, ξ)
    f = OptimizationFunction(logei, AutoForwardDiff())
    cands = [[uniform01(seed, 1000 + iter, (i - 1) * d + j) for j in 1:d] for i in 1:ncand]
    xb = X[argmax(y)]
    for i in (ncand - nlocal + 1):ncand
        σ = 10.0^(-3 + 2uniform01(seed, 1000 + iter, ncand * d + i))
        cands[i] = [clamp(xb[j] + σ * sqrt(2.0) * erfinv(2cands[i][j] - 1), 0.0, 1.0) for j in 1:d]
    end
    far(u) = minimum(xi -> norm(u .- xi), X) > apart
    vals = [far(u) ? logei(u) : -Inf for u in cands]
    best_u, best_v = cands[argmax(vals)], maximum(vals)
    for i in partialsortperm(vals, 1:min(nrefine, ncand); rev = true)
        sol = solve(OptimizationProblem(f, cands[i]; lb = zeros(d), ub = ones(d), sense = MaxSense), LBFGSB(); maxiters = 40, reltol = 1e-10)
        sol.objective > best_v && far(sol.u) && ((best_u, best_v) = (sol.u, sol.objective))
    end
    return best_u, expected_improvement(posterior(best_u, X, θ, C, α)..., ybest, ξ)
end

"""
    bayesopt(f, lo, hi; budget, n_init, x0, seed, ξ, ncand, nrefine, nlocal, apart, prior, stop, verbose) -> (; x, y, best_x, best_y, θ, ei)

Maximize `f` over the box `lo ≤ x ≤ hi` with `budget` evaluations: a Latin hypercube of `n_init`
points (cut to the budget; with a start `x0`, that point and a Latin hypercube of `n_init − 1`), then one expected-improvement point at a time, refitting the GP's
hyperparameters after every evaluation. Values are standardized (mean 0, standard deviation 1)
before each fit. `x` and `y` list every evaluation in order; `θ` and `ei` hold the fit and the
acquisition's maximum of each proposal. `nlocal` and `apart` go to [`propose`](@ref) and `prior` to
[`fit_gp`](@ref). `stop()` is asked after every evaluation and ends the search
when it returns `true`.
"""
function bayesopt(f, lo, hi; budget = 30, n_init = 2length(lo) + 1, x0 = nothing, seed = 1, ξ = 0.0, ncand = 2048, nrefine = 5,
                  nlocal = 0, apart = 1e-6, prior = :none, stop = () -> false, verbose = false)
    n_init >= 1 || throw(ArgumentError("the initial design needs at least one point, got n_init = $n_init"))
    budget >= 1 || throw(ArgumentError("the budget must be at least one evaluation, got $budget"))
    d = length(lo)
    to_box(u) = lo .+ u .* (hi .- lo)
    U, y = Vector{Float64}[], Float64[]
    θs, eis = Vector{Float64}[], Float64[]
    result() = (ib = argmax(y); (; x = to_box.(U), y, best_x = to_box(U[ib]), best_y = y[ib], θ = θs, ei = eis))
    design = x0 === nothing ? latin_hypercube(n_init, d, seed) :
             [[(collect(Float64, x0) .- lo) ./ (hi .- lo)]; n_init > 1 ? latin_hypercube(n_init - 1, d, seed) : Vector{Float64}[]]
    all(u -> all(0 .<= u .<= 1), design) || throw(ArgumentError("the start x0 = $x0 lies outside the box"))
    for u in design[1:min(n_init, budget)]
        push!(U, u); push!(y, f(to_box(u)))
        stop() && return result()
    end
    while length(y) < budget
        m = sum(y) / length(y)
        s = sqrt(sum(abs2, y .- m) / max(length(y) - 1, 1))
        s = s > 0 ? s : 1.0
        ys = (y .- m) ./ s
        fit = fit_gp(U, ys; starts = isempty(θs) ? Vector{Float64}[] : [θs[end]], prior)
        u, ei = propose(U, ys, fit.θ, seed, length(y); ξ, ncand, nrefine, nlocal, apart)
        push!(θs, fit.θ); push!(eis, ei); push!(U, u); push!(y, f(to_box(u)))
        verbose && println("  BO $(length(y)): x = ", round.(to_box(u); digits = 4), "  f = ", y[end], "  EI = ", ei, "  ℓ = ", round.(exp.(fit.θ[1:d]); digits = 3))
        stop() && return result()
    end
    return result()
end

"""
    BayesianEI(; n_init = nothing, seed = 1, ξ = 0.0, ncand = 2048, nrefine = 5, nlocal = 0, apart = 1e-6, prior = :none, start = false)

`bayesopt` as a solver of Optimization.jl, for a problem with bounds and either sense:
`solve(prob, BayesianEI(); maxiters, callback)` spends `maxiters` evaluations of the objective, the
`n_init` of the initial design included (2n + 1 for n unknowns when `nothing`), and needs no
gradient. With `start` the problem's `u0` is the first of them; otherwise it is not used. For more
than a few unknowns take `prior = :dimension` ([`fit_gp`](@ref)) and `nlocal` of about `ncand ÷ 2`
([`propose`](@ref)). The callback is called after every evaluation with the point and the objective there
(the problem's own, in either sense); when it returns `true` the search ends with that evaluation
(`ReturnCode.Terminated`; a spent budget is `ReturnCode.MaxIters`). `sol.original` is `bayesopt`'s
result, with every evaluation, the fitted hyperparameters and the acquisition's maxima; its values
`y` are the maximized ones, minus the objective for a minimization.
"""
Base.@kwdef struct BayesianEI
    n_init::Union{Nothing,Int} = nothing
    seed::Int = 1
    ξ::Float64 = 0.0
    ncand::Int = 2048
    nrefine::Int = 5
    nlocal::Int = 0
    apart::Float64 = 1e-6
    prior::Symbol = :none
    start::Bool = false
end

SciMLBase.has_init(::BayesianEI) = true
SciMLBase.allowsbounds(::BayesianEI) = true
SciMLBase.requiresbounds(::BayesianEI) = true
OptimizationBase.supports_sense(::BayesianEI) = true

function SciMLBase.__solve(cache::OptimizationCache{<:BayesianEI})
    opt = cache.opt
    budget = cache.solver_args.maxiters
    budget === nothing && throw(ArgumentError("BayesianEI needs `maxiters`, the number of evaluations to spend"))
    sign = cache.sense === MaxSense ? 1 : -1
    evals = Ref(0)
    halted = Ref(false)
    function f(x)
        v = first(cache.f(x, cache.p))
        evals[] += 1
        halted[] = cache.callback(OptimizationState(; iter = evals[], u = x, objective = v, p = cache.p), v)
        return sign * v
    end
    t = @elapsed r = bayesopt(f, cache.lb, cache.ub; budget = Int(budget), n_init = something(opt.n_init, 2length(cache.lb) + 1),
                             x0 = opt.start ? cache.u0 : nothing, opt.seed, opt.ξ, opt.ncand, opt.nrefine, opt.nlocal, opt.apart, opt.prior, stop = () -> halted[])
    stats = OptimizationStats(; iterations = evals[], time = t, fevals = evals[])
    return SciMLBase.build_solution(cache, opt, r.best_x, sign * r.best_y; original = r, stats,
                                    retcode = halted[] ? ReturnCode.Terminated : ReturnCode.MaxIters)
end

"""
    reach(best_so_far, cum_seconds, Jstar, ε) -> (; calls, seconds) or nothing

The first call whose best value so far is within ε·|J*| of `Jstar`, and the summed seconds up to and
including it; `nothing` if no call gets there.
"""
function reach(best_so_far, cum_seconds, Jstar, ε)
    i = findfirst(b -> b >= Jstar - ε * abs(Jstar), best_so_far)
    return i === nothing ? nothing : (; calls = i, seconds = cum_seconds[i])
end
