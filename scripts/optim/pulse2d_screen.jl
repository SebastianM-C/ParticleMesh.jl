# WP-099: which directions of WP-087's 2D pulse-shape box move the objective J, and whether the
# optimum's gain survives the carrier-envelope phase.
#
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse2d_screen.jl sobol [dir] [key=value ...]
#       the first `n` points of a Sobol design over `PULSE_BOX` (`sobol_points`), each one run with
#       duals in the five directions as WP-087's optimizer points are (`pulse_run_point`), into
#       <dir>/points/ (a `PointStore`, so a stopped run continues); keys: n=32, ppl=32 ny=2
#       float=32 backend=cuda (or cpu) gather=compensated (or plain)
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse2d_screen.jl phase [dir] from=<opt run dir> [key=value ...]
#       at the unaberrated pulse and at each start's optimum of WP-087's run <from>: J and its
#       gradient in the five parameters and in the carrier phase φ, at `phases` phases 2πk/phases,
#       into <dir>/phase/<point>-phase<k>.json; keys as `sobol`, phases=8
#   julia +1.13 --project=scripts scripts/optim/pulse2d_screen.jl report <out dir> <opt run dir> <sobol dir> <phase dir>
#       the figures and tables.md of reports/wp-099-pulse-shape-screening.md (pulse2d_screen_report.jl)
#
# The active subspace (`active_subspace`) is that of J in the box's unit coordinates u ∈ [−1, 1]⁵,
# x = lo + (u + 1)·(hi − lo)/2, so each parameter's range in the box weighs the same.

isdefined(@__MODULE__, :PULSE_OPT_DEFAULTS) || include(joinpath(@__DIR__, "pulse2d_opt.jl"))
using LinearAlgebra: LinearAlgebra, Symmetric, eigen, opnorm, norm, dot
using Statistics: Statistics, quantile, mean
using Sobol: Sobol, SobolSeq

# ---------------------------------------------------------------------------------------------
# the design

"""
    sobol_points(n) -> Vector of parameter vectors

The first `n` points of the five-dimensional Sobol sequence (Sobol.jl's direction numbers, which
leave out the sequence's first point, the origin; it is put back as the first point here, so
that the first 2ᵐ points are a (t, m, 5)-net and each of their one-dimensional projections puts
one point into each of 2ᵐ equal bins), mapped onto `PULSE_BOX`. The first point is the box's
lower corner. The design is the same on every machine, and n points are the first n of 2n.
"""
sobol_points(n::Integer) = [PULSE_BOX.lo .+ p .* (PULSE_BOX.hi .- PULSE_BOX.lo) for p in sobol_unit(n)]

"The first `n` points of the five-dimensional Sobol sequence in [0, 1)⁵, the origin first ([`sobol_points`](@ref))."
function sobol_unit(n::Integer)
    n >= 1 || throw(ArgumentError("sobol_points: n = $n; at least 1"))
    s = SobolSeq(length(PULSE_BOX.lo))
    return [[zeros(length(PULSE_BOX.lo))]; [Sobol.next!(s) for _ in 2:n]]
end

# ---------------------------------------------------------------------------------------------
# the active subspace

"The half-widths of `PULSE_BOX`: dx/du of the unit coordinates u ∈ [−1, 1]⁵."
box_halfwidth() = (PULSE_BOX.hi .- PULSE_BOX.lo) ./ 2

"The gradient in the box's unit coordinates from one in the physical parameters: ∂J/∂u = ∂J/∂x · (hi − lo)/2."
unit_gradient(g) = collect(Float64, g) .* box_halfwidth()

"The unit coordinates u ∈ [−1, 1]⁵ of the parameters `x`."
unit_coords(x) = (collect(Float64, x) .- PULSE_BOX.lo) ./ box_halfwidth() .- 1

"""
    active_subspace(G) -> (; C, λ, W)

The active subspace of gradient samples `G` (one sample per row): C = Gᵀ·G/M, the mean of ∇J∇Jᵀ
over the M samples, its eigenvalues λ in decreasing order and its eigenvectors W (columns), each
signed so that its largest component is positive. λ_k is the mean square of J's derivative along
W[:, k]; a gap after λ_k says that J varies mostly along the first k directions.
"""
function active_subspace(G::AbstractMatrix)
    M = size(G, 1)
    M >= 1 || throw(ArgumentError("active_subspace: no samples"))
    C = Matrix(G' * G) ./ M
    E = eigen(Symmetric(C))
    p = sortperm(E.values; rev = true)
    λ, W = E.values[p], E.vectors[:, p]
    for k in axes(W, 2)
        i = argmax(abs.(W[:, k]))
        W[i, k] < 0 && (W[:, k] .*= -1)
    end
    return (; C, λ, W)
end

"The distance between the spans of the first `k` columns of `W1` and `W2`: the 2-norm of the difference of their projectors, the sine of the largest principal angle."
subspace_distance(W1, W2, k) = opnorm(W1[:, 1:k] * W1[:, 1:k]' - W2[:, 1:k] * W2[:, 1:k]')

"""
    bootstrap_subspace(G; B = 2000, seed = 99, level = 0.9) -> (; λ, lo, hi, dist, dist_hi, λs, ds)

Bootstrap of [`active_subspace`](@ref) over the rows of `G`: `B` resamples with replacement,
drawn by the counter-based [`uniform01`](@ref) (the same on every machine), the eigenvalues'
central `level` interval (`lo`, `hi`), and for each k the median and upper end of the interval of
the distance of the resample's first k directions from the full sample's ([`subspace_distance`](@ref)).
A small distance for k says that the first k directions are resolved by the samples. `λs` and
`ds` hold every resample's eigenvalues and distances (one resample per row).
"""
function bootstrap_subspace(G::AbstractMatrix; B::Integer = 2000, seed::Integer = 99, level::Real = 0.9)
    M, m = size(G)
    base = active_subspace(G)
    λs = zeros(B, m)
    ds = zeros(B, m - 1)
    for b in 1:B
        a = active_subspace(G[bootstrap_indices(M, b; seed), :])
        λs[b, :] = a.λ
        for k in 1:(m - 1)
            ds[b, k] = subspace_distance(base.W, a.W, k)
        end
    end
    q = ((1 - level) / 2, (1 + level) / 2)
    return (; λ = base.λ, lo = [quantile(λs[:, j], q[1]) for j in 1:m], hi = [quantile(λs[:, j], q[2]) for j in 1:m],
            dist = [quantile(ds[:, k], 0.5) for k in 1:(m - 1)], dist_hi = [quantile(ds[:, k], q[2]) for k in 1:(m - 1)], λs, ds)
end

"The rows of the `b`-th bootstrap resample of `M` samples: `M` draws with replacement from 1:M by the counter-based [`uniform01`](@ref)."
bootstrap_indices(M::Integer, b::Integer; seed::Integer = 99) = [1 + min(M - 1, floor(Int, uniform01(seed, b, i) * M)) for i in 1:M]

# ---------------------------------------------------------------------------------------------
# where the wavefront puts the vacuum focus

"""
    beam_peak(b::PupilBeam) -> (ξ, y)

Where |U(ξ, y)|² of the paraxial profile `b` is largest: the largest sample over ξ ∈ [−80, 80],
y ∈ [−20, 20] (steps 1/2 and 1/4), refined by Newton's method on the gradient of |U|² with
ForwardDiff's Hessian. The unaberrated pupil's peak is (0, 0), the profile's normalization.
"""
function beam_peak(b::PupilBeam)
    I(v) = abs2(first(PulseShapes.profile(b, v[1], v[2])))
    best, v = -Inf, [0.0, 0.0]
    for ξ in -80.0:0.5:80.0, y in -20.0:0.25:20.0
        i = I((ξ, y))
        i > best && ((best, v) = (i, [ξ, y]))
    end
    for _ in 1:30
        g = ForwardDiff.gradient(I, v)
        H = ForwardDiff.hessian(I, v)
        s = H \ g
        v .-= s
        norm(s) < 1e-12 && break
    end
    return v[1], v[2]
end

"The [`PupilBeam`](@ref) `b` with its aberrations replaced by `aberrations` (in their element type)."
with_aberrations(b::PupilBeam, aberrations) = PupilBeam(; na = b.na, amplitude = b.amplitude, aberrations = Tuple(aberrations), samples = Int(b.samples))

"""
    peak_derivatives(b::PupilBeam) -> (; ξ, y, dξ, dy)

The vacuum peak ([`beam_peak`](@ref)) of `b` and its derivatives in each of `b`'s aberrations
(waves), by the implicit function theorem at the peak, where ∇|U|² = 0: d(ξ, y)/da = −H⁻¹·∂ₐ∇|U|²,
with the Hessian H in (ξ, y) and the mixed second derivatives from ForwardDiff. Defocus moves the
peak by exactly 6π/na² per wave along ξ (`PupilBeam`'s docstring), which T-1342 checks.
"""
function peak_derivatives(b::PupilBeam)
    ξ, y = beam_peak(b)
    m = length(b.aberrations)
    f(v) = abs2(first(PulseShapes.profile(with_aberrations(b, v[3:end]), v[1], v[2])))
    H = ForwardDiff.hessian(f, [ξ; y; collect(Float64, b.aberrations)])
    D = -(H[1:2, 1:2] \ H[1:2, 3:end])
    return (; ξ, y, dξ = D[1, :], dy = D[2, :])
end

"""
    peak_gradient(x) -> (; xpeak, gradient)

The position along x of the vacuum peak of the case's beam at the five parameters `x`, the focus
plus the peak's ξ ([`peak_derivatives`](@ref)), and its gradient in the five parameters: 1 for
the focus, dξ/da for P₃ and P₄, 0 for the GDD and the TOD (the envelope does not change the
paraxial profile).
"""
function peak_gradient(x)
    b = pulse_shape(collect(Float64, x)).profile
    p = peak_derivatives(b)
    g = [1.0; [p.dξ[m] for m in PCASE.modes]; zeros(length(x) - 1 - length(PCASE.modes))]
    return (; xpeak = x[1] + p.ξ, ypeak = p.y, gradient = g)
end

"""
    focus_share(g, gp; mode) -> (; actual, predicted)

How much of J's derivative in the aberration `mode` (an index into the five parameters) the shift
of the vacuum peak explains: if J depended on the wavefront only through the peak's position, its
derivative in the mode would be the peak's (gp[mode]) times J's derivative in the focus (g[1]),
since the focus moves the peak one for one. `actual` is g[mode], `predicted` gp[mode]·g[1].
"""
focus_share(g, gp; mode::Integer) = (; actual = g[mode], predicted = gp[mode] * g[1])

# ---------------------------------------------------------------------------------------------
# the runs

const SCREEN_DEFAULTS = (n = 32, ppl = 32, ny = 2, float = 32, backend = "cuda", gather = "compensated", phases = 8, from = "")

"The carrier phases 2πk/n, k = 0, …, n − 1."
phase_grid(n::Integer) = [2π * k / n for k in 0:(n - 1)]

"""
    phase_points(from) -> Vector of name => parameters

The points the phase runs are made at: the unaberrated, transform-limited pulse (`reference`,
`PCASE.x0`) and the optimum of each start of WP-087's run directory `from`, in the starts' order.
"""
function phase_points(from)
    results = load_results(from)
    names = sort(collect(keys(results)); by = n -> parse(Int, n[2:end]))
    return ["reference" => collect(PCASE.x0); [n => collect(Float64, results[n]["free"]) for n in names]]
end

"The phase runs' jobs: (id, parameters, phase) for each of `points` and each of `nphase` phases, the id `<point>-phase<k>`."
phase_jobs(points, nphase::Integer) = [("$name-phase$(k - 1)", x, φ) for (name, x) in points for (k, φ) in enumerate(phase_grid(nphase))]

function screen_manifest(name, dir, o; params = Dict{String,Any}())
    cuda = o["backend"] == "cuda"
    p = merge(Dict{String,Any}(o), params,
              Dict{String,Any}("box" => Dict("lo" => PULSE_BOX.lo, "hi" => PULSE_BOX.hi, "scale" => PULSE_BOX.scale),
                               "pulse" => Dict{String,Any}(string(k) => (v isa Tuple ? collect(v) : v) for (k, v) in pairs(PCASE)),
                               "energy" => budget(PCASE.a0_energy)))
    return run_dir(name, @__FILE__; prefix = "optim", work_package = "WP-099", dir, params = p,
                   backend = cuda ? "KernelAbstractions CUDA (CUDACore)" : "KernelAbstractions CPU",
                   extra = cuda ? Dict{String,Any}("gpu" => Base.invokelatest(() -> Main.CUDACore.name(Main.CUDACore.device()))) : Dict{String,Any}(),
                   extra_inputs = [joinpath(@__DIR__, f) for f in ("problem.jl", "trapped2d_opt.jl", "pulse2d_opt.jl", "pulse2d_case.jl", "trapped2d_case.jl", "born2d_case.jl")] ∪
                                  [joinpath(@__DIR__, "..", "..", "lib", "Wakefields", f) for f in ("src/atomic.jl", "src/cases2d.jl", "src/case.jl", "src/pulses.jl", "cases/born-2d.toml",
                                                                                                  "cases/trapped-2d.toml", "cases/pulse-2d.toml")])
end

"The Sobol design's runs: every point of [`sobol_points`](@ref)`(o[\"n\"])` not yet in the store, with duals in the five directions; `run` makes a point's record ([`pulse_run_point`](@ref); the tests pass a stub)."
function main_sobol(dir, o; run = pulse_run_point)
    cfg = pulse_config(o)
    d = screen_manifest("pulse2d-sobol", dir, o)
    store = PointStore(joinpath(d, "points"); run = x -> run(x; cfg..., grad = true))
    for (k, x) in enumerate(sobol_points(o["n"]))
        r = record!(store, x)
        println("sobol $k: J = $(r["J"]) at $x, $(round(r["seconds"]; digits = 1)) s"); flush(stdout)
    end
    println("sobol done: $d")
    return d
end

"The phase runs: every job of [`phase_jobs`](@ref) without a record, with duals in the five parameters and the phase; `run` as [`main_sobol`](@ref)'s."
function main_phase(dir, o; run = pulse_run_point)
    isempty(o["from"]) && error("phase needs from=<WP-087 run directory>")
    cfg = pulse_config(o)
    points = phase_points(o["from"])
    d = screen_manifest("pulse2d-phase", dir, o; params = Dict{String,Any}("points" => Dict(n => x for (n, x) in points), "from" => basename(normpath(o["from"]))))
    pdir = joinpath(d, "phase")
    mkpath(pdir)
    for (id, x, φ) in phase_jobs(points, o["phases"])
        f = joinpath(pdir, id * ".json")
        isfile(f) && continue
        r = run(x; cfg..., grad = true, phase = φ)
        r["id"] = id
        open(io -> JSON.print(io, r, 2), f * ".tmp", "w")
        mv(f * ".tmp", f; force = true)
        println("$id: J = $(r["J"]), dJ/dφ = $(r["dphase"]), $(round(r["seconds"]; digits = 1)) s"); flush(stdout)
    end
    println("phase done: $d")
    return d
end

const SCREEN_USAGE = "usage: pulse2d_screen.jl sobol [dir] [key=value...] | phase [dir] from=<dir> [key=value...] | report <out dir> <opt dir> <sobol dir> <phase dir>"

if abspath(PROGRAM_FILE) == (@__FILE__)
    isempty(ARGS) && error(SCREEN_USAGE)
    # the backend loads at top level, so that the runs that follow see its methods (world age)
    ARGS[1] in ("sobol", "phase") && parse_options(ARGS[2:end], SCREEN_DEFAULTS)[1]["backend"] == "cuda" && opt_backend("cuda")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS[1] in ("sobol", "phase")
        o, rest = parse_options(ARGS[2:end], SCREEN_DEFAULTS)
        (ARGS[1] == "sobol" ? main_sobol : main_phase)(isempty(rest) ? nothing : rest[1], o)
    elseif ARGS[1] == "report"
        include(joinpath(@__DIR__, "pulse2d_screen_report.jl"))
        screen_report(ARGS[2:5]...)
    else
        error(SCREEN_USAGE)
    end
end
