# WP-087, the 2D pilot: L-BFGS-B over the pulse's shape (pulse2d_case.jl) at a fixed plasma and a
# fixed laser energy, from several random starts, maximizing WP-065's trapped-electron objective or
# WP-118's beam metric.
# The five parameters are the focus, the Legendre modes P₃ and P₄ of the wavefront (waves), the
# GDD and the TOD, in `PULSE_BOX`.
#
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse2d_opt.jl opt [dir] [key=value ...]
#       the reference point (the unaberrated, transform-limited pulse, `PCASE.x0`) and then every
#       start of `starts=` into <dir>/<start>/, the points into <dir>/points/; keys: ppl=32 ny=2
#       (Δx = λ₀/ppl, Δy = π/(4·ny)), float=32, backend=cuda (or cpu), gather=compensated (or
#       plain), maxiters=25, pgtol=<rel> (the stopping tolerance on the projected gradient in z,
#       relative to the largest component of the reference point's gradient; default 2⁻⁶),
#       starts=r1,r2,r3,r4,r5 (random starts, `random_start`, drawn in `PULSE_BOX` whatever the
#       bound), seed=87, focus_hi=110 (the focus's upper bound, up to 140: `pulse_box`),
#       objective=trapped (J, or quality: WP-118's beam metric √Q·E/ΔE, `beam_quality`),
#       from="f,p3,p4,gdd,tod;..." (more starts, x1, x2, ..., at given points such as another
#       run's optima)
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse2d_opt.jl check <dir> [fdppl=32 fdny=2 power=13 backend=cpu]
#       at the best optimum of <dir>'s starts and at the reference point: a Float64 run with duals
#       and Float64 central differences at a step 2^-power of each parameter's scale in the five
#       directions, at fdppl×fdny, into <dir>/check/, on the optimization's backend or `backend`
#       (Float64 is slow on a consumer GPU); law=adk (or tong-lin), ppc=2 (the plasma's n×n
#       particles per cell), ion_ppc=1 (the dopant's), points=best,reference, grad=1 (0: the
#       run with duals only, no differences; 2: the differences only); a check off the case's
#       law and particle counts goes to its own directory (`check_dir`)
#   julia +1.13 --project=scripts scripts/optim/pulse2d_opt.jl report <out dir> <run dir>
#       the figures (pulse2d_paths.png, pulse2d_shapes.png), each with its JSON sidecar, and
#       tables.md, into <out dir> (pulse2d_opt_report.jl)
#
# Every point the optimizer asks for is one run with duals in the five directions, recorded as a
# JSON file named by the point's bits (WP-068's `PointStore`): a stopped optimization replays its
# path from the records and continues.

isdefined(@__MODULE__, :PointStore) || include(joinpath(@__DIR__, "trapped2d_opt.jl"))
isdefined(@__MODULE__, :PCASE) || include(joinpath(@__DIR__, "pulse2d_case.jl"))
using Wakefields: PULSE_CASE

"""
    pulse_box(focus_hi = 110) -> (; lo, hi, scale)

`PULSE_BOX` with the focus's upper bound at `focus_hi`, from 110 (the pilot's) to 140. The pilot's
optima all put the focus on 110 and P₄ moved the vacuum peak to x ≈ 131, past it; a bound past the
dopant's end at 132 lets the focus go there itself. At 140 the antenna's interior rows launch 97.2 %
of the unaberrated pulse's power and 93.2 % at the worst corner of the box (93.8 to 96 % at 110);
at 150 the worst corner would lose 8.4 %.
"""
function pulse_box(focus_hi::Real = PULSE_BOX.hi[1])
    PULSE_BOX.hi[1] <= focus_hi <= 140 || throw(ArgumentError("the focus's upper bound is 110 to 140, got $focus_hi"))
    return (; lo = copy(PULSE_BOX.lo), hi = [Float64(focus_hi); PULSE_BOX.hi[2:end]], scale = PULSE_BOX.scale)
end

"""
    PulseCoords(box = PULSE_BOX)

The solver's coordinates over the five parameters: z = x ./ `PULSE_BOX.scale`, with the bounds of
`box` ([`pulse_box`](@ref)). [`free_of`](@ref) and [`z_of`](@ref) map between them, as WP-068's
`Coords` do, so that its `optimize_start` runs on this case unchanged.
"""
struct PulseCoords
    lo::Vector{Float64}
    hi::Vector{Float64}
end
PulseCoords(box = PULSE_BOX) = PulseCoords(box.lo ./ PULSE_BOX.scale, box.hi ./ PULSE_BOX.scale)
free_of(::PulseCoords, z) = collect(z) .* PULSE_BOX.scale
z_of(::PulseCoords, free) = collect(Float64, free) ./ PULSE_BOX.scale

"SplitMix64's output function: a counter-based hash of a 64-bit word, the same on every machine and Julia version."
function splitmix64(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

"A number in [0, 1) from the counter (`seed`, `k`, `i`): the top 53 bits of [`splitmix64`](@ref)."
uniform01(seed::Integer, k::Integer, i::Integer) =
    (splitmix64(splitmix64(splitmix64(UInt64(seed)) ⊻ UInt64(k)) ⊻ UInt64(i)) >> 11) * 2.0^-53

"""
    random_start(k; seed = 87, margin = 0.1) -> x

The k-th random start: every parameter uniform over `PULSE_BOX` with `margin` of its width left
free at each side, from the counter-based [`uniform01`](@ref), so the starts are the same on
every machine. Every mode is away from zero (with probability one), so the modes that are odd
under the mirror y → −y start with a gradient (`questions/wp-087-pulse-shape-study.md` §4).
"""
function random_start(k::Integer; seed::Integer = 87, margin::Real = 0.1)
    lo, hi = PULSE_BOX.lo, PULSE_BOX.hi
    return [lo[i] + (margin + (1 - 2margin) * uniform01(seed, k, i)) * (hi[i] - lo[i]) for i in eachindex(lo)]
end

"The starts named `r<k>` in `names` (comma-separated), as a named tuple of [`random_start`](@ref)s."
function pulse_starts(names::AbstractString; seed::Integer = 87)
    ks = split(names, ",")
    all(n -> occursin(r"^r\d+$", n), ks) || error("the starts are r1, r2, …; got $names")
    return NamedTuple{Tuple(Symbol.(ks))}(Tuple(random_start(parse(Int, n[2:end]); seed) for n in ks))
end

"The starts at the points `from` lists (five numbers each, separated by semicolons), named x1, x2, …; none for an empty string."
function given_starts(from::AbstractString)
    xs = [parse.(Float64, split(p, ",")) for p in split(from, ";"; keepempty = false)]
    all(x -> length(x) == length(PCASE.x0), xs) || error("a start of `from` is $(length(PCASE.x0)) numbers, got $from")
    return NamedTuple{ntuple(k -> Symbol(:x, k), length(xs))}(Tuple(xs))
end

"Every start of a run's options (or manifest parameters): the random ones, then those of `from`."
opt_starts(o) = merge(isempty(o["starts"]) ? (;) : pulse_starts(o["starts"]; seed = o["seed"]), given_starts(get(o, "from", "")))

"""
    pulse_run_point(x; ppl, ny, float, backend, gather, grad, energy, read, objective, phase, law, ppc, ion_ppc, capacity, kw...) -> Dict

One run of the case at the five parameters `x` on `backend` in `float` with `gather`: J (WP-065's
`trapped_energy`), its gradient in the five parameters (physical units) when `grad` (duals in
the five directions; J is the plain run's to roundoff, T-1185), or with `objective = "quality"`
WP-118's beam metric ([`beam_quality`](@ref)) in J's place, with J kept as `J_trapped`; every record
holds the metric, its charge, energy, width and effective number of macro-particles (`quality_*`),
and the metric of the dopant's electrons alone (`quality_born`); with a carrier `phase` (WP-099)
the run is at that phase and, when `grad`, a sixth dual direction gives dJ/dφ (`dphase`). Then a₀, the vacuum focus's Strehl
ratio, the share of the profile's power the antenna launches ([`launched_fraction`](@ref)), the
envelope's centroid and duration, the run's seconds and [`trapped_summary`](@ref). `read` holds
`fade` and `rise` for J and the summary; `law` is the dopant's rate law and `ppc` and `ion_ppc`
the plasma's and the dopant's particles per cell (the case's by default: ADK, 2×2 and 1×1), the
born electrons' slots growing with the dopant's particles; the other keywords go to the case's
problem.
"""
function pulse_run_point(x; ppl::Integer, ny::Integer, float::Type{<:AbstractFloat} = Float64, backend = CPU(), gather = nothing,
                         grad::Bool = true, energy = budget(PCASE.a0_energy), read = (;), objective::AbstractString = "trapped", phase = nothing,
                         law::AbstractString = PULSE_CASE.dopant.law, ppc::NTuple{2,Int} = PULSE_CASE.plasma.particles_per_cell,
                         ion_ppc::NTuple{2,Int} = PULSE_CASE.dopant.particles_per_cell,
                         capacity::Integer = trapped_capacity(ppl, ny) * prod(ion_ppc), kw...)
    objective in ("trapped", "quality") || throw(ArgumentError("the objective is trapped or quality, got $objective"))
    F = float
    n = length(x) + (phase === nothing ? 0 : 1)
    arg(v, i) = grad ? ForwardDiff.Dual{Nothing}(F(v), ntuple(j -> F(j == i), n)) : F(v)
    xs = [arg(x[i], i) for i in eachindex(x)]
    ph = phase === nothing ? nothing : arg(phase, n)
    t = @elapsed st = pulse_state(xs; energy = F(energy), ppl, ny, float = F, backend, gather, phase = ph, law, ppc, ion_ppc, capacity, kw...)
    quality = beam_quality(st; read...)
    J = objective == "quality" ? quality.S : trapped_energy(st; read...)
    shape = pulse_shape(collect(Float64, x))
    prob = pulse_problem(collect(Float64, x); energy = Float64(energy), ppl, ny)
    out = Dict{String,Any}(string(k) => v for (k, v) in pairs(trapped_summary(st; read...)))
    out["J_trapped"] = out["J"]
    out["objective"], out["J"] = objective, Float64(value_of(J))
    out["quality"] = Float64(value_of(quality.S))
    for k in (:charge, :energy, :width, :electrons)
        out["quality_$k"] = Float64(value_of(quality[k]))
    end
    out["quality_born"] = Float64(value_of(beam_quality(st; read..., plasma = false).S))
    out["free"] = collect(Float64, x)
    out["z"] = collect(Float64, x) ./ PULSE_BOX.scale
    out["names"], out["scale"] = string.(collect(PCASE.names)), collect(Float64, PULSE_BOX.scale)
    out["a0"] = pulse_a0(shape; energy = Float64(energy))
    out["strehl"] = strehl(shape)
    lf = launched_fraction(prob)
    out["launched_box"], out["launched_interior"] = lf.box, lf.interior
    c, h = PulseShapes.envelope_extent(shape.envelope)
    out["envelope_centroid"], out["envelope_duration"] = c, h
    dJ = grad ? collect(Float64, ForwardDiff.partials(J)) : nothing
    out["gradient"] = grad ? dJ[eachindex(x)] : nothing
    if phase !== nothing
        out["phase"] = Float64(phase)
        out["dphase"] = grad ? dJ[n] : nothing
    end
    out["seconds"] = t
    out["eltype"] = string(eltype(st.species[1].w))
    out["ppl"], out["ny"] = ppl, ny
    out["law"], out["ppc"], out["ion_ppc"] = law, collect(ppc), collect(ion_ppc)
    out["gather"] = gather === nothing ? "plain" : "compensated"
    out["cells"] = collect(ncells(st.grid))
    return out
end

const PULSE_OPT_DEFAULTS = (ppl = 32, ny = 2, float = 32, backend = "cuda", gather = "compensated", maxiters = 25, pgtol = 2.0^-6,
                            starts = "r1,r2,r3,r4,r5", seed = 87, focus_hi = 110.0, objective = "trapped", from = "")

"The run's configuration from its options (or manifest parameters): what every point of a store is run with."
pulse_config(o) = (; ppl = o["ppl"], ny = o["ny"], float = element_type(o["float"]), backend = opt_backend(o["backend"]), gather = opt_gather(o["gather"]),
                     objective = string(get(o, "objective", "trapped")))

function pulse_manifest(dir, o)
    starts = opt_starts(o)
    box = pulse_box(get(o, "focus_hi", PULSE_BOX.hi[1]))
    params = merge(Dict{String,Any}(o), Dict{String,Any}("box" => Dict("lo" => box.lo, "hi" => box.hi, "scale" => box.scale),
                                                         "pulse" => Dict{String,Any}(string(k) => (v isa Tuple ? collect(v) : v) for (k, v) in pairs(PCASE)),
                                                         "na" => pulse_na(), "energy" => budget(PCASE.a0_energy),
                                                         "trapped" => Dict{String,Any}(string(k) => (v isa Tuple ? collect(v) : v) for (k, v) in pairs(TCASE)),
                                                         "start_points" => Dict(string(k) => v for (k, v) in pairs(starts))))
    return run_dir("pulse2d-opt", @__FILE__; prefix = "optim", work_package = o["objective"] == "quality" ? "WP-118" : "WP-087", dir, params, backend = opt_backend(o["backend"]))
end

"""
    check_settings(dir, o, defaults, keys) -> parameters or nothing

The parameters in the manifest of the run directory `dir` (`nothing` without one), after refusing
options `o` that differ from them in one of `keys`: its records say nothing of the options, so a
continued run would mix two settings. An option the manifest predates has its default.
"""
function check_settings(dir, o, defaults, keys)
    f = joinpath(dir, "manifest.toml")
    isfile(f) || return nothing
    old = merge(Dict{String,Any}(string(k) => v for (k, v) in pairs(defaults)), TOML.parsefile(f)["parameters"])
    for k in keys
        old[k] == o[k] || error("$dir was run with $k = $(old[k]), not $(o[k]); take another directory")
    end
    return old
end

"""
    check_resume(dir, o)

Refuses to continue the run directory `dir` with options that change what its records hold
([`check_settings`](@ref)): the store names a point by its parameters alone, so another objective or resolution would silently take
the old one's. More `starts`, and more points at the end of `from`, are allowed.
"""
function check_resume(dir, o)
    old = check_settings(dir, o, PULSE_OPT_DEFAULTS, ("ppl", "ny", "float", "gather", "maxiters", "pgtol", "seed", "focus_hi", "objective"))
    old === nothing && return nothing
    was, now = values(given_starts(old["from"])), values(given_starts(o["from"]))
    length(now) >= length(was) && now[eachindex(was)] == was || error("$dir was run from the points $(old["from"]), not $(o["from"]); take another directory")
    return nothing
end

"""
    main_pulse_opt(dir, o; point = pulse_run_point)

The reference point first (the unaberrated, transform-limited pulse), whose gradient sets the
stopping tolerance, `o["pgtol"]` times its largest component in z; then every start of
[`opt_starts`](@ref) in turn, with one store for all of them. `point` runs a point.
"""
function main_pulse_opt(dir, o; point = pulse_run_point)
    cfg = pulse_config(o)
    box = pulse_box(o["focus_hi"])
    starts = opt_starts(o)
    for (name, x) in pairs(starts)
        all(box.lo .<= x .<= box.hi) || error("the start $name = $x lies outside the box $(box.lo) to $(box.hi)")
    end
    dir === nothing || check_resume(dir, o)
    d = pulse_manifest(dir, o)
    store = PointStore(joinpath(d, "points"); run = x -> point(x; cfg..., grad = true))
    coords = PulseCoords(box)
    ref = record!(store, collect(PCASE.x0))
    gref = grad_z(coords, z_of(coords, PCASE.x0), ref["gradient"])
    pgtol = o["pgtol"] * maximum(abs, gref)
    println("reference point: J = $(ref["J"]), gradient in z $gref, pgtol $pgtol"); flush(stdout)
    for name in keys(starts)
        sdir = joinpath(d, string(name))
        isfile(joinpath(sdir, "result.json")) && (println("start $name: done"); continue)
        println("start $name from $(starts[name])"); flush(stdout)
        r = optimize_start(store, starts[name], sdir; maxiters = o["maxiters"], pgtol, coords)
        println("start $name: J = $(r["J"]) at $(r["free"]), $(r["retcode"]) after $(r["iterations"]) iterations, ",
                "$(r["points_run"]) points run in $(round(r["seconds"]; digits = 1)) s"); flush(stdout)
    end
    println("optimization done: $d")
    return d
end

"""
    pulse_check_jobs(points, o) -> Vector of (id, keywords)

At each of `points` (name => parameters): a Float64 run with duals and Float64 central differences
in each direction at the step 2^-power of the parameter's scale (the modes and the spectral phase
are near zero, so a step relative to the value would vanish), at `o["fdppl"]`×`o["fdny"]`.
`main_pulse_check` runs them for the points `o["points"]` names (`best`, `reference`) into
[`check_dir`](@ref), one directory per step, so that a second step shows whether a difference
between the two is J's roughness (it changes with the step) or the gradient's (it does not).
`o["grad"]` = 0 keeps only the runs with duals, 2 only the differences.
"""
function pulse_check_jobs(points, o)
    jobs = Tuple{String,Dict{Symbol,Any}}[]
    for (name, x) in points
        get(o, "grad", 1) == 2 || push!(jobs, ("$name-f64-grad", Dict{Symbol,Any}(:x => x, :grad => true)))
        get(o, "grad", 1) == 0 && continue
        for i in eachindex(x), (s, sgn) in (("p", 1), ("m", -1))
            h = PULSE_BOX.scale[i] * 2.0^-o["power"]
            y = copy(x)
            y[i] += sgn * h
            push!(jobs, ("$name-fd-$(PCASE.names[i])-$s", Dict{Symbol,Any}(:x => y, :grad => false, :direction => i, :sign => sgn, :h => h, :point => name)))
        end
    end
    return jobs
end

"""
    check_dir(dir, power[, o]) -> path

Where the check at the step 2^-`power` writes: `check` at the default 13, `check-p<power>`
otherwise, with `-<law>-ppc<n>-ion<m>` appended when the options `o` move the rate law or the
particle counts off the case's.
"""
function check_dir(dir, power, o = PULSE_CHECK_DEFAULTS)
    base = power == PULSE_CHECK_DEFAULTS.power ? "check" : "check-p$power"
    c = check_case(o)
    tag = c == check_case(PULSE_CHECK_DEFAULTS) ? "" : "-$(c.law)-ppc$(c.ppc[1])-ion$(c.ion_ppc[1])"
    return joinpath(dir, base * tag)
end

"The rate law and the particle counts of a check's options: `law`, and `ppc` and `ion_ppc` as n×n."
check_case(o) = (law = string(o isa NamedTuple ? o.law : o["law"]), ppc = ntuple(_ -> Int(o isa NamedTuple ? o.ppc : o["ppc"]), 2),
                 ion_ppc = ntuple(_ -> Int(o isa NamedTuple ? o.ion_ppc : o["ion_ppc"]), 2))

function main_pulse_check(dir, o; point = pulse_run_point)
    results = load_results(dir)
    isempty(results) && error("no start in $dir has a result")
    best = argmax(n -> results[n]["J"], collect(keys(results)))
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    cfg = pulse_config(merge(Dict{String,Any}(m), isempty(o["backend"]) ? Dict{String,Any}() : Dict{String,Any}("backend" => o["backend"])))
    cdir = check_dir(dir, o["power"], o)
    mkpath(cdir)
    c = check_case(o)
    points = filter(p -> p[1] in split(o["points"], ","), ["best" => Float64.(results[best]["free"]), "reference" => collect(PCASE.x0)])
    open(io -> TOML.print(io, Dict("start" => best, "best" => Float64.(results[best]["free"]), "fdppl" => o["fdppl"], "fdny" => o["fdny"],
                                   "power" => o["power"], "law" => c.law, "ppc" => collect(c.ppc), "ion_ppc" => collect(c.ion_ppc))),
         joinpath(cdir, "check.toml"), "w")
    for (id, j) in pulse_check_jobs(points, o)
        f = joinpath(cdir, id * ".json")
        isfile(f) && continue
        r = point(j[:x]; ppl = o["fdppl"], ny = o["fdny"], float = Float64, backend = cfg.backend, gather = cfg.gather, objective = cfg.objective, grad = j[:grad], c...)
        merge!(r, Dict{String,Any}(string(k) => v for (k, v) in j if k in (:direction, :sign, :h, :point)), Dict{String,Any}("id" => id, "start" => best))
        open(io -> JSON.print(io, r, 2), f, "w")
        println(id, ": J = ", r["J"], " in ", round(r["seconds"]; digits = 1), " s"); flush(stdout)
    end
    println("check done: $cdir")
end

const PULSE_CHECK_DEFAULTS = (fdppl = 32, fdny = 2, power = 13, backend = "", points = "best,reference", law = PULSE_CASE.dopant.law,
                              ppc = PULSE_CASE.plasma.particles_per_cell[1], ion_ppc = PULSE_CASE.dopant.particles_per_cell[1], grad = 1)

const PULSE_USAGE = "usage: pulse2d_opt.jl opt [dir] [key=value...] | check <dir> [key=value...] | report <out dir> <run dir>"
abspath(PROGRAM_FILE) == (@__FILE__) && isempty(ARGS) && error(PULSE_USAGE)

if abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS[1] == "opt"
        o, rest = parse_options(ARGS[2:end], PULSE_OPT_DEFAULTS)
        main_pulse_opt(isempty(rest) ? nothing : rest[1], o)
    elseif ARGS[1] == "check"
        o, _ = parse_options(ARGS[3:end], PULSE_CHECK_DEFAULTS)
        main_pulse_check(ARGS[2], o)
    elseif ARGS[1] == "report"
        include(joinpath(@__DIR__, "pulse2d_opt_report.jl"))
        pulse_report(ARGS[2], ARGS[3])
    else
        error(PULSE_USAGE)
    end
end
