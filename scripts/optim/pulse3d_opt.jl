# WP-087, the 3D half: L-BFGS-B over the pulse's shape (pulse3d_case.jl) at a fixed plasma and a
# fixed laser energy, from several random starts, maximizing the 3D case's trapped-electron
# objective. The fourteen parameters are the focus, eleven Zernike modes of the wavefront (OSA
# j = 3, 5 to 14, waves rms), the GDD and the TOD, in `PULSE3_BOX`.
#
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_opt.jl opt [dir] [key=value ...]
#       the reference point (the unaberrated, transform-limited pulse, `PCASE3.x0`) and then every
#       start of `starts=` into <dir>/<start>/, the points into <dir>/points/; keys: ppl=16 nt=1
#       (Δx = λ₀/ppl, Δy = Δz = π/(4·nt)), float=32, backend=cuda (or cpu), chunk=4 (partials per
#       run with duals: the gradient takes ⌈14/chunk⌉ of them), maxiters=20, pgtol=<rel> (the
#       stopping tolerance on the projected gradient in z, relative to the largest component of
#       the reference point's gradient; default 2⁻⁶), starts=r1,r2,r3,r4, seed=873,
#       spread=0.05 (the modes' start, uniform in ±spread waves)
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_opt.jl check <dir> [steps=5,7 directions=3]
#       at the best optimum of <dir>'s starts and at the reference point: central differences of
#       plain runs on the optimization's numerics along the gradient's direction in z and along
#       `directions − 1` random unit directions, at the steps 2^-s in z for s in `steps`, into
#       <dir>/check/, against the recorded gradient's projection
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_opt.jl ablate <dir> [phases=4]
#       at every start's optimum above the reference: plain runs without the modes, with the
#       balanced spherical mode alone, without the GDD, the TOD or both, and with the TOD's sign
#       changed, each at `phases` carrier phases evenly over half a cycle from 0, into <dir>/ablate/
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_opt.jl spectra <dir> [phases=4]
#       plain runs of the reference and of every start's optimum at the same carrier phases, for the
#       trapped electrons' energy spectra, into <dir>/spectra/
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_opt.jl chirpmap <dir> [phases=4 gdd=4,8,12 tod=-30,-15,0,15,30]
#       plain runs over a grid of the GDD and the TOD at the best optimum's focus and modes, at the
#       same carrier phases, into <dir>/chirpmap/; with points=gdd:tod,gdd:tod,... at those pairs
#       instead of the grid, into=chirpmap-<name> another directory, and wait=, tail= and
#       length_wavelengths= for pulses longer than the optimization's box allows (`main_pulse3_chirpmap`)
#   julia +1.13 --project=scripts scripts/optim/pulse3d_opt.jl report <out dir> <run dir>
#       the figures (pulse3d_paths.png, pulse3d_shapes.png), each with its JSON sidecar, and
#       tables.md, into <out dir> (pulse3d_opt_report.jl)
#
# Every point the optimizer asks for is ⌈14/chunk⌉ runs with duals (the same plain values, the
# partials of `chunk` parameters each), recorded as one JSON file named by the point's bits
# (WP-068's `PointStore`): a stopped optimization replays its path from the records and continues.

isdefined(@__MODULE__, :run_point) || include(joinpath(@__DIR__, "trapped2d_opt.jl"))
isdefined(@__MODULE__, :PULSE_OPT_DEFAULTS) || include(joinpath(@__DIR__, "pulse2d_opt.jl"))
isdefined(@__MODULE__, :PCASE3) || include(joinpath(@__DIR__, "pulse3d_case.jl"))
isdefined(@__MODULE__, :beam_spectrum) || include(joinpath(@__DIR__, "beam_spectrum.jl"))
isdefined(@__MODULE__, :phase_count) || include(joinpath(@__DIR__, "phases.jl"))

"""
    random_start3(k; seed = 873, spread = 0.05, margin = 0.1) -> x

The k-th random start: the focus, the GDD and the TOD uniform over `PULSE3_BOX` with `margin` of
their width left free at each side, and every Zernike mode uniform in ±`spread` waves, from the
counter-based [`uniform01`](@ref), so the starts are the same on every machine. The modes start
small: eleven modes drawn over their whole box give Strehl ratios of 0.35 to 0.82 (0.63 on average
over eight draws), where less is trapped, and at ±0.05 the first eight starts have 0.81 to 0.96
(0.88 on average; `questions/wp-087-pulse-shape-study.md` §7). Every mode is away from zero (with
probability one), so the modes odd under the mirror z → −z start with a gradient.
"""
function random_start3(k::Integer; seed::Integer = 873, spread::Real = 0.05, margin::Real = 0.1)
    lo, hi = PULSE3_BOX.lo, PULSE3_BOX.hi
    m = length(PCASE3.modes)
    u(i) = uniform01(seed, k, i)
    x = [lo[i] + (margin + (1 - 2margin) * u(i)) * (hi[i] - lo[i]) for i in eachindex(lo)]
    for i in 2:(1 + m)
        x[i] = spread * (2 * u(i) - 1)
    end
    return x
end

"The starts named `r<k>` in `names` (comma-separated), as a named tuple of [`random_start3`](@ref)s."
function pulse3_starts(names::AbstractString; seed::Integer = 873, spread::Real = 0.05)
    ks = split(names, ",")
    all(n -> occursin(r"^r\d+$", n), ks) || error("the starts are r1, r2, …; got $names")
    return NamedTuple{Tuple(Symbol.(ks))}(Tuple(random_start3(parse(Int, n[2:end]); seed, spread) for n in ks))
end

"The directions of the gradient in chunks of at most `chunk`, in order: `1:chunk`, `chunk+1:2chunk`, …"
gradient_chunks(n::Integer, chunk::Integer) = [i:min(i + chunk - 1, n) for i in 1:chunk:n]

"""
    pulse3_run_point(x; ppl, nt, float, backend, gather, grad, chunk, energy, read, kw...) -> Dict

One point of the case at the fourteen parameters `x` on `backend` in `float`: J (the 3D case's
`trapped_energy3`), its gradient in the fourteen parameters (physical units) when `grad`, from
one run with duals per chunk of `chunk` of the `directions` ([`gradient_chunks`](@ref); the
partials of the others are left zero, which only the tests use; J is the first run's
value, and `J_chunks` every run's, which agree to roundoff), or one plain run; a₀, the vacuum
focus's Strehl ratio, the share of the energy the antenna launches ([`launched_share3`](@ref)),
the envelope's centroid and duration, the seconds, [`trapped_summary`](@ref) and, of a plain run,
[`beam_spectrum`](@ref). `read` holds
`fade` and `rise`; the other keywords go to [`pulse3_problem`](@ref).
"""
function pulse3_run_point(x; ppl::Integer, nt::Integer = 1, float::Type{<:AbstractFloat} = Float32, backend = CPU(),
                          gather = CompensatedGather(; k = 1), grad::Bool = true, chunk::Integer = 4, directions = 1:pulse3_nparams(),
                          energy = budget3(PCASE3.a0_energy), read = (;), kw...)
    F = float
    n = length(x)
    n == pulse3_nparams() || throw(ArgumentError("pulse3_run_point takes the $(pulse3_nparams()) parameters, got $n"))
    dirs = collect(directions)
    runs = grad ? [dirs[c] for c in gradient_chunks(length(dirs), chunk)] : [Int[]]
    Js, gradient, seconds = Float64[], zeros(n), Float64[]
    summary, launched, cells, state_eltype, spectrum = nothing, nothing, nothing, "", nothing
    for c in runs
        arg(i) = grad ? ForwardDiff.Dual{Nothing}(F(x[i]), ntuple(j -> F(c[j] == i), length(c))) : F(x[i])
        xs = [arg(i) for i in 1:n]
        t = @elapsed begin
            st, p, prob = pulse3_start(xs; energy = F(energy), ppl, nt, float = F, backend, gather, kw...)
            launched === nothing && (launched = launched_share3(p.lasers[1]))
            run_to_end((st, p, prob))
            J = trapped_energy3(st; read...)
        end
        push!(Js, Float64(value_of(J)))
        grad && (gradient[c] .= Float64.(ForwardDiff.partials(J)))
        push!(seconds, t)
        summary === nothing && (summary = trapped_summary3(st; read...); state_eltype = string(eltype(st.ρ)))
        grad || (spectrum = beam_spectrum(st; read...))
        cells = collect(ncells(st.grid))
        st = nothing
        GC.gc()
    end
    shape = pulse3_shape(collect(Float64, x))
    out = Dict{String,Any}(string(k) => v for (k, v) in pairs(summary))
    out["J"] = Js[1]
    out["J_chunks"] = Js
    out["free"] = collect(Float64, x)
    out["z"] = collect(Float64, x) ./ PULSE3_BOX.scale
    grad || (out["spectrum"] = spectrum)
    out["a0"] = Float64(pulse3_a0(shape; energy = Float64(energy)))
    out["strehl"] = strehl3(shape)
    out["launched_box"], out["launched_interior"] = launched.box, launched.interior
    ce, he = PulseShapes.envelope_extent(shape.envelope)
    out["envelope_centroid"], out["envelope_duration"] = ce, he
    out["gradient"] = grad ? gradient : nothing
    out["chunk"] = grad ? chunk : 0
    out["directions"] = grad ? dirs : Int[]
    out["seconds"] = sum(seconds)
    out["seconds_runs"] = seconds
    out["eltype"] = string(F)
    out["state_eltype"] = state_eltype
    out["ppl"], out["nt"] = ppl, nt
    out["cells"] = cells
    return out
end

"""
    trapped_summary3(st; fade, rise) -> NamedTuple

[`trapped_summary`](@ref) of a 3D state: its sums over the cell's area times Δz, the cell's volume
(J, its parts and the weights and energies of the counted, window and dark electrons); the means,
the largest u_x and the particle count as they are.
"""
function trapped_summary3(st; fade = TCASE.fade, rise = TCASE.rise)
    s = trapped_summary(st; fade, rise)
    hz = Float64(value_of(cellsize(st.grid)[3]))
    scaled = (:J, :J_born, :J_plasma, :weight_born, :weight_plasma, :fast_born_window, :fast_plasma_window, :dark_weight, :dark_energy)
    return NamedTuple{keys(s)}(map(k -> k in scaled ? hz * s[k] : s[k], keys(s)))
end

const PULSE3_OPT_DEFAULTS = (ppl = 16, nt = 1, float = 32, backend = "cuda", chunk = 4, maxiters = 20, pgtol = 2.0^-6, starts = "r1,r2,r3,r4",
                             seed = 873, spread = 0.05)

"""
    check_pulse3_times(m)

Refuses the manifest parameters `m` of a run whose delay, window and end are not the case's of today:
its points and new ones would be of two cases. A manifest that states only the delay is of the
untrimmed case (WP-121), and is continued at the commit it names.
"""
function check_pulse3_times(m)
    haskey(m, "pulse") || return nothing
    for k in (:delay, :window_start, :t_end, :length_wavelengths)
        get(m["pulse"], string(k), nothing) == PCASE3[k] ||
            error("the run's manifest has $k = $(get(m["pulse"], string(k), "none")) and the case $(PCASE3[k]): continue it at the commit its manifest names, or start another directory")
    end
    return nothing
end

"The run's configuration from its options (or manifest parameters, [`check_pulse3_times`](@ref)): what every point of a store is run with."
pulse3_config(o) = (check_pulse3_times(o); (; ppl = o["ppl"], nt = o["nt"], float = element_type(o["float"]), backend = opt_backend(o["backend"]), chunk = o["chunk"]))

nt_dict(t) = Dict{String,Any}(string(k) => (v isa Tuple ? collect(v) : v) for (k, v) in pairs(t))

function pulse3_manifest(dir, o)
    old = dir === nothing ? "" : joinpath(dir, "manifest.toml")
    isfile(old) && check_pulse3_times(TOML.parsefile(old)["parameters"])
    starts = pulse3_starts(o["starts"]; seed = o["seed"], spread = o["spread"])
    params = merge(Dict{String,Any}(o), Dict{String,Any}("box" => Dict("lo" => PULSE3_BOX.lo, "hi" => PULSE3_BOX.hi, "scale" => PULSE3_BOX.scale),
                                                         "pulse" => nt_dict(PCASE3), "na" => pulse3_na(), "energy" => budget3(PCASE3.a0_energy),
                                                         "gather" => "CompensatedGather(k = 1)", "solver" => "Yee", "mode" => "Reference",
                                                         "trapped" => nt_dict(TCASE), "start_points" => Dict(string(k) => v for (k, v) in pairs(starts))))
    return run_dir("pulse3d-opt", @__FILE__; work_package = "WP-087", dir, params, backend = opt_backend(o["backend"]))
end

"""
    main_pulse3_opt(dir, o)

The reference point first (the unaberrated, transform-limited pulse), whose gradient sets the
stopping tolerance, `o["pgtol"]` times its largest component in z; then every start of
`o["starts"]` in turn, with one store for all of them.
"""
function main_pulse3_opt(dir, o)
    cfg = pulse3_config(o)
    d = pulse3_manifest(dir, o)
    store = PointStore(joinpath(d, "points"); run = x -> pulse3_run_point(x; cfg..., grad = true))
    coords = BoxCoords(PULSE3_BOX)
    starts = pulse3_starts(o["starts"]; seed = o["seed"], spread = o["spread"])
    return optimize_starts(store, coords, PCASE3.x0, starts, d; maxiters = o["maxiters"], pgtol = o["pgtol"])
end

"A unit vector in the fourteen z directions from the counter (`seed`, `k`): normalized uniform numbers in [−1, 1)."
function random_direction(k::Integer; seed::Integer = 8731)
    v = [2 * uniform01(seed, k, i) - 1 for i in 1:pulse3_nparams()]
    return v ./ sqrt(sum(abs2, v))
end

"""
    pulse3_check_jobs(points, o) -> Vector of (id, Dict)

At each of `points` (name => (x, gradient in physical units)): plain runs at x ± 2^-s·d (in z) for
every s of `o["steps"]` along the unit direction d of the gradient in z and along
`o["directions"] − 1` random unit directions ([`random_direction`](@ref)), each with the recorded
gradient's projection dJ/dz·d to compare with the central difference.
"""
function pulse3_check_jobs(points, o)
    coords = BoxCoords(PULSE3_BOX)
    steps = parse.(Int, split(o["steps"], ","))
    jobs = Tuple{String,Dict{Symbol,Any}}[]
    for (name, (x, g)) in points
        z = z_of(coords, x)
        gz = grad_z(coords, z, g)
        dirs = [gz ./ sqrt(sum(abs2, gz))]
        append!(dirs, [random_direction(k) for k in 1:(o["directions"] - 1)])
        for (q, d) in enumerate(dirs), s in steps, (sfx, sgn) in (("p", 1), ("m", -1))
            h = 2.0^-s
            y = free_of(coords, z .+ sgn * h .* d)
            push!(jobs, ("$name-d$q-s$s-$sfx", Dict{Symbol,Any}(:x => y, :point => name, :direction => q, :step => h, :sign => sgn, :d => d,
                                                                  :projection => sum(gz .* d))))
        end
    end
    return jobs
end

function main_pulse3_check(dir, o)
    results = load_results(dir)
    isempty(results) && error("no start in $dir has a result")
    best = argmax(n -> results[n]["J"], collect(keys(results)))
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    cfg = pulse3_config(m)
    store = PointStore(joinpath(dir, "points"); run = x -> error("the check reads the optimization's records; the point $x has none"))
    cdir = joinpath(dir, "check")
    mkpath(cdir)
    xb = Float64.(results[best]["free"])
    points = ["best" => (xb, record!(store, xb)["gradient"]), "reference" => (collect(PCASE3.x0), record!(store, collect(PCASE3.x0))["gradient"])]
    open(io -> TOML.print(io, Dict("start" => best, "best" => xb, "steps" => o["steps"], "directions" => o["directions"])), joinpath(cdir, "check.toml"), "w")
    for (id, j) in pulse3_check_jobs(points, o)
        f = joinpath(cdir, id * ".json")
        isfile(f) && continue
        r = pulse3_run_point(j[:x]; cfg..., grad = false)
        merge!(r, Dict{String,Any}(string(k) => v for (k, v) in j if k != :x), Dict{String,Any}("id" => id, "start" => best))
        open(io -> JSON.print(io, r, 2), f, "w")
        println(id, ": J = ", r["J"], " in ", round(r["seconds"]; digits = 1), " s"); flush(stdout)
    end
    println("check done: $cdir")
end

"""
    pulse3_ablations(x) -> Vector of (name, x′)

What the wavefront and the chirp add at an optimum `x`: `optimum` is `x` itself, run again on the
ablation's commit so the others compare with it like for like; `modes0` keeps the focus, the GDD and the
TOD and sets every mode to zero (the unaberrated pulse at the optimum's focus and chirp), `z12`
keeps only the balanced spherical mode of the modes, and `chirp0` keeps the focus and the modes
with GDD = TOD = 0. The chirp's two parts one at a time: `gdd0` and `tod0` set only the GDD or only
the TOD to zero, and `todflip` changes the TOD's sign, which mirrors the intensity envelope in time
and leaves its peak, its duration and the sign of the chirp as they are.
"""
function pulse3_ablations(x)
    k = length(PCASE3.modes)
    i12 = 1 + findfirst(==(12), PCASE3.modes)
    modes0 = copy(x); modes0[2:(1 + k)] .= 0
    z12 = copy(modes0); z12[i12] = x[i12]
    chirp0 = copy(x); chirp0[(2 + k):end] .= 0
    gdd0 = copy(x); gdd0[2 + k] = 0
    tod0 = copy(x); tod0[3 + k] = 0
    todflip = copy(x); todflip[3 + k] = -x[3 + k]
    return [("optimum", copy(x)), ("modes0", modes0), ("z12", z12), ("chirp0", chirp0), ("gdd0", gdd0), ("tod0", tod0), ("todflip", todflip)]
end

"""
    pulse3_check_records(d, plan, cfg; wait, tail, length_wavelengths)

Errors when a record in the directory `d` is not one of `plan`'s runs ([`pulse3_plain_runs`](@ref)):
its name is not in the plan, or it was run at another point, carrier phase, resolution, precision,
`wait`, `tail` or window length. Kept, it would stand under a manifest that states other parameters.
A record that does not state its window's length is of the untrimmed case (WP-121) and never one of them.
"""
function pulse3_check_records(d, plan, cfg; wait, tail, length_wavelengths)
    isdir(d) || return nothing
    planned = Dict(q.id => q for q in plan)
    for f in filter(endswith(".json"), readdir(d))
        q = get(planned, chopsuffix(f, ".json"), nothing)
        r = JSON.parsefile(joinpath(d, f))
        q !== nothing && r["free"] == q.x && r["phase"] == q.phase && get(r, "wait", 0.0) == wait && get(r, "tail", 0.0) == tail &&
            get(r, "length_wavelengths", nothing) == length_wavelengths &&
            r["ppl"] == cfg.ppl && r["nt"] == cfg.nt && r["eltype"] == string(cfg.float) ||
            error("$(joinpath(d, f)) is not one of the runs asked for (its GDD, TOD, carrier phase, wait, tail or window differ, or it does not state its window): take another directory, or the options that directory was run with")
    end
    return nothing
end

"""
    pulse3_plain_runs(kind, d, params, cfg, plan; wait = 0.0, tail = PULSE3_TAIL, length_wavelengths = PCASE3.length_wavelengths, run = pulse3_run_point) -> String

Plain runs of `plan`'s entries (id, x, phase, what), each into `d`/<id>.json with the entries of
`what`, next to a manifest of their own that states `params`; returns the directory. A record that is
there is kept, so an interrupted series continues. The records are checked first
([`pulse3_check_records`](@ref)), before the manifest is written.
"""
function pulse3_plain_runs(kind, d, params, cfg, plan; wait = 0.0, tail = PULSE3_TAIL, length_wavelengths = PCASE3.length_wavelengths, run = pulse3_run_point)
    pulse3_check_records(d, plan, cfg; wait, tail, length_wavelengths)
    d = run_dir("pulse3d-$kind", @__FILE__; work_package = "WP-087", dir = d, params, backend = cfg.backend)
    for q in plan
        f = joinpath(d, q.id * ".json")
        isfile(f) && continue
        r = run(q.x; cfg..., q.phase, wait, tail, length_wavelengths, grad = false)
        merge!(r, q.what, Dict{String,Any}("phase" => q.phase, "wait" => wait, "tail" => tail, "length_wavelengths" => length_wavelengths))
        open(io -> JSON.print(io, r, 2), f, "w")
        println("$(q.id): J = ", r["J"], " in ", round(r["seconds"]; digits = 1), " s"); flush(stdout)
    end
    return d
end

"""
    main_pulse3_ablate(dir, o)

At every start's optimum of `dir` with J above the reference point's, plain runs of
[`pulse3_ablations`](@ref) on the optimization's numerics at each of `o["phases"]` carrier phases
([`ablation_phases`](@ref)), into <dir>/ablate/<start>-<name>-p<k>.json ([`pulse3_plain_runs`](@ref)). A spectral phase also moves the carrier under the
envelope's peak, and a pulse of one or two cycles feels that, so what a part of the chirp does is
its effect on the mean over the phases.
"""
function main_pulse3_ablate(dir, o)
    results = load_results(dir)
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    cfg = pulse3_config(m)
    store = PointStore(joinpath(dir, "points"); run = x -> error("the ablation reads the optimization's records; the point $x has none"))
    Jref = record!(store, collect(PCASE3.x0))["J"]
    starts = filter(n -> results[n]["J"] > Jref, sort(collect(keys(results)); by = n -> parse(Int, n[2:end])))
    plan = [(; id = "$n-$name-p$(k - 1)", x, phase, what = Dict{String,Any}("start" => n, "ablation" => name, "J_optimum" => results[n]["J"]))
            for (k, phase) in enumerate(ablation_phases(o["phases"])) for n in starts for (name, x) in pulse3_ablations(Float64.(results[n]["free"]))]
    adir = pulse3_plain_runs("ablate", joinpath(dir, "ablate"), merge(m, Dict{String,Any}(o), Dict{String,Any}("run" => basename(abspath(dir)))), cfg, plan)
    println("ablation done: $adir")
end

"""
    main_pulse3_spectra(dir, o)

Plain runs of the reference point and of every start's optimum of `dir` with J above the
reference's, at each of `o["phases"]` carrier phases ([`ablation_phases`](@ref)), for the energy
spectra a plain run records ([`beam_spectrum`](@ref)), into <dir>/spectra/<start>-p<k>.json
([`pulse3_plain_runs`](@ref)).
"""
function main_pulse3_spectra(dir, o)
    results = load_results(dir)
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    cfg = pulse3_config(m)
    store = PointStore(joinpath(dir, "points"); run = x -> error("the spectra read the optimization's records; the point $x has none"))
    Jref = record!(store, collect(PCASE3.x0))["J"]
    starts = filter(n -> results[n]["J"] > Jref, sort(collect(keys(results)); by = n -> parse(Int, n[2:end])))
    points = [("reference", collect(Float64, PCASE3.x0)); [(n, Float64.(results[n]["free"])) for n in starts]]
    plan = [(; id = "$name-p$(k - 1)", x, phase, what = Dict{String,Any}("start" => name)) for (k, phase) in enumerate(ablation_phases(o["phases"])) for (name, x) in points]
    sdir = pulse3_plain_runs("spectra", joinpath(dir, "spectra"), merge(m, Dict{String,Any}(o), Dict{String,Any}("run" => basename(abspath(dir)))), cfg, plan)
    println("spectra done: $sdir")
end

"""
    pulse3_chirp_points(x, gdds, tods) -> Vector of (name, x′)

The optimum `x` with its GDD and TOD replaced by every pair of `gdds` and `tods`, named g<i>t<j>.
"""
function pulse3_chirp_points(x, gdds, tods)
    k = length(PCASE3.modes)
    return [("g$(i)t$(j)", [x[1:(1 + k)]; g; t]) for (i, g) in enumerate(gdds) for (j, t) in enumerate(tods)]
end

"""
    pulse3_chirp_list(x, points) -> Vector of (name, x′)

As [`pulse3_chirp_points`](@ref) for the pairs of a list "gdd:tod,gdd:tod,…", named g<gdd>t<tod>.
"""
function pulse3_chirp_list(x, points)
    k = length(PCASE3.modes)
    pairs = [parse.(Float64, split(p, ":")) for p in split(points, ",")]
    all(p -> length(p) == 2, pairs) || throw(ArgumentError("the points are gdd:tod pairs, got $points"))
    return [("g$(g)t$(t)", [x[1:(1 + k)]; g; t]) for (g, t) in pairs]
end

"""
    main_pulse3_chirpmap(dir, o)

Plain runs at the best start's focus and modes over the grid of the GDDs `o["gdd"]` and the TODs
`o["tod"]` ([`pulse3_chirp_points`](@ref)), or over the list `o["points"]` when it is not empty
([`pulse3_chirp_list`](@ref)), and the carrier phases of `o["phases"]` ([`ablation_phases`](@ref)),
into <dir>/<o["into"]>/<name>-p<k>.json ([`pulse3_plain_runs`](@ref)). For pulses longer than the
optimization's box allows, `o["wait"]` starts the pulse and the window that much later,
`o["length_wavelengths"]` is the window's length, whose front has to hold the pulse, and `o["tail"]`
is the envelope allowed where the run cuts it ([`pulse3_problem`](@ref)): 72, 24 and 1e-5 hold GDD
12 to 20 with TOD −75 to 45.
"""
function main_pulse3_chirpmap(dir, o)
    startswith(o["into"], r"chirpmap(-|$)") || error("into= is chirpmap or chirpmap-<name>, the directories the report reads, got $(o["into"])")
    results = load_results(dir)
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    cfg = pulse3_config(m)
    best = argmax(n -> results[n]["J"], collect(keys(results)))
    x = Float64.(results[best]["free"])
    points = isempty(o["points"]) ? pulse3_chirp_points(x, parse.(Float64, split(o["gdd"], ",")), parse.(Float64, split(o["tod"], ","))) :
             pulse3_chirp_list(x, o["points"])
    plan = [(; id = "$name-p$(k - 1)", x, phase, what = Dict{String,Any}("start" => best, "gdd" => x[end - 1], "tod" => x[end]))
            for (k, phase) in enumerate(ablation_phases(o["phases"])) for (name, x) in points]
    cdir = pulse3_plain_runs("chirpmap", joinpath(dir, o["into"]), merge(m, Dict{String,Any}(o), Dict{String,Any}("run" => basename(abspath(dir)), "start" => best)), cfg, plan;
                             wait = o["wait"], tail = o["tail"], length_wavelengths = o["length_wavelengths"])
    println("chirp map done: $cdir")
end

"""
    pulse3_check_rows(cdir, point) -> Vector of Dict

The check's central differences at `point` ("best" or "reference"): per direction and step, the
central difference (J(+) − J(−))/2h in z, the recorded gradient's projection and their relative
difference.
"""
function pulse3_check_rows(cdir, point)
    recs = [JSON.parsefile(joinpath(cdir, f)) for f in readdir(cdir) if endswith(f, ".json")]
    recs = filter(r -> get(r, "point", "") == point, recs)
    rows = Dict{String,Any}[]
    for q in sort(unique(r["direction"] for r in recs)), h in sort(unique(r["step"] for r in recs if r["direction"] == q); rev = true)
        p = filter(r -> r["direction"] == q && r["step"] == h, recs)
        jp = only(r["J"] for r in p if r["sign"] == 1)
        jm = only(r["J"] for r in p if r["sign"] == -1)
        fd = (jp - jm) / 2h
        ad = only(unique(r["projection"] for r in p))
        push!(rows, Dict{String,Any}("direction" => q, "step" => h, "fd" => fd, "ad" => ad, "relative" => abs(fd - ad) / abs(ad)))
    end
    return rows
end

const PULSE3_CHECK_DEFAULTS = (steps = "5,7", directions = 3)
const PULSE3_ABLATE_DEFAULTS = (phases = 4,)
const PULSE3_CHIRPMAP_DEFAULTS = (phases = 4, gdd = "4,8,12", tod = "-30,-15,0,15,30", points = "", wait = 0.0, tail = PULSE3_TAIL, length_wavelengths = PCASE3.length_wavelengths, into = "chirpmap")

const PULSE3_USAGE = "usage: pulse3d_opt.jl opt [dir] [key=value...] | check <dir> [key=value...] | ablate <dir> [phases=4] | spectra <dir> [phases=4] | chirpmap <dir> [key=value...] | report <out dir> <run dir>"
abspath(PROGRAM_FILE) == (@__FILE__) && isempty(ARGS) && error(PULSE3_USAGE)

if abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS[1] == "opt"
        o, rest = parse_options(ARGS[2:end], PULSE3_OPT_DEFAULTS)
        main_pulse3_opt(isempty(rest) ? nothing : rest[1], o)
    elseif ARGS[1] == "check"
        o, _ = parse_options(ARGS[3:end], PULSE3_CHECK_DEFAULTS)
        main_pulse3_check(ARGS[2], o)
    elseif ARGS[1] == "ablate"
        o, _ = parse_options(ARGS[3:end], PULSE3_ABLATE_DEFAULTS)
        main_pulse3_ablate(ARGS[2], o)
    elseif ARGS[1] == "spectra"
        o, _ = parse_options(ARGS[3:end], PULSE3_ABLATE_DEFAULTS)
        main_pulse3_spectra(ARGS[2], o)
    elseif ARGS[1] == "chirpmap"
        o, _ = parse_options(ARGS[3:end], PULSE3_CHIRPMAP_DEFAULTS)
        main_pulse3_chirpmap(ARGS[2], o)
    elseif ARGS[1] == "report"
        include(joinpath(@__DIR__, "pulse3d_opt_report.jl"))
        pulse3_report(ARGS[2], ARGS[3])
    else
        error(PULSE3_USAGE)
    end
end
