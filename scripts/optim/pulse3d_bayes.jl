# WP-123: Bayesian optimization against L-BFGS-B on WP-087's 3D pulse-shape problem, from the same
# starts, on the same card and for the same GPU time.
#
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_bayes.jl gradient <dir> [key=value ...]
#       the starts of `pulse3d_opt.jl opt` with its options, after one gradient that is not
#       recorded, so that no record's seconds hold the compilation
#   julia +1.13 --project=scripts -t 2 scripts/optim/pulse3d_bayes.jl bayes <dir> budget=<seconds> [key=value ...]
#       from every start of `starts=`, a Bayesian search (`BayesianEI` with the dimension-scaled
#       prior and candidates around the best point) of plain runs over the same box: the start, a
#       Latin hypercube, then one expected-improvement point at a time, until the runs have taken
#       `budget` seconds. Into <dir>/<start>/result.json and <dir>/points/; keys: ppl, nt, float,
#       backend, starts, seed, spread, objective, free, focus_hi, gdd, tod, wait, tail and
#       length_wavelengths as in pulse3d_opt.jl, and budget. A stopped search continues from its
#       records on the same path.
#   julia +1.13 --project=scripts scripts/optim/pulse3d_bayes.jl compare <out dir> <label>=<gradient dir>,<bayes dir> ...
#       pulse3d_bayes.png with its JSON sidecar and pulse3d_bayes.md: the best value so far against the GPU seconds
#
# The GPU seconds of a point are its record's: the problem's set-up, the steps and the objective, of
# every run the point takes (four with duals for the fourteen parameters' gradient). The search's own
# work on the host (the Gaussian process) is not in them and is reported apart.

const BAYES3_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
isdefined(@__MODULE__, :main_pulse3_opt) || include(joinpath(@__DIR__, "pulse3d_opt.jl"))
using CaseOptimization: case_problem, Record, BayesianEI
using Optimization: solve
using Statistics: median

const PULSE3_BAYES_KEYS = (:ppl, :nt, :float, :backend, :starts, :seed, :spread, :objective, :free, :focus_hi, :gdd, :tod, :wait, :tail, :length_wavelengths)
const PULSE3_BAYES_DEFAULTS = merge(PULSE3_OPT_DEFAULTS[PULSE3_BAYES_KEYS], (; starts = "r1,r2,r3,r4,r5", budget = 0.0))

"The Bayesian optimizer's settings for this problem, with the design and the candidates of `seed`."
pulse3_bayes_solver(seed::Integer) = BayesianEI(; seed, start = true, prior = :dimension, nlocal = 1024)

"""
    bayes_start(store, start, dir; box, free, budget, seed) -> Dict

[`pulse3_bayes_solver`](@ref) from `start` over the parameters `free` of `box` (the others stay as
in `start`), with the values of `store`, until the records of its points add up to `budget` seconds.
Writes `dir/result.json` and returns it: the best point, the path with the seconds spent up to each
point, and `host_seconds`, the wall time that went into no run.
"""
function bayes_start(store::PointStore, start, dir; box, free, budget::Real, seed::Integer)
    budget > 0 || throw(ArgumentError("the budget is a positive number of seconds, got $budget"))
    mkpath(dir)
    spent, running, path = Ref(0.0), Ref(0.0), Dict{String,Any}[]
    function J(x...)
        full = collect(Float64, start)
        full[free] .= x
        running[] += @elapsed r = record!(store, full)
        spent[] += r["seconds"]
        push!(path, Dict{String,Any}("key" => r["key"], "free" => full, "J" => r["J"], "seconds" => spent[]))
        return r["J"]
    end
    alg = pulse3_bayes_solver(seed)
    prob = case_problem(J, (lo = box.lo[free], hi = box.hi[free], scale = box.scale[free]), Tuple(start[free]))
    rec = Record(prob, alg; verbose = true)
    wall = @elapsed sol = solve(prob, alg; maxiters = 100_000, callback = (state, args...) -> (rec(state, args...); spent[] >= budget))
    best = path[argmax([q["J"] for q in path])]
    out = Dict{String,Any}("start" => collect(Float64, start), "seed" => seed, "budget" => budget, "free" => best["free"], "J" => best["J"], "key" => best["key"],
                           "retcode" => string(sol.retcode), "points_run" => length(path), "path" => path, "host_seconds" => wall - running[],
                           "lengthscales" => [exp.(θ[1:length(free)]) for θ in sol.original.θ], "expected_improvement" => sol.original.ei)
    open(io -> JSON.print(io, out, 2), joinpath(dir, "result.json"), "w")
    return out
end

"""
    main_pulse3_bayes(dir, o; point = pulse3_run_point)

[`bayes_start`](@ref) from every start of `o["starts"]` ([`pulse3_starts`](@ref)) whose result is
not there yet, with the start's number as the seed, after one plain run at the reference point that
is not recorded (the compilation). A directory is continued only with the options its records were
run with. `point` runs a point.
"""
function main_pulse3_bayes(dir, o; point = pulse3_run_point)
    cfg, box, free = pulse3_config(merge(o, Dict("chunk" => PULSE3_OPT_DEFAULTS.chunk))), pulse3_box(o), pulse3_free(o["free"])     # a plain run has no chunks
    check_settings(dir, o, PULSE3_BAYES_DEFAULTS, string.(filter(k -> !(k in (:backend, :starts)), keys(PULSE3_BAYES_DEFAULTS))))
    isfile(joinpath(dir, "manifest.toml")) && check_pulse3_times(TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"])
    starts = opt_starts3(o)
    params = merge(Dict{String,Any}(o), Dict{String,Any}("box" => Dict("lo" => box.lo, "hi" => box.hi, "scale" => box.scale), "pulse" => nt_dict(PCASE3),
                                                         "na" => pulse3_na(), "energy" => budget3(PCASE3.a0_energy), "gather" => "CompensatedGather(k = 1)", "solver" => "Yee",
                                                         "mode" => "Reference", "trapped" => nt_dict(TCASE), "start_points" => Dict(string(k) => v for (k, v) in pairs(starts)),
                                                         "optimizer" => string(pulse3_bayes_solver(0))))
    d = run_dir("pulse3d-bayes", @__FILE__; work_package = "WP-123", dir, params, backend = cfg.backend)
    run(x) = point(x; cfg..., grad = false)
    run(collect(Float64, PCASE3.x0))
    store = PointStore(joinpath(d, "points"); run)
    for (name, start) in pairs(starts)
        sdir = joinpath(d, string(name))
        isfile(joinpath(sdir, "result.json")) && (println("start $name: done"); continue)
        r = bayes_start(store, start, sdir; box, free, budget = o["budget"], seed = parse(Int, string(name)[2:end]))
        println("start $name: J = $(r["J"]) at $(r["free"]), $(r["points_run"]) points in $(round(r["path"][end]["seconds"]; digits = 1)) s and $(round(r["host_seconds"]; digits = 1)) s on the host"); flush(stdout)
    end
    println("search done: $d")
    return d
end

"[`main_pulse3_opt`](@ref) after one gradient at the reference point that is not recorded, for the compilation."
function main_pulse3_gradient(dir, o; point = pulse3_run_point)
    point(collect(Float64, PCASE3.x0); pulse3_config(o)..., grad = true, directions = pulse3_free(o["free"]))
    return main_pulse3_opt(dir, o; point)
end

"""
    climb(dir, start) -> (; seconds, J, points)

The best value so far of the start `start` of a gradient or a Bayesian run directory, after each of
its distinct points, against the seconds its records add up to; `points` counts them.
"""
function climb(dir, start)
    path = JSON.parsefile(joinpath(dir, start, "result.json"))["path"]
    seen, seconds, J = Set{String}(), Float64[], Float64[]
    for q in path
        q["key"] in seen && continue
        push!(seen, q["key"])
        r = JSON.parsefile(joinpath(dir, "points", q["key"] * ".json"))
        push!(seconds, (isempty(seconds) ? 0.0 : seconds[end]) + r["seconds"])
        push!(J, max(isempty(J) ? -Inf : J[end], r["J"]))
    end
    return (; seconds, J, points = length(J))
end

"The best value of `c` ([`climb`](@ref)) within `t` seconds, `NaN` before its first point."
at_time(c, t) = (i = searchsortedlast(c.seconds, t); i == 0 ? NaN : c.J[i])

"The seconds at which `c` ([`climb`](@ref)) first has `level`, `nothing` when it never does."
time_to(c, level) = (i = findfirst(>=(level), c.J); i === nothing ? nothing : c.seconds[i])

"The starts of the run directory `dir` that have a result, in their order."
finished_starts(dir) = sort(filter(n -> isfile(joinpath(dir, n, "result.json")), readdir(dir)); by = n -> parse(Int, n[2:end]))

const BAYES3_LEVELS = (0.5, 0.9, 0.95, 0.99)

"The comparison's table for the sets `label => (gradient dir, bayes dir)`: a row per start and method, with the GPU minutes to each of `BAYES3_LEVELS` of the best value any run of the set found."
function bayes3_table(io, sets)
    println(io, "| parameters | method | start | points | GPU min | best J | ", join(("min to $(round(Int, 100l)) %" for l in BAYES3_LEVELS), " | "), " | host min |")
    println(io, "|", repeat("---|", 7 + length(BAYES3_LEVELS)))
    m(t) = t === nothing ? "—" : string(round(t / 60; digits = 1))
    for (label, dirs) in sets
        runs = [(method, n, climb(d, n), JSON.parsefile(joinpath(d, n, "result.json"))) for (method, d) in zip(("L-BFGS-B", "Bayesian"), dirs) for n in finished_starts(d)]
        top = maximum(c.J[end] for (_, _, c, _) in runs)
        for (method, n, c, r) in runs
            println(io, "| ", join([label; method; n; c.points; m(c.seconds[end]); round(c.J[end]; digits = 4); [m(time_to(c, l * top)) for l in BAYES3_LEVELS]; haskey(r, "host_seconds") ? m(r["host_seconds"]) : "—"], " | "), " |")
        end
    end
end

"The comparison's figure for the same sets: the best J so far against the GPU minutes, a thin line per start and the median of the starts in bold up to the time that every start of the method has spent or stopped at."
function bayes3_figure(out, sets)
    colors = Dict("L-BFGS-B" => Makie.wong_colors()[6], "Bayesian" => Makie.wong_colors()[1])
    fig = Figure(; size = (560 * length(sets), 440))
    sidecar = Dict{String,Any}()
    for (i, (label, dirs)) in enumerate(sets)
        ax = Axis(fig[1, i]; xlabel = "GPU time (min)", ylabel = "best J so far", title = "$label parameters", limits = (0, nothing, 0, nothing))
        for (method, d) in zip(("L-BFGS-B", "Bayesian"), dirs)
            names = finished_starts(d)
            cs = [climb(d, n) for n in names]
            for c in cs
                stairs!(ax, c.seconds ./ 60, c.J; step = :post, color = (colors[method], 0.35), linewidth = 1)
            end
            ts = range(maximum(c.seconds[1] for c in cs), maximum(c.seconds[end] for c in cs); length = 400)
            med = [median(at_time(c, t) for c in cs) for t in ts]
            lines!(ax, ts ./ 60, med; color = colors[method], linewidth = 3, label = "$method, median of $(length(cs)) starts")
            sidecar["$label, $method"] = Dict("starts" => Dict(n => Dict("seconds" => c.seconds, "best_J" => c.J) for (n, c) in zip(names, cs)), "median" => Dict("seconds" => collect(ts), "best_J" => med))
        end
        axislegend(ax; position = :rb)
    end
    save_plot(out, "pulse3d_bayes", fig, sidecar)
end

function main_pulse3_compare(out, args)
    sets = map(args) do a
        label, dirs = split(a, "="; limit = 2)
        ds = split(dirs, ",")
        length(ds) == 2 || error("a set is <label>=<gradient dir>,<bayes dir>, got $a")
        string(label) => Tuple(string.(ds))
    end
    mkpath(out)
    open(io -> bayes3_table(io, sets), joinpath(out, "pulse3d_bayes.md"), "w")
    print(read(joinpath(out, "pulse3d_bayes.md"), String))
    bayes3_figure(out, sets)
end

const PULSE3_BAYES_USAGE = "usage: pulse3d_bayes.jl gradient <dir> [key=value...] | bayes <dir> budget=<seconds> [key=value...] | compare <out dir> <label>=<gradient dir>,<bayes dir> ..."

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(BAYES3_ARGS) >= 2 || error(PULSE3_BAYES_USAGE)
    cmd, dir, rest = BAYES3_ARGS[1], BAYES3_ARGS[2], BAYES3_ARGS[3:end]
    if cmd == "gradient"
        o, extra = parse_options(rest, PULSE3_OPT_DEFAULTS)
        isempty(extra) || error(PULSE3_BAYES_USAGE)
        main_pulse3_gradient(dir, o)
    elseif cmd == "bayes"
        o, extra = parse_options(rest, PULSE3_BAYES_DEFAULTS)
        isempty(extra) || error(PULSE3_BAYES_USAGE)
        main_pulse3_bayes(dir, o)
    elseif cmd == "compare" && !isempty(rest)
        main_pulse3_compare(dir, rest)
    else
        error(PULSE3_BAYES_USAGE)
    end
end
