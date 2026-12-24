# WP-118: what optimizing the beam metric √Q·E/ΔE in 2D gives, next to WP-087's optimum of J.
#
#   julia +1.13 --project=scripts -t 4 scripts/optim/pulse2d_quality.jl phases <dir> <label>=<point> ... [key=value ...]
#       plain runs of the 2D pulse case at each point and at the carrier phases kπ/n, recorded as
#       <dir>/<label>-p<k>.json (`pulse_run_point`, J and the metric with its parts); a point is
#       `reference` (the unaberrated, transform-limited pulse), five numbers f,p3,p4,gdd,tod, or
#       <run dir>:<start> (the optimum of a start of a pulse2d_opt.jl run); keys phases=4 ppl=32
#       ny=2 float=64 backend=cpu (or cuda) gather=compensated law=adk (or tong-lin); a run already recorded is kept, and
#       a directory takes more labels but no other settings
#   julia +1.13 --project=scripts scripts/optim/pulse2d_quality.jl report <out dir> <phases dir> <run dir> ...
#       the figure (pulse2d_quality.png with its JSON sidecar) and tables.md, from the starts of
#       the run directories and the runs at several carrier phases

const QUALITY_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
include(joinpath(@__DIR__, "pulse2d_frames.jl"))
include(joinpath(@__DIR__, "pulse2d_opt_report.jl"))

const QUALITY_PHASE_DEFAULTS = (phases = 4, ppl = 32, ny = 2, float = 64, backend = "cpu", gather = "compensated", law = "adk")

"The five parameters a point names: `reference`, five numbers, or `<run dir>:<start>`."
function quality_point(at)
    at == "reference" && return collect(Float64, PCASE.x0)
    i = findlast(':', at)
    i === nothing || return Float64.(load_results(at[1:prevind(at, i)])[at[nextind(at, i):end]]["free"])
    x = parse.(Float64, split(at, ","))
    length(x) == length(PCASE.x0) || error("a point is $(length(PCASE.x0)) numbers, got $at")
    return x
end

"""
    quality_phases(dir, points, o; point = pulse_run_point)

Runs every `label => x` of `points` at the carrier phases kπ/n into `dir`; `point` runs one. A `dir`
that holds runs keeps its settings ([`check_settings`](@ref)) and its labels' points, the manifest
lists the points of every call, and each record names the commit that ran it.
"""
function quality_phases(dir, points, o; point = pulse_run_point)
    old = dir === nothing ? nothing : check_settings(dir, o, QUALITY_PHASE_DEFAULTS, string.(keys(QUALITY_PHASE_DEFAULTS)))
    all_points = Dict{String,Any}(old === nothing ? () : old["points"])
    for (label, x) in points
        get!(all_points, label, x) == x || error("$dir has $label at $(all_points[label]), not $x; take another label or directory")
    end
    d = run_dir("pulse2d-quality-phases", @__FILE__; work_package = "WP-118", dir, backend = opt_backend(o["backend"]),
                params = merge(Dict{String,Any}(o), Dict{String,Any}("points" => all_points)),
                inputs = [joinpath(@__DIR__, f) for f in ("pulse2d_opt.jl", "pulse2d_case.jl")])
    code = RunManifests.git_commit(@__DIR__)
    for (label, x) in points, k in 0:(o["phases"] - 1)
        f = joinpath(d, "$label-p$k.json")
        isfile(f) && continue
        r = point(x; ppl = o["ppl"], ny = o["ny"], float = element_type(o["float"]), backend = opt_backend(o["backend"]),
                  gather = opt_gather(o["gather"]), law = o["law"], objective = "quality", grad = false, phase = π * k / o["phases"])
        r["label"], r["commit"], r["dirty"] = label, code.commit, code.dirty
        open(io -> JSON.print(io, r, 2), f, "w")
        println("$label-p$k: S = $(r["quality"]), J = $(r["J_trapped"]) in $(round(r["seconds"]; digits = 1)) s"); flush(stdout)
    end
    return d
end

"""
    phase_records(dir)

The records of [`quality_phases`](@ref) in `dir`, per label in the order of their phases; refuses a
directory where a label of the manifest lacks a phase, whose mean would be over the wrong ones.
"""
function phase_records(dir)
    recs = [JSON.parsefile(f) for f in readdir(dir; join = true) if occursin(r"-p\d+\.json$", f)]
    out = Dict{String,Vector{Any}}()
    for r in sort(recs; by = r -> r["phase"])
        push!(get!(out, r["label"], Any[]), r)
    end
    o = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    for l in keys(o["points"])
        n = length(get(out, l, ()))
        n == o["phases"] || error("$dir has $n of the $(o["phases"]) carrier phases of $l; run `phases` again to finish it")
    end
    return out
end

"Mean and range of `key` over records, as text."
function spread(rs, key)
    v = [r[key] for r in rs]
    return "$(pfmt(sum(v) / length(v); d = 3)) ($(pfmt(minimum(v); d = 3)) to $(pfmt(maximum(v); d = 3)))"
end

"""
    gradient_table(io, dir)

Of the checks in the run directory `dir` (`pulse2d_opt.jl check`) at its best optimum: dS/dz by
ForwardDiff and by central differences, one column per step (the power of two of the parameter's
scale). Checks at another point, resolution, rate law or particle count have a table of their own.
"""
function gradient_table(io, dir)
    groups = Dict{Any,Vector{Any}}()
    for d in filter(d -> isfile(joinpath(d, "check.toml")), readdir(dir; join = true))
        rows = Dict(r["direction"] => r for r in pulse_check_rows(d, "best"))
        isempty(rows) && continue
        ck = TOML.parsefile(joinpath(d, "check.toml"))
        at = (ck["best"], ck["fdppl"], ck["fdny"], get(ck, "law", "adk"), get(ck, "ppc", [2, 2]), get(ck, "ion_ppc", [1, 1]))
        push!(get!(groups, at, Any[]), (ck["power"], rows))
    end
    for at in sort(collect(keys(groups)); by = string)
        checks = sort(groups[at]; by = first)
        x, ppl, ny, law, ppc, ion = at
        println(io, "\ndS/dz at the best optimum of `$(basename(normpath(dir)))`, ($(join(pfmt.(x), ", "))), z = x ./ scale; ppl $ppl, ny $ny, $law, $(join(ppc, "×")) plasma and $(join(ion, "×")) dopant particles per cell:\n")
        println(io, "| direction | ForwardDiff | ", join(("central, 2^-$p" for (p, _) in checks), " | "), " |")
        println(io, "|---|---|", "---|"^length(checks))
        for n in PCASE.names
            ad = [rows[n]["ad_z"] for (_, rows) in checks if haskey(rows, n)]
            isempty(ad) && continue
            println(io, "| $n | $(pfmt(ad[1]; d = 3)) | ", join((haskey(rows, n) ? pfmt(rows[n]["fd_z"]; d = 3) : "–" for (_, rows) in checks), " | "), " |")
        end
    end
    return nothing
end

"""
    quality_report(out, phasedir, dirs)

`tables.md` and the figure of WP-118's report. The first table has one row per start of the run
directories `dirs`: the optimum, S, J, the metric's parts (in the case's units: energies in mₑc²)
and the x of the vacuum beam's brightest point (`vacuum_peak`), which joins the focus and the
wavefront; its last column counts the distinct points the solver asked for. The second has the points
of `phasedir` over the carrier phase, with the smallest effective number of macro-particles: a small
one says that a few of the plasma's own electrons carry the charge. All directories have to share the
resolution, the precision, the gather and the rate law. After them, the checks of the gradient ([`gradient_table`](@ref)).
"""
function quality_report(out, phasedir, dirs)
    mkpath(out)
    starts = Tuple{String,Dict,Any,Vector,Any}[]
    settings(d) = (o = TOML.parsefile(joinpath(d, "manifest.toml"))["parameters"]; [[o[k] for k in ("ppl", "ny", "float", "gather")]; get(o, "law", "adk")])
    allequal(settings.([phasedir; dirs])) || error("the directories were run with different ppl, ny, float, gather or law")
    all_points = Dict{String,Any}()
    for d in dirs
        points = pulse_points(d)
        merge!(all_points, points)
        for (n, r) in load_results(d)
            all(p -> p["objective"] == "quality", values(points)) || error("$d holds runs of another objective")
            push!(starts, (n, r, points[r["key"]], pulse_path(r, points), run_box(d)))
        end
    end
    allunique(first.(starts)) || error("two run directories hold the same start: $(first.(starts))")
    sort!(starts; by = first)
    phases = phase_records(phasedir)

    open(joinpath(out, "tables.md"), "w") do io
        println(io, "| start | start x | optimum x | S | J | charge | E (mₑc²) | ΔE (mₑc²) | macro-electrons | brightest at x | on bounds | solver, iterations | points |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (n, r, q, _, box) in starts
            println(io, "| $n | ", join(pfmt.(r["start"]; d = 3), ", "), " | ", join(pfmt.(r["free"]; d = 4), ", "), " | ",
                    join(pfmt.((q["quality"], q["J_trapped"], q["quality_charge"], q["quality_energy"], q["quality_width"])), " | "),
                    " | $(pfmt(q["quality_electrons"]; d = 3)) | $(pfmt(vacuum_peak(Float64.(r["free"])).x)) | $(pulse_on_bounds(r["free"], box)) | $(r["retcode"]) after $(r["iterations"]) | $(length(unique(c["key"] for c in r["calls"]))) |")
        end
        println(io, "\n| point | x | S, mean over the carrier phases (range) | J | charge | E (mₑc²) | ΔE (mₑc²) | S of the dopant's electrons | fewest macro-electrons |")
        println(io, "|---|---|---|---|---|---|---|---|---|")
        for l in sort(collect(keys(phases)))
            rs = phases[l]
            println(io, "| $l | ", join(pfmt.(rs[1]["free"]), ", "), " | ",
                    join((spread(rs, k) for k in ("quality", "J_trapped", "quality_charge", "quality_energy", "quality_width", "quality_born")), " | "), " | $(pfmt(minimum(r["quality_electrons"] for r in rs); d = 3)) |")
        end
        for d in dirs
            gradient_table(io, d)
        end
    end

    colors = Makie.wong_colors()
    fig = Figure(; size = (1500, 460))
    a1 = Axis(fig[1, 1]; xlabel = "point of the solver", ylabel = "S = √Q·E/ΔE", title = "the metric along each start")
    a2 = Axis(fig[1, 2]; xlabel = "J", ylabel = "S", title = "every point run: the metric against J")
    a3 = Axis(fig[1, 3]; xlabel = "x of the vacuum beam's brightest point (c/ω₀)", ylabel = "S", title = "every point run: where the light is focused (gray: the dopant)")
    sidecar = Dict{String,Any}("runs" => basename.(normpath.(dirs)), "starts" => Dict{String,Any}())
    vspan!(a3, BCASE.section.start, BCASE.section.stop; color = (:gray, 0.2))
    for (k, (n, r, _, path, _)) in enumerate(starts)
        c = colors[mod1(k, length(colors))]
        S, J = [p["quality"] for p in path], [p["J_trapped"] for p in path]
        x = [vacuum_peak(Float64.(p["free"])).x for p in path]
        lines!(a1, eachindex(S), S; color = c, label = n)
        scatter!(a2, J, S; color = c, markersize = 7)
        scatter!(a3, x, S; color = c, markersize = 7)
        sidecar["starts"][n] = Dict{String,Any}("S" => S, "J" => J, "brightest_x" => x, "free" => [p["free"] for p in path])
    end
    axislegend(a1; position = :rb)
    save_plot(out, "pulse2d_quality", fig, sidecar)
    println("report written to $out")
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    if length(QUALITY_ARGS) >= 3 && QUALITY_ARGS[1] == "phases"
        iskey(a) = any(k -> startswith(a, string(k) * "="), keys(QUALITY_PHASE_DEFAULTS))
        o, _ = parse_options(filter(iskey, QUALITY_ARGS[3:end]), QUALITY_PHASE_DEFAULTS)
        named = [split(a, "="; limit = 2) for a in QUALITY_ARGS[3:end] if !iskey(a)]
        quality_phases(QUALITY_ARGS[2], [string(l) => quality_point(string(at)) for (l, at) in named], o)
    elseif length(QUALITY_ARGS) >= 4 && QUALITY_ARGS[1] == "report"
        quality_report(QUALITY_ARGS[2], QUALITY_ARGS[3], QUALITY_ARGS[4:end])
    else
        error("usage: pulse2d_quality.jl phases <dir> <label>=<point> ... [key=value ...] | report <out dir> <phases dir> <run dir> ...")
    end
end
