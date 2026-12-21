# The figures and tables of the 3D section of reports/wp-087-pulse-shape-study.md from a run
# directory of pulse3d_opt.jl: `pulse3d_opt.jl report <out dir> <run dir>` (included by
# pulse3d_opt.jl).
using CairoMakie

"The point records of a run directory, by key."
pulse3_points(dir) = PointStore(joinpath(dir, "points"); run = _ -> error("the report runs nothing")).records

p3fmt(x; d = 4) = x === nothing ? "–" : x isa AbstractString ? x : x isa Integer ? string(x) : string(round(x; sigdigits = d))

"The modes of `x` other than the balanced spherical mode, as their rms in waves."
pulse3_other_rms(x) = sqrt(sum(abs2, x[1 + k] for (k, j) in enumerate(PCASE3.modes) if j != 12))

"The balanced spherical mode of `x`, in waves."
pulse3_z12(x) = x[1 + findfirst(==(12), PCASE3.modes)]

"x in four numbers: focus, the balanced spherical mode, GDD and TOD, then the other modes' rms."
pulse3_brief(x; d = 4) = join(p3fmt.([x[1], pulse3_z12(x), x[end - 1], x[end], pulse3_other_rms(x)]; d), ", ")

"""
    pulse3_start_points(results, names, points) -> Dict(start => keys)

The points each start asked for first, in the order it asked (from its `calls`): the reference
point and the points an earlier start asked for belong to that start, so every point is counted
once.
"""
function pulse3_start_points(results, names, points)
    seen = Set([point_key(collect(PCASE3.x0))])
    own = Dict{String,Vector{String}}()
    for n in names
        own[n] = String[]
        for c in results[n]["calls"]
            k = c["key"]
            k in seen && continue
            push!(seen, k)
            haskey(points, k) && push!(own[n], k)
        end
    end
    return own
end

"Which parameters of `x` sit on a bound of `PULSE3_BOX`, as `name=lo` or `name=hi`."
function pulse3_on_bounds(x)
    out = String[]
    for i in eachindex(x)
        x[i] <= PULSE3_BOX.lo[i] && push!(out, "$(PCASE3.names[i])=lo")
        x[i] >= PULSE3_BOX.hi[i] && push!(out, "$(PCASE3.names[i])=hi")
    end
    return isempty(out) ? "none" : join(out, ", ")
end

"The card a start ran on: the GPU of its own `manifest-*.toml` when it has one (a start run elsewhere and merged in), else the run's."
function pulse3_card(dir, n, m)
    for f in (isdir(joinpath(dir, n)) ? readdir(joinpath(dir, n)) : String[])
        startswith(f, "manifest") && endswith(f, ".toml") && return get(TOML.parsefile(joinpath(dir, n, f)), "gpu", "?")
    end
    return get(m, "gpu", "?")
end

"""
    shape3_curves(x) -> NamedTuple

What the shape at `x` looks like in vacuum, as plain numbers: |U|² across the focal plane along y
and along z through the axis, the on-axis |U|² along ξ around the focus, and the envelope's
intensity |A(s)|².
"""
function shape3_curves(x)
    sh = pulse3_shape(collect(Float64, x))
    b = sh.profile
    r = collect(range(-30, 30; length = 241))
    ξ = collect(range(-80, 80; length = 161))
    s = collect(range(-40, 40; length = 401))
    U(ξi, y, z) = abs2(first(PulseShapes.profile(b, ξi, y, z)))
    return (; r, focal_y = [U(0.0, ri, 0.0) for ri in r], focal_z = [U(0.0, 0.0, ri) for ri in r], ξ, axis = [U(ξi, 0.0, 0.0) for ξi in ξ],
            s, intensity = [abs2(PulseShapes.envelope(sh.envelope, si)) for si in s])
end

"The wavefront W(ρ, θ) of `x` in waves on a grid of the pupil's (y, z), NaN outside the disk."
function wavefront3_map(x; n = 81)
    b = pulse3_shape(collect(Float64, x)).profile
    g = collect(range(-1, 1; length = n))
    W = [hypot(u, v) <= 1 ? PulseShapes.wavefront(b, hypot(u, v), atan(v, u)) : NaN for u in g, v in g]
    return g, W
end

function pulse3_report(out, dir)
    mkpath(out)
    points = pulse3_points(dir)
    results = load_results(dir)
    names = sort(collect(keys(results)); by = n -> parse(Int, n[2:end]))
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))
    paths = Dict(n => [points[p["key"]] for p in results[n]["path"]] for n in names)
    own = pulse3_start_points(results, names, points)
    ref = points[point_key(collect(PCASE3.x0))]
    colors = Makie.wong_colors()
    color(k) = colors[mod1(k, length(colors))]

    # the paths: J, Strehl ratio, launched share, duration and the parameters along each start's solver
    fig = Figure(; size = (1500, 760))
    axJ = Axis(fig[1, 1]; xlabel = "point of the solver", ylabel = "J", title = "objective (dotted: the unaberrated pulse)")
    axS = Axis(fig[1, 2]; xlabel = "point of the solver", ylabel = "Strehl ratio", title = "vacuum Strehl ratio of the focus")
    axL = Axis(fig[1, 3]; xlabel = "point of the solver", ylabel = "1 − launched share", yscale = log10, title = "energy outside the absorbers' interior")
    axW = Axis(fig[1, 4]; xlabel = "point of the solver", ylabel = "envelope duration h", title = "stretched duration (6 at the transform limit)")
    pnames = ["focus", "z12 (balanced)", "gdd", "tod", "rms of the other ten modes"]
    pval = [x -> x[1], pulse3_z12, x -> x[end - 1], x -> x[end], pulse3_other_rms]
    plo = [PULSE3_BOX.lo[1], -PULSE3_MODE_BOUND, PULSE3_BOX.lo[end - 1], PULSE3_BOX.lo[end], nothing]
    phi = [PULSE3_BOX.hi[1], PULSE3_MODE_BOUND, PULSE3_BOX.hi[end - 1], PULSE3_BOX.hi[end], nothing]
    paxs = [Axis(fig[2, i]; xlabel = "point of the solver", ylabel = pnames[i], title = plo[i] === nothing ? pnames[i] : "$(pnames[i]) (dashed: the box)") for i in 1:5]
    hlines!(axJ, [ref["J"]]; color = :black, linestyle = :dot)
    sidecar = Dict{String,Any}("run" => basename(dir), "reference" => Dict("J" => ref["J"], "gradient" => ref["gradient"]),
                               "box" => Dict("lo" => PULSE3_BOX.lo, "hi" => PULSE3_BOX.hi, "names" => collect(PCASE3.names)), "starts" => Dict{String,Any}())
    for (k, n) in enumerate(names)
        P = paths[n]
        it = collect(1:length(P))
        J = [p["J"] for p in P]
        lines!(axJ, it, J; color = color(k), label = n); scatter!(axJ, it, J; color = color(k), markersize = 6)
        lines!(axS, it, [p["strehl"] for p in P]; color = color(k))
        lines!(axL, it, [max(1 - p["launched_interior"], 1.0e-16) for p in P]; color = color(k))
        lines!(axW, it, [p["envelope_duration"] for p in P]; color = color(k))
        for i in 1:5
            lines!(paxs[i], it, [pval[i](p["free"]) for p in P]; color = color(k))
        end
        sidecar["starts"][n] = Dict{String,Any}("J" => J, "free" => [p["free"] for p in P], "gradient" => [p["gradient"] for p in P],
                                                "strehl" => [p["strehl"] for p in P], "launched_interior" => [p["launched_interior"] for p in P],
                                                "envelope_duration" => [p["envelope_duration"] for p in P], "dark_weight" => [p["dark_weight"] for p in P],
                                                "dark_energy" => [p["dark_energy"] for p in P], "J_born" => [p["J_born"] for p in P], "J_plasma" => [p["J_plasma"] for p in P])
    end
    for i in 1:4
        hlines!(paxs[i], [plo[i], phi[i]]; color = :gray, linestyle = :dash)
    end
    axislegend(axJ; position = :rb)
    save_plot(out, "pulse3d_paths", fig, sidecar)

    # the shapes: the unaberrated pulse against each live start's optimum, and the best wavefront
    live = filter(n -> results[n]["J"] > ref["J"], names)
    best = argmax(n -> results[n]["J"], names)
    fig2 = Figure(; size = (1500, 420))
    g, W = wavefront3_map(results[best]["free"])
    a0 = Axis(fig2[1, 1]; xlabel = "pupil y", ylabel = "pupil z", aspect = DataAspect(), title = "wavefront of $best's optimum (waves)")
    hm = heatmap!(a0, g, g, W; colormap = :balance, colorrange = (-1, 1) .* maximum(abs, filter(isfinite, W)))
    Colorbar(fig2[1, 2], hm)
    a1 = Axis(fig2[1, 3]; xlabel = "y or z − axis (c/ω₀)", ylabel = "|U|²", title = "focal plane, vacuum (solid: y, dashed: z)")
    a2 = Axis(fig2[1, 4]; xlabel = "ξ = x − focus (c/ω₀)", ylabel = "|U|² on the axis", title = "on-axis intensity along the beam, vacuum")
    a3 = Axis(fig2[1, 5]; xlabel = "s (1/ω₀)", ylabel = "|A|²", title = "envelope intensity")
    side2 = Dict{String,Any}("best" => best, "wavefront" => Dict("grid" => g, "W" => [isfinite(w) ? w : nothing for w in W]))
    for (lab, x, c) in [("unaberrated", collect(PCASE3.x0), :black); [(n, results[n]["free"], color(findfirst(==(n), names))) for n in live]]
        sc = shape3_curves(x)
        lw = lab == best ? 2.5 : 1.2
        lines!(a1, sc.r, sc.focal_y; color = c, linewidth = lw, label = lab)
        lines!(a1, sc.r, sc.focal_z; color = c, linewidth = lw, linestyle = :dash)
        lines!(a2, sc.ξ, sc.axis; color = c, linewidth = lw)
        lines!(a3, sc.s, sc.intensity; color = c, linewidth = lw)
        side2[lab] = Dict{String,Any}(string(k) => v for (k, v) in pairs(sc))
        side2[lab]["x"] = collect(Float64, x)
    end
    axislegend(a1; position = :rt)
    save_plot(out, "pulse3d_shapes", fig2, side2)

    # tables
    io = IOBuffer()
    p = m["parameters"]
    println(io, "Run `$(basename(dir))` at commit `$(get(m, "commit", "?"))`: ppl $(p["ppl"]), nt $(p["nt"]), Float$(p["float"]), $(p["backend"]), $(p["gather"]), ",
            "chunk $(p["chunk"]), maxiters $(p["maxiters"]), pgtol $(p["pgtol"]) of the reference gradient, seed $(p["seed"]), spread $(p["spread"]), na $(p3fmt(p["na"]; d = 6)).\n")
    println(io, "Reference (unaberrated, transform-limited, focus 80): J = $(p3fmt(ref["J"])), a₀ = $(p3fmt(ref["a0"])), $(p3fmt(ref["seconds"]; d = 3)) s.\n")
    println(io, "x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).\n")
    println(io, "| start | card | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names
        r = results[n]
        q = points[r["key"]]
        println(io, "| $n | $(pulse3_card(dir, n, m)) | $(pulse3_brief(r["start"]; d = 3)) | $(pulse3_brief(r["free"])) | $(p3fmt(r["J"])) | $(p3fmt(r["J"] / ref["J"]; d = 3)) | ",
                "$(p3fmt(q["strehl"]; d = 3)) | $(p3fmt(q["envelope_duration"]; d = 3)) | $(pulse3_on_bounds(r["free"])) | $(r["retcode"]) | $(r["iterations"]) | $(length(own[n])) | ",
                "$(p3fmt(r["projected_gradient"]; d = 3)) |")
    end
    println(io, "\nOptima, every parameter:\n")
    println(io, "| start | ", join(PCASE3.names, " | "), " |")
    println(io, "|---|", repeat("---|", length(PCASE3.names)))
    for n in names
        println(io, "| $n | ", join(p3fmt.(results[n]["free"]; d = 3), " | "), " |")
    end
    for (card, ks) in [(c, [k for n in names if pulse3_card(dir, n, m) == c for k in own[n]]) for c in unique(pulse3_card(dir, n, m) for n in names)]
        secs = sort([points[k]["seconds"] for k in ks])
        isempty(secs) && continue
        println(io, "\n$(card): $(length(ks)) points, median $(p3fmt(secs[cld(length(secs), 2)]; d = 3)) s each.")
    end
    println(io, "\nLowest launched share inside the absorbers over all $(length(points)) points: $(p3fmt(minimum(q["launched_interior"] for q in values(points)); d = 4)).\n")
    cdir = joinpath(dir, "check")
    if isdir(cdir)
        ck = TOML.parsefile(joinpath(cdir, "check.toml"))
        println(io, "Check (`pulse3d_opt.jl check`: plain runs at x ± h·d in z, d1 the gradient's direction and d2, d3 random) at $(ck["start"])'s optimum (\"best\") and at the reference:\n")
        println(io, "| point | direction | h | central difference | dual projection | ratio |")
        println(io, "|---|---|---|---|---|---|")
        for point in ("best", "reference"), r in pulse3_check_rows(cdir, point)
            println(io, "| $point | d$(r["direction"]) | 2^$(round(Int, log2(r["step"]))) | $(p3fmt(r["fd"]; d = 5)) | $(p3fmt(r["ad"]; d = 5)) | $(p3fmt(r["fd"] / r["ad"]; d = 3)) |")
        end
        println(io)
    end
    adir = joinpath(dir, "ablate")
    if isdir(adir)
        recs = [JSON.parsefile(joinpath(adir, f)) for f in sort(readdir(adir)) if endswith(f, ".json")]
        phases = sort(unique(r["phase"] for r in recs))
        println(io, "Ablations (`pulse3d_opt.jl ablate`: plain runs at each optimum, again and with a part of the shape removed or the TOD's sign changed, on the ablation's commit): J at the optimization's carrier phase 0, and its mean over the $(length(phases)) carrier phases kπ/$(length(phases)) with its range:\n")
        println(io, "| start | carrier phase | optimum again | no modes | balanced spherical mode alone | no GDD and TOD | no GDD | no TOD | TOD's sign flipped |")
        println(io, "|---|---|---|---|---|---|---|---|---|")
        names = first.(pulse3_ablations(zeros(pulse3_nparams())))
        for n in unique(r["start"] for r in recs)
            Js(a) = [r["J"] for r in recs if r["start"] == n && r["ablation"] == a]
            J0(a) = only(r["J"] for r in recs if r["start"] == n && r["ablation"] == a && r["phase"] == 0)
            println(io, "| $n | 0 | ", join((p3fmt(J0(a)) for a in names), " | "), " |")
            println(io, "| $n | mean | ", join(("$(p3fmt(sum(Js(a)) / length(Js(a)))) ($(p3fmt(minimum(Js(a)); d = 3))–$(p3fmt(maximum(Js(a)); d = 3)))" for a in names), " | "), " |")
        end
        println(io)
    end
    mdir = joinpath(dir, "chirpmap")
    if isdir(mdir)
        recs = [JSON.parsefile(joinpath(mdir, f)) for f in sort(readdir(mdir)) if endswith(f, ".json")]
        gdds, tods, n = sort(unique(r["gdd"] for r in recs)), sort(unique(r["tod"] for r in recs)), length(unique(r["phase"] for r in recs))
        println(io, "Chirp map (`pulse3d_opt.jl chirpmap`: plain runs at $(recs[1]["start"])'s focus and modes): J's mean over the $n carrier phases kπ/$n with its range:\n")
        println(io, "| GDD | ", join(("TOD $(p3fmt(t))" for t in tods), " | "), " |")
        println(io, "|---|", repeat("---|", length(tods)))
        for g in gdds
            Js(t) = [r["J"] for r in recs if r["gdd"] == g && r["tod"] == t]
            println(io, "| $(p3fmt(g)) | ", join(("$(p3fmt(sum(Js(t)) / length(Js(t)))) ($(p3fmt(minimum(Js(t)); d = 3))–$(p3fmt(maximum(Js(t)); d = 3)))" for t in tods), " | "), " |")
        end
        println(io)
    end
    write(joinpath(out, "tables.md"), String(take!(io)))
    println("report written to $out")
end
