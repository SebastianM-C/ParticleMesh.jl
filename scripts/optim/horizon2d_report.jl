# WP-104: the analysis of horizon2d.jl batches, included by horizon2d.jl for its `report`, `summary` and `pulse` commands.
#
# Per configuration and direction, at every read time t: the dual's d J/d ln θ, the central
# differences at each step 2^-k, their relative difference, and the largest step whose difference
# is within `AGREE` of the dual at that step and at every smaller one (the scale below which the
# dual follows J's trend; `nothing` where no step agrees). From the dual run: the tangents of the
# electrons in the wake and of the fields against t, and an exponential rate fitted to the
# electrons' 90th percentile over t ≥ 150.

"The relative difference at which a central difference counts as agreeing with the dual."
const AGREE = 0.1

"The fraction of J's largest value below which a read time counts as having nothing trapped yet."
const J_TRAPPED = 1e-6

load_batch(dir) = Dict(splitext(f)[1] => JSON.parsefile(joinpath(dir, f)) for f in readdir(dir)
                       if endswith(f, ".json") && (startswith(f, "dual-") || startswith(f, "fd-")))

"The rate λ of a least-squares fit of log(y) = a + λt over the points with t ≥ t0 and y > 0."
function growth_rate(t, y; t0 = 150.0)
    sel = (t .>= t0) .& (y .> 0)
    count(sel) < 3 && return nothing
    tt, ly = t[sel], log.(y[sel])
    tm, lm = sum(tt) / length(tt), sum(ly) / length(ly)
    return sum((tt .- tm) .* (ly .- lm)) / sum((tt .- tm) .^ 2)
end

function analyse(runs)
    out = Dict{String,Any}()
    for (id, d) in runs
        startswith(id, "dual-") || continue
        c = d["config"]
        rows = d["rows"]
        t = [Float64(r["t"]) for r in rows]
        res = Dict{String,Any}("t" => t, "J" => [r["J"] for r in rows])
        for (j, name) in enumerate(d["dir_names"])
            # the direction's scale (batches before the phase direction recorded indices instead)
            θ = haskey(d, "scales") ? d["scales"][j] : d["x"][d["dirs"][j]]
            dual = [r["dJ"][j] * θ for r in rows]
            fds = Dict{String,Any}()
            powers = sort(unique([Int(v["power"]) for (k, v) in runs if startswith(k, "fd-$c-$name-")]))
            for k in powers
                p, m = get(runs, "fd-$c-$name-$k-p", nothing), get(runs, "fd-$c-$name-$k-m", nothing)
                (p === nothing || m === nothing) && continue
                h = Float64(p["h"])
                fds[string(k)] = [(rp["J"] - rm["J"]) / (2h) * θ for (rp, rm) in zip(p["rows"], m["rows"])]
            end
            ks = sort(parse.(Int, collect(keys(fds))))
            rel = Dict(string(k) => abs.(fds[string(k)] .- dual) ./ max.(abs.(dual), eps()) for k in ks)
            # the largest step from which on every smaller one agrees; none while J is below
            # `J_TRAPPED` of its largest value (nothing trapped yet), where every difference agrees
            # with the dual trivially
            Jmax = maximum(abs, res["J"])
            scale = map(eachindex(t)) do i
                kstar = nothing
                abs(res["J"][i]) <= J_TRAPPED * Jmax && return kstar
                for k in reverse(ks)
                    rel[string(k)][i] <= AGREE || break
                    kstar = k
                end
                kstar
            end
            tang = Dict{String,Any}(
                "ux_median" => [r["ux_$(name)"][1] for r in rows], "ux_p90" => [r["ux_$(name)"][2] for r in rows],
                "ux_max" => [r["ux_$(name)"][3] for r in rows], "x_p90" => [r["x_$(name)"][2] for r in rows],
                "Ex" => [r["Ex_$(name)"] for r in rows], "Ey" => [r["Ey_$(name)"] for r in rows],
                "n_trapped" => [r["n_trapped"] for r in rows])
            tang["rate_ux_p90"] = growth_rate(t, tang["ux_p90"])
            tang["rate_Ex"] = growth_rate(t, tang["Ex"])
            res[name] = Dict{String,Any}("dual" => dual, "fd" => fds, "rel" => rel, "powers" => ks, "agree_from_power" => scale,
                                         "tangents" => tang)
        end
        out[c] = res
    end
    return out
end

# Positive values for a log axis (NaN elsewhere); a series with none would leave the axis without limits.
pos(v) = (w = map(x -> x > 0 ? Float64(x) : NaN, v); all(isnan, w) ? fill(1.0, length(w)) : w)

fmt(v) = v === nothing ? "none" : (v isa AbstractFloat ? string(round(v; sigdigits = 3)) : string(v))

function tables(a)
    io = IOBuffer()
    for c in sort(collect(keys(a))), name in sort(filter(k -> k ∉ ("t", "J"), collect(keys(a[c]))))
        r = a[c][name]
        ks = r["powers"]
        println(io, "\n$c, $name: d J/d ln $name, the dual and the central differences at 2^-k (relative difference in brackets)\n")
        println(io, "| t | J | dual | ", join(("2^-$k" for k in ks), " | "), " | agrees from | trapped | u_x tangent p90 | E_x tangent | E_y tangent |")
        println(io, "|", repeat("---|", 8 + length(ks)))
        for i in eachindex(a[c]["t"])
            cells = ["$(fmt(r["fd"][string(k)][i])) ($(fmt(r["rel"][string(k)][i])))" for k in ks]
            kstar = r["agree_from_power"][i]
            println(io, "| ", round(a[c]["t"][i]; digits = 1), " | ", fmt(a[c]["J"][i]), " | ", fmt(r["dual"][i]), " | ", join(cells, " | "),
                    " | ", kstar === nothing ? "none" : "2^-$kstar", " | ", r["tangents"]["n_trapped"][i], " | ", fmt(r["tangents"]["ux_p90"][i]), " | ", fmt(r["tangents"]["Ex"][i]), " | ", fmt(r["tangents"]["Ey"][i]), " |")
        end
        println(io, "\nFitted rates over t ≥ 150 (1/(c/ω₀)): u_x tangent p90 $(fmt(r["tangents"]["rate_ux_p90"])), E_x $(fmt(r["tangents"]["rate_Ex"])).")
    end
    return String(take!(io))
end

function main_report(outdir, batchdir)
    mkpath(outdir)
    a = analyse(load_batch(batchdir))
    write(joinpath(outdir, "tables.md"), tables(a))
    configs = sort(collect(keys(a)))
    names = sort(filter(k -> k ∉ ("t", "J"), collect(keys(a[first(configs)]))))
    fig = Figure(; size = (1200, 380 * length(names)))
    for (row, name) in enumerate(names)
        ax1 = Axis(fig[row, 1]; xlabel = "t (1/ω₀)", ylabel = "|d J/d ln $name|", yscale = log10, title = "$(first(configs)): dual and central differences")
        r = a[first(configs)][name]
        t = a[first(configs)]["t"]
        lines!(ax1, t, pos(abs.(r["dual"])); label = "dual", linewidth = 3)
        for k in r["powers"]
            lines!(ax1, t, pos(abs.(r["fd"][string(k)])); label = "2^-$k")
        end
        axislegend(ax1; position = :lt, labelsize = 9)
        ax2 = Axis(fig[row, 2]; xlabel = "t (1/ω₀)", ylabel = "largest agreeing step k (2^-k)", title = "scale below which the dual follows J")
        for c in configs
            ks = a[c][name]["agree_from_power"]
            scatterlines!(ax2, a[c]["t"], [k === nothing ? NaN : Float64(k) for k in ks]; label = c)
        end
        axislegend(ax2; position = :lt, labelsize = 9)
        ax3 = Axis(fig[row, 3]; xlabel = "t (1/ω₀)", ylabel = "tangent per ln $name", yscale = log10, title = "trapped u_x tangent p90 (solid), E_x (dashed)")
        for c in configs
            tg = a[c][name]["tangents"]
            lines!(ax3, a[c]["t"], pos(tg["ux_p90"]); label = c)
            lines!(ax3, a[c]["t"], pos(tg["Ex"]); linestyle = :dash)
        end
        axislegend(ax3; position = :lt, labelsize = 9)
    end
    save_plot(outdir, "horizon2d", fig, a)
    println("wrote ", outdir)
end

# ---- the remedies (`horizon2d.jl batch <dir> kind=remedy`) ----

pct(x) = string(round(100x; digits = 1), " %")
mean_se(v) = (m = sum(v) / length(v); (m, sqrt(sum((v .- m) .^ 2) / (length(v) - 1) / length(v))))

"The slope of y regressed on x by least squares."
function slope(x, y)
    xm, ym = sum(x) / length(x), sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

"""
At each read time: for the phase average, the mean of the duals in the delay (envelope + phase),
in the envelope alone and in the phase alone (each with its standard error over the K phases)
against the central difference of the phase-averaged J at 2^-6 and 2^-9; for each cloud width,
the mean of the delay's duals against J's slope regressed on the delay. All times X0[4], so they
compare with the ladder batches' d J/d ln delay.
"""
function remedy_analysis(dir)
    runs = Dict(splitext(f)[1] => JSON.parsefile(joinpath(dir, f)) for f in readdir(dir) if endswith(f, ".json") && occursin(r"^(pavg|cloud)-", f))
    s = X0[4]
    # J repeats every half cycle of the carrier phase (to round-off: the field's sign flip mirrors the
    # 2D set-up), so phases from π on repeat earlier ones and would halve the standard errors falsely
    duals = sort([v for (k, v) in runs if startswith(k, "pavg-dual-") && v["x"][6] < π]; by = v -> v["k"])
    t = [Float64(r["t"]) for r in first(duals)["rows"]]
    out = Dict{String,Any}("t" => t, "K" => length(duals), "K_cloud" => count(k -> startswith(k, "cloud-6-"), keys(runs)))
    rows = Dict{String,Any}[]
    for i in eachindex(t)
        env = [d["rows"][i]["dJ"][1] * s for d in duals]
        ph = [d["rows"][i]["dJ"][2] * s for d in duals]
        r = Dict{String,Any}("t" => t[i], "J_mean" => mean_se([d["rows"][i]["J"] for d in duals]),
                             "pavg_delay" => mean_se(env .+ ph), "pavg_envelope" => mean_se(env), "pavg_phase" => mean_se(ph))
        for p in (6, 9)
            jp = [runs["pavg-fd-$p-p-$(d["k"])"]["rows"][i]["J"] for d in duals]
            jm = [runs["pavg-fd-$p-m-$(d["k"])"]["rows"][i]["J"] for d in duals]
            h = runs["pavg-fd-$p-p-1"]["h"]
            r["pavg_fd_$p"] = mean_se((jp .- jm) ./ (2h) .* s)
            cl = sort([v for (k, v) in runs if startswith(k, "cloud-$p-")]; by = v -> v["k"])
            dd = [(c["rows"][i]["dJ"][1] + c["rows"][i]["dJ"][2]) * s for c in cl]
            r["cloud_$(p)_dual"] = mean_se(dd)
            r["cloud_$(p)_regression"] = slope([c["x"][4] for c in cl], [c["rows"][i]["J"] for c in cl]) * s
        end
        push!(rows, r)
    end
    out["rows"] = rows
    # J at the last read over every phase run, and how far a phase from π on is from the one π before it
    alld = sort([v for (k, v) in runs if startswith(k, "pavg-dual-")]; by = v -> v["x"][6])
    out["phases"] = [[d["x"][6], d["rows"][end]["J"]] for d in alld]
    pairs = [(d, e) for d in alld for e in alld if d["x"][6] < π && isapprox(e["x"][6], d["x"][6] + π; atol = 1e-9)]
    out["half_cycle_repeat"] = isempty(pairs) ? nothing : maximum(abs(e["rows"][end]["J"] / d["rows"][end]["J"] - 1) for (d, e) in pairs)
    return out
end

pm(v) = "$(fmt(v[1])) ± $(fmt(v[2]))"

function main_remedy_report(outdir, dir)
    mkpath(outdir)
    a = remedy_analysis(dir)
    io = IOBuffer()
    println(io, "Phase average over K = $(a["K"]) carrier phases at the base point: d J̄/d ln delay as the mean of duals (± standard error) and as central differences of J̄ (same phases)\n")
    println(io, "| t | J̄ | duals: delay | envelope | phase | difference 2^-6 | difference 2^-9 |")
    println(io, "|---|---|---|---|---|---|---|")
    for r in a["rows"]
        println(io, "| ", round(r["t"]; digits = 1), " | ", pm(r["J_mean"]), " | ", pm(r["pavg_delay"]), " | ", pm(r["pavg_envelope"]), " | ", pm(r["pavg_phase"]),
                " | ", pm(r["pavg_fd_6"]), " | ", pm(r["pavg_fd_9"]), " |")
    end
    println(io, "\nCloud at phase 0: d J/d ln delay as the mean of K duals at delays X0·(1 + 2^-p z_k), against J's slope regressed on the delay over the same runs\n")
    println(io, "| t | p = 6: duals | p = 6: regression | p = 9: duals | p = 9: regression |")
    println(io, "|---|---|---|---|---|")
    for r in a["rows"]
        println(io, "| ", round(r["t"]; digits = 1), " | ", pm(r["cloud_6_dual"]), " | ", fmt(r["cloud_6_regression"]), " | ", pm(r["cloud_9_dual"]), " | ",
                fmt(r["cloud_9_regression"]), " |")
    end
    write(joinpath(outdir, "tables.md"), String(take!(io)))
    open(io -> JSON.print(io, a, 2), joinpath(outdir, "remedy.json"), "w")
    println("wrote ", outdir)
end

# ---- the report's summary over several batches (`horizon2d.jl summary <out dir> <batch dir>...`) ----

"""
    phase_swing(remedy)

J at the last read over the distinct carrier phases (those below π) of a remedy batch, relative to
its mean: `(lo, hi, n, repeat)` with `repeat` the largest relative difference between J at φ and
at φ + π (`nothing` without such pairs).
"""
function phase_swing(remedy)
    Jφ = [J for (φ, J) in remedy["phases"] if φ < π]
    Jm = sum(Jφ) / length(Jφ)
    return (lo = minimum(Jφ) / Jm - 1, hi = maximum(Jφ) / Jm - 1, n = length(Jφ), repeat = remedy["half_cycle_repeat"])
end

"The read time from which the summary measures the delay dual's error."
const RMS_FROM = 235.0
"The last read time of the summary's second window for the delay dual's error."
const RMS_MID = 270.0
"The read time from which the summary compares the delay's difference with J's rate of change."
const GAP_FROM = 220.0
"The read time from which the summary measures the growth of the tangents."
const GROWTH_FROM = 200.0

"""
    delay_dual_rms(ladders; t0 = RMS_FROM, t1 = Inf)

Per configuration with a delay ladder, the root mean square over the read times from `t0` to `t1`
of the delay's dual minus its central difference at 2^-6 (both d J/d ln delay): `config => rms`.
"""
delay_dual_rms(ladders; t0 = RMS_FROM, t1 = Inf) =
    [c => (late = findall(t -> t0 <= t <= t1, ladders[c]["t"]);
           sqrt(sum(abs2, ladders[c]["delay"]["dual"][late] .- ladders[c]["delay"]["fd"]["6"][late]) / length(late)))
     for c in sort(collect(keys(ladders))) if haskey(ladders[c], "delay")]

"""
    delay_time_gap(ladders; t0 = GAP_FROM)

Per configuration with a delay ladder, the largest gap from `t0` on between the delay's central
difference at 2^-6 and −θ·dJ/dt (θ the delay's scale), with dJ/dt from the dual run's reads of J
(central between neighbours, backward at the last read): a run launched Δ later reads at t the J
of the base run at t − Δ (`symmetry_analysis`). `config => gap`.
"""
function delay_time_gap(ladders; t0 = GAP_FROM)
    θ = DIRECTIONS["delay"].s
    out = Pair{String,Float64}[]
    for c in sort(collect(keys(ladders)))
        haskey(ladders[c], "delay") || continue
        t, J, fd = ladders[c]["t"], ladders[c]["J"], ladders[c]["delay"]["fd"]["6"]
        n = length(t)
        rate(i) = i == n ? (J[n] - J[n - 1]) / (t[n] - t[n - 1]) : (J[i + 1] - J[i - 1]) / (t[i + 1] - t[i - 1])
        push!(out, c => maximum(i -> abs(fd[i] + θ * rate(i)), findall(>=(t0), t)))
    end
    return out
end

"""
    symmetry_analysis(dir) -> Dict

A `kind=symmetry` batch (`symmetry_jobs`), compared step by step with its base run, relatively to
J's largest value: `both_max`, the run M steps later read M steps later; `window_max`, either
window shift; `delay_max`, each delay shift against the base run M steps earlier or later. Then
per step the delay's slope over ±M steps (d J/d ln delay) and −θ·dJ/dt from the base run over the
same ±M steps, and `slope_max` their largest gap relative to the largest −θ·dJ/dt.
"""
function symmetry_analysis(dir)
    rec(id) = JSON.parsefile(joinpath(dir, id * ".json"))
    bystep(r) = Dict(Int(row["step"]) => Float64(row["J"]) for row in r["rows"])
    base = rec("sym-base")
    M, dt = Int(base["M"]), Float64(base["dt"])
    B = bystep(base)
    scale = maximum(abs, values(B))
    gap(R, off) = maximum(k -> abs(R[k + off] - B[k]) / scale, [k for k in keys(B) if haskey(R, k + off)])
    θ = DIRECTIONS["delay"].s
    Dp, Dm = bystep(rec("sym-delay-p")), bystep(rec("sym-delay-m"))
    ks = sort([k for k in keys(B) if haskey(Dp, k) && haskey(Dm, k) && haskey(B, k - M) && haskey(B, k + M)])
    fd = [(Dp[k] - Dm[k]) / (2 * M * dt) * θ for k in ks]
    tr = [-(B[k + M] - B[k - M]) / (2 * M * dt) * θ for k in ks]
    return Dict{String,Any}("M" => M, "dt" => dt, "shift" => M * dt, "from" => minimum(keys(B)) * dt,
                            "both_max" => gap(bystep(rec("sym-both")), M),
                            "window_max" => max(gap(bystep(rec("sym-window-p")), 0), gap(bystep(rec("sym-window-m")), 0)),
                            "delay_max" => max(gap(Dp, M), gap(Dm, -M)),
                            "t" => ks .* dt, "slope_fd" => fd, "slope_time" => tr, "slope_max" => maximum(abs, fd .- tr) / maximum(abs, tr))
end

"""
    tangent_growth(ladders; t0 = GROWTH_FROM, t1 = 300)

The factor by which the trapped electrons' u_x tangent (90th percentile) grows from the read
nearest `t0` to the one nearest `t1`, its smallest and largest over every configuration and
direction: `(lo, hi)`.
"""
function tangent_growth(ladders; t0 = GROWTH_FROM, t1 = 300)
    f = Float64[]
    for (c, cfg) in ladders, (name, r) in cfg
        r isa AbstractDict && haskey(r, "tangents") || continue
        t = cfg["t"]
        i0, i1 = argmin(abs.(t .- t0)), argmin(abs.(t .- t1))
        u = r["tangents"]["ux_p90"]
        u[i0] > 0 && push!(f, u[i1] / u[i0])
    end
    return (lo = minimum(f), hi = maximum(f))
end

"""
    main_summary(outdir, dirs...)

The WP-104 report's figure and table from the ladder batches and the remedy batch among `dirs`:
`horizon2d-steps.png` (d J/d ln θ at the last read against the step 2^-k per direction and
configuration, the dual at the right, the phase-averaged slope as a band in the delay's panel),
`horizon2d-scale.png` (the largest step that agrees with the dual within `AGREE`, against t) with
their JSON sidecars, and `summary.md`.
"""
function main_summary(outdir, dirs...)
    mkpath(outdir)
    ladders = Dict{String,Dict{String,Any}}()
    remedy = sym = nothing
    for d in dirs
        if isfile(joinpath(d, "sym-base.json"))
            sym = symmetry_analysis(d)
        elseif isfile(joinpath(d, "pavg-dual-1.json"))
            remedy = remedy_analysis(d)
        else
            for (c, r) in analyse(load_batch(d))
                cfg = get!(ladders, c, Dict{String,Any}("t" => r["t"], "J" => r["J"]))
                for (k, v) in r
                    k in ("t", "J") || (cfg[k] = v)
                end
            end
        end
    end
    configs = sort(collect(keys(ladders)))
    directions = [n for n in ("delay", "phase", "envelope", "density") if any(c -> haskey(ladders[c], n), configs)]
    io = IOBuffer()
    t_last = ladders[first(configs)]["t"][end]
    println(io, "d J/d ln θ at t = $(round(t_last; digits = 1)): the dual, central differences at 2^-6 and 2^-9, and the largest step agreeing with the dual within $(AGREE) at t = 200, 250 and $(round(Int, t_last))\n")
    println(io, "| direction | configuration | dual | difference 2^-6 | difference 2^-9 | agrees from (t = 200, 250, $(round(Int, t_last))) |")
    println(io, "|---|---|---|---|---|---|")
    side = Dict{String,Any}()
    fig = Figure(; size = (1100, 800))
    fig2 = Figure(; size = (1100, 300))
    color = Dict(c => Makie.wong_colors()[mod1(i, 7)] for (i, c) in enumerate(configs))   # one colour per configuration in every panel
    for (n, name) in enumerate(directions)
        ax = Axis(fig[(n - 1) ÷ 2 + 1, (n - 1) % 2 + 1]; title = name, xlabel = "step 2^-k (k); the dual at the right", ylabel = "d J/d ln θ at t = $(round(Int, t_last))",
                  yscale = Makie.pseudolog10)
        ax2 = Axis(fig2[1, n]; title = name, xlabel = "t (1/ω₀)", ylabel = "largest agreeing k")
        if name == "delay" && remedy !== nothing
            m, se = remedy["rows"][end]["pavg_fd_6"]
            band!(ax, [4.0, 28.0], [m - 2se, m - 2se], [m + 2se, m + 2se]; color = (:gray, 0.3), label = "phase-averaged slope ± 2 s.e.")
        end
        for c in configs
            haskey(ladders[c], name) || continue
            r = ladders[c][name]
            ks = r["powers"]
            vals = [r["fd"][string(k)][end] for k in ks]
            scatterlines!(ax, Float64.(ks), vals; label = c, color = color[c])
            scatter!(ax, [27.0], [r["dual"][end]]; color = color[c], marker = :star5, markersize = 14)
            agree = r["agree_from_power"]
            scatterlines!(ax2, ladders[c]["t"], [k === nothing ? NaN : Float64(k) for k in agree]; label = c, color = color[c])
            side["$(name)_$(c)"] = Dict("powers" => ks, "differences" => vals, "dual" => r["dual"][end], "t" => ladders[c]["t"], "agree_from_power" => agree)
            at(tt) = (i = argmin(abs.(ladders[c]["t"] .- tt)); agree[i] === nothing ? "none" : "2^-$(agree[i])")
            println(io, "| ", name, " | ", c, " | ", fmt(r["dual"][end]), " | ", fmt(r["fd"]["6"][end]), " | ", fmt(r["fd"]["9"][end]), " | ",
                    at(200.0), ", ", at(250.0), ", ", at(t_last), " |")
        end
        axislegend(ax; position = :lt, labelsize = 9)
        n == 1 && axislegend(ax2; position = :lt, labelsize = 9)
    end
    if remedy !== nothing
        r = remedy["rows"][end]
        println(io, "\nThe remedies at t = $(round(Int, r["t"])) (d J/d ln delay, ± standard error): the mean of the duals over $(remedy["K"]) carrier phases ",
                pm(r["pavg_delay"]), " against the phase average's difference at 2^-6 ", pm(r["pavg_fd_6"]), " and at 2^-9 ", pm(r["pavg_fd_9"]),
                "; over a cloud of $(remedy["K_cloud"]) delays at phase 0, the mean of the duals ", pm(r["cloud_6_dual"]), " (σ = 2^-6) and ", pm(r["cloud_9_dual"]),
                " (σ = 2^-9) against J's regression slope ", fmt(r["cloud_6_regression"]), " and ", fmt(r["cloud_9_regression"]), ".")
        side["remedy"] = remedy
        sw = phase_swing(remedy)
        print(io, "\nOver the carrier phase J at t = $(round(Int, r["t"])) ranges from ", pct(sw.lo), " to ", pct(sw.hi), " of its mean over $(sw.n) phases")
        sw.repeat === nothing || print(io, ", and a phase π later gives the same J to ", fmt(sw.repeat), " relatively")
        println(io, ".")
        side["phase_swing"] = Dict("lo" => sw.lo, "hi" => sw.hi, "n" => sw.n, "repeat" => sw.repeat)
    end
    errs = delay_dual_rms(ladders)
    errs_mid = delay_dual_rms(ladders; t1 = RMS_MID)
    ts = ladders[first(configs)]["t"]
    t_from, t_mid = ts[findfirst(>=(RMS_FROM), ts)], ts[findlast(<=(RMS_MID), ts)]
    println(io, "\nRoot mean square of the delay's dual minus its difference at 2^-6 over t = ", round(Int, t_from), " to ", round(Int, t_last), ": ",
            join(["$(c) $(fmt(e))" for (c, e) in errs], ", "), "; over t = ", round(Int, t_from), " to ", round(Int, t_mid), ": ",
            join(["$(c) $(fmt(e))" for (c, e) in errs_mid], ", "), ".")
    side["delay_dual_rms"] = Dict(errs)
    side["delay_dual_rms_to_$(round(Int, t_mid))"] = Dict(errs_mid)
    gaps = delay_time_gap(ladders)
    println(io, "\nThe delay's difference at 2^-6 minus −θ·dJ/dt (J's change between reads of the dual run, θ = 54), largest over t = ",
            round(Int, GAP_FROM), " to ", round(Int, t_last), ": ", join(["$(c) $(fmt(e))" for (c, e) in gaps], ", "), ".")
    side["delay_time_gap"] = Dict(gaps)
    if sym !== nothing
        println(io, "\nThe whole run $(sym["M"]) steps later (delay and window start moved by $(fmt(sym["shift"]))) gives the base run's J at every step from t = ",
                round(Int, sym["from"]), " to within ", fmt(sym["both_max"]), " relatively; the window's start alone moved by as much changes J by at most ",
                fmt(sym["window_max"]), "; the delay alone by as much gives the base run's J that many steps earlier or later to ", fmt(sym["delay_max"]),
                ", so its slope over ±$(sym["M"]) steps is −θ·dJ/dt to ", fmt(sym["slope_max"]), " (d J/d ln delay; at t = ", round(Int, sym["t"][end]), ": ",
                fmt(sym["slope_fd"][end]), " against ", fmt(sym["slope_time"][end]), ").")
        side["symmetry"] = sym
    end
    g = tangent_growth(ladders; t1 = t_last)
    println(io, "\nThe trapped electrons' u_x tangent (90th percentile) grows from t = $(round(Int, GROWTH_FROM)) to $(round(Int, t_last)) by a factor of ", fmt(g.lo), " to ", fmt(g.hi),
            " over every configuration and direction.")
    side["tangent_growth"] = Dict("lo" => g.lo, "hi" => g.hi)
    side_scale = Dict(k => v for (k, v) in side if v isa AbstractDict && haskey(v, "agree_from_power"))
    save_plot(outdir, "horizon2d-steps", fig, side)
    save_plot(outdir, "horizon2d-scale", fig2, side_scale)
    write(joinpath(outdir, "summary.md"), String(take!(io)))
    println("wrote ", outdir)
end

# ---- WP-087's 2D optimum: duals against differences at several steps (`horizon2d.jl pulse <out dir> <run dir>`) ----

"The checks' directories of a run directory: `check*/` with a `check.toml`."
check_dirs(rundir) = filter(f -> startswith(f, "check") && isfile(joinpath(rundir, f, "check.toml")), readdir(rundir))

"""
    check_case_of(check) -> (; law, ppc, ion_ppc)

The rate law and the plasma's and the dopant's particles per cell (n for n×n) of a check's
`check.toml`; ADK, 2 and 1, the case's, for a check that predates the keys.
"""
check_case_of(ck) = (law = string(get(ck, "law", "adk")), ppc = Int(get(ck, "ppc", [2, 2])[1]), ion_ppc = Int(get(ck, "ion_ppc", [1, 1])[1]))

"The cases (rate law and particle counts) a run directory's checks ran, the case's first."
pulse_cases(rundir) = sort(unique([check_case_of(TOML.parsefile(joinpath(rundir, c, "check.toml"))) for c in check_dirs(rundir)]);
                           by = c -> (c.law != "adk", c.law, c.ppc, c.ion_ppc))

"""
    pulse_steps(rundir; point = "best", case = (law = "adk", ppc = 2, ion_ppc = 1)) -> Dict

The checks of a `pulse2d_opt.jl` run directory for one `case` ([`check_case_of`](@ref)), one
directory per step 2^-p: J, and per knob the dual's dJ/dz from the Float64 run with duals and the
central difference at each step, both in d J/dz with z the knob in units of its scale (the
record's `scale`, or for a record without one the step's `h` over 2^-p). A case may hold the run
with duals in one directory and the differences in others.
"""
function pulse_steps(rundir; point = "best", case = (law = "adk", ppc = 2, ion_ppc = 1))
    out = Dict{String,Any}()
    for cdir in check_dirs(rundir)
        ck = TOML.parsefile(joinpath(rundir, cdir, "check.toml"))
        check_case_of(ck) == case || continue
        p = ck["power"]
        jobs = Dict(splitext(f)[1] => JSON.parsefile(joinpath(rundir, cdir, f)) for f in readdir(joinpath(rundir, cdir)) if endswith(f, ".json"))
        g = get(jobs, "$point-f64-grad", nothing)
        g === nothing || (out["J"] = g["J"])
        if g !== nothing && haskey(g, "names")
            for (i, n) in enumerate(g["names"])
                get!(out, n, Dict{String,Any}("index" => i, "steps" => Dict{String,Any}()))["dual"] = g["gradient"][i] * g["scale"][i]
            end
        end
        for f in keys(jobs)
            m = match(Regex("^$point-fd-(.+)-p\$"), f)
            m === nothing && continue
            n = m[1]
            jp, jm = jobs[f], jobs["$point-fd-$n-m"]
            scale = jp["h"] * 2.0^p
            i = jp["direction"]
            r = get!(out, n, Dict{String,Any}("index" => i, "steps" => Dict{String,Any}()))
            g === nothing || (r["dual"] = g["gradient"][i] * scale)
            r["steps"][string(p)] = (jp["J"] - jm["J"]) / (2 * jp["h"]) * scale
        end
    end
    return out
end

"A case's label: its rate law and the plasma's and the dopant's particles per cell."
case_label(c) = "$(c.law == "adk" ? "ADK" : c.law == "tong-lin" ? "Tong–Lin" : c.law), $(c.ppc)×$(c.ppc) plasma and $(c.ion_ppc)×$(c.ion_ppc) dopant particles per cell"
case_key(c) = "$(c.law)-ppc$(c.ppc)-ion$(c.ion_ppc)"

"A case's short label for the overview: the law and the plasma's and the dopant's particles per cell."
case_short(c) = "$(c.law == "adk" ? "ADK" : c.law == "tong-lin" ? "Tong–Lin" : c.law), $(c.ppc)×$(c.ppc) and $(c.ion_ppc)×$(c.ion_ppc)"

"""
    pulse_overview(io, side, cases; power = 7)

Per point (`best`, `reference`) one table over the `cases` of [`main_pulse_steps`](@ref)'s
sidecar `side`: J and, per knob, the dual and in brackets the central difference at 2^-`power`.
"""
function pulse_overview(io, side, cases; power = 7)
    for point in ("best", "reference")
        rows = [(c, side[case_key(c)][point]) for c in cases if haskey(get(side, case_key(c), Dict()), point)]
        isempty(rows) && continue
        idx = Dict(k => v["index"] for (_, s) in rows for (k, v) in s if v isa AbstractDict)
        knobs = sort(collect(keys(idx)); by = k -> idx[k])
        cell(s, k) = haskey(s, k) ? "$(fmt(get(s[k], "dual", nothing))) ($(fmt(get(s[k]["steps"], string(power), nothing))))" : "none"
        println(io, "Every case at WP-087's 2D $point point (rate law, plasma and dopant particles per cell): J and dJ/dz, the dual and in brackets the central difference at 2^-$power\n")
        println(io, "| case | J | ", join(knobs, " | "), " |")
        println(io, "|---|---|", join(fill("---", length(knobs)), "|"), "|")
        for (c, s) in rows
            println(io, "| $(case_short(c)) | $(fmt(get(s, "J", nothing))) | ", join([cell(s, k) for k in knobs], " | "), " |")
        end
        println(io)
    end
end

"""
    pulse_overview_figure(outdir, side, cases)

`pulse-cases.png` and its sidecar: per point (rows) and knob (columns) the dual (star) and the
central differences at each step (circles) of every case, the cases along the x axis in the order
of [`pulse_cases`](@ref), so that a dual that settles with more particles, or does not, shows.
"""
function pulse_overview_figure(outdir, side, cases)
    points = [p for p in ("best", "reference") if any(c -> haskey(get(side, case_key(c), Dict()), p), cases)]
    idx = Dict(k => v["index"] for c in cases for p in points for (k, v) in get(get(side, case_key(c), Dict()), p, Dict()) if v isa AbstractDict)
    knobs = sort(collect(keys(idx)); by = k -> idx[k])
    fig = Figure(; size = (300 * length(knobs), 300 * length(points) + 80))
    sidecar = Dict{String,Any}("cases" => [case_short(c) for c in cases], "points" => Dict{String,Any}())
    xs = 1:length(cases)
    for (row, point) in enumerate(points), (col, k) in enumerate(knobs)
        ax = Axis(fig[row, col]; title = "$k, $point point", ylabel = col == 1 ? "dJ/dz" : "", xticks = (xs, [case_short(c) for c in cases]),
                  xticklabelrotation = π / 3, xticklabelsize = 9)
        xlims!(ax, 0.5, length(cases) + 0.5)
        hlines!(ax, [0.0]; color = :gray, linewidth = 0.5)
        recs = [get(get(get(side, case_key(c), Dict()), point, Dict()), k, nothing) for c in cases]
        steps = sort(unique(parse(Int, q) for r in recs if r !== nothing for q in keys(r["steps"])))
        for (j, q) in enumerate(steps)
            ys = [r === nothing ? NaN : Float64(something(get(r["steps"], string(q), nothing), NaN)) for r in recs]
            scatter!(ax, xs, ys; marker = :circle, color = Makie.wong_colors()[mod1(j + 1, 7)], label = "difference 2^-$q")
        end
        dual = [r === nothing ? NaN : Float64(something(get(r, "dual", nothing), NaN)) for r in recs]
        scatter!(ax, xs, dual; marker = :star5, markersize = 14, color = Makie.wong_colors()[1], label = "dual")
        get!(sidecar["points"], point, Dict{String,Any}())[k] = Dict("dual" => [r === nothing ? nothing : get(r, "dual", nothing) for r in recs], "steps" => steps,
            "differences" => Dict(string(q) => [r === nothing ? nothing : get(r["steps"], string(q), nothing) for r in recs] for q in steps))
        row == 1 && col == 1 && Legend(fig[length(points) + 1, :], ax; orientation = :horizontal, framevisible = false)
    end
    save_plot(outdir, "pulse-cases", fig, sidecar)
end

"""
    main_pulse_steps(outdir, rundir)

`pulse-steps.md` and `pulse-steps.json` in `outdir`: [`pulse_steps`](@ref) for every case of the
run directory's checks and each point (`best`, `reference`) they ran, one table each, after
[`pulse_overview`](@ref)'s tables over the cases when there are several, which
[`pulse_overview_figure`](@ref) also plots.
"""
function main_pulse_steps(outdir, rundir)
    mkpath(outdir)
    io = IOBuffer()
    side = Dict{String,Any}()
    cases = pulse_cases(rundir)
    for c in cases, point in ("best", "reference")
        s = pulse_steps(rundir; point, case = c)
        knobs = sort([k for k in keys(s) if s[k] isa AbstractDict]; by = k -> s[k]["index"])
        isempty(knobs) && continue
        get!(side, case_key(c), Dict{String,Any}())[point] = s
        ps = sort(unique(parse(Int, p) for k in knobs for p in keys(s[k]["steps"])))
        println(io, "dJ/dz at WP-087's 2D $(point == "best" ? "best" : "reference") point (J = $(fmt(get(s, "J", nothing)))), $(case_label(c)); z each knob in units of its scale: the dual and central differences at 2^-p\n")
        println(io, "| knob | dual | ", join(["2^-$p" for p in ps], " | "), " |")
        println(io, "|---|---|", join(fill("---", length(ps)), "|"), "|")
        for k in knobs
            println(io, "| $k | $(fmt(get(s[k], "dual", nothing))) | ", join([fmt(get(s[k]["steps"], string(p), nothing)) for p in ps], " | "), " |")
        end
        println(io)
    end
    text = String(take!(io))
    if length(side) > 1
        ov = IOBuffer()
        pulse_overview(ov, side, cases)
        text = String(take!(ov)) * text
        pulse_overview_figure(outdir, side, cases)
    end
    write(joinpath(outdir, "pulse-steps.md"), text)
    open(io -> JSON.print(io, side, 2), joinpath(outdir, "pulse-steps.json"), "w")
    println("wrote ", outdir)
end
