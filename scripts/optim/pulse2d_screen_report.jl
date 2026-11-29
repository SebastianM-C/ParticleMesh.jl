# The figures and tables of reports/wp-099-pulse-shape-screening.md: `pulse2d_screen.jl report
# <out dir> <opt run dir> <sobol dir> <phase dir>` (included by pulse2d_screen.jl).
isdefined(@__MODULE__, :pulse_report) || include(joinpath(@__DIR__, "pulse2d_opt_report.jl"))
using CairoMakie

"The records of a Sobol run directory in the design's order (the first n of [`sobol_points`](@ref), n from its manifest); a missing point is an error."
function sobol_records(dir)
    n = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]["n"]
    recs = pulse_points(dir)
    return [haskey(recs, point_key(x)) ? recs[point_key(x)] : error("the Sobol point $k ($x) has no record in $dir") for (k, x) in enumerate(sobol_points(n))]
end

"The records of a phase run directory, by id."
phase_records(dir) = Dict(r["id"] => r for r in (JSON.parsefile(joinpath(dir, "phase", f)) for f in readdir(joinpath(dir, "phase")) if endswith(f, ".json")))

"The gradient samples of `recs` in unit coordinates, one per row, and the samples' J; `log` takes ∇ln J = ∇J/J instead, over the samples with J > 0 (where no electron is trapped, J and its gradient are 0)."
function gradient_matrix(recs; log::Bool = false)
    log && (recs = filter(r -> r["J"] > 0, recs))
    G = reduce(vcat, (unit_gradient(r["gradient"])' ./ (log ? r["J"] : 1.0) for r in recs))
    return G, [r["J"] for r in recs]
end

"""
    phase_summary(recs, name, nphase) -> NamedTuple

The phase runs of the point `name`: the phases, J and dJ/dφ at each, J's mean, minimum and
maximum over the phases, and the derivative at each phase of the trigonometric interpolant of the
`nphase` values (a check of the duals' dJ/dφ that is exact when J has no harmonic above nphase/2 − 1).
"""
function phase_summary(recs, name, nphase)
    rs = [recs["$name-phase$k"] for k in 0:(nphase - 1)]
    φ = [r["phase"] for r in rs]
    J = [r["J"] for r in rs]
    dJ = [r["dphase"] for r in rs]
    return (; φ, J, dJ, mean = mean(J), min = minimum(J), max = maximum(J), dinterp = trig_derivative(J), gradient = [r["gradient"] for r in rs],
            dark = [r["dark_weight"] for r in rs])
end

"The derivative at the n equally spaced nodes of the trigonometric interpolant of the values `J` (the n/2 harmonic split evenly, so its derivative at the nodes is zero)."
function trig_derivative(J)
    n = length(J)
    φ = [2π * k / n for k in 0:(n - 1)]
    d = zeros(n)
    for m in 1:fld(n - 1, 2)
        a = 2 / n * sum(J .* cos.(m .* φ))
        b = 2 / n * sum(J .* sin.(m .* φ))
        d .+= m .* (b .* cos.(m .* φ) .- a .* sin.(m .* φ))
    end
    return d
end

"The trigonometric interpolant of the values `J` at the n equally spaced nodes, at the phases `ψ`."
function trig_interp(J, ψ)
    n = length(J)
    φ = [2π * k / n for k in 0:(n - 1)]
    out = fill(sum(J) / n, length(ψ))
    for m in 1:fld(n, 2)
        w = (iseven(n) && m == n ÷ 2) ? 1 / n : 2 / n
        a = w * sum(J .* cos.(m .* φ))
        b = w * sum(J .* sin.(m .* φ))
        out .+= a .* cos.(m .* ψ) .+ b .* sin.(m .* ψ)
    end
    return out
end

"The largest component, in z = x ./ scale, of the gradient `g` projected onto `PULSE_BOX` at `x` (a component pushing out of the box at a bound is dropped)."
function projected_gradient(x, g)
    gz = collect(Float64, g) .* PULSE_BOX.scale
    return maximum(abs(gz[i]) * !((x[i] >= PULSE_BOX.hi[i] && gz[i] > 0) || (x[i] <= PULSE_BOX.lo[i] && gz[i] < 0)) for i in eachindex(gz))
end

fmtv(v; d = 3) = join(pfmt.(v; d), ", ")

function screen_report(out, optdir, sobdir, phdir)
    mkpath(out)
    colors = Makie.wong_colors()
    names = collect(PCASE.names)
    paths = collect(values(pulse_points(optdir)))
    sob = sobol_records(sobdir)
    sets = [("Sobol design", sob), ("optimizer points", paths), ("both", [sob; paths])]
    io = IOBuffer()
    m = TOML.parsefile(joinpath(sobdir, "manifest.toml"))
    p = m["parameters"]
    println(io, "Sobol run `$(basename(sobdir))` at commit `$(get(m, "commit", get(get(m, "git", Dict()), "commit", "?")))`: $(p["n"]) points, ppl $(p["ppl"]), ny $(p["ny"]), ",
            "Float$(p["float"]), $(p["backend"]), $(p["gather"]) gather; WP-087's optimizer points from `$(basename(normpath(optdir)))` ($(length(paths)) points). ",
            "Unit coordinates u ∈ [−1, 1]⁵ over the box, half-widths ", fmtv(box_halfwidth()), " (", join(names, ", "), ").\n")

    # the spectra, with bootstrap intervals, for J and ln J
    side = Dict{String,Any}("names" => names, "halfwidth" => box_halfwidth(), "sets" => Dict{String,Any}())
    fig = Figure(; size = (1500, 820))
    axλ = Axis(fig[1, 1]; yscale = log10, xlabel = "k", ylabel = "λ_k (J² per unit u)", title = "eigenvalues of mean ∇J∇Jᵀ (bars: 90 % bootstrap)")
    axλl = Axis(fig[1, 2]; yscale = log10, xlabel = "k", ylabel = "λ_k (per unit u)", title = "the same for ln J")
    axd = Axis(fig[1, 3]; xlabel = "k", ylabel = "distance of the first k directions", title = "bootstrap distance (median, 95th percentile)")
    for (s, (label, recs)) in enumerate(sets)
        c = colors[s]
        side["sets"][label] = Dict{String,Any}()
        for (ax, lg) in ((axλ, false), (axλl, true))
            G, _ = gradient_matrix(recs; log = lg)
            bs = bootstrap_subspace(G)
            a = active_subspace(G)
            k = collect(1:length(bs.λ)) .+ 0.15 * (s - 2)
            fl(v) = max.(v, eps() * bs.λ[1])                                      # roundoff below zero, for the log axis
            scatter!(ax, k, fl(bs.λ); color = c, label)
            rangebars!(ax, k, fl(bs.lo), fl(bs.hi); color = c)
            lg || (scatterlines!(axd, collect(1:length(bs.dist)) .+ 0.1 * (s - 2), bs.dist; color = c);
                   scatter!(axd, collect(1:length(bs.dist)) .+ 0.1 * (s - 2), bs.dist_hi; color = c, marker = :hline, markersize = 14))
            key = lg ? "lnJ" : "J"
            side["sets"][label][key] = Dict{String,Any}("lambda" => bs.λ, "lo" => bs.lo, "hi" => bs.hi, "dist" => bs.dist, "dist_hi" => bs.dist_hi,
                                                         "W" => [a.W[:, j] for j in axes(a.W, 2)], "C" => [a.C[i, :] for i in axes(a.C, 1)], "samples" => size(G, 1))
            println(io, "Active subspace of $(lg ? "ln J" : "J"), $label ($(size(G, 1)) samples):\n")
            println(io, "| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (", join(names, ", "), ") |")
            println(io, "|---|---|---|---|---|---|")
            for j in eachindex(bs.λ)
                dd = j < length(bs.λ) ? "$(pfmt(bs.dist[j]; d = 2)), $(pfmt(bs.dist_hi[j]; d = 2))" : "–"
                println(io, "| $j | $(pfmt(bs.λ[j]; d = 3)) | $(pfmt(bs.lo[j]; d = 3)) to $(pfmt(bs.hi[j]; d = 3)) | $(pfmt(bs.λ[j] / sum(bs.λ); d = 3)) | $dd | ", fmtv(a.W[:, j]; d = 2), " |")
            end
            println(io, "\nPer parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: ",
                    join(("$(names[i]) $(pfmt(a.C[i, i] / sum(a.C[j, j] for j in axes(a.C, 1)); d = 3))" for i in axes(a.C, 1)), ", "), ".\n")
        end
    end
    axislegend(axλ; position = :rt)

    # the summary plots: J against the first two active variables of the Sobol design
    aS = active_subspace(gradient_matrix(sob)[1])
    for (j, title) in ((1, "J against the first active variable"), (2, "J against the second"))
        ax = Axis(fig[2, j]; xlabel = "W_$(j)ᵀu (Sobol design's W)", ylabel = "J", title)
        for (s, (label, recs)) in enumerate(sets[1:2])
            t = [dot(aS.W[:, j], unit_coords(r["free"])) for r in recs]
            scatter!(ax, t, [r["J"] for r in recs]; color = (colors[s], 0.7), markersize = 7, label)
            side["summary$j"] = get(side, "summary$j", Dict{String,Any}())
            side["summary$j"][label] = Dict("t" => t, "J" => [r["J"] for r in recs])
        end
        j == 1 && axislegend(ax; position = :lt)
    end

    # the wavefront as focus: dJ/dP_n against the peak shift times dJ/dfocus
    axf = Axis(fig[2, 3]; xlabel = "(dx_peak/dP₄)·∂J/∂focus", ylabel = "∂J/∂P₄", title = "P₄ through the vacuum peak alone (line: y = x)")
    side["focus"] = Dict{String,Any}()
    println(io, "The wavefront as focus: J's derivative in P_n against (dx_peak/dP_n)·∂J/∂focus, which it would equal if the mode acted only through the vacuum peak's position x_peak.\n")
    println(io, "| points | J | mode | samples | median abs(dx_peak/dP_n) | Σ(actual − predicted)²/Σ actual² | correlation | median actual/predicted |")
    println(io, "|---|---|---|---|---|---|---|---|")
    for (s, (label, recs)) in enumerate(sets[1:2])
        pg = [peak_gradient(r["free"]) for r in recs]
        side["focus"][label] = Dict{String,Any}("xpeak" => [q.xpeak for q in pg], "ypeak" => [q.ypeak for q in pg], "dpeak" => [q.gradient for q in pg])
        for (mode, mname) in ((3, "P₄"), (2, "P₃"))
            sh = [focus_share(r["gradient"], q.gradient; mode) for (r, q) in zip(recs, pg)]
            a, pr = [v.actual for v in sh], [v.predicted for v in sh]
            mode == 3 && scatter!(axf, pr, a; color = (colors[s], 0.7), markersize = 7, label)
            side["focus"][label][mname] = Dict("actual" => a, "predicted" => pr)
            # the samples split by J: where little is trapped and near the optima the mode acts differently
            for (jl, keep) in (("all", J -> true), ("< 0.05", J -> 0 < J < 0.05), ("≥ 0.15", J -> J >= 0.15))
                sel = [keep(r["J"]) for r in recs]
                count(sel) < 2 && continue
                as, ps = a[sel], pr[sel]
                r2 = sum(abs2, as .- ps) / sum(abs2, as)
                cr = sum((as .- mean(as)) .* (ps .- mean(ps))) / sqrt(sum(abs2, as .- mean(as)) * sum(abs2, ps .- mean(ps)))
                ratios = sort([x / y for (x, y) in zip(as, ps) if y != 0])
                dp = sort([abs(q.gradient[mode]) for (q, k) in zip(pg, sel) if k])
                println(io, "| $label | $jl | $mname | $(count(sel)) | $(pfmt(dp[cld(length(dp), 2)]; d = 3)) | $(pfmt(r2; d = 3)) | $(pfmt(cr; d = 3)) | ",
                        "$(isempty(ratios) ? "–" : pfmt(ratios[cld(length(ratios), 2)]; d = 3)) |")
            end
        end
    end
    # the first active direction of ln J against the direction in u that moves the vacuum peak
    println(io, "\nThe angle between the first active direction W₁ and the direction ∇ᵤx_peak that moves the vacuum peak (degrees; the median over the samples' ∇ᵤx_peak, and at the unaberrated pulse):\n")
    println(io, "| points | of | samples | median angle | at the unaberrated pulse |")
    println(io, "|---|---|---|---|---|")
    peak_angle(w, x) = (d = unit_gradient(peak_gradient(x).gradient); acosd(min(1.0, abs(dot(w, d)) / norm(d))))
    for (label, recs) in [sets[1:2]; ("optimizer points with J ≥ 0.15", filter(r -> r["J"] >= 0.15, paths))], lg in (false, true)
        G = gradient_matrix(recs; log = lg)[1]
        w = active_subspace(G).W[:, 1]
        an = sort([peak_angle(w, r["free"]) for r in recs])
        println(io, "| $label | $(lg ? "ln J" : "J") | $(size(G, 1)) | $(pfmt(an[cld(length(an), 2)]; d = 3)) | $(pfmt(peak_angle(w, collect(PCASE.x0)); d = 3)) |")
    end
    lim = maximum(abs, vcat((side["focus"][l]["P₄"]["actual"] for l in keys(side["focus"]))...))
    lines!(axf, [-lim, lim], [-lim, lim]; color = :black, linestyle = :dot)
    save_plot(out, "screen_subspace", fig, side)

    # the optima's vacuum peaks
    results = load_results(optdir)
    starts = sort(collect(keys(results)); by = n -> parse(Int, n[2:end]))
    allp = pulse_points(optdir)
    println(io, "\nAt the named points (WP-087's records), the vacuum peak and J's derivatives in the modes against the peak's prediction (per wave):\n")
    println(io, "| point | mode | x_peak | dx_peak/dP_n | ∂J/∂P_n | (dx_peak/dP_n)·∂J/∂focus |")
    println(io, "|---|---|---|---|---|---|")
    for n in ["reference"; starts]
        x = n == "reference" ? collect(PCASE.x0) : collect(Float64, results[n]["free"])
        r = allp[point_key(x)]
        q = peak_gradient(x)
        for (mode, mname) in ((3, "P₄"), (2, "P₃"))
            f = focus_share(r["gradient"], q.gradient; mode)
            println(io, "| $n | $mname | $(pfmt(q.xpeak; d = 4)) | $(pfmt(q.gradient[mode]; d = 3)) | $(pfmt(f.actual; d = 3)) | $(pfmt(f.predicted; d = 3)) |")
        end
    end
    println(io)

    # the carrier phase
    recs = phase_records(phdir)
    pm = TOML.parsefile(joinpath(phdir, "manifest.toml"))["parameters"]
    nphase = pm["phases"]
    pnames = ["reference"; starts]
    sums = Dict(n => phase_summary(recs, n, nphase) for n in pnames)
    ref = sums["reference"]
    stored = pulse_points(optdir)
    fig2 = Figure(; size = (1500, 460))
    ax1 = Axis(fig2[1, 1]; xlabel = "carrier phase φ (rad)", ylabel = "J", title = "J over the carrier phase (curves: trigonometric interpolant)")
    ax2 = Axis(fig2[1, 2]; xlabel = "carrier phase φ (rad)", ylabel = "J / mean_φ J(reference)", title = "gain over the unaberrated pulse's phase mean")
    ax3 = Axis(fig2[1, 3]; xlabel = "carrier phase φ (rad)", ylabel = "dark-current weight", title = "dark current over the carrier phase (not in J)")
    ψ = range(0, 2π; length = 241)
    side2 = Dict{String,Any}("phases" => phase_grid(nphase), "points" => Dict{String,Any}())
    println(io, "Carrier phase, $nphase phases 2πk/$nphase, Float$(pm["float"]) at ppl $(pm["ppl"]), ny $(pm["ny"]), $(pm["backend"]):\n")
    println(io, "| point | x | J(φ = 0) | WP-087's J | mean_φ J | min_φ J | max_φ J | mean / reference mean | min / reference max | dark-current weight over φ |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|")
    for (k, n) in enumerate(pnames)
        s = sums[n]
        x = n == "reference" ? collect(PCASE.x0) : collect(Float64, results[n]["free"])
        c = n == "reference" ? :black : colors[mod1(k - 1, length(colors))]
        scatter!(ax1, s.φ, s.J; color = c, label = n)
        lines!(ax1, collect(ψ), trig_interp(s.J, ψ); color = c)
        scatter!(ax2, s.φ, s.J ./ ref.mean; color = c)
        pg = [projected_gradient(x, g) for g in s.gradient]
        scatterlines!(ax3, s.φ, s.dark; color = c)
        side2["points"][n] = Dict{String,Any}("x" => x, "J" => s.J, "dJdphi" => s.dJ, "dinterp" => s.dinterp, "gradient" => s.gradient, "projected" => pg, "dark_weight" => s.dark)
        st = get(stored, point_key(x), nothing)
        println(io, "| $n | $(fmtv(x; d = 4)) | $(pfmt(s.J[1])) | $(st === nothing ? "–" : pfmt(st["J"])) | $(pfmt(s.mean)) | $(pfmt(s.min)) | $(pfmt(s.max)) | ",
                "$(pfmt(s.mean / ref.mean; d = 3)) | $(pfmt(s.min / ref.max; d = 3)) | $(pfmt(minimum(s.dark); d = 2)) to $(pfmt(maximum(s.dark); d = 2)) |")
    end
    axislegend(ax1; position = :lt)
    save_plot(out, "screen_phase", fig2, side2)
    # the mirror: at P₃ = 0 J has the period π in φ
    if iseven(nphase)
        h = nphase ÷ 2
        println(io, "\nMirror check at the reference (P₃ = 0, so J(φ + π) = J(φ)): largest |J(φ_k + π) − J(φ_k)|/J(φ_k) over k = $(pfmt(maximum(abs(ref.J[k + h] - ref.J[k]) / ref.J[k] for k in 1:h); d = 2)).")
    end
    println(io, "\nMedian seconds per phase run: $(pfmt(sort([r["seconds"] for r in values(recs)])[cld(length(recs), 2)]; d = 3)); per Sobol run: $(pfmt(sort([r["seconds"] for r in sob])[cld(length(sob), 2)]; d = 3)).")
    write(joinpath(out, "tables.md"), String(take!(io)))
    println("report written to $out")
end
