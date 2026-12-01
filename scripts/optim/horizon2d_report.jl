# WP-104: the report of a horizon2d.jl batch. Included by `horizon2d.jl report <out dir> <batch dir>`.
#
# Per configuration and direction, at every read time t: the dual's d J/d ln θ, the central
# differences at each step 2^-k, their relative difference, and the largest step whose difference
# is within `AGREE` of the dual at that step and at every smaller one (the scale below which the
# dual follows J's trend; `nothing` where no step agrees). From the dual run: the tangents of the
# electrons in the wake and of the fields against t, and an exponential rate fitted to the
# electrons' 90th percentile over t ≥ 150.

"The relative difference at which a central difference counts as agreeing with the dual."
const AGREE = 0.1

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
            # the largest step from which on every smaller one agrees
            scale = map(eachindex(t)) do i
                kstar = nothing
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
