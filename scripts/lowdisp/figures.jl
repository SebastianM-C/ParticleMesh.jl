# The figures of reports/wp-095-field-solver-dispersion.md (WP-095), each a CairoMakie PNG next to a
# JSON sidecar of the numbers it draws (F3), from the results that lowdisp.jl collects.
#
#   julia +1.13 --project=scripts scripts/lowdisp/figures.jl <results.json> <dir>
using CairoMakie, JSON
include(joinpath(@__DIR__, "lowdisp.jl"))
using .LowDisp

"""
    figures(res, dir)

The report's figures as CairoMakie PNGs, each with a JSON sidecar of the numbers it draws:
`vacuum_slip.png` (centroid against the λ₀/64 M4 run), `dispersion.png` (1 − v_g over resolution,
theory and measured), `j_convergence.png` (J over the converged J per solver), `regimes.png` (Yee's
error against the wake's physical deficit at low density).
"""
function figures(res, dir)
    CM = CairoMakie
    mkpath(dir)
    colors = Dict("Yee-yee" => :royalblue, "M4-yee" => :darkorange, "Lehe-yee" => :seagreen, "Lehe-0.92" => :purple, "Yee-0.5" => :lightskyblue, "M4-0.5" => :sandybrown)
    names = Dict(LowDisp.CONFIGS)
    ref = res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]
    # 1. vacuum slip
    fig = CM.Figure(size = (900, 360))
    side = Dict{String,Any}()
    for (j, c) in enumerate(("Yee-yee", "M4-yee"))
        ax = CM.Axis(fig[1, j]; title = names[c], xlabel = "t (1/ω₀)", ylabel = "centroid − λ₀/64 M4 (c/ω₀)")
        for g in LowDisp.GRIDS
            k = "lowdisp-vac-$g-$c"
            haskey(res["vacuum"], k) || continue
            v = res["vacuum"][k]
            sel = 60 .<= v["t"] .<= 290
            t = v["t"][sel]
            y = [v["centroid"][i] - LowDisp.interp(ref["t"], ref["centroid"], v["t"][i]) for i in findall(sel)]
            CM.lines!(ax, t, y; label = "λ₀/$(split(g[2:end], 'x')[1])")
            side["$c-$g"] = Dict("t" => t, "slip" => y)
        end
        CM.axislegend(ax; position = :lb)
    end
    save_fig(CM, fig, dir, "vacuum_slip", side, "Laser centroid on the axis in vacuum relative to the λ₀/64 M4 run, per solver and grid")
    # 2. dispersion: theory lines (the stencil's error against c at k = ω₀), measured points (the
    # centroid's slope against the λ₀/64 M4 run's, whose own error is below 10⁻⁶)
    fig = CM.Figure(size = (620, 460))
    ax = CM.Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "cells per λ₀", ylabel = "|1 − v_g| of the laser on the axis",
                 xticks = [16, 32, 64, 128])
    side = Dict{String,Any}()
    for (s, lab, col) in (("Yee", "yee", :royalblue), ("M4", "yee", :darkorange), ("Lehe", "yee", :seagreen), ("Lehe", "0.92", :purple))
        pts = filter(p -> p["dt"] == lab, res["theory"][s])
        x = [p["ppl"] for p in pts]
        y = [abs(p["one_minus_vg"]) for p in pts]
        CM.lines!(ax, x, max.(y, 1e-9); color = col, label = "$s, Δt $(lab == "yee" ? "as Yee" : "= 0.92Δx")")
        side["theory-$s-$lab"] = Dict("ppl" => x, "abs_one_minus_vg" => y)
        meas = sort([(parse(Int, split(v["grid"][2:end], 'x')[1]), abs(v["dv"]), v["dv_spread"]) for (k, v) in res["vacuum"]
                     if v["config"] == "$s-$lab" && k != "lowdisp-vac-r64x4-M4-yee"])
        if !isempty(meas)
            x, y, e = getindex.(meas, 1), getindex.(meas, 2), getindex.(meas, 3)
            CM.rangebars!(ax, x, max.(y .- e, 1e-8), y .+ e; color = col, whiskerwidth = 6)
            CM.scatter!(ax, x, max.(y, 1e-8); color = col, marker = :circle)
            side["measured-$s-$lab"] = Dict("ppl" => x, "abs_vref_minus_v" => y, "spread" => e)
        end
    end
    CM.Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false)
    save_fig(CM, fig, dir, "dispersion", side, "Laser group-velocity error on the axis: lines from each stencil's dispersion relation at k = ω₀ (against c), points the vacuum runs' centroid slopes over t = 150-290 against the λ₀/64 M4 run's (absolute values), bars the spread of that difference over the window's two halves")
    # 3. J convergence
    fig = CM.Figure(size = (900, 560))
    ax = CM.Axis(fig[1, 1]; xscale = log10, xlabel = "cells per λ₀", ylabel = "J / converged", xticks = [16, 32, 64, 96, 128])
    R = LowDisp.reference_J(res)
    side = Dict{String,Any}("converged_J" => R)
    for (c, name) in LowDisp.CONFIGS
        xs, ms, ss = Int[], Float64[], Float64[]
        for g in LowDisp.GRIDS
            rows = LowDisp.plasma_rows(res, c, g)
            isempty(rows) && continue
            m, s, _ = LowDisp.stat(rows, "J")
            push!(xs, parse(Int, split(g[2:end], 'x')[1])); push!(ms, m / R); push!(ss, s === nothing ? 0.0 : s / R)
        end
        CM.scatterlines!(ax, xs, ms; color = colors[c], label = "Smilei $name")
        CM.errorbars!(ax, xs, ms, 2 .* ss; color = colors[c])
        side["smilei-$c"] = Dict("ppl" => xs, "J_over_converged" => ms, "sd_over_converged" => ss)
    end
    pmref = res["pm"]["plain-r128x4"]["J"]
    for (gather, col) in (("plain", :gray40), ("compensated", :black))
        pts = sort([(parse(Int, split(p["grid"][2:end], 'x')[1]), p["J"] / pmref) for (_, p) in res["pm"] if p["gather"] == gather])
        isempty(pts) && continue
        CM.scatterlines!(ax, first.(pts), last.(pts); color = col, linestyle = :dash, label = "ParticleMesh Yee, $gather gather")
        side["pm-$gather"] = Dict("ppl" => first.(pts), "J_over_pm_r128" => last.(pts))
    end
    for (sv, gather, col, mk) in (("M4", "compensated", :red, :xcross), ("M4", "plain", :red, :circle))
        pts = sort([(parse(Int, split(p["grid"][2:end], 'x')[1]), p["J"] / pmref) for (_, p) in get(res, "pm_solver", Dict())
                    if p["solver"] == sv && p["gather"] == gather && p["float"] == "Float64"])
        isempty(pts) && continue
        CM.scatterlines!(ax, first.(pts), last.(pts); color = col, marker = mk, markersize = 12, linestyle = gather == "plain" ? :dash : :solid,
                         label = "ParticleMesh M4, $gather gather")
        side["pm-M4-$gather"] = Dict("ppl" => first.(pts), "J_over_pm_r128" => last.(pts))
    end
    CM.Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 4, framevisible = false)
    save_fig(CM, fig, dir, "j_convergence", side, "J over the converged J (mean of Smilei's λ₀/96 Yee and M4 runs), bars ±2 seed standard deviations where three or five seeds ran, the Δt = 0.5Δx runs single points at λ₀/32; ParticleMesh's grid campaign (GPU) and its CPU reruns with Yee and M4 over its own λ₀/128 plain-gather run")
    # 4. regimes
    fig = CM.Figure(size = (620, 420))
    ax = CM.Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "cells per λ₀", ylabel = "1 − v", xticks = [16, 32, 64, 128])
    side = Dict{String,Any}()
    for (label, col) in (("2D, Δy = 2Δx", :royalblue), ("2D, Δy = 8Δx", :teal), ("3D, Δy = Δz = 2Δx", :crimson))
        pts = res["regimes"][label]
        CM.lines!(ax, [p["ppl"] for p in pts], [p["yee"] for p in pts]; color = col, label = "Yee, $label")
        side[label] = Dict("ppl" => [p["ppl"] for p in pts], "yee" => [p["yee"] for p in pts])
    end
    pts = res["regimes"]["2D, Δy = 2Δx"]
    CM.lines!(ax, [p["ppl"] for p in pts], [abs(p["m4"]) for p in pts]; color = :darkorange, label = "M4, 2D, Δy = 2Δx (absolute)")
    side["m4-2D"] = Dict("ppl" => [p["ppl"] for p in pts], "abs_m4" => [abs(p["m4"]) for p in pts])
    for (n, lab) in ((0.0018, "n = 1.8·10⁻³ n_c"), (0.003, "n = 3·10⁻³ n_c"), (0.072, "n = 0.072 n_c (this case)"))
        CM.hlines!(ax, [n / 2]; color = :gray50, linestyle = :dot)
        CM.text!(ax, 13, n / 2; text = "wake n/2n_c, $lab", fontsize = 10, align = (:left, :bottom))
        side["wake-$n"] = n / 2
    end
    CM.axislegend(ax; position = :lb)
    save_fig(CM, fig, dir, "regimes", side, "Yee's laser group-velocity error on the axis (Δt = 0.95 of the Courant limit) against the wake's physical phase-velocity deficit n/2n_c")
    return nothing
end

function save_fig(CM, fig, dir, name, data, caption)
    CM.save(joinpath(dir, name * ".png"), fig; px_per_unit = 2)
    open(joinpath(dir, name * ".json"), "w") do io
        JSON.print(io, Dict("figure" => name * ".png", "caption" => caption, "data" => data), 1)
    end
end


if abspath(PROGRAM_FILE) == @__FILE__
    figures(JSON.parsefile(ARGS[1]), ARGS[2])
end
