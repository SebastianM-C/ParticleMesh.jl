# The figure of scripts/resolution/laws.jl (CairoMakie), a PNG with its JSON sidecar; laws.jl
# includes this file for `figures` only, so that its table and its test do not load the plotting stack.
using CairoMakie

"`laws.png` with its sidecar `laws.json`: the release ratios against a₀ (solid: the reference's piecewise rate, dashed: its smooth one; shaded: T-1361's range), and J of each law and gather against the grid."
function figures(S, dir)
    mkpath(dir)
    f = Figure(; size = (1100, 440))
    rel = S["release"]
    ax1 = Axis(f[1, 1]; xlabel = "peak a₀ of the vacuum pulse (τ = 6)", ylabel = "N⁵⁺ released over the MCTDHF reference's",
               title = "N⁵⁺ → N⁶⁺ on the pulse's axis (dashed: smooth reference)")
    hlines!(ax1, [1.0]; color = :gray, linewidth = 1)
    for (i, (k, name)) in enumerate((("adk", "ADK, FBPIC's conventions"), ("tong_lin", "Tong–Lin"), ("fit_without_factor", "fit's rate, no factor")))
        scatterlines!(ax1, Float64.(rel["a0"]), Float64.(rel[k]); label = name, color = Makie.wong_colors()[i])
        lines!(ax1, Float64.(rel["a0"]), Float64.(rel[k * "_smooth"]); color = Makie.wong_colors()[i], linestyle = :dash)
    end
    vspan!(ax1, [1.7], [2.2]; color = (:gray, 0.12))
    axislegend(ax1; position = :rc, framevisible = false, labelsize = 11)
    ax2 = Axis(f[1, 2]; xscale = log10, xticks = ([16, 32, 48, 64], ["16", "32", "48", "64"]), xlabel = "cells per laser wavelength along x (Δy = 2Δx)",
               ylabel = "J", title = "the trapped-beam objective by law and gather")
    for (i, (law, name)) in enumerate(LAW_NAMES), (gather, ls) in (("plain", :dash), ("compensated", :solid))
        pts = [(p, S["runs"]["$law/$gather/$p"]["J"]) for (p, _) in LAW_GRIDS if haskey(S["runs"], "$law/$gather/$p")]
        isempty(pts) && continue
        scatterlines!(ax2, Float64.(first.(pts)), Float64.(last.(pts)); color = Makie.wong_colors()[i], linestyle = ls,
                      label = "$name, " * (gather == "plain" ? "grid's fields" : "compensated"))
    end
    Legend(f[1, 3], ax2; framevisible = false, labelsize = 10)
    save(joinpath(dir, "laws.png"), f; px_per_unit = 2)
    open(io -> JSON.print(io, Dict("title" => "N⁵⁺ release over the MCTDHF reference's; J of the trapped-beam case by law and gather",
                                   "release" => S["release"],
                                   "J" => Dict(k => v["J"] for (k, v) in S["runs"])), 1), joinpath(dir, "laws.json"), "w")
    println("wrote ", joinpath(dir, "laws.png"))
end

