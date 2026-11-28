# The figures of report.jl (CairoMakie), each a PNG with its JSON sidecar; report.jl includes this
# file for `figures` only, so that its table and its test do not load the plotting stack.
using CairoMakie

"""
    figures(S, dir)

Two figures with their JSON sidecars: `grid.png`, J/J∞ − 1 of every solver and gather against the
cells per wavelength; `pushers.png`, J of each pusher against Boris and of each shape against the
quadratic one on the same grid.
"""
function figures(S, dir)
    mkpath(dir)
    R = rows(S)
    plotrows(pred) = [(l, Dict(string(k) => v for (k, v) in d)) for (l, u, d) in R if u == "%" && pred(l)]
    sets = [("grid", "J against the continuum estimate J∞, 2D", plotrows(l -> occursin("Δy", l))),
            ("pushers", "J against Boris and against the quadratic shape, 2D",
             plotrows(l -> occursin("against Boris", l) || occursin("against quadratic", l)))]
    for (name, title, rs) in sets
        isempty(rs) && continue
        fig = Figure(; size = (1000, 560))
        ax = Axis(fig[1, 1]; xscale = log10, xticks = (collect(COLUMNS), string.(COLUMNS)), title,
                  xlabel = "cells per laser wavelength along x", ylabel = "relative difference of J (%)")
        hlines!(ax, [0.0]; color = :gray, linewidth = 1)
        for (l, d) in rs
            ps = sort(parse.(Int, collect(keys(d))))
            scatterlines!(ax, Float64.(ps), [100 * d[string(p)] for p in ps]; label = l)
        end
        Legend(fig[1, 2], ax; framevisible = false, labelsize = 11)
        save(joinpath(dir, name * ".png"), fig)
        open(io -> JSON.print(io, Dict("title" => title, "x" => "cells per laser wavelength along x", "y" => "relative difference of J",
                                       "limits" => Dict(string(k) => v for (k, v) in pairs(limits(S))), "series" => Dict(rs)), 1),
             joinpath(dir, name * ".json"), "w")
        println("wrote ", joinpath(dir, name * ".png"))
    end
end
