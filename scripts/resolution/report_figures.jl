# The figures of report.jl (CairoMakie), each a PNG with its JSON sidecar; report.jl includes this
# file for `figures` only, so that its table and its test do not load the plotting stack.
using CairoMakie

"""
A row's line: the colour of what it compares (the label before its first comma; each off-diagonal row of the
offdiag campaign, a fixed Δy finer than λ₀/8 or a smaller Courant number, a colour of its own), the dash of how
(the gather, the transverse cell).
"""
function rowstyle(label, keys)
    k = (occursin("Courant", label) || occursin("Δy = λ₀/16", label) || occursin("Δy = λ₀/32", label)) ? label : first(split(label, ","))
    k in keys || push!(keys, k)
    color = Makie.wong_colors()[mod1(findfirst(==(k), keys), 7)]
    linestyle = occursin("λ₀/8", label) ? :dashdot : occursin("Galerkin", label) ? :dot : occursin("grid's fields", label) ? :dash : :solid
    return (; color, linestyle)
end

"""
    figures(S, dir)

Two figures with their JSON sidecars: `grid.png`, J/J∞ − 1 of every solver and gather against the
cells per wavelength; `pushers.png`, J of each pusher against Boris with Yee (the M4 rows, one grid only, are in
the table) and of each shape against the quadratic one on the same grid, in two panels.
"""
function figures(S, dir)
    mkpath(dir)
    R = rows(S)
    plotrows(pred) = [(l, Dict(string(k) => v for (k, v) in d)) for (l, u, d) in R if u == "%" && pred(l)]
    sets = [("grid", [("J against the continuum estimate J∞, 2D", plotrows(l -> occursin("Δy", l)))]),
            ("pushers", [("J against Boris, 2D", plotrows(l -> occursin("against Boris", l) && !occursin("M4", l))),
                         ("J against the quadratic shape, 2D", plotrows(l -> occursin("against quadratic", l)))])]
    for (name, panels) in sets
        all(p -> isempty(p[2]), panels) && continue
        fig = Figure(; size = (1000, 480 * length(panels)))
        for (i, (title, rs)) in enumerate(panels)
            ax = Axis(fig[i, 1]; xscale = log10, xticks = (collect(COLUMNS), [string(p) for p in COLUMNS]), title,
                      xlabel = "cells per laser wavelength along x", ylabel = "relative difference of J (%)")
            hlines!(ax, [0.0]; color = :gray, linewidth = 1)
            keys_ = String[]
            for (l, d) in rs
                ps = sort(parse.(Int, collect(keys(d))))
                scatterlines!(ax, Float64.(ps), [100 * d[string(p)] for p in ps]; label = l, rowstyle(l, keys_)..., markercolor = rowstyle(l, keys_).color)
            end
            Legend(fig[i, 2], ax; framevisible = false, labelsize = 11)
        end
        save(joinpath(dir, name * ".png"), fig; px_per_unit = 2)
        series = Dict(l => d for (_, rs) in panels for (l, d) in rs)
        open(io -> JSON.print(io, Dict("title" => join(first.(panels), "; "), "x" => "cells per laser wavelength along x",
                                       "y" => "relative difference of J", "limits" => Dict(string(k) => v for (k, v) in pairs(limits(S))),
                                       "series" => series), 1),
             joinpath(dir, name * ".json"), "w")
        println("wrote ", joinpath(dir, name * ".png"))
    end
end
