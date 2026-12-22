# How every script saves a figure (F3): a CairoMakie PNG next to a JSON sidecar with its numbers.
# `common.jl` includes this file; an analysis that needs no backend and no run directory includes it alone.
using CairoMakie: CairoMakie, save
using JSON: JSON

"""
    save_plot(dir, name, fig, sidecar) -> path of the PNG

Save `fig` as `<dir>/<name>.png` (two pixels per unit) next to `<dir>/<name>.json`, which holds
`sidecar`, the plotted numbers. Makes `dir` if there is none.
"""
function save_plot(dir, name, fig, sidecar)
    mkpath(dir)
    path = joinpath(dir, "$name.png")
    save(path, fig; px_per_unit = 2)
    open(io -> JSON.print(io, sidecar, 2), joinpath(dir, "$name.json"), "w")
    return path
end
