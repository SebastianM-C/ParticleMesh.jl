# The points of an optimization, each in a file of its own, and L-BFGS-B on them (WP-068).
#
# Every point the solver asks for, for its value or for its gradient, is one run that gives both:
# L-BFGS-B asks for the two separately at the same point (#440). A point with a record is not run
# again, so an optimization that was stopped replays its path from the records (L-BFGS-B is
# deterministic) and continues where it stopped.

"""
    BoxCoords(box)

The solver's coordinates over a box `(; lo, hi, scale)` in physical units: z = x ./ scale, with the
bounds `lo` and `hi` in z.
"""
struct BoxCoords
    lo::Vector{Float64}
    hi::Vector{Float64}
    scale::Vector{Float64}
end
BoxCoords(box) = BoxCoords(box.lo ./ box.scale, box.hi ./ box.scale, collect(Float64, box.scale))

"""
    free_of(coords, z) -> x

The physical parameters at the solver's coordinates `z`. Carries duals through. A coordinate type of
a case adds its method here and to [`z_of`](@ref), and has the bounds of z as `lo` and `hi`.
"""
free_of(c::BoxCoords, z) = collect(z) .* c.scale

"The solver's coordinates of the physical parameters `free`, the inverse of [`free_of`](@ref)."
z_of(c::BoxCoords, free) = collect(Float64, free) ./ c.scale

"The gradient in the solver's coordinates at `z` from `g`, the gradient in the physical parameters (the chain rule through [`free_of`](@ref))."
grad_z(c, z, g) = ForwardDiff.jacobian(u -> free_of(c, u), collect(Float64, z))' * collect(Float64, g)

"A point's name: the bits of its free parameters in hexadecimal."
point_key(free) = join((string(reinterpret(UInt64, Float64(v)); base = 16, pad = 16) for v in free), "-")

"""
    PointStore(dir; run)

The records of the points in `dir`, one JSON file per point named by the point's bits
([`point_key`](@ref)), read when the store is made, and `run(free) -> Dict` that makes a new one at
the parameters `free` (physical units). A record holds at least the objective `"J"` and its
gradient `"gradient"` in the parameters, both from one run of the case, or `nothing` there for a
search that asks for values only ([`BayesianEI`](@ref)); what else it holds is the case's. `made` counts the points this store ran. A store that only reads passes a `run` that throws.
"""
mutable struct PointStore
    dir::String
    run::Function
    records::Dict{String,Dict{String,Any}}
    made::Int
end
function PointStore(dir; run)
    mkpath(dir)
    records = Dict{String,Dict{String,Any}}()
    for f in readdir(dir)
        endswith(f, ".json") || continue
        r = JSON.parsefile(joinpath(dir, f))
        records[r["key"]] = r
    end
    return PointStore(dir, run, records, 0)
end

"Write `x` to the JSON file `path`, whole or not at all: a stopped process leaves no cut-off file under that name."
function write_json(path, x)
    text = sprint(JSON.print, x, 2)
    write(path * ".tmp", text)
    mv(path * ".tmp", path; force = true)
    return path
end

"The record of the point `free` in `store`, made (and written) if it has none. A run whose objective or gradient is not finite is an error, and leaves no record."
function record!(store::PointStore, free)
    k = point_key(free)
    haskey(store.records, k) && return store.records[k]
    r = store.run(collect(Float64, free))
    isfinite(r["J"]) && (r["gradient"] === nothing || all(isfinite, r["gradient"])) || error("the run at $(collect(free)) gave J = $(r["J"]) with the gradient $(r["gradient"])")
    r["key"] = k
    write_json(joinpath(store.dir, k * ".json"), r)
    store.records[k] = r
    store.made += 1
    return r
end

"""
    stored_objective(store, calls) -> J(free...)

The objective for [`case_problem`](@ref) from the store's records: J at the point, and for duals
J + Σ ∂J/∂x_i·(x_i − value(x_i)), the record's gradient carried by whatever duals the solver's
AD hands in. Each call appends to `calls` the point's key, its parameters, what was asked
(`value` or `gradient`) and whether the store had the record.
"""
function stored_objective(store::PointStore, calls::Vector)
    return function (x...)
        v = Float64[ForwardDiff.value(xi) for xi in x]
        had = haskey(store.records, point_key(v))
        r = record!(store, v)
        push!(calls, Dict{String,Any}("key" => r["key"], "free" => v, "asked" => eltype(x) <: ForwardDiff.Dual ? "gradient" : "value", "stored" => had))
        J = Float64(r["J"])
        eltype(x) <: ForwardDiff.Dual || return J
        g = Float64.(r["gradient"])
        return J + sum(g[i] * (x[i] - v[i]) for i in eachindex(g))
    end
end

"The largest component of the projected gradient in z at `z` (a component pushing out of the box at its bound counts zero): what L-BFGS-B's `pgtol` bounds, for a maximum."
function projected_gradient(gz, z, lb, ub)
    p = map(eachindex(gz)) do i
        (z[i] <= lb[i] && gz[i] < 0) || (z[i] >= ub[i] && gz[i] > 0) ? 0.0 : gz[i]
    end
    return maximum(abs, p)
end

"""
    optimize_start(store, start, dir; coords, maxiters, pgtol) -> Dict

L-BFGS-B over the bounds of `coords` in its coordinates z, from `start` (physical parameters),
with the store's objective and `pgtol` as the bound on the [`projected_gradient`](@ref). Writes
`dir/result.json` and returns it: the solution, the path (every point the solver reported), the
calls, and every number of the optimum's record that the result has no entry of its own for.
"""
function optimize_start(store::PointStore, start, dir; coords, maxiters::Integer, pgtol::Real)
    mkpath(dir)
    calls = Dict{String,Any}[]
    J = stored_objective(store, calls)
    prob = case_problem((z...) -> J(free_of(coords, collect(z))...), (lo = coords.lo, hi = coords.hi, scale = ones(length(coords.lo))), Tuple(z_of(coords, start)))
    rec = Record(prob, LBFGSB(); verbose = true)
    made = store.made
    t = @elapsed sol = solve(prob, LBFGSB(); callback = rec, maxiters, reltol = pgtol)
    Jopt = Float64(sol.objective)
    r = record!(store, free_of(coords, sol.u))
    out = Dict{String,Any}("start" => collect(Float64, start), "u" => collect(sol.u), "free" => free_of(coords, sol.u), "J" => Jopt,
                           "retcode" => string(sol.retcode), "iterations" => sol.stats.iterations, "fevals" => sol.stats.fevals,
                           "maxiters" => maxiters, "pgtol" => pgtol, "seconds" => t, "points_run" => store.made - made,
                           "key" => r["key"], "projected_gradient" => projected_gradient(grad_z(coords, sol.u, r["gradient"]), sol.u, prob.lb, prob.ub),
                           "path" => [Dict{String,Any}("z" => u, "J" => j, "seconds" => s, "key" => point_key(free_of(coords, u))) for (u, j, s) in zip(rec.u, rec.objective, rec.seconds)],
                           "calls" => calls)
    out = merge(filter(kv -> kv[2] isa Real, r), out)
    write_json(joinpath(dir, "result.json"), out)
    return out
end

"""
    optimize_starts(store, coords, reference, starts, dir; maxiters, pgtol) -> dir

[`optimize_start`](@ref) from every one of `starts` (name => physical parameters, in order) into
`dir/<name>/`, with one store for all of them. The point `reference` is run first: the stopping
tolerance is `pgtol` times the largest component of its gradient in z, so it does not depend on the
start. A start whose `result.json` exists is done and is not run again.
"""
function optimize_starts(store::PointStore, coords, reference, starts, dir; maxiters::Integer, pgtol::Real)
    ref = record!(store, reference)                 # as given: z and back could move its last bits, and so its key
    g = grad_z(coords, z_of(coords, reference), ref["gradient"])
    tol = pgtol * maximum(abs, g)
    println("reference point: J = $(ref["J"]) at $(collect(reference)), gradient in z $g, pgtol $tol"); flush(stdout)
    for (name, start) in pairs(starts)
        sdir = joinpath(dir, string(name))
        isfile(joinpath(sdir, "result.json")) && (println("start $name: done"); continue)
        println("start $name from $start"); flush(stdout)
        r = optimize_start(store, start, sdir; coords, maxiters, pgtol = tol)
        println("start $name: J = $(r["J"]) at $(r["free"]), $(r["retcode"]) after $(r["iterations"]) iterations, ",
                "$(r["points_run"]) points run in $(round(r["seconds"]; digits = 1)) s"); flush(stdout)
    end
    println("optimization done: $dir")
    return dir
end
