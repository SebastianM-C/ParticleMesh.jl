# Shared plumbing of the 1D electromagnetic runs (WP-014): case loading, run directories with a
# manifest (F3), PNG + JSON sidecar output, host-side checks. Used by case.jl, timing.jl,
# gradient.jl and crosscode.jl, and by the 2D and 3D cross-code scripts.

using ParticleMesh
using ParticleMeshElectromagnetic
using KernelAbstractions
using CairoMakie
using JSON
using TOML
using Dates

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const EM_TEST = joinpath(REPO, "lib", "ParticleMeshElectromagnetic", "test")
const CASES = joinpath(REPO, "scripts", "crosscode", "cases")

using RunManifests
using RunManifests: write_manifest, backend_named, hardware
# CUDACore at the top level, before any function of a script runs: `backend_named("cuda")` and the
# backend's methods are then older than every call that uses them. It loads on a machine without
# a GPU too, where `backend_named("cuda")` refuses.
using CUDACore: CUDACore, CUDABackend
using LinearModes: Observables, Theory
using .Observables: damping_from_peaks, growth_from_window
using .Theory: landau_root, two_stream_cold_growth, landau_rate_relativistic, weibel_cold_growth, weibel_dispersion

load_case(name) = TOML.parsefile(joinpath(CASES, "$name.toml"))

"""
    run_dir(name, script, case_name; params, work_package = "WP-014", extra_inputs = String[], backend, extra, prefix = "em1d") -> dir

Create `scripts/runs/<prefix>-<name>-<timestamp>/` and write its `manifest.toml` (F3,
`RunManifests.write_manifest`): the commit and the hashes of the tracked files that differ from
it, the hardware of `backend` (a KernelAbstractions backend, the CPU by default), the script and
the case (relative to the repository; `case_name` may be `nothing`), the parameters and the
work package, plus `extra`; `extra_inputs` are files the run reads, hashed when git does not
fix them.
"""
function run_dir(name, script, case_name; params = Dict{String,Any}(), work_package = "WP-014", extra_inputs = String[],
                 backend = CPU(), extra = Dict{String,Any}(), prefix = "em1d")
    stamp = Dates.format(now(UTC), "yyyymmddTHHMMSS")
    dir = joinpath(REPO, "scripts", "runs", "$prefix-$name-$stamp")
    mkpath(dir)
    case = case_name === nothing ? String[] : [joinpath(CASES, "$case_name.toml")]
    write_manifest(dir; root = REPO, backend, inputs = [case; extra_inputs],
                   extra = merge(Dict{String,Any}("run_id" => basename(dir), "work_package" => work_package, "parameters" => params,
                                                  "script" => relpath(script, REPO),
                                                  "case" => case_name === nothing ? "none" : relpath(only(case), REPO)), extra))
    return dir
end

"Save `fig` as `<dir>/<name>.png` next to `<dir>/<name>.json` holding `sidecar` (the plotted scalars)."
function save_plot(dir, name, fig, sidecar)
    save(joinpath(dir, "$name.png"), fig; px_per_unit = 2)
    open(io -> JSON.print(io, sidecar, 2), joinpath(dir, "$name.json"), "w")
    return joinpath(dir, "$name.png")
end

"Discrete Gauss residual max|D⁻Ex − (ρ − mean ρ)| and its scale n·max|ρ| (host check, between steps)."
function gauss_check(st)
    (; grid, numerics) = st
    T = eltype(st.ρ)
    ρ = field(CPU(), T, grid)
    for (s, ws) in zip(st.species, st.ws)
        deposit!(numerics.mode, ρ, s, numerics.shape, RHO_STAGGER, grid, ws)
    end
    fold_guards!(ρ, grid)
    g, n, dx = guards(grid), ncells(grid), cellsize(grid)
    r = ρ[(g + 1):(g + n)]
    E = Array(st.fields.Ex)
    ρ̄ = sum(r) / n
    res = maximum(abs((E[g + j] - E[g + j - 1]) / dx - (r[j] - ρ̄)) for j in 1:n)
    return res, n * maximum(abs, r)
end

"Phase-space samples (x, u_component) of every alive particle of the state, every `stride`-th."
function phase_space(st, comp; stride = 1)
    xs, us = Float64[], Float64[]
    dx = cellsize(st.grid)
    for s in st.species
        alive = findall(==(0x01), Array(s.status))[1:stride:end]
        append!(xs, (Array(s.cell[1])[alive] .- 1 .+ Array(s.offset[1])[alive]) .* dx)
        append!(us, Array(s.u[comp])[alive])
    end
    return xs, us
end
