# Shared plumbing of the WP-018 measurements (the engine at N = 2): run directories with a
# manifest (F3), PNG + JSON sidecar output, and a repeated timer. Used by n1_bits.jl and
# timing.jl.

using ParticleMesh
using KernelAbstractions
using CairoMakie
using JSON
using TOML
using Dates
using Statistics

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const CORE_TEST = joinpath(REPO, "lib", "ParticleMeshCore", "test")
const EM_TEST = joinpath(REPO, "lib", "ParticleMeshElectromagnetic", "test")

using RunManifests
using RunManifests: write_manifest, backend_named, hardware
# CUDACore at the top level, before any function of a script runs: `backend_named("cuda")` and the
# backend's methods are then older than every call that uses them. It loads on a machine without
# a GPU too, where `backend_named("cuda")` refuses.
using CUDACore: CUDACore, CUDABackend

"""
    run_dir(name, script; params, work_package, backend, extra, extra_inputs, prefix, dir) -> dir

Create `scripts/runs/<prefix>-<name>-<timestamp>/` (prefix `engine2d` by default) and write its
`manifest.toml` (F3, `RunManifests.write_manifest`): the commit and the hashes of the tracked
files that differ from it, the hardware of `backend` (a KernelAbstractions backend, the CPU by
default), the script (relative to the repository), the parameters and the work package, plus
`extra`; `extra_inputs` are files the run reads, hashed when git does not fix them. With `dir`,
the manifest goes into that directory instead (one named in advance, such as a request of
`scripts/cpu-box.sh`).
"""
function run_dir(name, script; params = Dict{String,Any}(), extra_inputs = String[], work_package = "WP-018",
                 backend = CPU(), extra = Dict{String,Any}(), prefix = "engine2d", dir = nothing)
    stamp = Dates.format(now(UTC), "yyyymmddTHHMMSS")
    dir = dir === nothing ? joinpath(REPO, "scripts", "runs", "$prefix-$name-$stamp") : abspath(dir)
    mkpath(dir)
    write_manifest(dir; root = REPO, backend, inputs = extra_inputs,
                   extra = merge(Dict{String,Any}("run_id" => basename(dir), "work_package" => work_package, "parameters" => params,
                                                  "script" => relpath(script, REPO)), extra))
    return dir
end

"Save `fig` as `<dir>/<name>.png` next to `<dir>/<name>.json` holding `sidecar` (the plotted numbers)."
function save_plot(dir, name, fig, sidecar)
    save(joinpath(dir, "$name.png"), fig; px_per_unit = 2)
    open(io -> JSON.print(io, sidecar, 2), joinpath(dir, "$name.json"), "w")
    return joinpath(dir, "$name.png")
end

"""
    timed(f; reps, inner) -> (; median, min, max, samples)

Seconds per call of `f()`: one warm-up call, then `reps` samples, each the mean over `inner`
calls. The machine is a shared cloud VM, so the spread (`min`, `max`) is reported with the median.
"""
function timed(f; reps = 7, inner = 5)
    f()
    samples = map(1:reps) do _
        t = @elapsed for _ in 1:inner
            f()
        end
        t / inner
    end
    return (; median = median(samples), min = minimum(samples), max = maximum(samples), samples)
end

cpu_model() = Sys.cpu_info()[1].model
