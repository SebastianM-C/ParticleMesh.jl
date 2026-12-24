# What the scripts share: the checkout's paths, the backend a command line names, run directories
# with a manifest (F3) and the figure saver. A script includes this file and files of its own
# directory; anything else it needs from another script belongs in a package under lib/ (WP-092).
using ParticleMesh
using KernelAbstractions
using CairoMakie
using JSON
using TOML
using Dates
using Statistics
using RunManifests
using RunManifests: backend_named, hardware
# CUDACore at the top level, before any function of a script runs: `backend_named("cuda")` and the
# backend's methods are then older than every call that uses them. It loads on a machine without
# a GPU too, where `backend_named("cuda")` refuses.
using CUDACore: CUDACore, CUDABackend
# AMDGPU only for a command line that names rocm, so that no other run loads it
any(a -> a in ("rocm", "backend=rocm"), ARGS) && @eval using AMDGPU

const REPO = normpath(joinpath(@__DIR__, ".."))
const CORE_TEST = joinpath(REPO, "lib", "ParticleMeshCore", "test")
const EM_TEST = joinpath(REPO, "lib", "ParticleMeshElectromagnetic", "test")

include(joinpath(@__DIR__, "plots.jl"))

"`RunManifests.run_dir` in this checkout: a new `scripts/runs/<prefix>-<name>-<timestamp>/` with its manifest."
run_dir(name, script; kw...) = RunManifests.run_dir(REPO, name, script; kw...)

cpu_model() = Sys.cpu_info()[1].model

"`key=value` options from `args` over `defaults`, each parsed to its default's type; an unknown key is an error."
function parse_options(args, defaults)
    opts = Dict{String,Any}(string(k) => v for (k, v) in pairs(defaults))
    rest = String[]
    for a in args
        m = match(r"^(\w+)=(.*)$", a)
        m === nothing && (push!(rest, a); continue)
        k, v = m[1], m[2]
        haskey(opts, k) || error("unknown option $k; the options are $(join(sort(collect(keys(opts))), ", "))")
        d = opts[k]
        opts[k] = d isa Integer ? parse(Int, v) : d isa AbstractFloat ? parse(Float64, v) : v
    end
    return opts, rest
end
