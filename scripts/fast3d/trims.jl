# Whole runs of the 3D pulse-shape case (WP-087): their time and J without the vacuum's particles
# (WP-120), with the case's trims (WP-121) and in half the box with a mirror plane (WP-125).
#
#   julia +1.13 --project=scripts scripts/fast3d/trims.jl run <cpu|cuda> <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/trims.jl table <run dir>...
#
# At each of `POINTS` (the base pulse, the corners of the optimizer's chirp box and WP-087's
# optimum of the 2D pilot carried over), the case as its file has it (`trimmed`), in the window of
# 14 λ₀ with the pulse 54 after t = 0 as before WP-121 (`untrimmed`), and with one trim at a time
# (`early`, `short`), and as its file has it in half the box (`mirror`). With `partials=4` the first point again with duals of four parameters. Every
# setting runs once before the clock runs. The time is the steps' alone, the device synchronized
# at both ends. For the time with the vacuum's particles, run this file with the project and the
# packages of a checkout of 7a9d6d6d (`--project=<checkout>/scripts`, `variants=file`): there the
# case's file is the untrimmed one.
#
# Keys (defaults): variants=trimmed,untrimmed,early,short partials=4 ppl=16. Outputs: result.toml
# and the manifest in the run directory.

using ParticleMesh, ParticleMeshElectromagnetic, KernelAbstractions
using ForwardDiff: ForwardDiff, Dual, partials, value
using TOML
using RunManifests: write_manifest, file_hash
using Wakefields: PCASE3, pulse3_start, trapped_energy3
const PMC = ParticleMesh.ParticleMeshCore
const REPO = dirname(dirname(Base.active_project()))
length(ARGS) >= 2 && ARGS[1] == "run" && ARGS[2] == "cuda" && @eval using CUDACore: CUDACore, CUDABackend

struct TrimTag end
point(focus, gdd, tod; z12 = 0.0) = [focus; [j == 12 ? z12 : 0.0 for j in PCASE3.modes]; gdd; tod]
const POINTS = ("base" => point(80.0, 0.0, 0.0), "gdd12-tod-30" => point(80.0, 12.0, -30.0), "gdd-12-tod-30" => point(80.0, -12.0, -30.0),
                "gdd12-tod30" => point(80.0, 12.0, 30.0), "focus110-chirped" => point(110.0, 10.48, -30.0; z12 = -0.05))
const VARIANTS = Dict("file" => (;), "trimmed" => (;), "untrimmed" => (; wait = 30.0, length_wavelengths = 14), "early" => (; length_wavelengths = 14),
                      "short" => (; wait = 30.0), "mirror" => (; mirror = true))

scalars(x::AbstractFloat) = [Float64(x)]
scalars(x::Dual) = Float64[value(x), partials(x)...]

"One run of the case at `x`: the seconds of its steps, its J, its steps, the memory its arrays take on the device (0 on the CPU), and the plasma's electrons alive at the start and the end."
function timed_run(x, be; ppl, kw...)
    used() = be isa CPU ? 0 : (KernelAbstractions.synchronize(be); Int(CUDACore.used_memory()))
    before = used()
    st, p, prob = pulse3_start(x; backend = be, ppl, float = Float32, kw...)
    GC.gc(true)
    bytes = used() - before
    alive0 = count(==(PMC.ALIVE), st.species[1].status)
    KernelAbstractions.synchronize(be)
    t0 = time_ns()
    run!(st, p, prob.nsteps; observer = nothing)
    KernelAbstractions.synchronize(be)
    seconds = (time_ns() - t0) / 1e9
    r = Dict{String,Any}("seconds" => seconds, "bytes" => bytes, "steps" => prob.nsteps, "J" => scalars(trapped_energy3(st)),
                         "alive" => [alive0, count(==(PMC.ALIVE), st.species[1].status)], "capacity" => PMC.capacity(st.species[1]), "cells" => collect(prob.cells))
    st = p = nothing
    GC.gc(true)
    be isa CPU || CUDACore.reclaim()
    return r
end

function run_case(backend_name, dir, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    ppl, P = parse(Int, get(kv, "ppl", "16")), parse(Int, get(kv, "partials", "4"))
    variants = split(get(kv, "variants", "trimmed,untrimmed,early,short"), ',')
    all(v -> haskey(VARIANTS, v), variants) || error("the variants are $(join(sort(collect(keys(VARIANTS))), ", "))")
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    res = Dict{String,Any}("ppl" => ppl, "gpu" => gpu)
    mkpath(dir)
    plain = [(name, Float32.(x)) for (name, x) in POINTS]
    # the focus, z12, the GDD and the TOD carry the partials
    seeds = P == 0 ? Int[] : [1, 1 + findfirst(==(12), PCASE3.modes), length(PCASE3.x0) - 1, length(PCASE3.x0)][1:P]
    duals = [("$name-dual$P", [Dual{TrimTag}(Float32(v), ntuple(j -> Float32(seeds[j] == i), P)...) for (i, v) in enumerate(x)]) for (name, x) in POINTS[1:(P > 0)]]
    for v in variants, group in (plain, duals)
        isempty(group) || timed_run(group[1][2], be; ppl, VARIANTS[v]...)       # compiles
        for (name, x) in group
            r = timed_run(x, be; ppl, VARIANTS[v]...)
            get!(res, name, Dict{String,Any}())[v] = r
            println("trims.jl: $name $v: ", round(r["seconds"]; digits = 2), " s over ", r["steps"], " steps, J ", r["J"], ", alive ", r["alive"])
            flush(stdout)
            open(io -> TOML.print(io, res; sorted = true), joinpath(dir, "result.toml"), "w")
        end
    end
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => basename(normpath(dir)), "generator" => "scripts/fast3d/trims.jl", "work_package" => "WP-121",
        "args" => join(ARGS, ' '), "backend" => backend_name, "gpu" => gpu, "float" => "Float32",
        "outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(dir, "result.toml")))))
    return res
end

"One row per point and variant over the run directories: the time, its ratio to the first directory's first listed variant of the point (`file` where there is one) and J against that one's."
function table(dirs)
    runs = [TOML.parsefile(joinpath(d, "result.toml")) for d in dirs]
    println("| point | variant | steps | run, s | ms per step | times faster | J | J against the first |")
    println("|---|---|---|---|---|---|---|---|")
    order = ["file", "untrimmed", "early", "short", "trimmed", "mirror"]
    for name in unique(k for r in runs for k in sort(collect(keys(r))) if r[k] isa Dict)
        rows = [(v, r[name][v]) for r in runs if haskey(r, name) for v in order if haskey(r[name], v)]
        ref = rows[1][2]
        for (v, r) in rows
            println("| $name | $v | $(r["steps"]) | $(round(r["seconds"]; digits = 2)) | $(round(1e3 * r["seconds"] / r["steps"]; digits = 2)) | ",
                    "$(round(ref["seconds"] / r["seconds"]; digits = 2)) | $(r["J"][1]) | $(round(100 * (r["J"][1] / ref["J"][1] - 1); digits = 3)) % |")
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = isempty(ARGS) ? "" : ARGS[1]
    cmd == "run" ? run_case(ARGS[2], ARGS[3], Dict(String(a[1]) => String(a[2]) for a in (split(x, '='; limit = 2) for x in ARGS[4:end]))) :
    cmd == "table" ? table(ARGS[2:end]) : error("trims.jl: run or table")
end
