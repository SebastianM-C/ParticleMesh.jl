# The workload of the hardware-counter study (WP-091): one case of the trapped-beam optimization
# on CUDA, run unprofiled to a step inside its run, then a few steps timed, then a few steps
# inside GPUDiagnostics' profiling window (`hw_counter_window`), which an Nsight Compute started
# with `profile_from_start = false` profiles and nothing else does. `study.jl` starts it under ncu;
# without ncu it is a plain run that prints its timing.
#
#   julia +1.13 --project=scripts scripts/counters/workload.jl <case> <eltype> <out.toml> [key=value ...]
#
# <case>    2d: WP-068's case (`trapped2d_case.jl`) at λ₀/32, Δy = π/8, the compensated gather;
#           3d: WP-084's case (`trapped3d_case.jl`) at λ₀/16, Δy = Δz = π/4, its GPU defaults.
# <eltype>  f32 (Float32) or dual4 (Dual{Float32,4}: duals in the four free directions, as the
#           optimization's gradient runs).
# keys      at = the window's first step as a fraction of the run's steps (default 0.6), steps =
#           steps in the window (2), tsteps = timed steps before it (20), ppl, ny (2D), nt (3D),
#           point = born (WP-068's born-only optimum, default) or base (TCASE.x0); mode = profile
#           (default: the window for ncu) or analyse (no window: the window's steps run inside
#           GPUDiagnostics' `compiled_kernels` with launch records, and `memory_view.jl` writes
#           `memory.json` next to <out.toml> from them and from the cell's `traffic` collection)
#           or timeline (no window and no profiler: at `points` windows spread over the run, default
#           10, at the middles of its tenths, `tsteps` steps (default 5) are timed and the next `steps`
#           (default 3) run inside GPUDiagnostics' `kernel_times`; `timeline.json` next to <out.toml>
#           gets each window's step, particles alive per species, step time and kernel times).
#
# The window starts after the timed steps. <out.toml> gets the case, the steps, the seconds per
# step of the timed steps and the device's name.
#
# With PM_GPU_HOLD set (a driver started outside the machine's GPU queue, `scripts/gpu-queue.sh`),
# the workload first compiles on a small case without holding the GPU, then runs the cell inside
# its GPU turn (`with_turn`); a timeout around it counts the wait for the turn too.
include(joinpath(@__DIR__, "..", "optim", "trapped3d_case.jl"))
using CUDA
using GPUDiagnostics: hw_counter_window, compiled_kernels, kernel_times
include(joinpath(@__DIR__, "memory_view.jl"))
include(joinpath(@__DIR__, "..", "..", "lib", "ParticleMeshCore", "test", "gpu_switch.jl"))
using ForwardDiff: ForwardDiff
using TOML

# `PM_COUNTERS_BACKEND=cpu` runs the same steps on the CPU without the window, to check the script.
const ON_CPU = get(ENV, "PM_COUNTERS_BACKEND", "cuda") == "cpu"
const BE = ON_CPU ? CPU() : CUDABackend()

const POINTS = (born = (7.762, 7.348, 110.0, 0.1), base = (TCASE.x0[1], TCASE.x0[2], TCASE.x0[3], TCASE.x0[5]))

"The key=value arguments after the first three as a Dict of strings."
parse_keys(args) = Dict(String(first(split(a, "="; limit = 2))) => String(last(split(a, "="; limit = 2))) for a in args)

"The four free parameters in the element type: plain Float32, or Float32 duals in the four free directions."
function free_args(point, eltype)
    eltype == "f32" && return Float32.(point)
    eltype == "dual4" && return ntuple(k -> ForwardDiff.Dual{Nothing}(Float32(point[k]), ntuple(j -> Float32(j == k), 4)), 4)
    error("workload.jl: the element type is f32 or dual4, got $eltype")
end

"The state at its start, its parameters and the problem of the case."
function case_start(case, eltype, keys)
    free = free_args(getfield(POINTS, Symbol(get(keys, "point", "born"))), eltype)
    if case == "2d"
        ppl = parse(Int, get(keys, "ppl", "32"))
        ny = parse(Int, get(keys, "ny", "2"))
        x = trapped_point(free)
        prob = trapped_problem(x...; energy = Float32(budget()), ppl, ny, float = Float32)
        return start_of(prob; ppl, ny, backend = BE, gather = CompensatedGather())
    elseif case == "3d"
        ppl = parse(Int, get(keys, "ppl", "16"))
        nt = parse(Int, get(keys, "nt", "1"))
        return trapped3d_start(free; backend = BE, ppl, nt)
    end
    error("workload.jl: the case is 2d or 3d, got $case")
end

"""
The keys of the small case on which a cell compiles before its GPU turn: the same case, element
type and point at a coarser resolution (2D: `ppl=16 ny=1`, half the cells in each direction, as
`study.jl`'s probe; 3D: `ppl=8`), so that its kernels have the cell's types.
"""
small_keys(case, keys) = merge(keys, case == "2d" ? Dict("ppl" => "16", "ny" => "1") : Dict("ppl" => "8"))

"""
    with_turn(warm, cell) -> (cell's result, seconds of the warm-up or `nothing`)

`cell()` inside the machine's GPU turn (`gpu_turn`, taken through PM_GPU_HOLD), after `warm()` has
compiled the kernels on the small case without the turn, so that a driver started outside the
queue does not hold the card while it compiles. Without PM_GPU_HOLD (a job of the queue, which
holds the card already, or a machine without a queue) `cell()` runs at once and nothing is warmed.
"""
function with_turn(warm, cell)
    isempty(get(ENV, "PM_GPU_HOLD", "")) && return cell(), nothing
    t = @elapsed warm()
    GC.gc(true)
    ON_CPU || CUDACore.reclaim()
    println("warm-up on the small case: ", round(t; digits = 1), " s; now waiting for the GPU turn"); flush(stdout)
    return gpu_turn(cell), t
end

"The small case of `small_keys`, run to the cell's window and through it: compiles what the cell's steps launch."
function warm_up(case, eltype, keys)
    st, p, prob = case_start(case, eltype, small_keys(case, keys))
    k0 = max(1, round(Int, parse(Float64, get(keys, "at", "0.6")) * prob.nsteps))
    run!(st, p, min(prob.nsteps, k0 + parse(Int, get(keys, "steps", "2"))))
    KernelAbstractions.synchronize(BE)
    return nothing
end

"Particles alive in each species, the ionization electrons last."
alive_per_species(st) = [count(==(ALIVE), Array(s.status)) for s in (st.species..., ionization_electrons(st))]

"""
The timeline mode: from the start of the run, at `points` windows centred in equal parts of it,
`tsteps` steps timed and then `steps` steps inside `kernel_times`; returns the windows' records.
"""
function timeline(st, p, prob, keys)
    npts = parse(Int, get(keys, "points", "10"))
    steps = parse(Int, get(keys, "steps", "3"))
    tsteps = parse(Int, get(keys, "tsteps", "5"))
    sync() = KernelAbstractions.synchronize(BE)
    done = 0
    pts = Dict{String,Any}[]
    for j in 1:npts
        k0 = max(done + 1, round(Int, (j - 0.5) / npts * prob.nsteps))
        k0 + tsteps + steps - 1 <= prob.nsteps || break
        k0 > done + 1 && run!(st, p, k0 - 1 - done; first = done + 1)
        sync()
        t = @elapsed (run!(st, p, tsteps; first = k0); sync())
        kw = k0 + tsteps
        kt = ON_CPU ? nothing : kernel_times(BE) do
            run!(st, p, steps; first = kw)
        end
        ON_CPU && run!(st, p, steps; first = kw)
        done = kw + steps - 1
        d = Dict{String,Any}("first_step" => kw, "steps" => steps, "fraction" => kw / prob.nsteps, "seconds_per_step" => t / tsteps,
                             "alive" => alive_per_species(st))
        kt === nothing || (d["kernel_times"] = times_per_step(kt, steps))
        push!(pts, d)
        println("workload.jl timeline: step ", kw, " of ", prob.nsteps, ": ", round(1e3 * t / tsteps; digits = 3), " ms per step, kernels busy ",
                kt === nothing || kt.busy_s === missing ? "-" : round(1e3 * kt.busy_s / steps; digits = 3), " ms per step, alive ", d["alive"])
    end
    return pts
end

function main(args)
    length(args) >= 3 || error("usage: workload.jl <case> <eltype> <out.toml> [key=value ...]")
    case, eltype, out = args[1], args[2], args[3]
    keys = parse_keys(args[4:end])
    info, t_warm = with_turn(() -> warm_up(case, eltype, keys), () -> run_cell(case, eltype, out, keys))
    t_warm === nothing || (info["warm_up_seconds"] = t_warm; open(io -> TOML.print(io, info), out, "w"))
    return info
end

"The cell's run: the timeline, or the run to the window, the timed steps and the window; writes <out.toml>."
function run_cell(case, eltype, out, keys)
    st, p, prob = case_start(case, eltype, keys)
    if get(keys, "mode", "profile") == "timeline"
        pts = timeline(st, p, prob, keys)
        info = Dict{String,Any}("case" => case, "eltype" => eltype, "mode" => "timeline", "nsteps" => prob.nsteps, "points" => length(pts),
                                "cells" => collect(st.grid.n), "gpu" => ON_CPU ? "none" : CUDA.name(CUDA.device()), "keys" => keys)
        mkpath(dirname(abspath(out)))
        open(io -> JSON.print(io, merge(info, Dict("windows" => pts)), 1), joinpath(dirname(abspath(out)), "timeline.json"), "w")
        open(io -> TOML.print(io, info), out, "w")
        return info
    end
    at = parse(Float64, get(keys, "at", "0.6"))
    steps = parse(Int, get(keys, "steps", "2"))
    tsteps = parse(Int, get(keys, "tsteps", "20"))
    k0 = max(1, round(Int, at * prob.nsteps))
    k0 + tsteps + steps - 1 <= prob.nsteps || error("workload.jl: the window ends after the run's $(prob.nsteps) steps")
    run!(st, p, k0 - 1)
    KernelAbstractions.synchronize(BE)
    t = @elapsed begin
        run!(st, p, tsteps; first = k0)
        KernelAbstractions.synchronize(BE)
    end
    kw = k0 + tsteps
    analyse = get(keys, "mode", "profile") == "analyse"
    if ON_CPU
        run!(st, p, steps; first = kw)
    elseif analyse
        cks = compiled_kernels(BE; launches = true) do
            run!(st, p, steps; first = kw)
        end
        memory_view(cks, BE; dir = dirname(abspath(out)), meta = Dict{String,Any}("case" => case, "eltype" => eltype, "window_first_step" => kw,
                                                                                  "window_steps" => steps, "seconds_per_step" => t / tsteps))
    else
        hw_counter_window(BE) do
            run!(st, p, steps; first = kw)
        end
    end
    ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot")
    alive = sum(s -> count(==(ALIVE), Array(s.status)), (st.species..., ionization_electrons(st)))
    info = Dict{String,Any}("case" => case, "eltype" => eltype, "nsteps" => prob.nsteps, "first_timed_step" => k0, "timed_steps" => tsteps,
                            "seconds_per_step" => t / tsteps, "window_first_step" => kw, "window_steps" => steps,
                            "cells" => collect(st.grid.n), "particles_alive" => alive, "gpu" => ON_CPU ? "none" : CUDA.name(CUDA.device()),
                            "keys" => keys)
    mkpath(dirname(abspath(out)))
    open(io -> TOML.print(io, info), out, "w")
    println("workload.jl: ", case, " ", eltype, ": ", round(1e3 * t / tsteps; digits = 3), " ms per step at step ", k0, " of ", prob.nsteps,
            "; window at steps ", kw, " to ", kw + steps - 1)
    return info
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
