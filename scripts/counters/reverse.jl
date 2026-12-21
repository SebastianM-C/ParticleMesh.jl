# The reverse-mode workload of the hardware-counter study: Enzyme's reverse pass of a few steps of
# the trapped-beam case on CUDA, inside GPUDiagnostics' profiling window, the forward study's
# companion (`workload.jl`). The state is the forward study's Float32 state at the window's step;
# the differentiated function is the steps from there, then J's summands per particle slot of both
# electron species (seeded with ones), as in `scripts/enzyme/trapped.jl`'s `steps_J!`, with the
# state `Duplicated` and the parameters in a `Ref`, as the optimization's checkpointed gradient
# differentiates each step (`StepBody`). Inside the window run both the augmented forward kernels and
# the reverse kernels of those steps.
#
#   PM_BACKEND=cuda PM_COUNTERS_BACKEND=cuda \
#     JULIA_LOAD_PATH=@:<repo>:<repo>/lib/Wakefields:<repo>/scripts:@stdlib \
#     julia +1.13 --project=lib/ParticleMeshElectromagnetic/test scripts/counters/reverse.jl <case> <out.toml> [key=value ...]
#
# The electromagnetic test environment carries Enzyme and CUDA; the root project, lib/Wakefields
# and scripts/ (for GPUDiagnostics) are stacked behind it. `common.jl` of scripts/enzyme sets the
# options of the KernelAbstractions fork's reverse rule (`ka_reverse_rule.jl`) and takes them,
# `overwritten=`, `kaconst=`, `tape=` and `sync=`, out of the arguments; PM_CUDA_HEAP sets the device malloc heap that Enzyme's dynamic
# tapes use.
#
# <case>  2d or 3d, as in `workload.jl` (Float32 only).
# keys    workload.jl's `at`, `ppl`, `ny`, `nt`, `point`; `steps` = steps differentiated inside the
#         window (default 1); `reps` = timed reverse passes before the window (default 2), each
#         from a copy of the window's state, after one that compiles; `shadow=shared|full` (default
#         shared: the shadow shares the deposition workspaces with the state, as trapped3d.jl);
#         `mode=analyse` runs the last reverse pass inside `compiled_kernels` in place of the window
#         and writes `memory.json` next to <out.toml> (`memory_view.jl`, as `workload.jl`);
#         `mode=timeline` times a plain step and the reverse pass at `points` windows over the run
#         (`reverse_timeline`) into `timeline.json`.
#
# <out.toml> gets the case, the seconds of the plain steps and of the reverse passes (compiling and
# timed), the parameters' adjoint of each timed pass, the device memory around them, the KA rule's
# switches and the device's name. With PM_GPU_HOLD set, a reverse pass on `workload.jl`'s small case
# compiles first, without the GPU turn (`with_turn`, `warm_up_seconds`), and the compiling pass of
# the cell then compiles only what the small case did not launch.
include(joinpath(@__DIR__, "..", "enzyme", "common.jl"))
include(joinpath(@__DIR__, "..", "enzyme", "contract.jl"))
include(joinpath(@__DIR__, "workload.jl"))
using ParticleMeshCore: cellsize
using ParticleMeshElectromagnetic: ionization_electrons
using Statistics: median

"The steps `first:first+k-1` of `step!(st, pr[], i)`, then J's summands of the plasma's electrons into `Je` and of the born electrons into `Jb`."
function window_J!(Je, Jb, st, pr, first, k, fade, rise)
    for i in first:(first + k - 1)
        step!(st, pr[], i; observer = ())
    end
    h1 = cellsize(st.grid)[1]
    summands!(Je, st.species[1], h1, fade, rise)
    summands!(Jb, ionization_electrons(st), h1, fade, rise)
    return nothing
end

"The state's shadow: `make_zero`, or with `shared` one whose deposition workspaces are the state's own (scratch, no adjoint; see trapped3d.jl's `shadow_of`)."
function shadow_of(st, shared)
    seen = IdDict{Any,Any}()
    if shared
        for ws in ParticleMeshElectromagnetic.deposited_workspaces(st), a in values(all_arrays(ws))
            seen[a] = a
        end
    end
    return Enzyme.make_zero(Core.Typeof(st), seen, st)
end

"Enzyme's reverse pass of `window_J!` from `st` (overwritten), with the summands' adjoints at one."
function reverse_window!(st, p, first, k; shared, fade = TCASE.fade, rise = TCASE.rise)
    Je, Jb = similar(st.species[1].w), similar(ionization_electrons(st).w)
    fill!(Je, 0); fill!(Jb, 0)
    dJe, dJb = similar(Je), similar(Jb)
    fill!(dJe, 1); fill!(dJb, 1)
    dst = shadow_of(st, shared)
    pr, dpr = Ref(p), Ref(Enzyme.make_zero(p))
    Enzyme.autodiff(set_runtime_activity(Enzyme.Reverse), window_J!, Const, Duplicated(Je, dJe), Duplicated(Jb, dJb), Duplicated(st, dst),
                    Duplicated(pr, dpr), Const(first), Const(k), Const(fade), Const(rise))
    sync()
    return dst, dpr[]
end

"The parameters' adjoint as text (every digit `show` prints), so runs with other rule options can be compared; cut at 4000 characters."
adjoint_text(dp) = (t = sprint(show, dp); length(t) > 4000 ? first(t, 4000) * "…" : t)

pool_gib() = ON_GPU ? CUDACore.MemoryInfo().pool_used_bytes / 2^30 : 0.0
reclaim() = (GC.gc(true); ON_GPU && CUDACore.reclaim())

"""
The timeline mode: at `points` windows centred in equal parts of the run (default 10), one plain
step and one reverse pass of `steps` steps, each from a copy of the state there, the reverse inside
`kernel_times`; the first reverse pass compiles and is not recorded. Returns the windows' records.
"""
function reverse_timeline(st, p, prob, keys; shared)
    npts = parse(Int, get(keys, "points", "10"))
    k = parse(Int, get(keys, "steps", "1"))
    done = 0
    pts = Dict{String,Any}[]
    for j in 1:npts
        kw = max(done + 1, round(Int, (j - 0.5) / npts * prob.nsteps))
        kw + k - 1 <= prob.nsteps || break
        kw > done + 1 && run!(st, p, kw - 1 - done; first = done + 1)
        done = kw - 1
        sync()
        j == 1 && reverse_window!(deepcopy(st), p, kw, k; shared)      # compiles
        reclaim()
        s = deepcopy(st); sync()
        t_plain = @elapsed (run!(s, p, k; first = kw); sync())
        s = deepcopy(st); sync()
        reclaim()
        base = pool_gib()
        kt = kernel_times(BE) do
            reverse_window!(s, p, kw, k; shared)
        end
        d = Dict{String,Any}("first_step" => kw, "steps" => k, "fraction" => kw / prob.nsteps, "plain_seconds_per_step" => t_plain / k,
                             "pool_after_reverse_gib" => pool_gib() - base, "alive" => alive_per_species(st), "kernel_times" => times_per_step(kt, k))
        push!(pts, d)
        s = nothing
        println("reverse.jl timeline: step ", kw, " of ", prob.nsteps, ": plain ", round(1e3 * t_plain / k; digits = 2), " ms, reverse wall ",
                round(1e3 * kt.wall_s / k; digits = 2), " ms, kernels busy ", kt.busy_s === missing ? "-" : round(1e3 * kt.busy_s / k; digits = 2),
                " ms per step, alive ", d["alive"]); flush(stdout)
    end
    return pts
end

"The small case of `small_keys` to the cell's window, then one reverse pass there: compiles the augmented forward and reverse kernels of the cell's steps."
function reverse_warm_up(case, keys; shared)
    st, p, prob = case_start(case, "f32", small_keys(case, keys))
    k = parse(Int, get(keys, "steps", "1"))
    kw = max(1, round(Int, parse(Float64, get(keys, "at", "0.6")) * prob.nsteps))
    kw + k - 1 <= prob.nsteps || return nothing
    run!(st, p, kw - 1)
    run!(deepcopy(st), p, k; first = kw)
    sync()
    reverse_window!(st, p, kw, k; shared)
    return nothing
end

function reverse_main(args)
    length(args) >= 2 || error("usage: reverse.jl <case> <out.toml> [key=value ...]")
    case, out = args[1], args[2]
    keys = parse_keys(args[3:end])
    shared = get(keys, "shadow", "shared") == "shared"
    info, t_warm = with_turn(() -> reverse_warm_up(case, keys; shared), () -> reverse_cell(case, out, keys; shared))
    t_warm === nothing || (info["warm_up_seconds"] = t_warm; open(io -> TOML.print(io, info), out, "w"))
    return info
end

"The cell's run: the reverse timeline, or the run to the window, the plain and reverse passes timed and the window; writes <out.toml>."
function reverse_cell(case, out, keys; shared)
    st, p, prob = case_start(case, "f32", keys)
    if get(keys, "mode", "profile") == "timeline"
        ON_GPU || error("reverse.jl: the timeline needs the GPU (Enzyme's reverse fails on the CPU backend, #509)")
        pts = reverse_timeline(st, p, prob, keys; shared)
        info = Dict{String,Any}("case" => case, "eltype" => "f32", "mode" => "reverse-timeline", "nsteps" => prob.nsteps, "points" => length(pts),
                                "shadow" => shared ? "shared" : "full", "ka_reverse_rule" => ka_rule_manifest(), "heap_bytes" => get(ENV, "PM_CUDA_HEAP", "default"),
                                "cells" => collect(st.grid.n), "gpu" => CUDA.name(CUDA.device()), "keys" => keys)
        mkpath(dirname(abspath(out)))
        open(io -> JSON.print(io, merge(info, Dict("windows" => pts)), 1), joinpath(dirname(abspath(out)), "timeline.json"), "w")
        open(io -> TOML.print(io, info), out, "w")
        return info
    end
    at = parse(Float64, get(keys, "at", "0.6"))
    k = parse(Int, get(keys, "steps", "1"))
    reps = parse(Int, get(keys, "reps", "2"))
    kw = max(1, round(Int, at * prob.nsteps))
    kw + k - 1 <= prob.nsteps || error("reverse.jl: the window ends after the run's $(prob.nsteps) steps")
    run!(st, p, kw - 1)
    sync()
    # the plain steps, for the reverse's ratio
    t_plain = median(map(1:3) do _
        s = deepcopy(st); sync()
        @elapsed (run!(s, p, k; first = kw); sync())
    end)
    reclaim()
    t_compile = @elapsed reverse_window!(deepcopy(st), p, kw, k; shared)
    println("reverse.jl: ", case, ": first reverse pass (compiles) ", round(t_compile; digits = 1), " s"); flush(stdout)
    ts = Float64[]
    adjoints = String[]
    peak = 0.0
    for _ in 1:reps
        reclaim()
        s = deepcopy(st); sync()
        base = pool_gib()
        t = @elapsed (r = reverse_window!(s, p, kw, k; shared))
        peak = max(peak, pool_gib() - base)
        push!(ts, t)
        push!(adjoints, adjoint_text(r[2]))
        r = nothing; s = nothing
    end
    reclaim()
    s = deepcopy(st); sync()
    if ON_GPU && get(keys, "mode", "profile") == "analyse"
        cks = compiled_kernels(BE; launches = true) do
            reverse_window!(s, p, kw, k; shared)
        end
        memory_view(cks, BE; dir = dirname(abspath(out)), meta = Dict{String,Any}("case" => case, "eltype" => "rev", "window_first_step" => kw,
                                                                                  "window_steps" => k, "shadow" => shared ? "shared" : "full"))
    elseif ON_GPU
        hw_counter_window(BE) do
            reverse_window!(s, p, kw, k; shared)
        end
    else
        reverse_window!(s, p, kw, k; shared)
    end
    alive = sum(sp -> count(==(ALIVE), Array(sp.status)), (st.species..., ionization_electrons(st)))
    info = Dict{String,Any}("case" => case, "eltype" => "f32", "mode" => "reverse", "nsteps" => prob.nsteps, "window_first_step" => kw, "window_steps" => k,
                            "plain_seconds_per_step" => t_plain / k, "reverse_compile_seconds" => t_compile, "reverse_seconds" => ts,
                            "reverse_seconds_per_step" => median(ts) / k, "pool_after_reverse_gib" => peak, "shadow" => shared ? "shared" : "full",
                            "parameter_adjoints" => adjoints,
                            "ka_reverse_rule" => ka_rule_manifest(), "heap_bytes" => get(ENV, "PM_CUDA_HEAP", "default"),
                            "cells" => collect(st.grid.n), "particles_alive" => alive, "gpu" => ON_GPU ? CUDA.name(CUDA.device()) : "none",
                            "keys" => keys)
    mkpath(dirname(abspath(out)))
    open(io -> TOML.print(io, info), out, "w")
    println("reverse.jl: ", case, ": plain ", round(1e3 * t_plain / k; digits = 2), " ms per step, reverse ", round(1e3 * median(ts) / k; digits = 2),
            " ms per step at step ", kw, " of ", prob.nsteps)
    return info
end

abspath(PROGRAM_FILE) == (@__FILE__) && reverse_main(ARGS)
