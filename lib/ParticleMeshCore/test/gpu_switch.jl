# The GPU switch of WP-013, read once by setup.jl (and on its own by T-199's subprocess).

using CUDACore: CUDACore

"""
    gpu_switch(env = get(ENV, "PM_TEST_GPU", ""), functional = CUDACore.functional()) -> (; run, reason)

Whether the GPU testsets run. `PM_TEST_GPU` unset (or empty): they run if and only if CUDA is
functional, so a plain `Pkg.test()` on a machine with a GPU runs them and CPU CI skips them.
`PM_TEST_GPU=1` requires them: without a functional GPU this throws, so the suite fails and a
GPU run can never skip silently. `PM_TEST_GPU=0` turns them off. Any other value throws.
"""
function gpu_switch(env::AbstractString = get(ENV, "PM_TEST_GPU", ""), functional::Bool = CUDACore.functional())
    if env == "0"
        return (; run = false, reason = "PM_TEST_GPU=0")
    elseif env == "1"
        functional || error("PM_TEST_GPU=1 requires the GPU tests, but CUDA is not functional on this machine")
        return (; run = true, reason = "PM_TEST_GPU=1")
    elseif isempty(env)
        return functional ? (; run = true, reason = "a functional CUDA GPU was found") :
               (; run = false, reason = "no functional CUDA GPU (CUDACore.functional() is false)")
    end
    error("PM_TEST_GPU must be unset, 0 or 1; it is $(repr(env))")
end

"The one line the suite prints when the GPU testsets do not run."
gpu_skip_line(sw) = "GPU tests (WP-013) not run: $(sw.reason)"

"The hold processes of `gpu_hold`, kept open until this process exits."
const GPU_HOLD = Base.Process[]

"""
    gpu_hold(cmd = get(ENV, "PM_GPU_HOLD", "")) -> Union{Nothing,Base.Process}

The GPU testsets' turn in a machine's GPU queue, taken by gpu.jl just before its first GPU
testset, so that the CPU testsets before it run without holding the card. `PM_GPU_HOLD` unset or
empty: nothing. Otherwise it is a shell command that waits for the GPU, prints `granted` and keeps
the GPU until its standard input closes, which happens when this process exits (a queue's hold
mode, such as `gpu-run --hold -t <tag>`). Any other answer throws.
"""
function gpu_hold(cmd::AbstractString = get(ENV, "PM_GPU_HOLD", ""))
    isempty(cmd) && return nothing
    p = open(`sh -c $cmd`, "r+")
    answer = readline(p)
    if answer != "granted"
        close(p)
        error("PM_GPU_HOLD: `$cmd` answered $(repr(answer)) instead of \"granted\"")
    end
    push!(GPU_HOLD, p)
    return p
end

"""
    gpu_turn(f, cmd = get(ENV, "PM_GPU_HOLD", ""))

Run `f()` holding the machine's GPU through `cmd`, as [`gpu_hold`](@ref) takes it, and give the
GPU back as soon as `f` returns or throws. For a driver started outside the queue: it compiles on a
tiny case first, which needs no turn, and holds the card only for the part it measures, so the
card is not idle through minutes of compilation. Drivers in `scripts/` include this file.
With `cmd` empty, or while this process already holds the GPU (a turn inside a turn, or a hold
taken by `gpu_hold`), `f()` runs without a new turn.
"""
function gpu_turn(f, cmd::AbstractString = get(ENV, "PM_GPU_HOLD", ""))
    isempty(GPU_HOLD) || return f()
    p = gpu_hold(cmd)
    p === nothing && return f()
    try
        return f()
    finally
        close(p.in)
        wait(p)
        filter!(!=(p), GPU_HOLD)
    end
end
