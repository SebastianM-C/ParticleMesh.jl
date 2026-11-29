# What the precondition checks of WP-100 cost a step: the module's step with `EMNumerics`'
# `checks = :off`, `:run` (the default: device flags, read once at the end of a run) and `:step`
# (read after every step, a device sync each), on a 1D, a 2D and a 3D case.
#
#   julia +1.13 -t 4 --project=scripts scripts/optim/checks_cost.jl [cpu|cuda] [small]
#
# The cases: the 1D Landau case of the cross-code set (tiled along x), the WP-045 wake case in 2D
# (`wake2d_case.jl`, with the full sort of every step and with the sort from the last order,
# `resort = true`, whose own checks the flags add to) and the WP-084 trapped-beam case in 3D
# (`trapped3d_case.jl`, with its field ionization, whose past-peak flag is one of the checks).
# Every setting of a case has its own state from the same start; the states advance together, in
# blocks of `STEPS` steps taken in turn (the order rotated each round), so that each setting is
# timed over the same steps of the run. The table gives the median milliseconds per step over the
# rounds and each setting's ratio to `:off`. `small` shrinks every case (a smoke run).
include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
include(joinpath(@__DIR__, "wake2d_case.jl"))
include(joinpath(@__DIR__, "trapped3d_case.jl"))
using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: problem_from_case, numerics_from_case

const BACKEND_NAME = isempty(ARGS) ? "cpu" : ARGS[1]
if BACKEND_NAME == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
    @eval const BE = CUDABackend()
elseif BACKEND_NAME == "cpu"
    const BE = CPU()
else
    error("checks_cost.jl: the first argument is cpu or cuda, got $BACKEND_NAME")
end
const SMALL = "small" in ARGS
const SETTINGS = (:off, :run, :step)
const STEPS = SMALL ? 4 : 10
const ROUNDS = SMALL ? 3 : 7

sync() = KernelAbstractions.synchronize(BE)
"Free the last case's states before the next case builds its own (three states of a large case fill a 16 GB card)."
release() = (GC.gc(true); BACKEND_NAME == "cuda" && CUDACore.reclaim(); nothing)

"`n` with its checks set to `c`, every other setting kept."
with_checks(n::EMNumerics, c) = EMNumerics(; (k => getfield(n, k) for k in fieldnames(EMNumerics) if k !== :checks)..., checks = c)

"The cases: a label, the problem, its numerics with the checks off, and the steps run before the timing."
function cases(T)
    landau = TOML.parsefile(joinpath(REPO, "scripts", "crosscode", "cases", "landau.toml"))
    f = BACKEND_NAME == "cuda" && !SMALL ? 8 : 1
    landau["grid"]["length"] *= f
    landau["grid"]["cells"] *= f
    foreach(s -> haskey(s, "perturbation") && (s["perturbation"]["mode"] *= f), landau["species"])
    nsteps = 20 + ROUNDS * STEPS * length(SETTINGS)
    p1 = problem_from_case(landau, T; t_end = (nsteps + 10) * landau["time"]["dt"])
    n1 = numerics_from_case(landau; mode = Reference())
    p2 = wake_problem(T(7), T(100); nsteps = 2048, cells = SMALL ? (224, 32) : (224, 64) .* (BACKEND_NAME == "cuda" ? 4 : 1))
    ppl3 = SMALL ? 8 : 16
    rows3 = BACKEND_NAME == "cuda" && !SMALL ? 96 : 48
    p3 = trapped3d_problem(TCASE.x0...; float = T, ppl = ppl3, rows = rows3)
    return (("1D Landau ×$f", p1, n1, 5),
            ("2D wake, full sort", p2, EMNumerics(; mode = Reference()), 5),
            ("2D wake, resort", p2, EMNumerics(; mode = Reference(), resort = true), 5),
            ("3D trapped beam (ppl $ppl3, $rows3 rows)", p3, trapped3d_numerics(ppl3), 5))
end

"Median milliseconds per step of each setting of one case, timed in turn over the same steps."
function measure(label, prob, numerics, warm)
    p = params(prob)
    states = map(SETTINGS) do c
        st = EMState(prob, with_checks(numerics, c); record = (), backend = BE)
        initialize!(st, p)
        st
    end
    k = Ref(0)
    run_block!(st, n) = (for j in 1:n
                             step!(st, p, k[] + j)
                         end; sync())
    foreach(st -> run_block!(st, warm), states)
    k[] += warm
    samples = Dict(c => Float64[] for c in SETTINGS)
    for r in 1:ROUNDS
        order = circshift(collect(eachindex(SETTINGS)), r - 1)
        for i in order
            t = @elapsed run_block!(states[i], STEPS)
            push!(samples[SETTINGS[i]], 1000 * t / STEPS)
        end
        k[] += STEPS
    end
    foreach(st -> check_preconditions(st), states)        # every run within its preconditions
    np = sum(st -> sum(alive_count, st.species), states[1:1])
    ms = Dict(string(c) => median(samples[c]) for c in SETTINGS)
    row = Dict{String,Any}("case" => label, "particles" => np, "ms_per_step" => ms,
                           "spread" => Dict(string(c) => [minimum(samples[c]), maximum(samples[c])] for c in SETTINGS),
                           "ratio_to_off" => Dict(string(c) => ms[string(c)] / ms["off"] for c in SETTINGS))
    return row
end

function table(rows, T)
    io = IOBuffer()
    println(io, "| case ($T) | particles | off ms/step | run ms/step | step ms/step | run/off | step/off |")
    println(io, "|---|---:|---:|---:|---:|---:|---:|")
    for r in rows
        ms, q = r["ms_per_step"], r["ratio_to_off"]
        println(io, "| ", r["case"], " | ", r["particles"], " | ", round(ms["off"]; digits = 3), " | ", round(ms["run"]; digits = 3), " | ",
                round(ms["step"]; digits = 3), " | ", round(q["run"]; digits = 3), " | ", round(q["step"]; digits = 3), " |")
    end
    return String(take!(io))
end

function main()
    gpu = BACKEND_NAME == "cuda" ? CUDACore.name(CUDACore.device()) : nothing
    extra = gpu === nothing ? Dict{String,Any}() : Dict{String,Any}("gpu" => gpu, "cudacore" => string(pkgversion(CUDACore)))
    types = BACKEND_NAME == "cuda" ? (Float32,) : (Float64,)
    dir = run_dir("checks-cost-$BACKEND_NAME" * (SMALL ? "-small" : ""), @__FILE__; prefix = "optim", work_package = "WP-100",
                  backend = BACKEND_NAME == "cuda" ? "KernelAbstractions CUDA (CUDACore)" : "KernelAbstractions CPU",
                  params = Dict{String,Any}("steps" => STEPS, "rounds" => ROUNDS, "small" => SMALL, "types" => string.(collect(types))),
                  extra_inputs = [joinpath(@__DIR__, f) for f in ("wake2d_case.jl", "trapped2d_case.jl", "trapped3d_case.jl")], extra)
    where_ = gpu === nothing ? "$(Threads.nthreads()) threads, $(Sys.cpu_info()[1].model)" : gpu
    out = Dict{String,Any}("where" => where_, "rows" => Dict{String,Any}())
    tables = "Milliseconds per step, the median of $ROUNDS blocks of $STEPS steps per setting ($where_):\n\n"
    for T in types
        rows = Dict{String,Any}[]
        for (label, prob, numerics, warm) in cases(T)
            push!(rows, measure(label, prob, numerics, warm))
            release()
            println(table(rows[end:end], T))
            flush(stdout)
        end
        out["rows"][string(T)] = rows
        tables *= table(rows, T) * "\n"
    end
    open(io -> JSON.print(io, out, 2), joinpath(dir, "checks_cost.json"), "w")
    write(joinpath(dir, "tables.md"), tables)
    print(tables)
    println("checks_cost: outputs in ", relpath(dir, REPO))
    return dir
end

main()
