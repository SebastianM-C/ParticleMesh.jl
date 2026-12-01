# WP-104: whether a long-horizon gradient follows J's trend. The first batch, on WP-065's
# trapped-beam case (trapped2d_case.jl) at its base point: J and its dual read every 10 c/ω₀ of
# one run, against central differences of plain runs at a ladder of steps read at the same times,
# along the delay (#495) and the density, at two particle counts and two particle shapes; and
# from the dual run, how the tangents of the electrons in the wake grow in time, to tell
# exponential (chaotic) growth from piecewise smoothness.
#
# A batch is a list of runs ("jobs"); every job runs in this one process, one after the other (a
# process per job would pay the compilation each time), writes `<id>.json` into the batch's
# directory, and is skipped when that file exists, so a stopped batch continues where it stopped.
#
#   julia +1.13 --project=scripts scripts/optim/horizon2d.jl batch <dir> [configs=q2,l2,q4,l4] [ppl=16] [ny=1]
#         [powers=6,9,12,15,18,21,24] [dirs=delay,density] [t_end=300] [every=10] [float=64] [backend=cuda] [only=dual]
#       dirs: of DIRECTIONS (delay, density, phase, envelope, duration, waist, focus);
#       configs: q2, q4 (quadratic shape; 2×2 plasma and 1×1 dopant particles per cell, or 4×4 and 2×2), l2, l4 (linear shape),
#         q2d (2×2 and 2×2), q4p (4×4 and 1×1);
#       powers: the central differences' relative steps 2^-k; only=dual runs the dual jobs alone
#   julia +1.13 --project=scripts scripts/optim/horizon2d.jl batch <dir> kind=remedy [K=16] [configs=q2] [every=50] ...
#       the two remedies at the base point (`remedy_jobs`)
#   julia +1.13 --project=scripts scripts/optim/horizon2d.jl batch <dir> kind=symmetry [configs=q2] [M=3] [from=250] ...
#       plain runs shifted in time by M steps (`symmetry_jobs`), J read at every step from `from`
#   julia +1.13 --project=scripts scripts/optim/horizon2d.jl report <out dir> <batch dir>
#   julia +1.13 --project=scripts scripts/optim/horizon2d.jl summary <out dir> <batch dir>...
#       the WP-104 report's figures and table over the ladder batches and the remedy batch (`main_summary`)
#
# The report writes horizon2d.png + .json and tables.md into <out dir>.

include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
include(joinpath(@__DIR__, "trapped2d_case.jl"))
using Wakefields: start_of, budget, TCASE, trapped_problem, trapped_parts, trapped_capacity, TRAPPED_CASE
using ParticleMeshElectromagnetic: ionization_electrons, ionization_lost
using ParticleMeshElectromagnetic.ParticleMeshCore: Linear, Quadratic
using SpecialFunctions: erfinv

"""
The batch's configurations: the particles per cell of the plasma and of the dopant (whose born
electrons make J at the base point), and the particles' shape (`nothing`: the module's
`Quadratic`). The `4` configurations have four times the particles of both species; `q2d` four
times the dopant's alone and `q4p` four times the plasma's alone.
"""
const CONFIGS = Dict("q2" => (ppc = (2, 2), ion_ppc = (1, 1), shape = nothing), "q4" => (ppc = (4, 4), ion_ppc = (2, 2), shape = nothing),
                     "l2" => (ppc = (2, 2), ion_ppc = (1, 1), shape = Linear), "l4" => (ppc = (4, 4), ion_ppc = (2, 2), shape = Linear),
                     "q2d" => (ppc = (2, 2), ion_ppc = (2, 2), shape = nothing), "q4p" => (ppc = (4, 4), ion_ppc = (1, 1), shape = nothing))
"""
The parameters a job sets: the case's five (`TCASE.names`) and the carrier-envelope `phase` of
the laser (0 in the case), at the base point `X0`.
"""
const PARAMS = (TCASE.names..., "phase")
const X0 = [collect(Float64, TCASE.x0); 0.0]

"""
The directions a batch may name: a vector `v` over `PARAMS` and a scale `s`. A step of 2^-k moves
the parameters by `s·2^-k·v`, and the report gives J's derivative along `v` times `s` (for one
parameter, d J/d ln θ). The delay moves the envelope and the carrier together; `phase` moves the
carrier alone and `envelope` the envelope alone (the delay up, the phase down by the same amount:
φ = t − delay − phase), both on the delay's scale, so the three compare directly.
"""
const DIRECTIONS = let e(i) = (v = zeros(6); v[i] = 1.0; v)
    Dict("duration" => (v = e(1), s = X0[1]), "waist" => (v = e(2), s = X0[2]), "focus" => (v = e(3), s = X0[3]),
         "delay" => (v = e(4), s = X0[4]), "density" => (v = e(5), s = X0[5]), "phase" => (v = e(6), s = X0[4]),
         "envelope" => (v = e(4) .- e(6), s = X0[4]))
end

"""
The forward momentum above which an electron counts in the tangents' statistics: the trapping
weight's lower edge (`TCASE.rise[1]`), so that the statistics follow the electrons J reads and not
those quivering in the laser, whose u_x tangent is the laser's phase moving with the delay.
"""
const UX_TRAPPED = Float64(TCASE.rise[1])

job_id(parts...) = join(string.(parts), "-")

"The backend of a job: the CPU, or CUDA (loaded on first use)."
function job_backend(name)
    name == "cpu" && return CPU()
    name == "cuda" || error("a job's backend is cpu or cuda, got $name")
    @eval Main using CUDACore: CUDACore, CUDABackend
    return Base.invokelatest(() -> Main.CUDABackend())
end

"""
    batch_jobs(; configs, dirs, powers, ...) -> Vector{Dict}

Per configuration: one dual run with partials along every direction in `dirs`, and for each
direction and power k two plain runs at the base point moved by ±x_i·2^-k.
"""
function batch_jobs(; configs, dirs, powers, ppl, ny, t_end, every, float, backend, only = "")
    x0 = X0
    jobs = Dict{String,Any}[]
    common = Dict{String,Any}("ppl" => ppl, "ny" => ny, "t_end" => t_end, "every" => every, "float" => float, "backend" => backend,
                              "a0E" => 1.9)
    for c in configs
        push!(jobs, merge(common, Dict{String,Any}("id" => job_id("dual", c), "config" => c, "x" => x0, "dirs" => collect(String, dirs))))
        only == "dual" && continue
        for d in dirs, k in powers, sgn in (1, -1)
            v, sc = DIRECTIONS[d]
            h = sc * 2.0^-k
            x = x0 .+ (sgn * h) .* v
            push!(jobs, merge(common, Dict{String,Any}("id" => job_id("fd", c, d, k, sgn > 0 ? "p" : "m"), "config" => c, "x" => x,
                                                       "dirs" => String[], "direction" => d, "power" => k, "sign" => sgn, "h" => h)))
        end
    end
    return jobs
end

part(v, j) = Float64(ForwardDiff.partials(v, j))
q(v, p) = isempty(v) ? 0.0 : quantile(v, p)

# ‖∂a/∂θ_j‖₂/‖a‖₂ of a device array of duals.
function relative_tangent(a, j)
    h = Array(a)
    den = sum(v -> Float64(ForwardDiff.value(v))^2, h; init = 0.0)
    return den > 0 ? sqrt(sum(v -> part(v, j)^2, h; init = 0.0) / den) : 0.0
end

"""
The tangents' statistics at one read: for the electrons (plasma and born) alive with u_x above
`UX_TRAPPED`, the median, 90th percentile and largest |∂u_x/∂ln θ| and |∂x/∂ln θ| per direction,
and their number; and the relative tangent ‖∂F/∂ln θ‖₂/‖F‖₂ of E_x (the wake's field) and of E_y
(the laser's).
"""
function tangent_stats(st, dirs)
    h1 = Float64(ForwardDiff.value(cellsize(st.grid)[1]))
    out = Dict{String,Any}()
    us = [Float64[] for _ in dirs]
    xs = [Float64[] for _ in dirs]
    for s in (st.species..., ionization_electrons(st))
        alive = Array(s.status) .== ALIVE
        u1 = Array(s.u[1])[alive]
        o1 = Array(s.offset[1])[alive]
        sel = ForwardDiff.value.(u1) .> UX_TRAPPED
        for (j, d) in enumerate(dirs)
            sc = DIRECTIONS[d].s
            append!(us[j], abs.(part.(u1[sel], j)) .* sc)
            append!(xs[j], abs.(part.(o1[sel], j)) .* (h1 * sc))
        end
    end
    out["n_trapped"] = length(first(us))
    for (j, n) in enumerate(dirs)
        sc = DIRECTIONS[n].s
        out["ux_$(n)"] = [q(us[j], 0.5), q(us[j], 0.9), isempty(us[j]) ? 0.0 : maximum(us[j])]
        out["x_$(n)"] = [q(xs[j], 0.5), q(xs[j], 0.9), isempty(xs[j]) ? 0.0 : maximum(xs[j])]
        out["Ex_$(n)"] = relative_tangent(st.fields.Ex, j) * sc
        out["Ey_$(n)"] = relative_tangent(st.fields.Ey, j) * sc
    end
    return out
end

"""
    seeded(x, dirs, F)

The six parameters `x` (`PARAMS`) in element type `F`, as duals whose partial j is component i of
`DIRECTIONS[dirs[j]].v`, so that partial j of J is J's derivative along that direction; plain `F`
values when `dirs` is empty.
"""
function seeded(x, dirs, F)
    isempty(dirs) && return F.(x)
    nd = length(dirs)
    return [ForwardDiff.Dual{Nothing}(F(x[i]), ntuple(j -> F(DIRECTIONS[dirs[j]].v[i]), nd)) for i in 1:6]
end

"""
    run_series(job) -> Dict

One run of the case from its start to `t_end`, reading J (its two parts, and with duals their
partials along the job's directions) and, with duals, the tangents' statistics every `every`
c/ω₀ from t = 100, or at every step from `every_step_from` when the job names it. A job may
shift the delay and the window's start by whole steps (`delay_shift`, `window_shift`) and its
reads by `read_shift` steps (`symmetry_jobs`).
"""
function run_series(job)
    F = job["float"] == 32 ? Float32 : Float64
    backend = job_backend(job["backend"])
    cfg = CONFIGS[job["config"]]
    x, dirs = Float64.(job["x"]), String.(job["dirs"])
    nd = length(dirs)
    args = seeded(x, dirs, F)
    energy = nd > 0 ? ForwardDiff.Dual{Nothing}(F(budget(job["a0E"])), ntuple(_ -> zero(F), nd)) : F(budget(job["a0E"]))
    phase, args = args[6], args[1:5]
    ppl, ny = Int(job["ppl"]), Int(job["ny"])
    capacity = trapped_capacity(ppl, ny) * prod(cfg.ion_ppc)
    build(delay, window_start) = trapped_problem(args[1:3]..., delay, args[5]; energy, phase, ppl, ny, float = F, ppc = cfg.ppc, ion_ppc = cfg.ion_ppc,
                                                capacity, t_end = Float64(job["t_end"]), window_start)
    prob = build(args[4], TRAPPED_CASE.window.start)
    Md, Mw = Int(get(job, "delay_shift", 0)), Int(get(job, "window_shift", 0))
    if Md != 0 || Mw != 0
        Δ = Float64(ForwardDiff.value(prob.dt))
        prob = build(args[4] + F(Md * Δ), TRAPPED_CASE.window.start + Mw * Δ)
    end
    st, p, _ = start_of(prob; ppl, ny, backend, particle_shape = cfg.shape)
    dt = Float64(ForwardDiff.value(st.dt))
    reads = collect(100.0:Float64(job["every"]):Float64(job["t_end"]))
    steps = haskey(job, "every_step_from") ? collect(round(Int, job["every_step_from"] / dt):prob.nsteps) : round.(Int, reads ./ dt)
    steps = unique(clamp.(steps .+ Int(get(job, "read_shift", 0)), 1, prob.nsteps))
    rows = Dict{String,Any}[]
    done = 0
    t = @elapsed for k in steps
        run!(st, p, k - done; first = done + 1)
        done = k
        parts = trapped_parts(st)
        row = Dict{String,Any}("step" => k, "t" => k * dt, "J" => Float64(value_of(parts.born + parts.plasma)),
                               "J_born" => Float64(value_of(parts.born)), "J_plasma" => Float64(value_of(parts.plasma)))
        if nd > 0
            J = parts.born + parts.plasma
            row["dJ"] = [part(J, j) for j in 1:nd]
            row["dJ_born"] = [part(parts.born, j) for j in 1:nd]
            merge!(row, tangent_stats(st, dirs))
        end
        push!(rows, row)
    end
    ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot: raise `capacity`")
    out = Dict{String,Any}(job)
    out["rows"] = rows
    out["seconds"] = t
    out["dt"] = dt
    out["eltype"] = string(F)
    out["cells"] = collect(ncells(st.grid))
    out["dir_names"] = dirs
    out["scales"] = [DIRECTIONS[d].s for d in dirs]
    return out
end

"The K stratified points of a standard normal: its quantiles at (k − 1/2)/K."
normal_points(K) = [sqrt(2) * erfinv(2 * (k - 0.5) / K - 1) for k in 1:K]

"""
    remedy_jobs(; K, config, ...) -> Vector{Dict}

The two remedies of WP-104 at the base point, every run with duals along `envelope` and `phase`
(the delay's derivative is their sum):

- `pavg`: J averaged over K carrier phases (π(k − 1/2)/K, half a cycle: J repeats when the
  field's sign flips, which mirrors the 2D set-up; batch wp104-cpu-c spread them over a full cycle): the dual at each, and plain runs at the
  same phases with the delay moved by ±X0[4]·2^-p (p = 6, 9), whose central difference is the
  phase average's slope over that step;
- `cloud`: the phase fixed at 0 and the delay at X0[4] + σ·z_k with z_k K stratified normal points
  and σ = X0[4]·2^-p (p = 6, 9): the mean of the duals against the slope of J regressed on the
  delay over the same runs.
"""
function remedy_jobs(; K, config, ppl, ny, t_end, every, float, backend)
    x0 = X0
    common = Dict{String,Any}("ppl" => ppl, "ny" => ny, "t_end" => t_end, "every" => every, "float" => float, "backend" => backend,
                              "a0E" => 1.9, "config" => config)
    jobs = Dict{String,Any}[]
    z = normal_points(K)
    for k in 1:K
        φ = π * (k - 0.5) / K
        x = copy(x0); x[6] = φ
        push!(jobs, merge(common, Dict{String,Any}("id" => job_id("pavg", "dual", k), "x" => x, "dirs" => ["envelope", "phase"],
                                                   "group" => "pavg", "k" => k)))
        for p in (6, 9), sgn in (1, -1)
            h = x0[4] * 2.0^-p
            xs = copy(x); xs[4] += sgn * h
            push!(jobs, merge(common, Dict{String,Any}("id" => job_id("pavg", "fd", p, sgn > 0 ? "p" : "m", k), "x" => xs, "dirs" => String[],
                                                       "group" => "pavg-fd", "k" => k, "power" => p, "sign" => sgn, "h" => h)))
        end
    end
    for p in (6, 9), k in 1:K
        σ = x0[4] * 2.0^-p
        x = copy(x0); x[4] += σ * z[k]
        push!(jobs, merge(common, Dict{String,Any}("id" => job_id("cloud", p, k), "x" => x, "dirs" => ["envelope", "phase"],
                                                   "group" => "cloud", "k" => k, "power" => p, "z" => z[k], "sigma" => σ)))
    end
    return jobs
end

"""
    symmetry_jobs(; config, M, from, t_end, ppl, ny, every, float, backend) -> Vector{Dict}

Plain runs at the base point that test what sees the delay, each reading J at every step from
`from` to `t_end` + 2: `sym-base`; `sym-both`, the whole run M steps later (the delay and the
window's start each moved by M·dt and the reads by M steps); `sym-window-p` and `-m`, the window's
start alone moved by ±M·dt; `sym-delay-p` and `-m`, the delay alone moved by ±M·dt. Nothing in the
case moves before the pulse arrives, so `sym-both` is the base run shifted in time.
"""
function symmetry_jobs(; config, M, from, t_end, ppl, ny, every, float, backend)
    common = Dict{String,Any}("ppl" => ppl, "ny" => ny, "t_end" => t_end + 2, "every" => every, "float" => float, "backend" => backend,
                              "a0E" => 1.9, "config" => config, "x" => X0, "dirs" => String[], "every_step_from" => from, "group" => "symmetry", "M" => M)
    shifts = ("sym-base" => (0, 0, 0), "sym-both" => (M, M, M), "sym-window-p" => (0, M, 0), "sym-window-m" => (0, -M, 0),
              "sym-delay-p" => (M, 0, 0), "sym-delay-m" => (-M, 0, 0))
    return [merge(common, Dict{String,Any}("id" => id, "delay_shift" => d, "window_shift" => w, "read_shift" => r)) for (id, (d, w, r)) in shifts]
end

function opt(args, key, default)
    for a in args
        startswith(a, key * "=") && return split(a, "=", limit = 2)[2]
    end
    return default
end

function main_batch(dir, args)
    configs = split(opt(args, "configs", "q2,l2,q4,l4"), ",")
    dirs = split(opt(args, "dirs", "delay,density"), ",")
    powers = parse.(Int, split(opt(args, "powers", "6,9,12,15,18,21,24"), ","))
    ppl, ny = parse(Int, opt(args, "ppl", "16")), parse(Int, opt(args, "ny", "1"))
    t_end, every = parse(Float64, opt(args, "t_end", "300")), parse(Float64, opt(args, "every", "10"))
    float, backend = parse(Int, opt(args, "float", "64")), opt(args, "backend", "cuda")
    kind = opt(args, "kind", "ladder")
    jobs = kind == "remedy" ?
           remedy_jobs(; K = parse(Int, opt(args, "K", "16")), config = first(configs), ppl, ny, t_end, every, float, backend) :
           kind == "symmetry" ?
           symmetry_jobs(; config = first(configs), M = parse(Int, opt(args, "M", "3")), from = parse(Float64, opt(args, "from", "250")), t_end,
                         ppl, ny, every, float, backend) :
           batch_jobs(; configs, dirs, powers, ppl, ny, t_end, every, float, backend, only = opt(args, "only", ""))
    params = Dict{String,Any}("kind" => kind, "configs" => configs, "dirs" => dirs, "powers" => powers, "ppl" => ppl, "ny" => ny, "t_end" => t_end,
                              "every" => every, "float" => float, "backend" => backend, "jobs" => length(jobs), "point" => "TCASE.x0, a0E 1.9")
    extra = backend == "cuda" ? Dict{String,Any}("gpu" => (job_backend("cuda"); Base.invokelatest(() -> Main.CUDACore.name(Main.CUDACore.device())))) :
            Dict{String,Any}()
    isfile(joinpath(dir, "manifest.toml")) ||
        run_dir("horizon2d", @__FILE__; params, work_package = "WP-104", prefix = "optim", dir,
                backend = backend == "cuda" ? "KernelAbstractions CUDA" : "KernelAbstractions CPU", extra,
                extra_inputs = [joinpath(@__DIR__, "trapped2d_case.jl"), joinpath(@__DIR__, "born2d_case.jl"),
                                joinpath(REPO, "lib", "Wakefields", "cases", "trapped-2d.toml"),
                                joinpath(REPO, "lib", "Wakefields", "src", "cases2d.jl"), joinpath(REPO, "lib", "Wakefields", "src", "case.jl")])
    todo = filter(j -> !isfile(joinpath(dir, j["id"] * ".json")), jobs)
    println("$(length(todo)) of $(length(jobs)) jobs to run into $dir"); flush(stdout)
    for j in todo
        t = @elapsed out = run_series(j)
        open(io -> JSON.print(io, out, 2), joinpath(dir, j["id"] * ".json"), "w")
        println("done ", j["id"], " in ", round(t; digits = 1), " s (run ", round(out["seconds"]; digits = 1), " s)"); flush(stdout)
        GC.gc()
    end
    println("batch done"); flush(stdout)
    return dir
end

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = isempty(ARGS) ? "" : ARGS[1]
    if cmd == "batch"
        main_batch(ARGS[2], ARGS[3:end])
    elseif cmd == "report"
        include(joinpath(@__DIR__, "horizon2d_report.jl"))
        Base.invokelatest(isfile(joinpath(ARGS[3], "pavg-dual-1.json")) ? main_remedy_report : main_report, ARGS[2], ARGS[3])
    elseif cmd == "pulse"
        include(joinpath(@__DIR__, "horizon2d_report.jl"))
        Base.invokelatest(main_pulse_steps, ARGS[2], ARGS[3])
    elseif cmd == "summary"
        include(joinpath(@__DIR__, "horizon2d_report.jl"))
        Base.invokelatest(main_summary, ARGS[2], ARGS[3:end]...)
    else
        error("usage: horizon2d.jl batch <dir> [options] | report <out dir> <batch dir> | summary <out dir> <batch dir>... | pulse <out dir> <pulse2d_opt run dir>")
    end
end
