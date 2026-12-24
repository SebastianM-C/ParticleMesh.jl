# The time of a step of the trapped-beam cases and of a uniform plasma, by phase, for modes, sort periods and
# tiles (WP-116, WP-122).
#
#   julia +1.13 --project=scripts scripts/fast3d/trapped.jl run <cpu|cuda> <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/trapped.jl check            # CPU: the timed step has step!'s bits
#   julia +1.13 --project=scripts scripts/fast3d/trapped.jl table <run dir>...
#
# The case is the trapped 3D one (WP-084; `ppl` cells per λ₀, `rows` transverse cells), or with
# `axes=2` the 2D one (WP-065; `ny` its transverse refinement): a moving window that refills, field
# ionization, PMLs. `cells=<n>` takes a uniform warm plasma instead (0.072 n_c, v_th = 0.05 c, λ₀/32 cells, `n` of
# them and `ppc` electrons per cell along each of the `axes`, periodic, 100 steps after the split ones). Each step
# variant, `reference-sort<K>`, `reference-sort<K>-tile<B>` or `fast-sort<K>`
# (`EMNumerics(; mode, sort_every = K, tile = B)`), runs the case to its end: `split` steps from step `at` on
# with the device synchronized around each phase, then ms per step over the rest of the run with the
# device synchronized at its ends only, the objective J (with its partials for `partials=4`, duals of
# the four free parameters; of a uniform plasma, whose density and thermal speeds carry them, ΣE₁²), the slots and the births that found none free. A small run of each
# variant goes first, so that nothing compiles while the clock runs.
#
# Keys (defaults): steps=reference-sort4,reference-sort1,fast-sort4 axes=3 partials=0 float=32 ppl=16
# rows=128 ny=1 t_end=300 at=600 split=20 wp=WP-116 (WP-122 with tiles; the manifest names it). Outputs: result.toml
# and the manifest in the run directory. `table` takes the mean of the runs that repeat a case, step and commit.
#
# The per-bin patches that `Reference()` summed before WP-116 are timed by this folder's `fixed.jl
# trapped` at commit 2662c478; `table` reads its run directories, too.

using ParticleMesh, ParticleMeshElectromagnetic, KernelAbstractions
using ForwardDiff: ForwardDiff, Dual, partials, value
using TOML
using RunManifests: write_manifest, file_hash
using Wakefields: TCASE, born_numerics, budget, budget3, trapped3d_capacity, trapped3d_numerics, trapped3d_problem, trapped_energy, trapped_energy3, trapped_point, trapped_problem
const PME = ParticleMeshElectromagnetic
const PMC = ParticleMesh.ParticleMeshCore
const REPO = normpath(joinpath(@__DIR__, "..", ".."))
length(ARGS) >= 2 && ARGS[1] == "run" && ARGS[2] == "cuda" && @eval using CUDACore: CUDACore, CUDABackend

struct StepTag end
const PHASES = (:push, :sort, :window, :deposit, :fields)
scalars(x::AbstractFloat) = [Float64(x)]
scalars(x::Dual) = Float64[value(x), partials(x)...]
sync(be) = KernelAbstractions.synchronize(be)
release(be) = (GC.gc(true); be isa CPU || CUDACore.reclaim(); nothing)
parse_kv(args) = Dict(String(a[1]) => String(a[2]) for a in (split(x, '='; limit = 2) for x in args))

function parse_step(v)
    m = match(r"^(reference|fast)-sort(\d+)(?:-tile(\d+))?$", v)
    m === nothing && error("step $v: reference-sort<K>, reference-sort<K>-tile<B> or fast-sort<K>")
    return (; name = String(v), mode = m[1] == "fast" ? Fast() : Reference(), sort_every = parse(Int, m[2]), tile = m[3] === nothing ? 0 : parse(Int, m[3]))
end

"The case's numerics with the step variant `v`'s mode, sort period and tiles."
with_step(n::EMNumerics, v) =
    EMNumerics(; (k => getfield(n, k) for k in fieldnames(EMNumerics) if k ∉ (:mode, :sort_every, :tile))..., v.mode, v.sort_every, v.tile)

"The state of the case at its start, its parameters and its problem."
function start(θ, v; N, V, ppl, rows, ny, t_end, backend, uniform = nothing)
    prob, numerics = uniform === nothing ? trapped_case(θ; N, V, ppl, rows, ny, t_end) :
                     (uniform_case(θ; N, V, uniform...), EMNumerics(; shape = Quadratic, pusher = Boris(), solver = Yee(), current = Esirkepov()))
    st = EMState(prob, with_step(numerics, v); record = (), backend)
    p = params(prob)
    initialize!(st, p)
    return st, p, prob
end
function trapped_case(θ; N, V, ppl, rows, ny, t_end)
    x = trapped_point(θ)
    # the energy in V too: with a Float64 one, Float32 duals run as Float64 duals
    N == 3 ? (trapped3d_problem(x...; float = V, energy = V(budget3()), ppl, rows, t_end, capacity = trapped3d_capacity(ppl)), trapped3d_numerics(ppl)) :
             (trapped_problem(x...; energy = V(budget()), ppl, ny, t_end, float = V), born_numerics(ppl, ny))
end

"A uniform warm plasma whose density and thermal speeds carry the partials of `θ`."
function uniform_case(θ; N, V, cells, ppc, steps)
    T = eltype(θ)
    x(v, j) = T <: Dual ? Dual{StepTag}(V(v), ntuple(i -> V(i == j || i > 2), length(θ))) : V(v)
    dx, v = 2π / 32, x(0.05, 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), x(0.072, 1), zero(T), ntuple(d -> Int(d == 1), N), ntuple(_ -> ppc, N),
                              (zero(T), zero(T), zero(T)), (v, v, v), 1)
    return EMProblem("uniform", ntuple(_ -> T(cells * dx), N), ntuple(_ -> cells, N), T(0.95 / sqrt(N / dx^2)), steps, (e,), 1, ntuple(d -> Int(d == 1), N))
end
objective(st, N, uniform) = scalars(uniform !== nothing ? sum(abs2, st.fields.Ex) : N == 3 ? trapped_energy3(st) : trapped_energy(st))

"The module's `step!` without an observer and a witness, with the device synchronized around each phase and its seconds added to `times`."
function timed_step!(st, p, k, times)
    (; numerics, grid, fields, dt) = st
    be = get_backend(st.ρ)
    n, g = Int32.(grid.n), Int32(PMC.guards(grid))
    dt_dx = map(h -> dt / h, grid.dx)
    window = PME.window_frame(st)
    function phase!(f, name)
        sync(be)
        t0 = time_ns()
        f()
        sync(be)
        times[name] += (time_ns() - t0) / 1e9
        return nothing
    end
    PME.check_params(st, p)
    st.fresh[] = false
    phase!(:push) do
        PME.sharpen_gather!(st)
        PME.ionize!(PME.ionization_frame(st), st, p, k)
        pf = PME.particle_fields(st)
        for s in PME.deposited_species(st)
            PMC.launcher(PME.push_kernel!, be, numerics.workgroupsize)(s, pf, numerics.pusher, PME.read_shape(numerics), g, s.q / s.m * dt / 2, dt_dx, n;
                                                                       ndrange = PMC.capacity(s))
        end
        PME.retire_x!(window, st)
    end
    phase!(() -> PME.sort_species!(st, k), :sort)
    phase!(() -> PME.current!(numerics.current, st), :deposit)
    phase!(:fields) do
        PME.retire_open!(PME.open_absorbers(st), st)
        PME.solve_fields!(numerics.solver, fields, grid, dt, st.modifiers, p, k)
    end
    phase!(() -> PME.advance_window!(window, st, p, k), :window)
    return st
end

function run_case(backend_name, dir, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    int(k, d) = parse(Int, get(kv, k, d))
    P, ppl, rows, at, nsplit, N, ny = int("partials", "0"), int("ppl", "16"), int("rows", "128"), int("at", "600"), int("split", "20"), int("axes", "3"), int("ny", "1")
    V = get(kv, "float", "32") == "64" ? Float64 : Float32
    t_end = parse(Float64, get(kv, "t_end", "300"))
    θ0 = [TCASE.x0[i] for i in TCASE.free]
    θ = P == 0 ? V.(θ0) : [Dual{StepTag}(V(θ0[j]), ntuple(i -> V(i == j), P)...) for j in eachindex(θ0)]
    uniform = haskey(kv, "cells") ? (; cells = int("cells", ""), ppc = int("ppc", "2"), steps = at + nsplit + 99) : nothing
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    res = Dict{String,Any}("ppl" => ppl, "rows" => rows, "axes" => N, "ny" => ny, "float" => string(V), "partials" => P, "gpu" => gpu, "at" => at, "split" => nsplit)
    uniform === nothing || merge!(res, Dict("cells" => uniform.cells, "ppc" => uniform.ppc))
    mkpath(dir)
    variants = parse_step.(split(get(kv, "steps", "reference-sort4,reference-sort1,fast-sort4"), ','))
    foreach(v -> warm_up(v, θ, N, V, t_end, be, uniform), variants)
    for v in variants
        st, p, prob = start(θ, v; N, V, ppl, rows, ny, t_end, backend = be, uniform)
        nsteps = prob.nsteps
        run!(st, p, at - 1; observer = nothing)
        times = Dict(ph => 0.0 for ph in PHASES)
        for k in at:(at + nsplit - 1)
            timed_step!(st, p, k, times)
        end
        rest = nsteps - at - nsplit + 1
        sync(be)
        t0 = time_ns()
        for k in (at + nsplit):nsteps
            step!(st, p, k; observer = nothing)
        end
        sync(be)
        ms = (time_ns() - t0) / 1e6 / rest
        PMC.check_preconditions(st)
        ss, wss = PME.deposited_species(st), PME.deposited_workspaces(st)
        r = Dict{String,Any}("ms_per_step" => ms, "steps" => nsteps, "J" => objective(st, N, uniform),
                             "alive" => [alive_count(s) for s in ss], "capacity" => [PMC.capacity(s) for s in ss],
                             "births_delayed" => uniform === nothing ? PME.ionization_lost(st) : 0,
                             "scratch_MB" => PMC.sum_bytes(first(wss).flux) / 1e6,       # the species share it
                             "split_ms" => Dict(String(ph) => 1e3 * t / nsplit for (ph, t) in times))
        res[v.name] = r
        println("trapped.jl: $(v.name): $(round(ms; digits = 3)) ms per step, split ", join(("$ph $(round(r["split_ms"][String(ph)]; digits = 2))" for ph in PHASES), ", "),
                ", J ", r["J"], ", alive ", r["alive"])
        flush(stdout)
        open(io -> TOML.print(io, res), joinpath(dir, "result.toml"), "w")
        st = p = ss = wss = nothing
        release(be)
    end
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => basename(normpath(dir)), "generator" => "scripts/fast3d/trapped.jl", "work_package" => get(kv, "wp", any(v -> v.tile > 0, variants) ? "WP-122" : "WP-116"),
        "args" => join(ARGS, ' '), "backend" => backend_name, "gpu" => gpu, "float" => P == 0 ? string(V) : "Dual{$V,$P}",
        "outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(dir, "result.toml")))))
    return res
end

"A whole run of the case with few particles and rows, half of its steps timed, so that no kernel or method compiles in the measured one."
function warm_up(v, θ, N, V, t_end, be, uniform = nothing)
    small = uniform === nothing ? nothing : (; cells = 16, ppc = 2, steps = 20)
    st, p, prob = start(θ, v; N, V, small_case(N)..., t_end, backend = be, uniform = small)
    times = Dict(ph => 0.0 for ph in PHASES)
    for k in 1:prob.nsteps
        isodd(k) ? step!(st, p, k; observer = nothing) : timed_step!(st, p, k, times)
    end
    release(be)
    return nothing
end
small_case(N) = (; ppl = 8, rows = N == 3 ? 64 : 0, ny = 1)

"Whether `timed_step!` gives `step!`'s fields and particles bit for bit, in 2D and 3D, on the CPU backend on small runs."
function check()
    for (N, nsteps) in ((2, 60), (3, 8)), name in ("reference-sort4", "reference-sort1", "reference-sort4-tile4")
        v = parse_step(name)
        θ = Float32[TCASE.x0[i] for i in TCASE.free]
        (a, p, _), (b, _, _) = ntuple(_ -> start(θ, v; N, V = Float32, small_case(N)..., t_end = 300.0, backend = CPU()), 2)
        times = Dict(ph => 0.0 for ph in PHASES)
        for k in 1:nsteps
            step!(a, p, k; observer = nothing)
            timed_step!(b, p, k, times)
        end
        same = all(map(isequal, map(Array, Tuple(a.fields)), map(Array, Tuple(b.fields)))) &&
               all(map((x, y) -> isequal(x.u, y.u) && isequal(x.offset, y.offset) && isequal(x.status, y.status), a.species, b.species))
        same || error("$(N)D $name: the timed step does not have step!'s bits")
        println("check: $(N)D $name: the timed step has step!'s bits over $nsteps steps")
    end
    return true
end

"""
One row per step variant and commit of the run directories, the runs of one case and type together: the mean over the runs
that repeat one, whose J has to be the same bits. The speedup is against `reference`, the patches at commit 2662c478, where a
directory holds it, or else against `reference-sort4`, of the first directory that has it.
"""
function table(dirs)
    runs = map(d -> merge(TOML.parsefile(joinpath(d, "result.toml")), Dict("commit" => first(TOML.parsefile(joinpath(d, "manifest.toml"))["commit"], 8))), dirs)
    case(r) = (string(r["axes"], "D", haskey(r, "cells") ? " uniform, $(r["ppc"]^r["axes"]) per cell" : ""), r["partials"] == 0 ? r["float"] : "Dual{$(r["float"]),$(r["partials"])}")
    ms(x) = string(round(x; digits = 2))
    mean(f, vs) = sum(f, vs) / length(vs)
    phase(vs, ph) = mean(v -> v["split_ms"][String(ph)], vs)
    total(vs) = sum(ph -> phase(vs, ph), PHASES)
    rest(vs) = mean(v -> v["ms_per_step"], vs)
    println("| case | type | step | commit | runs | ", join(PHASES, " | "), " | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |")
    println("|", repeat("---|", 11 + length(PHASES)))
    for c in unique(map(case, runs))
        mine = [((k, r["commit"]), r[k]) for r in runs if case(r) == c for k in keys(r) if r[k] isa Dict]
        steps = [(key, [v for (k, v) in mine if k == key]) for key in unique(map(first, mine))]
        for ((k, commit), vs) in steps
            allequal(v["J"] for v in vs) || error("$(c[1]) $(c[2]) $k: the runs at $commit give different J")
        end
        i = findfirst(x -> x[1][1] == "reference", steps)
        i === nothing && (i = findfirst(x -> x[1][1] == "reference-sort4", steps))
        ref = i === nothing ? nothing : steps[i][2]
        speed(f, vs) = ref === nothing ? "" : string(round(f(ref) / f(vs); digits = 2))
        for ((k, commit), vs) in sort(steps; by = x -> (x[2] !== ref, total(x[2])))
            J = first(vs)["J"]
            dJ = ref === nothing || vs === ref ? "" : string(round(maximum(abs.(J .- first(ref)["J"]) ./ abs.(first(ref)["J"])); sigdigits = 2))
            println("| $(c[1]) | $(c[2]) | $k | $commit | $(length(vs)) | ", join((ms(phase(vs, ph)) for ph in PHASES), " | "), " | $(ms(total(vs))) | $(speed(total, vs)) | ",
                    "$(ms(rest(vs))) | $(speed(rest, vs)) | $dJ | $(first(vs)["births_delayed"]) |")
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = isempty(ARGS) ? "check" : ARGS[1]
    cmd == "check" ? check() : cmd == "run" ? run_case(ARGS[2], ARGS[3], parse_kv(ARGS[4:end])) : cmd == "table" ? table(ARGS[2:end]) :
        error("trapped.jl: run, check or table")
end
