# Why Fast mode (atomic deposition) does not pay off in 3D, and what would make it (#550).
#
#   julia +1.13 --project=scripts scripts/fast3d/fast3d.jl run <cpu|cuda> <tag> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/fast3d.jl check                      # CPU, the variants against the module's step!
#   julia +1.13 --project=scripts scripts/fast3d/fast3d.jl plot <run dir>              # figures with their sidecars
#   julia +1.13 --project=scripts scripts/fast3d/fast3d.jl summary <summary.json> <out>  # the sizes figure of a summary
#   julia +1.13 --project=scripts scripts/fast3d/fast3d.jl profile <cpu|cuda> <out.toml> [key=value ...]  # the workload of counters.jl
#
# The case is the `uniform` plasma of WP-090's 3D GPU benchmark against PIConGPU: electrons on a quiet
# lattice in a periodic cube of λ₀/32 cells, 0.072 n_c, v_th = 0.05 c per component, Δt at 0.95 of
# the 3D Courant limit; quadratic shape, Esirkepov, Boris, Yee, no filter, no output in the loop.
# Each size of `cells` runs every variant of `variants` in one process:
#
# - `reference`: the module's step in Reference mode (the full sort of every step, the patch flux);
# - `fast`: the module's step in Fast mode (atomic flux, the particles never sorted), which leaves
#   out the adds of values that are zero by construction (WP-106: a particle whose old and new
#   stencils start on the same node along an axis adds nothing on its frame's last node across that
#   axis, 81 of the 144 adds at order 2 when it crosses no node boundary);
# - `fast-all`: Fast with every one of the 144 values added (the atomic flux before WP-106, a
#   kernel of this script on the engine's helpers); bitwise `fast` on one thread;
# - `fast-sort<K>`, `fast-all-sort<K>`: either, with the module's sort period
#   `EMNumerics(; fast_sort = K)` (the gather and the atomics see the particles in cell order again).
#
# Per run: step 1 (it compiles), then `split` steps with the device synchronized around each phase
# (the early split: push with gather, sort, current deposition with fold, field solve), then the
# block-timed steps to `steps` (the device synchronized every `block` steps: the trajectory of
# seconds per step, which shows Fast's slowdown as the particles lose the load's order), then
# `split` more phase-timed steps (the late split). Fast()'s adds and the nonzero flux values per
# particle are counted on the last state. Outputs: scripts/runs/fast3d-<tag>/results.json, table.md
# and manifest.toml.
#
# Keys (defaults): cells=64,96,128 (cubes) ppc=2x2x2 steps=400 block=20 split=5 float=32
# variants=reference,fast,fast-all,fast-sort10,fast-all-sort10,fast-sort50

using ParticleMesh, ParticleMeshElectromagnetic, KernelAbstractions
using JSON, TOML, Dates
const PME = ParticleMeshElectromagnetic
const PMC = ParticleMesh.ParticleMeshCore
const REPO = normpath(joinpath(@__DIR__, "..", ".."))
using RunManifests: write_manifest, file_hash

const CMD = isempty(ARGS) ? "check" : ARGS[1]
if CMD in ("run", "profile") && length(ARGS) >= 2 && ARGS[2] == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
end
CMD == "profile" && length(ARGS) >= 2 && ARGS[2] == "cuda" && @eval begin
    using CUDA: CUDA   # GPUDiagnostics' CUDA extension
    using GPUDiagnostics: hw_counter_window
end
CMD in ("plot", "summary") && @eval using CairoMakie   # at top level, so the plots below see its names

# --- the case -------------------------------------------------------------------------------------

"WP-090's uniform plasma on `cells` with `ppc`, in T."
function uniform_problem(cells::NTuple{3,Int}, ppc::NTuple{3,Int}, steps; T = Float32)
    dx = 2π / 32
    dt = 0.95 / sqrt(3 / dx^2)
    L = ntuple(k -> T(cells[k] * dx), 3)
    v = T(0.05)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(0.072), zero(T), (1, 0, 0), ppc, (zero(T), zero(T), zero(T)), (v, v, v), 1)
    return EMProblem("fast3d-$(join(cells, 'x'))", L, cells, T(dt), steps, (e,), 1, (1, 0, 0))
end

numerics(v) = EMNumerics(; shape = Quadratic, mode = v.mode, pusher = Boris(), solver = Yee(), current = Esirkepov(), fast_sort = v.every)

"A variant's name parsed: the module mode, whether the flux adds every value of the frame, the sort period (0: never)."
function parse_variant(v::AbstractString)
    v == "reference" && return (; name = v, mode = Reference(), all = false, every = 0)
    m = match(r"^fast(-all)?(?:-sort(\d+))?$", v)
    m === nothing && error("variant $v: reference, fast, fast-all, fast-sort<K> or fast-all-sort<K>")
    return (; name = v, mode = Fast(), all = m[1] !== nothing, every = m[2] === nothing ? 0 : parse(Int, m[2]))
end

# --- Fast()'s atomic flux without WP-106's skip: every value of the particle's frame added --------

@kernel function flux_atomic_all_kernel!(Jx, Jy, Jz, s, shape, st::NTuple{N,Any}, n::NTuple{N,Int32}, g::Int32, sx, quantities) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
        full = ntuple(_ -> true, Val(N))
        b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(N)), ax)
        PMC.atomic_component!(Jx, Val(1), s, i, ax, b, sx, quantities[1], full)
        PMC.atomic_component!(Jy, Val(2), s, i, ax, b, sx, quantities[2], full)
        PMC.atomic_component!(Jz, Val(3), s, i, ax, b, sx, quantities[3], full)
    end
end

function deposit_all!(st)
    (; numerics, grid, fields, dt) = st
    s = only(st.species)
    sx = map(h -> h / dt, PMC.cellsize(grid))
    q = (PMC.NoQuantity(), PMC.NoQuantity(), PMC.NoQuantity())
    flux_atomic_all_kernel!(get_backend(s))(fields.Jx, fields.Jy, fields.Jz, s, numerics.shape, PME.rho_stagger(Val(3)), Int32.(grid.n),
                                            Int32(PMC.guards(grid)), sx, q; ndrange = PMC.capacity(s))
    return nothing
end

unval(::Val{G}) where {G} = G

# The adds the engine's Fast() makes for one component (`fast_flux_kept`, counted per axis) and
# how many of the component's values are nonzero.
@inline function component_counts(vC::Val, s, i, ax, sx, full::NTuple{N,Bool}) where {N}
    kind = PMC.flux_kind(vC, Val(N))
    parts = PMC.flux_parts(kind, s, i, ax, sx, PMC.NoQuantity(), Val(false))
    v = PMC.flux_values(kind, parts)
    D = PMC.flux_dims(kind, parts)
    G = unval(PMC.guarded_axes(kind, Val(N)))
    kept = Int32(prod(ntuple(d -> (d in G && !full[d]) ? D[d] - 1 : D[d], Val(N))))
    nz = Int32(0)
    for x in v
        nz += !iszero(x)
    end
    return kept, nz
end

@kernel function count_kernel!(kept, nonzero, s, shape, st::NTuple{N,Any}, n::NTuple{N,Int32}, sx) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
        full = PMC.particle_full(s, i, shape, st, n)
        k1, z1 = component_counts(Val(1), s, i, ax, sx, full)
        k2, z2 = component_counts(Val(2), s, i, ax, sx, full)
        k3, z3 = component_counts(Val(3), s, i, ax, sx, full)
        kept[i] = k1 + k2 + k3
        nonzero[i] = z1 + z2 + z3
    else
        kept[i] = Int32(0)
        nonzero[i] = Int32(0)
    end
end

"The mean count per alive particle, on the state's last move, of Fast()'s adds and of the nonzero values among the 3(P + 1)(P + 2)² of its frame."
function flux_counts(st)
    s = only(st.species)
    be = get_backend(s)
    kept = KernelAbstractions.zeros(be, Int32, PMC.capacity(s))
    nonzero = KernelAbstractions.zeros(be, Int32, PMC.capacity(s))
    sx = map(h -> h / st.dt, PMC.cellsize(st.grid))
    count_kernel!(be)(kept, nonzero, s, st.numerics.shape, PME.rho_stagger(Val(3)), Int32.(PMC.ncells(st.grid)), sx; ndrange = PMC.capacity(s))
    KernelAbstractions.synchronize(be)
    np = alive_count(s)
    return (; adds = sum(Int64, kept) / np, nonzero = sum(Int64, nonzero) / np)
end

# --- the step, phase by phase ---------------------------------------------------------------------

const PHASES = (:sort, :push, :deposit, :fields)

function phase!(f, times, phase, be)
    times === nothing && return f()
    KernelAbstractions.synchronize(be)
    t0 = time_ns()
    f()
    KernelAbstractions.synchronize(be)
    times[phase] += (time_ns() - t0) / 1e9
    return nothing
end

"""
    variant_step!(st, p, k, v; times = nothing)

The module's `step!` (lib/ParticleMeshElectromagnetic/src/step.jl) for the periodic 3D plasma (no
witness, dopant, window, open axis, modifier, filter or observer), with the variant's sort and
flux; with `times`, the device synchronized around each phase and its seconds added there.
`check` holds it to `step!`'s bits for `reference` and `fast`.
"""
function variant_step!(st, p, k, v; times = nothing)
    (; numerics, grid, fields, dt) = st
    s, ws = only(st.species), only(st.ws)
    be = get_backend(s)
    n = Int32.(grid.n)
    g = Int32(PMC.guards(grid))
    dt_dx = map(h -> dt / h, grid.dx)
    T = eltype(st.ρ)
    st.fresh[] = false
    v.every > 0 && (k - 1) % v.every == 0 && phase!(() -> PME.fast_sort!(st, k), times, :sort, be)
    pf = PME.particle_fields(st)
    phase!(times, :push, be) do
        PMC.launcher(PME.push_kernel!, be, nothing)(s, pf, numerics.pusher, PME.read_shape(numerics), g, s.q / s.m * dt / 2, dt_dx, n;
                                                    ndrange = PMC.capacity(s))
    end
    PME.sorts(st, s) && phase!(() -> PMC.resort_by_cell!(s, grid, ws), times, :sort, be)
    phase!(times, :deposit, be) do
        fill!(fields.Jx, zero(T))
        fill!(fields.Jy, zero(T))
        fill!(fields.Jz, zero(T))
        if v.all
            deposit_all!(st)
        else
            deposit_flux!(PME.deposit_mode(st, s), fields.Jx, fields.Jy, fields.Jz, s, numerics.shape, PME.rho_stagger(Val(3)), grid, ws; dt)
        end
        foreach(J -> PMC.fold_guards!(J, grid), (fields.Jx, fields.Jy, fields.Jz))
    end
    phase!(() -> PME.solve_fields!(numerics.solver, fields, grid, dt, st.modifiers, p, k), times, :fields, be)
    return st
end

sync(be) = KernelAbstractions.synchronize(be)

function new_state(cells, ppc, steps, v, be, T)
    prob = uniform_problem(cells, ppc, steps; T)
    st = EMState(prob, numerics(v); record = (), backend = be)
    p = params(prob)
    initialize!(st, p)
    sync(be)
    return st, p
end

function split_steps!(st, p, v, be, ks)
    times = Dict(ph => 0.0 for ph in PHASES)
    for k in ks
        variant_step!(st, p, k, v; times)
    end
    return Dict(String(ph) => 1e3 * times[ph] / length(ks) for ph in PHASES)    # ms per step
end

"One variant on one size: the early and late splits, the block trajectory, the zero fraction."
function run_one(cells, ppc, steps, block, split, v, be, T)
    t0 = time()
    st, p = new_state(cells, ppc, steps + 2split + 1, v, be, T)
    np = alive_count(only(st.species))
    t_ready = time()
    variant_step!(st, p, 1, v)
    sync(be)
    t_first = time() - t_ready
    early = split_steps!(st, p, v, be, 2:(split + 1))
    k0 = split + 2
    marks = Tuple{Int,Float64}[]
    sync(be)
    t1 = time_ns()
    push!(marks, (k0 - 1, 0.0))
    for k in k0:(k0 + steps - 1)
        variant_step!(st, p, k, v)
        if (k - k0 + 1) % block == 0
            sync(be)
            push!(marks, (k, (time_ns() - t1) / 1e9))
        end
    end
    kl = k0 + steps
    late = split_steps!(st, p, v, be, kl:(kl + split - 1))
    counts = flux_counts(st)
    per_block = [1e3 * (marks[j][2] - marks[j - 1][2]) / (marks[j][1] - marks[j - 1][1]) for j in 2:length(marks)]
    out = Dict{String,Any}("variant" => v.name, "cells" => collect(cells), "ppc" => collect(ppc), "particles" => np,
        "setup_seconds" => t_ready - t0, "first_step_seconds" => t_first, "split_early_ms" => early, "split_late_ms" => late,
        "marks" => [[m[1], m[2]] for m in marks], "ms_per_step_blocks" => per_block,
        "ms_per_step_first_block" => per_block[1], "ms_per_step_last_block" => per_block[end],
        "ns_per_particle_step_last_block" => 1e6 * per_block[end] / np,
        "flux_adds_per_particle" => v.all ? 144.0 : counts.adds, "flux_nonzero_per_particle" => counts.nonzero, "flux_values_per_particle" => 144)
    @info "$(join(cells, '×')) ppc $(join(ppc, '×')) $(v.name): first block $(round(per_block[1]; digits = 3)) ms/step, last $(round(per_block[end]; digits = 3)) ms/step, " *
          "flux adds $(round(v.all ? 144.0 : counts.adds; digits = 1)) of 144, nonzero values $(round(counts.nonzero; digits = 1))" early late
    st = nothing
    return out
end

function release(be)
    GC.gc(true)
    be isa CPU || CUDACore.reclaim()
    return nothing
end

parse_kv(args) = Dict(String(a[1]) => String(a[2]) for a in (split(x, '='; limit = 2) for x in args))

function run_sweep(backend_name, tag, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    sizes = parse.(Int, split(get(kv, "cells", "64,96,128"), ','))
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))
    steps = parse(Int, get(kv, "steps", "400"))
    block = parse(Int, get(kv, "block", "20"))
    split_n = parse(Int, get(kv, "split", "5"))
    T = get(kv, "float", "32") == "64" ? Float64 : Float32
    variants = parse_variant.(split(get(kv, "variants", "reference,fast,fast-all,fast-sort10,fast-all-sort10,fast-sort50"), ','))
    steps % block == 0 || error("steps must be a multiple of block")
    dir = joinpath(REPO, "scripts", "runs", "fast3d-$tag")
    mkpath(dir)
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    results = Any[]
    meta = Dict{String,Any}("tag" => tag, "backend" => backend_name, "gpu" => gpu, "cpu" => Sys.cpu_info()[1].model,
        "threads" => Threads.nthreads(), "julia" => string(VERSION), "float" => string(T), "steps" => steps, "block" => block,
        "split" => split_n, "ppc" => collect(ppc), "cells" => sizes, "variants" => [v.name for v in variants],
        "started" => string(now(UTC)))
    for c in sizes, v in variants
        push!(results, run_one((c, c, c), ppc, steps, block, split_n, v, be, T))
        release(be)
        open(io -> JSON.print(io, Dict("meta" => meta, "results" => results), 2), joinpath(dir, "results.json"), "w")
    end
    write(joinpath(dir, "table.md"), table(results))
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => "fast3d-$tag", "work_package" => "#550",
        "generator" => "scripts/fast3d/fast3d.jl", "args" => join(ARGS, ' '), "backend" => backend_name, "gpu" => gpu, "float" => string(T),
        "outputs" => Dict(f => "sha256:" * file_hash(joinpath(dir, f)) for f in ("results.json", "table.md"))))
    print(table(results))
    return dir
end

"""
    profile(backend_name, out, kv)

The workload of `counters.jl`: one variant on one size, run unprofiled to step `at`, then `tsteps`
steps timed, then `window` steps inside GPUDiagnostics' profiling window (`hw_counter_window`),
which an Nsight Compute started with `profile_from_start = false` profiles and nothing else does.
Without ncu it is a plain run. Keys (defaults): cells=128 ppc=2x2x2 variant=fast-sort5 at=400
tsteps=20 window=5 float=32. `window` = 5 holds one sort of `fast-sort5` (at step `at` + `tsteps`
+ 1 when that is 1 mod 5). `out` gets the case, the steps, ms per step and the particle count.
"""
function profile(backend_name, out, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    c = parse(Int, get(kv, "cells", "128"))
    cells = (c, c, c)
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))
    v = parse_variant(get(kv, "variant", "fast-sort5"))
    at = parse(Int, get(kv, "at", "400"))
    tsteps = parse(Int, get(kv, "tsteps", "20"))
    window = parse(Int, get(kv, "window", "5"))
    T = get(kv, "float", "32") == "64" ? Float64 : Float32
    kend = at + tsteps + window - 1
    st, p = new_state(cells, ppc, kend, v, be, T)
    for k in 1:(at - 1)
        variant_step!(st, p, k, v)
    end
    sync(be)
    t = @elapsed begin
        for k in at:(at + tsteps - 1)
            variant_step!(st, p, k, v)
        end
        sync(be)
    end
    kw = at + tsteps
    work() = (for k in kw:kend; variant_step!(st, p, k, v); end; sync(be))
    be isa CPU ? work() : hw_counter_window(work, be)
    s = only(st.species)
    info = Dict{String,Any}("variant" => v.name, "cells" => collect(cells), "ppc" => collect(ppc), "float" => string(T),
        "particles" => alive_count(s), "capacity" => PMC.capacity(s), "first_timed_step" => at, "timed_steps" => tsteps,
        "ms_per_step" => 1e3 * t / tsteps, "window_first_step" => kw, "window_steps" => window,
        "sorts_in_window" => v.every > 0 ? count(k -> (k - 1) % v.every == 0, kw:kend) : (v.mode isa Reference ? window : 0),
        "gpu" => be isa CPU ? "none" : string(CUDACore.name(CUDACore.device())), "keys" => kv)
    mkpath(dirname(abspath(out)))
    open(io -> TOML.print(io, info), out, "w")
    println("fast3d.jl profile: ", v.name, " ", join(cells, 'x'), " ppc ", join(ppc, 'x'), ": ", round(1e3 * t / tsteps; digits = 3),
            " ms per step at step ", at, "; window at steps ", kw, " to ", kend)
    return info
end

fmt(x) = string(round(x; sigdigits = 3))

function table(results)
    io = IOBuffer()
    println(io, "| Cells | Particles | Variant | ms/step, steps $(results[1]["marks"][1][1] + 1)+ (first block) | ms/step, last block | ns per particle-step, last block | ",
            "late split: sort / push / deposit / fields (ms) | flux adds / nonzero values of 144 |")
    println(io, "|---|---|---|---|---|---|---|---|")
    for r in results
        l = r["split_late_ms"]
        println(io, "| $(join(r["cells"], '×')) | $(r["particles"]) | $(r["variant"]) | $(fmt(r["ms_per_step_first_block"])) | $(fmt(r["ms_per_step_last_block"])) | ",
                "$(fmt(r["ns_per_particle_step_last_block"])) | $(fmt(l["sort"])) / $(fmt(l["push"])) / $(fmt(l["deposit"])) / $(fmt(l["fields"])) | ",
                "$(fmt(r["flux_adds_per_particle"])) / $(fmt(r["flux_nonzero_per_particle"])) |")
    end
    return String(take!(io))
end

# --- check: the variants against the module's step! on the CPU ----------------------------------

function state_arrays(st)
    s = only(st.species)
    f = st.fields
    return (Array.(s.cell)..., Array.(s.offset)..., Array.(s.u)..., Array(s.w), Array(f.Ex), Array(f.Ey), Array(f.Ez), Array(f.Bx), Array(f.By), Array(f.Bz),
            Array(f.Jx), Array(f.Jy), Array(f.Jz))
end

function check()
    be = CPU()
    cells, ppc, nsteps = (12, 10, 8), (2, 2, 2), 6
    worst = 0.0
    one = Threads.nthreads() == 1
    for (vname, against, bitwise) in (("reference", "reference", true), ("fast", "fast", one), ("fast-all", "fast", one),
                                      ("fast-sort2", "fast-sort2", one), ("fast-all-sort3", "fast-sort3", one), ("fast-sort2", "fast", false))
        v, a = parse_variant(vname), parse_variant(against)
        st, p = new_state(cells, ppc, nsteps, v, be, Float64)
        ref, pr = new_state(cells, ppc, nsteps, a, be, Float64)
        for k in 1:nsteps
            variant_step!(st, p, k, v; times = isodd(k) ? Dict(ph => 0.0 for ph in PHASES) : nothing)
            step!(ref, pr, k; observer = nothing)
        end
        x, y = state_arrays(st), state_arrays(ref)
        if bitwise
            all(map(==, x, y)) || error("$vname is not bitwise the module's $against step")
            println("check: $vname is bitwise the module's $against step over $nsteps steps")
        else
            # a sort permutes the particles: compare the fields, which do not depend on the order but through roundoff
            e = maximum(j -> maximum(abs, x[j] .- y[j]) / max(maximum(abs, y[j]), eps()), 11:length(x))
            sort(Array(only(st.species).w)) == sort(Array(only(ref.species).w)) || error("$vname: the weights differ as sets")
            e < 1e-10 || error("$vname: fields differ from the module's $against step by $e (relative)")
            worst = max(worst, e)
            println("check: $vname's fields match the module's $against step to $(fmt(e)) relative over $nsteps steps")
        end
        c = flux_counts(st)
        0 < c.nonzero <= c.adds <= 144 || error("counts $c out of range: the adds Fast() makes hold every nonzero value")
        println("check: $vname: $(fmt(c.adds)) adds and $(fmt(c.nonzero)) nonzero flux values of 144 per particle on the last move")
    end
    return worst
end

# --- plot -----------------------------------------------------------------------------------------

function plot_run(dir)
    R = JSON.parsefile(joinpath(dir, "results.json"))
    res = R["results"]
    sizes = unique(r["cells"][1] for r in res)
    variants = unique(r["variant"] for r in res)
    fig = Figure(; size = (420 * length(sizes), 360))
    side = Dict{String,Any}("meta" => R["meta"], "series" => Any[])
    for (j, c) in enumerate(sizes)
        ax = Axis(fig[1, j]; title = "$(c)³, $(join(R["meta"]["ppc"], '×')) per cell", xlabel = "step",
                               ylabel = j == 1 ? "ns per particle-step" : "")
        for v in variants
            r = only(filter(r -> r["cells"][1] == c && r["variant"] == v, res))
            ks = [m[1] for m in r["marks"][2:end]]
            y = 1e6 .* r["ms_per_step_blocks"] ./ r["particles"]
            lines!(ax, ks, y; label = v)
            push!(side["series"], Dict("cells" => c, "variant" => v, "step" => ks, "ns_per_particle_step" => y))
        end
        j == length(sizes) && axislegend(ax; position = :lt, labelsize = 10)
    end
    save(joinpath(dir, "trajectory.png"), fig)
    open(io -> JSON.print(io, side, 2), joinpath(dir, "trajectory.json"), "w")
    println("wrote $(joinpath(dir, "trajectory.png"))")
end

"""
    plot_summary(json, out)

The figure of a summary file (ms per step of the first and last block per size and variant, as
/mnt/project-files/fast3d/summary-5090.json holds them): ns per particle-step against the cells per
side, one panel per lattice, as `out`.png with `out`.json.
"""
function plot_summary(file, out)
    S = JSON.parsefile(file)
    keys_ = filter(k -> k != "source", collect(keys(S)))
    sort!(keys_; by = k -> -parse(Int, k[2:end]))
    fig = Figure(; size = (1000, 380))
    side = Dict{String,Any}("source" => S["source"], "panels" => Any[])
    for (j, k) in enumerate(keys_)
        P = S[k]
        ax = Axis(fig[1, j]; title = "$(k[2:end]) particle$(k == "p1" ? "" : "s") per cell, last block", xlabel = "cells per side",
                  ylabel = j == 1 ? "ns per particle-step" : "", xticks = P["cells"])
        panel = Dict{String,Any}("ppc" => k, "cells" => P["cells"], "series" => Dict{String,Any}())
        known = ("reference", "fast-all", "fast", "fast-nz", "fast-sort50", "fast-sort10", "fast-all-sort10", "fast-nz-sort10")
        for v in [filter(in(keys(P["last"])), collect(known)); sort(filter(!in(known), collect(keys(P["last"]))))]
            y = 1e6 .* Float64.(P["last"][v]) ./ P["particles"]
            scatterlines!(ax, P["cells"], y; label = v, linestyle = v == "reference" ? :dash : :solid)
            panel["series"][v] = y
        end
        ylims!(ax, 0, nothing)
        push!(side["panels"], panel)
    end
    Legend(fig[1, length(keys_) + 1], content(fig[1, 1]); labelsize = 11)
    save(out * ".png", fig)
    open(io -> JSON.print(io, side, 2), out * ".json", "w")
    println("wrote $out.png")
end

if abspath(PROGRAM_FILE) == @__FILE__
    if CMD == "check"
        check()
    elseif CMD == "run"
        run_sweep(ARGS[2], ARGS[3], parse_kv(ARGS[4:end]))
    elseif CMD == "plot"
        plot_run(ARGS[2])
    elseif CMD == "summary"
        plot_summary(ARGS[2], ARGS[3])
    elseif CMD == "profile"
        profile(ARGS[2], ARGS[3], parse_kv(ARGS[4:end]))
    else
        error("fast3d.jl: run, check, plot, summary or profile")
    end
end
