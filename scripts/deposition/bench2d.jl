# The engine's sort and 2D flux deposition against the prototypes of proto.jl, on states of the
# WP-045 case (scripts/optim/wake2d_case.jl):
#
#   julia +1.13 -t 4 --project=scripts scripts/deposition/bench2d.jl [cpu|cuda] [S,M,L] [f32,f64,d32,d64,d32x3]
#
# Per size and element type the case runs to its end in Reference mode; one more push and a sort
# give the sorted state every deposition variant is timed on, and one further push the unsorted
# state (with the segments of the sort before it) that the sorts are timed on, the engine's sort
# from the last order (`resort_by_cell!`, WP-041) among them where the engine has it, with the full
# sort in that sort's workspace (its gather is another one), and the engine's deposition and sort by
# nearest-node bins (WP-041) where the engine has them. Each time is the least of 9 calls,
# with the device waited for. Every variant is compared with the engine on the
# same state before it is timed (the incremental sort bitwise, the depositions to roundoff), and
# the differences are in the output. Writes `bench2d.json`, `tables.md` and a manifest into
# scripts/runs/deposition-bench2d-<backend>-<time>/. `PM_BENCH_ONLY` (substrings of the row names,
# separated by commas) limits a run to the rows that match.
include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
include(joinpath(@__DIR__, "..", "optim", "wake2d_case.jl"))
include(joinpath(@__DIR__, "common.jl"))

const PME = ParticleMeshElectromagnetic

const BACKEND_NAME = isempty(ARGS) ? "cpu" : ARGS[1]
if BACKEND_NAME == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
    @eval const BE = CUDABackend()
elseif BACKEND_NAME == "cpu"
    const BE = CPU()
else
    error("bench2d.jl: the first argument is cpu or cuda, got $BACKEND_NAME")
end

const ONLY = filter(!isempty, split(get(ENV, "PM_BENCH_ONLY", ""), ","))
wanted(name) = isempty(ONLY) || any(o -> occursin(o, name), ONLY)

"The sizes: the case's box at `ppl` cells per wavelength along x, Δy = `dy_cells`·Δx, run to t ≈ 185."
const SIZES = Dict("S" => (ppl = 16, dy_cells = 4, ppc = (2, 2), nsteps = 512),
                   "M" => (ppl = 32, dy_cells = 4, ppc = (4, 4), nsteps = 1024),
                   "L" => (ppl = 32, dy_cells = 1, ppc = (4, 4), nsteps = 1400))

d2(::Type{T}) where {T} = (Dual{Nothing}(T(7), one(T), zero(T)), Dual{Nothing}(T(100), zero(T), one(T)))
"The two parameters with three partials, the width of the A8 test matrix: the third repeats the second's direction."
d3(::Type{T}) where {T} = (Dual{Nothing}(T(7), one(T), zero(T), zero(T)), Dual{Nothing}(T(100), zero(T), one(T), one(T)))
const ELEMENTS = Dict("f32" => ("Float32", (7.0f0, 100.0f0)), "f64" => ("Float64", (7.0, 100.0)),
                      "d32" => ("Dual{Float32,2}", d2(Float32)), "d64" => ("Dual{Float64,2}", d2(Float64)),
                      "d32x3" => ("Dual{Float32,3}", d3(Float32)))

# The patch kernel's last arguments on a tree with the precondition flags (WP-100): none, the bins, the bins per axis.
patch_checks(ws, n) = isdefined(PMC, :PRECONDITIONS) ? (nothing, ws.bins, Int32.(PMC.nbins(ws.bins, Tuple(n)))) : ()

"The module's push of one step, and the window's retirement after it (step.jl)."
function push_once!(st)
    (; numerics, grid, fields, dt) = st
    wgs = numerics.workgroupsize
    for s in st.species
        PME.launcher(PME.push_kernel!, get_backend(s), wgs)(s, fields, numerics.pusher, numerics.shape, Int32(guards(grid)), s.q / s.m * dt / 2,
                                                            map(h -> dt / h, grid.dx), Int32.(grid.n); ndrange = capacity(s))
    end
    PME.retire_x!(PME.window_frame(st), st)
    return st
end

"The module's numerics with the sort by cell, which every prototype here assumes; the engine's nearest-node bins (WP-041) have rows of their own."
numerics(mode) = :node_bins in fieldnames(EMNumerics) ? EMNumerics(; mode, node_bins = false) : EMNumerics(; mode)

function final_state(x, size, mode)
    prob = wake_problem(x...; SIZES[size]...)
    st = EMState(prob, numerics(mode); backend = BE, record = ())
    initialize!(st, prob)
    run!(st, params(prob), prob.nsteps)
    return st
end

"A copy of the species with its slots in a random order."
function shuffled(s)
    c = copy_species(s)
    perm = randperm(Xoshiro(3), PMC.capacity(s))
    foreach((a, b) -> copyto!(a, Array(b)[perm]), species_arrays(c), species_arrays(s))
    return c
end

ms(t) = 1e3 * t

"The engine's 2D flux through its public `deposit_flux!`, `components` of the three per launch (`nothing`: all three)."
engine_flux!(mode, a, s, shape, stg, grid, ws, dt, qz; components = nothing) =
    PMC.deposit_flux!(mode, a..., s, shape, stg, grid, ws; dt, quantity_z = qz, components)

function measure(size, label, x)
    st = final_state(x, size, Reference())
    s, ws, grid = st.species[1], st.ws[1], st.grid
    T = eltype(s)
    shape, stg = st.numerics.shape, PME.rho_stagger(Val(2))
    qz = PME.transverse_currents(Val(2)).quantity_z
    dt = st.dt
    sx = map(h -> h / dt, grid.dx)
    n = Int32.(grid.n)
    J = zero_fields(BE, T, grid)
    fresh() = zero_fields(BE, T, grid)
    seg = (ws.seg_start, ws.seg_stop)
    time_ = Dict{String,Any}()
    diff = Dict{String,Any}()

    # the sorted state: every deposition variant
    push_once!(st)
    sort_by_cell!(s, grid, ws)
    V = copy_species(s)
    segV = map(copy, seg)
    alive = alive_count(s)
    ref = fresh()
    engine_flux!(Reference(), ref, s, shape, stg, grid, ws, dt, qz)
    folded(a) = (foreach(x -> fold_guards!(x, grid), a); a)
    ref_folded = folded(map(copy, ref))
    timed!(f, name; kw...) = wanted(name) && (time_[name] = ms(least(f, BE; kw...)); nothing)
    function variant!(f, name; fold = false)                     # `fold`: the variant bins its particles in other cells at the seam
        wanted(name) || return nothing
        diff[name] = fold ? field_difference(folded(f(fresh())), ref_folded) : field_difference(f(fresh()), ref)
        time_[name] = ms(least(() -> f(J), BE))
        return nothing
    end
    timed!(() -> push_once!(st), "push"; setup = () -> restore!(s, V))
    restore!(s, V)
    variant!(a -> engine_flux!(Reference(), a, s, shape, stg, grid, ws, dt, qz), "engine: patch + reduce")
    M = PMC.flux_widths(shape, stg)
    frame = PMC.CellFrame()
    ranges = ntuple(C -> (C, (C - 1) * prod(M), 0, prod(M)), 3)   # all of the three components in one launch: (component, offset, first value, values)
    timed!("engine: patch kernel alone") do
        PMC.item_launcher(PMC.flux_patch_kernel!, BE, nothing)(ws.flux_patch, s, seg..., shape, stg, frame, n, sx,
                                                               (PMC.NoQuantity(), PMC.NoQuantity(), qz), ws.flux_layout,
                                                               PMC.closing(frame, Val(2)), Val(ranges), patch_checks(ws, n)...; ndrange = prod(n))
    end
    # the engine's patch with fewer components per launch (WP-041's `components`; one per launch is the study's choice for duals)
    for c in (1, 2)
        variant!(a -> engine_flux!(Reference(), a, s, shape, stg, grid, ws, dt, qz; components = c), "engine: patch + reduce, $c per launch")
    end
    if has_bins()
        # the engine's nearest-node bins: of the flux's shape and stagger on both axes (a periodic box), and with the cell on x, as
        # the module bins the species of a moving window; each on a copy of the state sorted by its bins
        for (tag, bins) in ((", node bins", PMC.NodeBins(shape, stg)), (", node bins on y", PMC.NodeBins(shape, (PME.cell_stagger(shape), stg[2]))))
            wanted("engine: patch + reduce" * tag) || continue
            sb = copy_species(s)
            wb = Workspace(sb, grid; flux = (shape, stg), bins)
            sort_by_cell!(sb, grid, wb)
            variant!(a -> engine_flux!(Reference(), a, sb, shape, stg, grid, wb, dt, qz), "engine: patch + reduce" * tag; fold = true)
        end
    end
    variant!(a -> deposit_patch!(a, s, factored_stencil, shape, stg, grid, ws, sx, qz), "patch, factored stencil")
    variant!(a -> deposit_patch!(a, s, :split, shape, stg, grid, ws, sx, qz), "patch, one component per launch")
    if wanted("nearest-node")
        stc = (Center(), Center())
        sh = half_cell_shifted(s, grid)
        wsh = Workspace(sh, grid; flux = (shape, stc))
        sort_by_cell!(sh, grid, wsh)
        variant!(a -> engine_flux!(Reference(), a, sh, shape, stc, grid, wsh, dt, qz), "patch, nearest-node binning (5 × 5)";
                 fold = true)
        variant!(a -> deposit_patch!(a, sh, factored_stencil, shape, stc, grid, wsh, sx, qz), "patch, nearest-node binning, factored stencil"; fold = true)
        variant!(a -> deposit_patch!(a, sh, :split, shape, stc, grid, wsh, sx, qz), "patch, nearest-node binning, one component per launch";
                 fold = true)
    end
    for (S, frame) in ((1, CellFrame()), (1, MinFrame()), (2, MinFrame()), (4, MinFrame()), (8, MinFrame()), (16, MinFrame()))
        name = "tiles S = $S" * (frame isa CellFrame ? ", cell frame" : "")
        wanted(name) || continue
        tb = TileBuffers(BE, T, grid, shape, stg, S)
        variant!(a -> deposit_tiles!(a, tb, s, frame, shape, stg, grid, seg..., sx, qz), name)
        BE isa CPU && S == 4 &&
            variant!(a -> deposit_tiles!(a, tb, s, frame, shape, stg, grid, seg..., sx, qz; launch = PMC.item_launcher), name * ", work-groups of one")
    end
    for S in (5, 8, 16)
        variant!(a -> deposit_coloured!(a, s, MinFrame(), shape, stg, grid, seg..., sx, qz, S), "coloured tiles S = $S")
        BE isa CPU && S == 8 &&
            variant!(a -> deposit_coloured!(a, s, MinFrame(), shape, stg, grid, seg..., sx, qz, S; launch = PMC.item_launcher),
                     "coloured tiles S = $S, work-groups of one")
    end
    if T <: AbstractFloat && wanted("atomics")
        variant!(a -> engine_flux!(Fast(), a, s, shape, stg, grid, ws, dt, qz), "engine atomics, sorted particles")
        variant!(a -> deposit_atomic!(a, s, MinFrame(), shape, stg, grid, sx, qz), "atomics 4 × 4, sorted particles")
        let r = shuffled(s)
            variant!(a -> engine_flux!(Fast(), a, r, shape, stg, grid, ws, dt, qz), "engine atomics, shuffled particles")
            variant!(a -> deposit_atomic!(a, r, MinFrame(), shape, stg, grid, sx, qz), "atomics 4 × 4, shuffled particles")
        end
    end

    # the unsorted state: the sorts
    # the sort by nearest-node bins starts from its own state, sorted by those bins before the push (after a sort by cell the
    # particles are out of the bins' order, which a sort pays for), and the state goes back to the one sorted by cell
    wb, Ub = nothing, nothing
    if has_bins() && wanted("engine sort_by_cell!, node bins")
        wb = Workspace(s, grid; bins = PMC.NodeBins(shape, stg))
        sort_by_cell!(s, grid, wb)
        push_once!(st)
        Ub = copy_species(s)
        restore!(s, V)
    end
    # where the engine has the sort from the last order: a workspace with the tail of a window's refill (one column of
    # cells), which sorts the sorted state once (the identity) and so knows its order
    wr = nothing
    if has_resort() && (wanted("engine resort_by_cell!") || wanted("engine sort_by_cell!, workspace with append"))
        wr = Workspace(s, grid; append = grid.n[2] * prod(SIZES[size].ppc))
        sort_by_cell!(s, grid, wr)
    end
    countV = copy(s.count)
    push_once!(st)
    U = copy_species(s)
    wsp = sortperm_workspace(ws)
    if wr !== nothing
        wanted("engine resort_by_cell!") && resort_row!(time_, diff, s, grid, wr, U, segV, countV)
        timed!(() -> sort_by_cell!(s, grid, wr), "engine sort_by_cell!, workspace with append"; setup = () -> restore!(s, U))
    end
    if wb !== nothing
        timed!(() -> sort_by_cell!(s, grid, wb), "engine sort_by_cell!, node bins"; setup = () -> restore!(s, Ub))
        # the same sort on the state sorted by cell before the push: what the order of the input is worth
        timed!(() -> sort_by_cell!(s, grid, wb), "engine sort_by_cell!, node bins, from the cells' order"; setup = () -> restore!(s, U))
    end
    timed!(() -> sort_by_cell!(s, grid, ws), "engine sort_by_cell!"; setup = () -> restore!(s, U))
    timed!("engine sort: keys and sortperm! alone"; setup = () -> restore!(s, U)) do
        engine_keys!(ws, s, grid)
        PMC.AK.sortperm!(ws.perm, ws.key; workspace = wsp)
    end
    if wanted("engine sort: keys, sort!")                         # the permutation from a plain sort of the keys (they end in the slot)
        restore!(s, U)
        engine_keys!(ws, s, grid)
        PMC.AK.sortperm!(ws.perm, ws.key; workspace = wsp)
        perm0 = Array(ws.perm)
        for (alg, tag) in (BE isa CPU ? ((PMC.AK.Auto(), "the default sort"),) : ((PMC.AK.MergeSort(), "merge sort"), (PMC.AK.RadixSort(), "radix sort")))
            name = "engine sort: keys, sort! (" * tag * ") and decode alone"
            wk = PMC.AK.workspace(PMC.AK.sort!, ws.key; alg)
            perm_by_key_sort!(ws, s, grid; alg, workspace = wk)
            diff[name] = Array(ws.perm) != perm0
            timed!(() -> perm_by_key_sort!(ws, s, grid; alg, workspace = wk), name; setup = () -> restore!(s, U))
        end
    end
    restore!(s, U)
    sort_by_cell!(s, grid, ws)                                   # the engine's result, to compare with
    n1 = alive_count(s)
    same_as_engine(b) = all(((p, q),) -> Array(p)[1:n1] == Array(q)[1:n1], zip(species_arrays(b.dst), species_arrays(s))) &&
                        Array(b.dst.status) == Array(s.status) && Array(b.seg_start) == Array(ws.seg_start) &&
                        Array(b.seg_stop) == Array(ws.seg_stop) && alive_count(b.dst) == n1
    for (name, make, sort!) in (("incremental sort", IncrementalSort, incremental_sort!), ("incremental sort, scatter form", ScatterSort, scatter_sort!),
                               ("incremental sort, permutation form", PermSort, perm_sort!))
        wanted(name) || continue
        b = make(s, grid)
        sort!(b, U, grid, segV...)
        diff[name] = !same_as_engine(b)
        b isa PermSort && timed!(() -> incremental_perm!(b, U, grid, segV...), "$name, the permutation alone")
        timed!(() -> sort!(b, U, grid, segV...), "$name, two buffers")
        work = copy_species(U)
        segW = map(copy, segV)
        timed!(() -> sort!(b, work, grid, segW...; copy_back = true), "$name, copied back";
               setup = () -> (restore!(work, U); foreach(copyto!, segW, segV)))
    end

    row = Dict{String,Any}("size" => size, "T" => label, "cells" => collect(grid.n), "ppc" => collect(SIZES[size].ppc), "steps" => SIZES[size].nsteps,
                           "alive" => alive, "capacity" => capacity(s), "ms" => time_, "difference" => diff)
    if T <: AbstractFloat && wanted("state of a Fast run")       # the state a Fast run leaves: its particles were never sorted
        sf = final_state(x, size, Fast())
        push_once!(sf)
        f = sf.species[1]
        row["alive_fast"] = count(==(PMC.ALIVE), Array(f.status))
        time_["engine atomics, state of a Fast run"] = ms(least(() -> engine_flux!(Fast(), J, f, shape, stg, grid, ws, dt, qz), BE))
        time_["atomics 4 × 4, state of a Fast run"] = ms(least(() -> deposit_atomic!(J, f, MinFrame(), shape, stg, grid, sx, qz), BE))
    end
    return row
end

fmt(x) = x >= 100 ? string(round(Int, x)) : x >= 10 ? string(round(x; digits = 1)) : x >= 1 ? string(round(x; digits = 2)) : string(round(x; sigdigits = 2))

function table(rows)
    io = IOBuffer()
    for size in unique(r["size"] for r in rows)
        rs = filter(r -> r["size"] == size, rows)
        r1 = first(rs)
        println(io, "Size $size: $(r1["cells"][1]) × $(r1["cells"][2]) cells, $(prod(r1["ppc"])) particles per cell, $(r1["alive"]) alive. Milliseconds per call.\n")
        println(io, "| | ", join(("`$(r["T"])`" for r in rs), " | "), " |")
        println(io, "|---|", join(("---" for _ in rs), "|"), "|")
        names = unique(vcat((collect(keys(r["ms"])) for r in rs)...))
        for name in sort(names)
            println(io, "| ", name, " | ", join((haskey(r["ms"], name) ? fmt(r["ms"][name]) : "" for r in rs), " | "), " |")
        end
        println(io)
    end
    return String(take!(io))
end

function main()
    sizes = length(ARGS) >= 2 ? split(ARGS[2], ",") : ["S"]
    elements = length(ARGS) >= 3 ? split(ARGS[3], ",") : ["f32", "f64", "d32", "d64"]
    gpu = BACKEND_NAME == "cuda" ? CUDACore.name(CUDACore.device()) : nothing
    extra = gpu === nothing ? Dict{String,Any}() : Dict{String,Any}("gpu" => gpu, "cudacore" => string(pkgversion(CUDACore)))
    dir = run_dir("bench2d-$BACKEND_NAME", @__FILE__; prefix = "deposition", work_package = "deposition study",
                  backend = BACKEND_NAME == "cuda" ? "KernelAbstractions CUDA (CUDACore)" : "KernelAbstractions CPU",
                  params = Dict{String,Any}("case" => "wake_problem(7, 100)", "sizes" => collect(String, sizes), "elements" => collect(String, elements),
                                            "only" => collect(String, ONLY)),
                  extra_inputs = [joinpath(@__DIR__, "..", "optim", "wake2d_case.jl"), joinpath(@__DIR__, "proto.jl"), joinpath(@__DIR__, "common.jl")],
                  extra)
    rows = Dict{String,Any}[]
    for size in sizes, e in elements
        label, x = ELEMENTS[e]
        push!(rows, measure(String(size), label, x))
        println(table(rows[end:end]))
        bad = filter(((k, v),) -> v isa Bool ? v : v > (occursin("32", label) ? 1e-3 : 1e-10), rows[end]["difference"])
        isempty(bad) || println("DIFFERENCES ABOVE ROUNDOFF: ", bad)
        open(io -> JSON.print(io, Dict("rows" => rows, "threads" => Threads.nthreads(), "cpu" => cpu_model(), "gpu" => gpu, "backend" => BACKEND_NAME), 2),
             joinpath(dir, "bench2d.json"), "w")
    end
    write(joinpath(dir, "tables.md"), table(rows))
    println("wrote ", relpath(dir, REPO))
    return dir
end

Base.invokelatest(main)
