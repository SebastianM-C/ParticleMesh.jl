# A prototype of a deterministic tile deposit for Reference() at N = 3: the engine's per-bin
# patches summed in shared memory per tile of bins instead of going through DRAM. Not adopted:
# it pays in Float32 only (reports/wp-115-tile-deposit.md).
#
#   julia +1.13 --project=scripts scripts/fast3d/tiles.jl check                       # CPU: against the engine's Reference, bits across reruns
#   julia +1.13 --project=scripts scripts/fast3d/tiles.jl time <cpu|cuda> <run dir> [key=value ...]
#   ncu --profile-from-start off ... julia +1.13 --project=scripts scripts/fast3d/tiles.jl profile cuda <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/tiles.jl table <run dir>...        # the report's table
#   julia +1.13 --project=scripts scripts/fast3d/tiles.jl ncutable <run dir>...     # per kernel, from ncu's details page
#
# `time` writes `result.toml` and `manifest.toml` into its run directory, `profile` the manifest
# (ncu writes its report next to it).
#
# The engine's Reference() deposit (`flux_reference.jl`) writes every bin's patch (its particles'
# flux values on the nodes of the bin's frame, summed in slot order) to a global array and then
# sums, per node, the patches of the bins whose frame holds it. On the RTX 5090 that round trip
# is 420 B per particle-step at 8 particles per cell and about 2000 B at 1 per cell
# (`counters.jl`). Here one workgroup takes a tile of B³ bins, one work item per bin: each writes
# its patch (the engine's `patch_zeros`/`patch_add`, the same values) into shared memory, and the
# workgroup then sums, per node of the tile's footprint, the patches of its bins that hold the
# node, in increasing column-major bin order within the tile, into one partial per node and tile.
# A second kernel adds, per node, the partials of the tiles whose footprint holds it, in
# increasing column-major tile order. Every sum has a fixed order, so the result is bitwise the
# same across reruns, thread counts and launch shapes; it differs from the engine's Reference()
# by the order of the additions (roundoff).
#
# Keys of `time` (defaults): cells=128 ppc=2x2x2 B=4 layout=cell,bins reps=10 float=32 at=20.
# `layout` picks the second phase: `cell` and `stencil` sum per footprint node over the tile's
# bins, with the shared patch CellMajor (bin index fastest, as the engine on GPUs) or StencilMajor;
# `bins` adds one bin at a time to partials held in shared memory (`BinMajor`). All three give the
# same bits. It runs the module's
# Reference step `at` steps (so the species is sorted and has moved), then times the engine's
# Reference deposit, the tile deposit and the engine's Fast deposit on that state, each `reps`
# times (least of), and records their largest difference from the engine's Reference (Fast's
# after the guards are folded).

const PROGRAM_ARGS = copy(ARGS)
const CMD_TILES = isempty(ARGS) ? "check" : ARGS[1]
empty!(ARGS)
push!(ARGS, "none")   # fast3d.jl's own command: none of its branches runs
include(joinpath(@__DIR__, "fast3d.jl"))
if CMD_TILES in ("time", "profile") && length(PROGRAM_ARGS) >= 2 && PROGRAM_ARGS[2] == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
end
CMD_TILES == "profile" && @eval begin
    using CUDA: CUDA   # GPUDiagnostics' CUDA extension
    using GPUDiagnostics: hw_counter_window
end

# --- the tile kernels ------------------------------------------------------------------------------

# The launches `LS` of one component, each a tuple of ranges `(C, off, K0, Ks)` (the engine's plan
# for the component's group), accumulated one after the other into the shared patch of
# local bin `l`; `K0` places a launch's values.
@generated function tile_patch!(sh, layout, l, s, seg, shape, st, frame, n, sx, quantities, cl, inside, ::Val{LS}) where {LS}
    blocks = map(LS) do R
        quote
            acc = PMC.patch_zeros(T, Val($R))
            if inside
                @inbounds for i in seg[1]:seg[2]
                    acc = PMC.patch_add(acc, s, i, PMC.particle_axes(frame, s, i, shape, st, n), sx, quantities, cl, Val($R))
                end
            end
            $(map(enumerate(R)) do (j, (_, _, K0, Ks))
                quote
                    a = acc[$j]
                    for k in 1:$Ks
                        @inbounds sh[PMC.patch_index(layout, $K0 + k, l)...] = a[k]
                    end
                end
            end...)
        end
    end
    return quote
        $(Expr(:meta, :inline))
        T = eltype(sh)
        $(blocks...)
        return nothing
    end
end

# The column-major Cartesian index (from 1) of linear index `i` (from 1) in `dims`.
@inline function unlinear(i::Int32, dims::NTuple{3,Int32})
    z = i - Int32(1)
    a = z % dims[1]
    z = z ÷ dims[1]
    return (a + Int32(1), z % dims[2] + Int32(1), z ÷ dims[2] + Int32(1))
end

@kernel function tile_partial_kernel!(partial, s, @Const(seg_start), @Const(seg_stop), shape, st, frame, n, sx, quantities, cl,
                                      nb::NTuple{3,Int32}, nt::NTuple{3,Int32}, vLS::Val, ::Val{B}, ::Val{K}, ::Val{F}, vDS::Val, ::Val{B3}, layout, ::Val{SD}) where {B,K,F,B3,SD}
    l = @index(Local, Linear)
    t = @index(Group, Linear)
    T = eltype(partial)
    sh = @localmem eltype(partial) SD
    b0 = tile_first(unlinear(Int32(t), nt), Int32(B))
    b = plus_minus1(b0, unlinear(Int32(l), (Int32(B), Int32(B), Int32(B))))
    inside = (b[1] <= nb[1]) & (b[2] <= nb[2]) & (b[3] <= nb[3])
    L = inside ? PMC.linear_cell(b, nb) : Int32(1)
    @inbounds seg = (seg_start[L], seg_stop[L])
    tile_patch!(sh, layout, l, s, seg, shape, st, frame, n, sx, quantities, cl, inside, vLS)
    @synchronize
    nf = Int32(F[1] * F[2] * F[3])
    f = Int32(l)
    while f <= nf
        partial_node!(partial, sh, layout, f, Int32(t), b0, nb, Val(B), Val(F), vDS)
        f += Int32(B3)
    end
end

@inline tile_first(tc::NTuple{3,Int32}, B::Int32) = ((tc[1] - Int32(1)) * B + Int32(1), (tc[2] - Int32(1)) * B + Int32(1), (tc[3] - Int32(1)) * B + Int32(1))
@inline plus_minus1(a::NTuple{3,Int32}, c::NTuple{3,Int32}) = (a[1] + c[1] - Int32(1), a[2] + c[2] - Int32(1), a[3] + c[3] - Int32(1))

# The bin-major second phase: the shared patch is StencilMajor with a leading dimension `KP`
# (K rounded up to odd, so that neither the per-bin writes, stride KP, nor the per-entry reads,
# stride 1, conflict in the banks), and the footprint's partials accumulate in shared memory one
# bin at a time, in increasing column-major order within the tile, the work items taking the
# bin's stencil entries. A node gets at most one value per bin, so each partial is the same sum
# in the same order as `partial_node!`'s, bit for bit, with a fixed number of barriers and no
# per-node search over the bins.
struct BinMajor end

# The shared patch of the bin-major phase, StencilMajor with leading dimension KP, and the
# footprint's partials after it, in one shared array (`footprint_index`).
struct PaddedStencil{KP} end
@inline PMC.patch_index(::PaddedStencil{KP}, k, l) where {KP} = (Int32(k) + (Int32(l) - Int32(1)) * Int32(KP),)

@kernel function tile_partial_bins_kernel!(partial, s, @Const(seg_start), @Const(seg_stop), shape, st, frame, n, sx, quantities, cl,
                                           nb::NTuple{3,Int32}, nt::NTuple{3,Int32}, vLS::Val, ::Val{B}, ::Val{K}, ::Val{F}, ::Val{D},
                                           ::Val{B3}, ::Val{KP}, ::Val{NF}, ::Val{NS}) where {B,K,F,D,B3,KP,NF,NS}
    l = @index(Local, Linear)
    t = @index(Group, Linear)
    sh = @localmem eltype(partial) (NS,)
    b0 = tile_first(unlinear(Int32(t), nt), Int32(B))
    b = plus_minus1(b0, unlinear(Int32(l), (Int32(B), Int32(B), Int32(B))))
    inside = in_bins(b, nb)
    L = inside ? PMC.linear_cell(b, nb) : Int32(1)
    @inbounds seg = (seg_start[L], seg_stop[L])
    tile_patch!(sh, PaddedStencil{KP}(), l, s, seg, shape, st, frame, n, sx, quantities, cl, inside, vLS)
    zero_foot!(sh, Int32(l), Val(B3), Val(NF), Val(KP * B3))
    @synchronize
    ll = Int32(1)
    while ll <= Int32(B3)
        add_bin!(sh, Int32(l), ll, b0, nb, Val(B), Val(K), Val(F), Val(D), Val(B3), Val(KP))
        @synchronize
        ll += Int32(1)
    end
    store_foot!(partial, sh, Int32(l), Int32(t), Val(B3), Val(NF), Val(KP * B3))
end

@inline in_bins(b::NTuple{3,Int32}, nb::NTuple{3,Int32}) = (b[1] <= nb[1]) & (b[2] <= nb[2]) & (b[3] <= nb[3])

@inline function zero_foot!(sh, l::Int32, ::Val{B3}, ::Val{NF}, ::Val{O}) where {B3,NF,O}
    f = l
    while f <= Int32(NF)
        @inbounds sh[Int32(O) + f] = zero(eltype(sh))
        f += Int32(B3)
    end
end

@inline function store_foot!(partial, sh, l::Int32, t::Int32, ::Val{B3}, ::Val{NF}, ::Val{O}) where {B3,NF,O}
    f = l
    while f <= Int32(NF)
        @inbounds partial[f, t] = sh[Int32(O) + f]
        f += Int32(B3)
    end
end

# Work item `l` adds the stencil entries `l, l + B3, ...` of local bin `ll` to the footprint;
# a bin outside the grid is skipped (as `partial_node!` clips it), the same for the whole group.
@inline function add_bin!(sh, l::Int32, ll::Int32, b0::NTuple{3,Int32}, nb::NTuple{3,Int32}, ::Val{B}, ::Val{K}, ::Val{F}, ::Val{D}, ::Val{B3}, ::Val{KP}) where {B,K,F,D,B3,KP}
    lb = unlinear(ll, (Int32(B), Int32(B), Int32(B)))
    k = in_bins(plus_minus1(b0, lb), nb) ? l : Int32(K + 1)
    while k <= Int32(K)
        r = unlinear(k, (Int32(D[1]), Int32(D[2]), Int32(D[3])))
        fl = PMC.linear_cell(plus_minus1(lb, r), (Int32(F[1]), Int32(F[2]), Int32(F[3])))
        @inbounds sh[Int32(KP * B3) + fl] += sh[k + (ll - Int32(1)) * Int32(KP)]
        k += Int32(B3)
    end
    return nothing
end

# The partial of footprint node `f` of tile `t` (first bin `b0`): the shared patches of the tile's
# bins that hold the node, in increasing column-major order within the tile.
@inline function partial_node!(partial, sh, layout, f::Int32, t::Int32, b0::NTuple{3,Int32}, nb::NTuple{3,Int32}, ::Val{B}, ::Val{F}, vDS) where {B,F}
    T = eltype(partial)
    H = PMC.flux_hull(vDS)
    j = plus_minus1(b0, unlinear(f, (Int32(F[1]), Int32(F[2]), Int32(F[3]))))
    acc = (zero(T),)
    @inbounds for Bc in CartesianIndices(ntuple(d -> max(b0[d], j[d] - H[d] + Int32(1)):min(b0[d] + Int32(B - 1), j[d], nb[d]), Val(3)))
        bb = ntuple(d -> Int32(Bc[d]), Val(3))
        ll = PMC.linear_cell(ntuple(d -> bb[d] - b0[d] + Int32(1), Val(3)), (Int32(B), Int32(B), Int32(B)))
        acc = PMC.reduce_add(acc, sh, layout, ntuple(d -> j[d] - bb[d] + Int32(1), Val(3)), ll, vDS)
    end
    @inbounds partial[f, t] = acc[1]
    return nothing
end

# One work item per node of J (guards included): the partials of the tiles whose footprint holds
# the node, in increasing column-major tile order, summed from zero and added to J.
@kernel function tile_reduce_kernel!(Jc, @Const(partial), nt::NTuple{3,Int32}, g::Int32, lo::NTuple{3,Int32}, ::Val{B}, ::Val{F}) where {B,F}
    I = @index(Global, Cartesian)
    T = eltype(partial)
    j = ntuple(d -> Int32(I[d]) - g - lo[d], Val(3))
    tmin = ntuple(d -> max(Int32(1), Int32(cld(j[d] - Int32(F[d]), Int32(B))) + Int32(1)), Val(3))
    tmax = ntuple(d -> min(nt[d], Int32(fld(j[d] - Int32(1), Int32(B))) + Int32(1)), Val(3))
    acc = zero(T)
    @inbounds for Tc in CartesianIndices(ntuple(d -> tmin[d]:tmax[d], Val(3)))
        tt = ntuple(d -> Int32(Tc[d]), Val(3))
        f = PMC.linear_cell(ntuple(d -> j[d] - (tt[d] - Int32(1)) * Int32(B), Val(3)), map(Int32, F))
        acc += partial[f, PMC.linear_cell(tt, nt)]
    end
    @inbounds Jc[I] += acc
end

"The tile deposit's scratch: B bins per axis per tile, F footprint nodes per axis, one partial per footprint node and tile."
struct Tiles{A,B,L}
    partial::A
    nt::NTuple{3,Int32}
    F::NTuple{3,Int}
    layout::L
end

function tile_setup(st, B, layout = PMC.CellMajor())
    s, ws, grid = only(st.species), only(st.ws), st.grid
    shape, stg = st.numerics.shape, PME.rho_stagger(Val(3))
    nb = Int32.(PMC.nbins(ws.bins, grid.n))
    dims = PMC.flux_patch_dims(shape, stg, ws.bins)
    H = map(d -> maximum(D -> D[d], dims), (1, 2, 3))
    F = ntuple(d -> B + H[d] - 1, 3)
    nt = Int32.(cld.(nb, B))
    partial = KernelAbstractions.allocate(get_backend(s), eltype(st.ρ), prod(F), prod(nt))
    return Tiles{typeof(partial),B,typeof(layout)}(partial, nt, F, layout)
end

"`deposit_flux!(Reference(), ...)` by tiles: the same patches, summed through shared memory."
function deposit_tiles!(J, tl::Tiles{A,B}, st) where {A,B}
    s, ws, grid = only(st.species), only(st.ws), st.grid
    shape, stg = st.numerics.shape, PME.rho_stagger(Val(3))
    T = eltype(st.ρ)
    be = get_backend(s)
    n = Int32.(grid.n)
    g = Int32(PMC.guards(grid))
    nb = Int32.(PMC.nbins(ws.bins, grid.n))
    r = ntuple(d -> PMC.flux_bin_reach(ws.bins, shape, stg[d], d), 3)
    lo = map(first, r)
    frame = PMC.bin_frame(ws.bins)
    cl = PMC.closing(frame, Val(3))
    sx = map(h -> h / st.dt, PMC.cellsize(grid))
    q = (PMC.NoQuantity(), PMC.NoQuantity(), PMC.NoQuantity())
    dims = PMC.flux_patch_dims(shape, stg, ws.bins)
    plan = PMC.flux_plan_for(T, Val(3), dims, nothing, nothing)
    for (launches, reduces) in plan
        length(reduces) == 1 || error("tiles.jl: one component per group at N = 3")
        (C, D, off) = only(reduces)
        K = prod(D)
        LS = map(R -> map(x -> (x[1], 0, x[3], x[4]), R), launches)   # values placed from 1 in the shared patch
        KP = isodd(K) ? K : K + 1
        if tl.layout isa BinMajor
            tile_partial_bins_kernel!(be, B^3)(tl.partial, s, ws.seg_start, ws.seg_stop, shape, stg, frame, n, sx, q, cl, nb, tl.nt, Val(LS), Val(B),
                                               Val(K), Val(tl.F), Val(D), Val(B^3), Val(KP), Val(prod(tl.F)), Val(KP * B^3 + prod(tl.F));
                                               ndrange = B^3 * prod(tl.nt))
        else
            tile_partial_kernel!(be, B^3)(tl.partial, s, ws.seg_start, ws.seg_stop, shape, stg, frame, n, sx, q, cl, nb, tl.nt, Val(LS), Val(B), Val(K),
                                          Val(tl.F), Val(((D, 0),)), Val(B^3), tl.layout, Val(PMC.flux_patch_size(tl.layout, K, B^3));
                                          ndrange = B^3 * prod(tl.nt))
        end
        PMC.launcher(tile_reduce_kernel!, be, nothing)(J[C], tl.partial, tl.nt, g, lo, Val(B), Val(tl.F); ndrange = size(J[C]))
    end
    return J
end

engine_deposit!(J, st, mode) = deposit_flux!(mode, J..., only(st.species), st.numerics.shape, PME.rho_stagger(Val(3)), st.grid, only(st.ws); dt = st.dt)

zeroJ!(J) = foreach(x -> fill!(x, zero(eltype(x))), J)
newJ(st) = map(x -> similar(x), (st.fields.Jx, st.fields.Jy, st.fields.Jz))

"The largest |a - b| over a component, relative to the largest |b|."
reldiff(a, b) = maximum(abs, Array(a) .- Array(b)) / max(maximum(abs, Array(b)), floatmin(Float64))

function reference_state(cells, ppc, at, be, T)
    v = parse_variant("reference")
    st, p = new_state(cells, ppc, at + 1, v, be, T)
    for k in 1:at
        variant_step!(st, p, k, v)
    end
    sync(be)
    return st
end

"""
    check_cases() -> Vector of named tuples

The CPU check of every second phase on three small states: the largest difference from the
engine's `Reference()` relative to the component's largest value (`d`, and `bound`, 100 eps),
whether a second deposit gives the same bits (`rerun`), and for the bin-major phase whether it has
the per-node phase's bits (`as_per_node`; `true` for the others). T-1480 runs it.
"""
function check_cases()
    out = NamedTuple[]
    for (cells, ppc, B, T) in (((12, 12, 12), (2, 2, 2), 4, Float64), ((12, 10, 9), (1, 1, 1), 4, Float32), ((8, 8, 8), (2, 2, 2), 2, Float32)),
        layout in (PMC.CellMajor(), PMC.StencilMajor(), BinMajor())
        st = reference_state(cells, ppc, 3, CPU(), T)
        Je, Jt, Jt2 = newJ(st), newJ(st), newJ(st)
        zeroJ!(Je); engine_deposit!(Je, st, Reference())
        zeroJ!(Jt); deposit_tiles!(Jt, tile_setup(st, B, layout), st)
        zeroJ!(Jt2); deposit_tiles!(Jt2, tile_setup(st, B, layout), st)
        as_per_node = true
        if layout isa BinMajor
            Jn = newJ(st); zeroJ!(Jn); deposit_tiles!(Jn, tile_setup(st, B, PMC.StencilMajor()), st)
            as_per_node = all(map((a, b) -> Array(a) == Array(b), Jt, Jn))
        end
        name = "$(join(cells, '×')) cells, $(join(ppc, '×')) per cell, B = $B, $(nameof(typeof(layout))), $T"
        push!(out, (; name, d = maximum(map(reldiff, Jt, Je)), bound = 100 * eps(T), rerun = all(map((a, b) -> Array(a) == Array(b), Jt, Jt2)),
                    as_per_node, T))
    end
    return out
end

function check()
    ok = true
    for c in check_cases()
        good = c.d < c.bound && c.rerun && c.as_per_node
        ok &= good
        println("tiles check: $(c.name): tiles vs engine Reference max rel diff $(c.d) ($(round(c.d / eps(c.T); digits = 2)) eps); ",
                "rerun bitwise $(c.rerun); as per node $(c.as_per_node): ", good ? "ok" : "FAIL")
    end
    ok || error("tiles.jl check failed")
    return ok
end

function time_ms(f, be, reps)
    best = Inf
    for _ in 1:reps
        sync(be)
        t0 = time_ns()
        f()
        sync(be)
        best = min(best, (time_ns() - t0) / 1e6)
    end
    return best
end

function time_tiles(backend_name, dir, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    c = parse(Int, get(kv, "cells", "128"))
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))
    Bs = parse.(Int, split(get(kv, "B", "4"), ','))
    reps = parse(Int, get(kv, "reps", "10"))
    at = parse(Int, get(kv, "at", "20"))
    T = get(kv, "float", "32") == "64" ? Float64 : Float32
    st = reference_state((c, c, c), ppc, at, be, T)
    Je, Jt, Jf = newJ(st), newJ(st), newJ(st)
    res = Dict{String,Any}("cells" => [c, c, c], "ppc" => collect(ppc), "float" => string(T), "particles" => alive_count(only(st.species)),
                           "at" => at, "reps" => reps, "gpu" => be isa CPU ? "none" : string(CUDACore.name(CUDACore.device())))
    res["reference_ms"] = time_ms(() -> (zeroJ!(Je); engine_deposit!(Je, st, Reference())), be, reps)
    res["fast_sorted_ms"] = time_ms(() -> (zeroJ!(Jf); engine_deposit!(Jf, st, Fast())), be, reps)
    # Fast() adds in the particle's frame, Reference() in the bin's: their guards hold different
    # parts of the seam's contributions, so the two compare after the fold
    folded(J) = map(x -> (y = copy(x); PMC.fold_guards!(y, st.grid); y), J)
    res["fast_vs_reference_reldiff_folded"] = maximum(map(reldiff, folded(Jf), folded(Je)))
    layouts = Dict("cell" => PMC.CellMajor(), "stencil" => PMC.StencilMajor(), "bins" => BinMajor())
    for B in Bs, name in split(get(kv, "layout", "cell,bins"), ',')
        tl = tile_setup(st, B, layouts[name])
        key = "tiles_B$(B)_$(name)"
        res["$(key)_ms"] = time_ms(() -> (zeroJ!(Jt); deposit_tiles!(Jt, tl, st)), be, reps)
        res["$(key)_vs_reference_reldiff"] = maximum(map(reldiff, Jt, Je))
        Jt2 = newJ(st)
        zeroJ!(Jt2); deposit_tiles!(Jt2, tl, st)
        res["$(key)_rerun_bitwise"] = all(map((a, b) -> Array(a) == Array(b), Jt, Jt2))
        res["$(key)_partial_MB"] = sizeof(tl.partial) / 1e6
    end
    mkpath(dir)
    out = joinpath(dir, "result.toml")
    open(io -> TOML.print(io, res), out, "w")
    tiles_manifest(dir, backend_name, res["gpu"], T; outputs = ("result.toml",))
    for k in sort(collect(keys(res)))
        println("tiles.jl: ", k, " = ", res[k])
    end
    return res
end

"""
One engine Reference deposit and one tile deposit (B, layout) inside GPUDiagnostics' profiling
window, after a warm-up of each, for ncu with `--profile-from-start off`: the kernels in the
window are flux_patch/flux_reduce (engine) and tile_partial/tile_reduce, one launch each per
component. Keys as `time` (one B, one layout).
"""
function profile_tiles(dir, kv)
    be = CUDABackend()
    c = parse(Int, get(kv, "cells", "128"))
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))
    B = parse(Int, get(kv, "B", "4"))
    layout = Dict("cell" => PMC.CellMajor(), "stencil" => PMC.StencilMajor(), "bins" => BinMajor())[get(kv, "layout", "bins")]
    T = get(kv, "float", "32") == "64" ? Float64 : Float32
    st = reference_state((c, c, c), ppc, parse(Int, get(kv, "at", "20")), be, T)
    Je, Jt = newJ(st), newJ(st)
    tl = tile_setup(st, B, layout)
    ref() = (zeroJ!(Je); engine_deposit!(Je, st, Reference()); sync(be))
    tiles() = (zeroJ!(Jt); deposit_tiles!(Jt, tl, st); sync(be))
    ref(); tiles()
    hw_counter_window(() -> (ref(); tiles()), be)
    println("tiles.jl profile: done, $(alive_count(only(st.species))) particles, B=$B $(nameof(typeof(layout)))")
    mkpath(dir)
    tiles_manifest(dir, "cuda", string(CUDACore.name(CUDACore.device())), T)
end

function tiles_manifest(dir, backend_name, gpu, T; outputs = ())
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => basename(normpath(dir)), "work_package" => "WP-115",
        "generator" => "scripts/fast3d/tiles.jl", "args" => join(PROGRAM_ARGS, ' '), "backend" => backend_name, "gpu" => gpu,
        "float" => string(T), "outputs" => Dict{String,Any}(f => "sha256:" * file_hash(joinpath(dir, f)) for f in outputs)))
end

"The report's table: per run directory of `time`, the deposit times and the tile deposit's checks."
function tiles_table(dirs)
    rows = ["| float | particles per cell | particles | Reference ms | Fast (sorted) ms | tiles, per node ms | tiles, by bin ms | tiles vs Reference, max rel. diff | tiles rerun bitwise |",
            "|---|---|---|---|---|---|---|---|---|"]
    r3(x) = string(round(x; digits = 2))
    for d in dirs
        r = TOML.parsefile(joinpath(d, "result.toml"))
        B = only(unique(m[1] for m in (match(r"^tiles_B(\d+)_", k) for k in keys(r)) if m !== nothing))
        k(name, what) = r["tiles_B$(B)_$(name)_$(what)"]
        push!(rows, "| $(r["float"]) | $(prod(r["ppc"])) | $(r["particles"]) | $(r3(r["reference_ms"])) | $(r3(r["fast_sorted_ms"])) | " *
                    "$(r3(k("cell", "ms"))) | $(r3(k("bins", "ms"))) | $(round(max(k("cell", "vs_reference_reldiff"), k("bins", "vs_reference_reldiff")); sigdigits = 2)) | " *
                    "$(k("cell", "rerun_bitwise") & k("bins", "rerun_bitwise")) |")
    end
    println(join(rows, '\n'))
end

# The fields of one line of ncu's CSV export: every field quoted, a quote inside doubled.
function csv_fields(line)
    out, buf, inq, i = String[], IOBuffer(), false, 1
    c = collect(line)
    while i <= length(c)
        ch = c[i]
        if inq
            if ch == '"'
                (i < length(c) && c[i + 1] == '"') ? (write(buf, '"'); i += 1) : (inq = false)
            else
                write(buf, ch)
            end
        elseif ch == '"'
            inq = true
        elseif ch == ','
            push!(out, String(take!(buf)))
        else
            write(buf, ch)
        end
        i += 1
    end
    push!(out, String(take!(buf)))
    return out
end

const NCU_COLUMNS = [("Duration", "ms"), ("Registers Per Thread", ""), ("Static Shared Memory Per Block", "KB"), ("Block Size", ""),
                     ("Block Limit Registers", ""), ("Block Limit Shared Mem", ""), ("Theoretical Occupancy", "%"), ("Achieved Occupancy", "%"),
                     ("Eligible Warps Per Scheduler", ""), ("Compute (SM) Throughput", "%"), ("Memory Throughput", "%"), ("DRAM Throughput", "%")]

"Per run directory of `profile`: one row per kernel launch of the deposit kernels, from ncu's details page (`profile_details.csv`)."
function ncu_table(dirs)
    println("| run | kernel | launch | ", join(map(c -> c[2] == "" ? c[1] : "$(c[1]) ($(c[2]))", NCU_COLUMNS), " | "), " |")
    println("|", repeat("---|", 3 + length(NCU_COLUMNS)))
    for d in dirs
        lines = readlines(joinpath(d, "profile_details.csv"))
        head = csv_fields(lines[1])
        col(name) = findfirst(==(name), head)
        vals = Dict{Tuple{String,String},String}()
        kname = Dict{String,String}()
        order = String[]
        for l in lines[2:end]
            f = csv_fields(l)
            length(f) >= col("Metric Value") || continue
            id, metric, unit, value = f[col("ID")], f[col("Metric Name")], f[col("Metric Unit")], f[col("Metric Value")]
            haskey(kname, id) || (push!(order, id); kname[id] = f[col("Kernel Name")])
            metric == "" && continue
            v = metric == "Duration" && unit == "us" ? string(parse(Float64, replace(value, "," => "")) / 1000) :
                metric == "Static Shared Memory Per Block" && unit == "byte/block" ? string(parse(Float64, replace(value, "," => "")) / 1000) : value
            metric == "Memory Throughput" && unit != "%" && continue
            vals[(id, metric)] = v
            metric == "Block Size" && (vals[(id, metric)] = value)
        end
        seen = Dict{String,Int}()
        for id in order
            stem = match(r"^gpu_(\w+?)_kernel_", kname[id])
            stem === nothing && continue
            k = stem.captures[1]
            seen[k] = get(seen, k, 0) + 1
            fmt(v) = (x = tryparse(Float64, replace(v, "," => ""))) === nothing ? v : isinteger(x) ? string(Int(x)) : string(round(x; sigdigits = 3))
            println("| ", basename(normpath(d)), " | ", k, " | ", seen[k], " | ", join(map(c -> fmt(get(vals, (id, c[1]), "")), NCU_COLUMNS), " | "), " |")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if CMD_TILES == "check"
        check()
    elseif CMD_TILES == "time"
        time_tiles(PROGRAM_ARGS[2], PROGRAM_ARGS[3], parse_kv(PROGRAM_ARGS[4:end]))
    elseif CMD_TILES == "profile"
        profile_tiles(PROGRAM_ARGS[3], parse_kv(PROGRAM_ARGS[4:end]))
    elseif CMD_TILES == "table"
        tiles_table(PROGRAM_ARGS[2:end])
    elseif CMD_TILES == "ncutable"
        ncu_table(PROGRAM_ARGS[2:end])
    else
        error("tiles.jl: check, time, profile or table")
    end
end
