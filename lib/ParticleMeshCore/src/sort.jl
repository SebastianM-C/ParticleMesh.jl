"""
    Workspace(species, grid; flux = false, append = nothing, bins = CellBins(),
              key_sort = key_sort_alg(backend, capacity(species)), swap = true, checks = true)

Scratch for one species on one grid, allocated once: the sort keys and the `Int32` permutation, the
AcceleratedKernels sort workspace, one permutation buffer per element type of the core SoA
arrays (`Int32`, `T`, `UInt8`), the buffers of the species' extras, with `swap` the spare set of
the species' arrays (`spare`), and the per-cell segment
bounds `seg_start`, `seg_stop` that `sort_by_cell!` writes and the `Reference()` `deposit!` reads,
one entry per linear bin (`bin_count(bins, nbins(bins, n))` of them, `prod(n)` but for an open axis of
`NodeBins` and the padding of `TiledBins`; an empty bin has `seg_start = 1`, `seg_stop = 0`).
The bins are `bins`: the cells (`CellBins()`, the default) or the first nodes of the particles'
stencils (`NodeBins(shape, stagger)`, WP-041), which the sort, `resort_by_cell!` and the
`Reference()` `deposit!` all use, or either of them numbered tile by tile ([`TiledBins`](@ref), WP-122),
which adds `tiles`, a [`TileBounds`](@ref): the `Reference()` `deposit_flux!` then adds the particles tile by
tile. `tiles` is `nothing` otherwise. `resort_by_cell!`'s scratch (`append`) needs bins in the plain order.

`tmp_extras` holds one permutation buffer per extra, in the extras' order: the core buffer of
the same element type where there is one (so `Int32`- and `T`-valued extras cost no scratch),
otherwise one new buffer per further element type, shared by the extras of that type. An empty
extras tuple costs nothing.

`swap = true` (the default) adds `spare`, a second set of every array of the species (the core
arrays and the extras, as `SpeciesArrays`), into which the sort gathers all of them in one launch
([`sort_by_cell!`](@ref)): a species that owns its arrays then takes the spare set as its own and
the workspace keeps the old one as its spare, so nothing is copied back; a species over arrays it
does not own gets them back by one copy launch. `swap = false` keeps the gather array by array
through the shared buffers with a copy back, for half the scratch: `spare` is `nothing`.

`key_sort` is the AcceleratedKernels algorithm that sorts the keys ([`key_sort_alg`](@ref) by
default). The keys are unique, so every algorithm gives the same permutation: the choice changes
the time, never the bits.

`append = k` (an integer ≥ 0) adds the scratch of [`resort_by_cell!`](@ref) (`resort`, a
[`ResortScratch`](@ref)), which sorts from the order of the last sort with a tail of up to `k`
particles added behind its count; without it `resort` is `nothing` and costs nothing.

`flux = true` adds the integer sums that the `Reference()` [`deposit_flux!`](@ref) adds into, a
[`FluxSums`](@ref) of the grid; a `FluxSums` itself is taken as it is, so that several species share
one. Without it `ws.flux` is `nothing` and costs nothing.

`checks = true` (the default) adds `flags`, one device `Int32` per precondition that the kernels
which read the workspace check for free ([`PRECONDITIONS`](@ref): a value that is not finite, a move
of more than one cell, a broken precondition of `resort_by_cell!`),
set in those kernels and read with [`check_preconditions`](@ref); with `checks = false` `flags` is
`nothing` and the kernels are compiled without the checks.
"""
struct Workspace{VK,VP,AW,VI,VT,VS,XT<:Tuple,SP,FS,RS,B,TB,FG}
    key::VK
    perm::VP
    ak::AW
    tmp_i32::VI
    tmp_T::VT
    tmp_u8::VS
    tmp_extras::XT
    spare::SP
    seg_start::VI
    seg_stop::VI
    flux::FS
    resort::RS
    bins::B
    tiles::TB
    flags::FG
end

"""
    key_sort_alg(backend, capacity)

The algorithm that sorts a workspace's `Int64` keys: `AK.RadixSort()` on any backend but the CPU from
`2^20` slots, AcceleratedKernels' `AK.Auto()` otherwise. `Auto()` switches to radix sort for
64-bit keys only from `2^23` elements on CUDA (AcceleratedKernels 0.5); on an RTX 5090 radix sort
of keys built like these is already 1.2× faster at `2^20`, 1.6× at `2^22` and 2.2× at `2^23`, and
on smaller arrays the two are within a few percent. The CPU backend keeps `Auto()`, whose radix sort is a GPU kernel.
"""
key_sort_alg(backend, cap::Integer) = !(backend isa KernelAbstractions.CPU) && cap >= (1 << 20) ? AK.RadixSort() : AK.Auto()

function Workspace(s::Species{N,T}, grid::PeriodicGrid{N}; flux = false, append = nothing, bins = CellBins(),
                   key_sort = key_sort_alg(get_backend(s), capacity(s)), swap::Bool = true, checks::Bool = true) where {N,T}
    flux isa Union{Bool,FluxSums} || throw(ArgumentError("flux: true, false or a FluxSums to share, got $flux"))
    backend = get_backend(s)
    cap = capacity(s)
    cap <= typemax(Int32) || throw(ArgumentError("capacity $cap exceeds the Int32 permutation"))
    key = KernelAbstractions.zeros(backend, Int64, cap)
    perm = KernelAbstractions.zeros(backend, Int32, cap)
    ak = AK.workspace(AK.sort!, key; alg = key_sort)
    tmp_i32 = KernelAbstractions.zeros(backend, Int32, cap)
    tmp_T = KernelAbstractions.zeros(backend, T, cap)
    tmp_u8 = KernelAbstractions.zeros(backend, UInt8, cap)
    tmp_extras = extras_buffers(backend, cap, Tuple(values(s.extras)), (tmp_i32, tmp_T, tmp_u8))
    spare = swap ? Ref(similar_arrays(species_data(s))) : nothing
    bins_fit(bins, N) ||
        throw(ArgumentError("bins: CellBins() or NodeBins(shape, stagger) with one stagger per axis (N = $N), or TiledBins of them, got $bins"))
    append === nothing || !(bins isa TiledBins) ||
        throw(ArgumentError("append: resort_by_cell! sorts by bins in the plain order, not by TiledBins"))
    check_tile(bins, N, T)
    n = bin_count(bins, nbins(bins, grid.n))
    seg_start = KernelAbstractions.ones(backend, Int32, n)
    seg_stop = KernelAbstractions.zeros(backend, Int32, n)
    sums = flux isa Bool ? (flux ? FluxSums(backend, T, grid) : nothing) : flux
    resort = append === nothing ? nothing : ResortScratch(s, n, append)
    flags = checks ? precondition_flags(backend) : nothing
    return Workspace(key, perm, ak, tmp_i32, tmp_T, tmp_u8, tmp_extras, spare, seg_start, seg_stop, sums, resort, bins, tile_bounds(bins, backend, grid), flags)
end

# A second set of arrays of the same types and sizes (contents undefined).
similar_arrays(a::SpeciesArrays) = SpeciesArrays(map(similar, a.cell), map(similar, a.offset), map(similar, a.u), similar(a.w),
                                                 similar(a.status), map(similar, a.extras))

# One buffer per extra: the first of `pool` with the extra's element type, else a new one,
# which joins the pool for the extras after it.
extras_buffers(backend, cap, ::Tuple{}, pool) = ()
function extras_buffers(backend, cap, extras::Tuple, pool)
    E = eltype(first(extras))
    i = findfirst(b -> eltype(b) === E, pool)
    buf = i === nothing ? KernelAbstractions.zeros(backend, E, cap) : pool[i]
    return (buf, extras_buffers(backend, cap, Base.tail(extras), i === nothing ? (pool..., buf) : pool)...)
end

"""
    check_workspace(ws, species, grid)

Throw an `ArgumentError` unless `ws` was built for a species of this capacity and a grid of this
many cells (as many bins, `nbins`). The kernels that read the workspace run under `@inbounds`, so a mismatch would write
out of bounds. Lengths are static shapes, so the check is host-side and allowed by §0.4.
"""
function check_workspace(ws::Workspace, s::Species, grid::PeriodicGrid)
    length(ws.key) == capacity(s) ||
        throw(ArgumentError("workspace built for capacity $(length(ws.key)), species has capacity $(capacity(s))"))
    n = bin_count(ws.bins, nbins(ws.bins, grid.n))
    length(ws.seg_start) == n || throw(ArgumentError("workspace built for $(length(ws.seg_start)) bins, the grid has $n of its bins"))
    return nothing
end

"Bytes of scratch held by a workspace (for the write-up's scratch-per-particle figure)."
function scratch_bytes(ws::Workspace)
    core = (ws.tmp_i32, ws.tmp_T, ws.tmp_u8)
    own = unique(objectid, Iterators.filter(b -> !any(c -> c === b, core), ws.tmp_extras))
    spare = ws.spare === nothing ? 0 : sum(sizeof, flat_arrays(ws.spare[]))
    return sizeof(ws.key) + sizeof(ws.perm) + sizeof(ws.tmp_i32) + sizeof(ws.tmp_T) + sizeof(ws.tmp_u8) +
           sum(sizeof, own; init = 0) + spare + sizeof(ws.seg_start) + sizeof(ws.seg_stop) + sum_bytes(ws.flux) + AK.nbytes(ws.ak.plan) +
           resort_bytes(ws.resort) + tile_bytes(ws.tiles)
end

# The permutation from the sorted keys: each key ends in its slot (`key % cap` is `slot - 1`), so
# sorting the keys alone gives `sortperm`'s permutation, the keys being unique.
@kernel function perm_from_keys_kernel!(perm, @Const(key), cap::Int64)
    j = @index(Global, Linear)
    @inbounds perm[j] = Int32(key[j] % cap) + Int32(1)
end

# Sort the keys in place with AcceleratedKernels' `sort!`, with the algorithm the workspace's sort
# plan resolved from its `key_sort`, and decode the permutation; `ws.key` is left sorted.
function sort_keys!(ws, cap, backend, workgroupsize)
    AK.sort!(ws.key; alg = ws.ak.plan.alg, workspace = ws.ak)
    launcher(perm_from_keys_kernel!, backend, workgroupsize)(ws.perm, ws.key, Int64(cap); ndrange = cap)
    return nothing
end

# The slots a gather moves: every one (`live = nothing`), or the alive ones, the first `live[1]` of the
# sorted order (`sort_by_cell!`'s `lean`; `live` is the species' count). The slots behind take the
# `free_entry` of each array, so that no bit of them depends on what the buffers held (A4).
@inline moves(::Nothing, i) = true
@inline moves(live, i) = @inbounds i <= live[1]
@inline free_entry(::Type{Int32}) = one(Int32)    # a cell
@inline free_entry(::Type{E}) where {E} = zero(E)  # an offset, a momentum, a weight, `FREE`

@kernel function gather_perm_kernel!(dst, @Const(src), @Const(perm), live)
    i = @index(Global, Linear)
    @inbounds dst[i] = moves(live, i) ? src[perm[i]] : free_entry(eltype(dst))
end

@kernel function reset_segments_kernel!(seg_start, seg_stop, count)
    c = @index(Global, Linear)
    @inbounds begin
        seg_start[c] = Int32(1)
        seg_stop[c] = Int32(0)
        c == 1 && (count[1] = Int32(0))
    end
end

# The segment bounds from the sorted keys: after `sort_keys!`, `ws.key[i] ÷ cap` is the bin of the
# particle now in slot `i` less one (its linear bin at N > 1), and `ncell` for a free slot, so the
# bins need not be evaluated again. The keys are unique and sorted, so slot `i` holds the `i`-th
# key and a neighbour is in the same bin when its key lies in `[c·cap, (c + 1)·cap)`: one division
# per slot.
@kernel function segments_from_keys_kernel!(seg_start, seg_stop, count, @Const(key), ncell::Int64, cap::Int64)
    i = @index(Global, Linear)
    @inbounds begin
        c = key[i] ÷ cap
        if c < ncell
            lo = c * cap
            hi = lo + cap
            last_alive = i == cap || key[i + 1] >= ncell * cap
            if i == 1 || key[i - 1] < lo
                seg_start[c + 1] = Int32(i)
            end
            if last_alive || key[i + 1] >= hi
                seg_stop[c + 1] = Int32(i)
            end
            last_alive && (count[1] = Int32(i))
        end
    end
end

function permute!(a::AbstractVector, tmp::AbstractVector, perm, workgroupsize, live = nothing)
    launcher(gather_perm_kernel!, get_backend(a), workgroupsize)(tmp, a, perm, live; ndrange = length(a))
    copyto!(a, tmp)
    return a
end

permute_all!(::Tuple{}, ::Tuple{}, perm, workgroupsize) = nothing
function permute_all!(as::Tuple, tmps::Tuple, perm, workgroupsize)
    permute!(first(as), first(tmps), perm, workgroupsize)
    return permute_all!(Base.tail(as), Base.tail(tmps), perm, workgroupsize)
end

"Every SoA array of a species, the extras last, in the order `Species` lists them."
species_arrays(s::Species) = flat_arrays(species_data(s))
flat_arrays(a::SpeciesArrays) = (core_arrays(a)..., values(a.extras)...)
core_arrays(a::SpeciesArrays) = (a.cell..., a.offset..., a.u..., a.w, a.status)

@inline copy_each!(::Tuple{}, ::Tuple{}, j, i) = nothing
@inline function copy_each!(d::Tuple, a::Tuple, j, i)
    @inbounds first(d)[j] = first(a)[i]
    return copy_each!(Base.tail(d), Base.tail(a), j, i)
end

@inline free_each!(::Tuple{}, i) = nothing
@inline function free_each!(d::Tuple, i)
    @inbounds first(d)[i] = free_entry(eltype(first(d)))
    return free_each!(Base.tail(d), i)
end

# One work item per slot: slot `i` of every array of `dst` takes slot `perm[i]` of `src`; the
# permutation is read once for all of them.
@kernel function gather_all_kernel!(dst, @Const(src), @Const(perm), live)
    i = @index(Global, Linear)
    @inbounds if moves(live, i)
        copy_each!(dst, src, i, perm[i])
    else
        free_each!(dst, i)
    end
end

@kernel function copy_all_kernel!(dst, @Const(src))
    i = @index(Global, Linear)
    copy_each!(dst, src, i, i)
end

# Every SoA array of the species, the extras included, gathered by `ws.perm` (slot `i` takes what
# slot `ws.perm[i]` held); with `lean` the core arrays alone and of the alive slots only (`moves`),
# which the sort has counted before. With the workspace's spare set (`swap`), a species that owns its arrays
# is gathered in one launch into it, takes the spare set and leaves its old one as the workspace's
# spare (no copy). A species over arrays it does not own keeps them: on the CPU one launch gathers
# into the spare set and one copies back; on a GPU the arrays go one by one through the shared
# buffers, which can stay in its L2 cache between the gather and the copy back (WP-041,
# `git show 1333cd0:scripts/sort/gather_bench.jl`: on an RTX 5090 the two-launch form took 1.2 to 2
# times as long at
# 3.8 million particles and in Float64 and duals at 0.9 million, and less below; on a 4-thread CPU
# a third as long). Without the spare set, or for a species of other array types than the
# workspace's (a workspace lent to another species), array by array as well. The choice reads types,
# the backend and host references only.
permute_species!(s::Species, ws::Workspace, workgroupsize; lean::Bool = false) =
    permute_species!(s, ws, ws.spare, workgroupsize, lean ? s.count : nothing)
gathered(::Nothing, a::SpeciesArrays) = flat_arrays(a)
gathered(live, a::SpeciesArrays) = core_arrays(a)
function permute_species!(s::Species, ws::Workspace, spare::Base.RefValue{A}, workgroupsize, live) where {A<:SpeciesArrays}
    a = species_data(s)
    backend = get_backend(s)
    (a isa A && (owns_arrays(s) || backend isa KernelAbstractions.CPU)) || return permute_species!(s, ws, nothing, workgroupsize, live)
    b = spare[]
    shares_array(flat_arrays(a), flat_arrays(b)) && return permute_species!(s, ws, nothing, workgroupsize, live)
    launcher(gather_all_kernel!, backend, workgroupsize)(gathered(live, b), gathered(live, a), ws.perm, live; ndrange = capacity(s))
    if owns_arrays(s)
        getfield(s, :data)[] = b
        spare[] = a
    else
        launcher(copy_all_kernel!, backend, workgroupsize)(gathered(live, a), gathered(live, b); ndrange = capacity(s))
    end
    return s
end
# Whether a species' arrays and the spare set have an array in common: a borrowed species can
# hold arrays that its owner's swap left in the spare set (a state view shares the owner's
# extras), and gathering into them would read and write one array. Host references only.
shares_array(a::Tuple, b::Tuple) = any(x -> any(y -> x === y, b), a)

function permute_species!(s::Species{N}, ws::Workspace, ::Nothing, workgroupsize, live) where {N}
    for d in 1:N
        permute!(s.cell[d], ws.tmp_i32, ws.perm, workgroupsize, live)
        permute!(s.offset[d], ws.tmp_T, ws.perm, workgroupsize, live)
    end
    for d in 1:3
        permute!(s.u[d], ws.tmp_T, ws.perm, workgroupsize, live)
    end
    permute!(s.w, ws.tmp_T, ws.perm, workgroupsize, live)
    permute!(s.status, ws.tmp_u8, ws.perm, workgroupsize, live)
    live === nothing && permute_all!(Tuple(values(s.extras)), ws.tmp_extras, ws.perm, workgroupsize)
    return s
end

# Total order: alive particles by (bin, slot), free slots after all of them by slot. The key is
# `(linear bin - 1)·capacity + slot - 1`, free slots `ncell·capacity + slot - 1`, with the
# linear bin of `linear_bin` on `nb` bins per axis, `ncell` in all. Keys are unique, so every correct
# sort gives the same permutation on every backend and thread count (A4). The bin is read only for
# an alive slot: a free slot's offset is not state and may be anything.
@kernel function sort_key_kernel!(key, s, bins, position, n, ncell::Int64, cap::Int64)
    i = @index(Global, Linear)
    @inbounds begin
        c = s.status[i] == ALIVE ? linear_bin(bins, map(Int64, position_bin(bins, position(s, i)..., map(Int32, n))), n) - 1 : ncell
        key[i] = c * cap + (i - 1)
    end
end

"""
    sort_by_cell!(species, grid, ws; workgroupsize = nothing, position = CurrentPosition(), lean = false)

Sort the particles in place by (bin, slot), with free slots last, the bin being the workspace's
(`ws.bins`: the cell for `CellBins()`, the default, the first node of the stencil for
`NodeBins`; `particle_bin`), by its linear index of `linear_bin` (column-major, or tile by tile for
`TiledBins`); apply
the one permutation to every SoA array, the module's extras included (`ws.perm[i]` is the slot
that slot `i` held before; with the workspace's spare set, a species that owns its arrays ends on
the spare set and the workspace keeps its old arrays, see [`Workspace`](@ref)); write the per-bin segment bounds into `ws` and the alive count into
`species.count`.
Deterministic: the keys are unique, so the result does not depend on the sort algorithm, the
backend, the thread count or `workgroupsize` (A4; T-136, T-173, T-177). `workgroupsize`
applies to the engine's own kernels; AcceleratedKernels' sort launches as its workspace plan
says.

`position` is where a particle is taken to be, a device callable `(species, i) -> (cell, offset)`
like [`CurrentPosition`](@ref): a step that sorts before it moves the particles gives the place they
are about to reach, so that they are in order for the deposition that follows. The segments are
then those of these places, which a `Reference()` [`deposit!`](@ref) must not read before the particles are there;
[`deposit_flux!`](@ref) takes the particles in any order.

`lean = true` moves what a push needs and nothing else: the core arrays of the alive particles. The
free slots end up empty (cell 1, zeros, `FREE`) instead of keeping what they held, and the
extras are undefined until the module writes them again, as a push writes the old positions. Not for a species
whose extras carry state.
"""
function sort_by_cell!(s::Species{N}, grid::PeriodicGrid{N}, ws::Workspace; workgroupsize = nothing, position = CurrentPosition(),
                       lean::Bool = false) where {N}
    check_workspace(ws, s, grid)
    backend = get_backend(s)
    cap = capacity(s)
    nb = nbins(ws.bins, grid.n)
    ncell = bin_count(ws.bins, nb)
    ncell <= typemax(Int32) || throw(ArgumentError("$ncell bins exceed the Int32 segment index"))
    (Int128(ncell) + 1) * cap <= typemax(Int64) || throw(ArgumentError("sort key overflows Int64: $ncell bins × capacity $cap"))
    launcher(sort_key_kernel!, backend, workgroupsize)(ws.key, s, ws.bins, position, Int64.(nb), Int64(ncell), Int64(cap);
                                                          ndrange = cap)
    sort_keys!(ws, cap, backend, workgroupsize)
    # the count before the gather, whose lean form reads it
    launcher(reset_segments_kernel!, backend, workgroupsize)(ws.seg_start, ws.seg_stop, s.count; ndrange = ncell)
    launcher(segments_from_keys_kernel!, backend, workgroupsize)(ws.seg_start, ws.seg_stop, s.count, ws.key,
                                                                 Int64(ncell), Int64(cap); ndrange = cap)
    permute_species!(s, ws, workgroupsize; lean)
    # an order by another position is not one `resort_by_cell!` can start from
    position isa CurrentPosition ? note_sorted!(ws.resort, s) : forget_order!(ws.resort)
    bound_tiles!(ws.tiles, ws, cap, workgroupsize)
    return s
end
