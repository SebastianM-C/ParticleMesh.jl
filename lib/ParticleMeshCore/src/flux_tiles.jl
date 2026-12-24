# The Reference() flux tile by tile (WP-122): the particles of a tile of B^N bins, which the sort put
# next to each other (`TiledBins`), are added by one workgroup, or by several where they are many
# (WP-127), into integer sums in its shared memory, which then go to the grid's sums (flux_sums.jl) with
# one add per node. Where many particles share a node that replaces most of the grid's atomic adds, which
# limit the plain kernel in Float32.
#
# Which particles a workgroup takes, and where its box lies on the grid, matter for the speed alone. The
# workgroups cover every slot once whatever has moved since the sort (`group_slots`), a particle whose
# stencil leaves its workgroup's box adds to the grid's sums itself, and every value becomes its integers
# before the kernel looks at where they go.

"""
    TileBounds(start, shift)

Where the tiles of a [`Workspace`](@ref) with [`TiledBins`](@ref) lie: `start[t]:start[t + 1] - 1` are the slots
that the last sort gave tile `t`, and the last entry is the first slot behind them all. `shift` counts the
cells that every particle has been moved back along axis 1 since ([`note_shift!`](@ref)).
"""
struct TileBounds{V<:AbstractVector{Int32}}
    start::V
    shift::Base.RefValue{Int}
end
tile_bounds(_, backend, grid) = nothing
tile_bounds(b::TiledBins, backend, grid) =
    TileBounds(KernelAbstractions.ones(backend, Int32, prod(ntiles(b, nbins(b, grid.n))) + 1), Ref(0))
tile_bytes(::Nothing) = 0
tile_bytes(t::TileBounds) = sizeof(t.start)

"""
    note_shift!(ws::Workspace, cells = 1) -> ws

Tell the workspace that its species' particles were all moved back by `cells` along axis 1, as a moving
window does, without a sort. A deposit tile by tile ([`TiledBins`](@ref)) moves its tiles along; the result
does not depend on it, only the time. Nothing for other bins.
"""
note_shift!(ws::Workspace, cells::Integer = 1) = (note_shift!(ws.tiles, cells); ws)
note_shift!(::Nothing, cells) = nothing
note_shift!(t::TileBounds, cells) = (t.shift[] += cells; nothing)

copy_tiles(::Nothing) = nothing
copy_tiles(t::TileBounds) = TileBounds(copy(t.start), Ref(t.shift[]))
restore_tiles!(::Nothing, ::Nothing) = nothing
restore_tiles!(t::TileBounds, saved::TileBounds) = (copyto!(t.start, saved.start); t.shift[] = saved.shift[]; nothing)

# `start[t]`: the first slot whose key is not below tile `t`'s first, by bisection of the sorted keys.
@kernel function tile_start_kernel!(start, @Const(key), keys_per_tile::Int64)
    t = @index(Global, Linear)
    first_key = (t - 1) * keys_per_tile
    lo, hi = 1, length(key) + 1
    while lo < hi
        mid = (lo + hi) >> 1
        below = @inbounds key[mid] < first_key
        lo = ifelse(below, mid + 1, lo)
        hi = ifelse(below, hi, mid)
    end
    @inbounds start[t] = Int32(lo)
end
bound_tiles!(::Nothing, ws, cap, workgroupsize) = nothing
function bound_tiles!(t::TileBounds, ws, cap, workgroupsize)
    keys_per_tile = Int64(length(ws.seg_start) ÷ (length(t.start) - 1)) * cap
    launcher(tile_start_kernel!, get_backend(t.start), workgroupsize)(t.start, ws.key, keys_per_tile; ndrange = length(t.start))
    t.shift[] = 0
    return nothing
end

"""
    tile_box(bins::TiledBins, shape, stagger, g, shift) -> (origin, dims)

The nodes a tile's workgroup keeps sums of, per axis: `dims` nodes behind the field index `origin` for the
first tile, on `g` guards and after a `shift` ([`note_shift!`](@ref)); `box_origin` moves them to another tile. They are
the nodes that the flux of a particle in one of the tile's bins reaches (`deposit_reach`), and one more on each
side for a particle that has moved on since the sort.
"""
function tile_box(bins::TiledBins{B}, shape, st::NTuple{N,Stagger}, g, shift) where {B,N}
    reach = ntuple(d -> deposit_reach(bins, shape, st[d], d), Val(N))
    return (ntuple(d -> Int(reach[d][1]) - 1 + Int(g) - (d == 1 ? shift : 0), Val(N)), map(r -> B + Int(r[2] - r[1]) + 2, reach))
end
@inline box_origin(t, tiles, origin, B) = map((q, o) -> (q - 1) * B + o, cartesian_cell(t, tiles), origin)

# The most shared memory a workgroup's sums take: a CUDA launch has 48 KiB unless it asks for more.
const TILE_BYTES = 40 * 1024
"The shared memory for `nodes` nodes of one component of the current in `T`; an `ArgumentError` past `TILE_BYTES`."
function component_bytes(nodes, B, ::Type{T}) where {T}
    bytes = 8 * nodes * scalar_count(T) * limbs(scalar_type(T))
    bytes <= TILE_BYTES ||
        throw(ArgumentError("tiles of $B bins per axis need $(round(Int, bytes / 1024)) KiB of shared memory for one component of the current in $T, " *
                            "more than the $(TILE_BYTES ÷ 1024) KiB a workgroup may take: choose a smaller tile"))
    return bytes
end
# A tile whose bins alone take more is refused before anything is allocated for its bins.
check_tile(bins, N, T) = nothing
check_tile(::TiledBins{B}, N, T) where {B} = (component_bytes(Float64(B)^N, B, T); nothing)
# The work items per tile, the fastest on an RTX 5090 for tiles of 8 (N = 2) and 4 bins (N = 3). At least two:
# with one the CPU backend's compiled kernel adds every particle twice (T-1560).
tile_items(N) = N == 3 ? 64 : 128

# The most slots a workgroup takes: a tile with more is split over several workgroups, each with a box of its own, so
# that no workgroup keeps the card waiting (the electrons that ionization frees gather in a few tiles of the wake).
const TILE_SLOTS = 1024
"""
    group_size(capacity) -> (slots, low)

The most slots a workgroup takes of a species with `capacity` slots, and the bits in the low part of its shared sums.
An integer, at most `2^(62 - h)` in size with `2^h` at least the capacity (flux_sums.jl), is kept as two 32-bit sums,
of its `low` lowest bits and of the rest. With at most `2^c` slots per workgroup, `low = 32 - c` and `2c ≤ h`,
neither can overflow, so no add has to wait for another one's carry.
"""
function group_size(capacity)
    slots = min(TILE_SLOTS, 1 << (Base.top_set_bit(capacity - 1) ÷ 2))
    return slots, 32 - Base.top_set_bit(slots - 1)
end

"""
    TileSums{W}(nodes, sums, origin, inside, low)

Component `nodes` (a `ScaledNodes`) as a tile's workgroup adds to it: `sums` points at the component's
integers in shared memory, a box of `W` nodes per axis whose first node is `origin .+ 1`, each integer as
two 32-bit sums ([`group_size`](@ref)). The integers of a value go there where the particle's stencil is
`inside` the box, and to the grid's sums otherwise.
"""
struct TileSums{W,N,J<:ScaledNodes,P}
    nodes::J
    sums::P
    origin::NTuple{N,Int}
    inside::Bool
    low::Int32
end
TileSums{W}(nodes::J, sums::P, origin::NTuple{N,Int}, inside, low) where {W,N,J,P} = TileSums{W,N,J,P}(nodes, sums, origin, inside, low)

@inline function local_add!(p, r::UInt32)
    UnsafeAtomics.modify!(p, +, r, UnsafeAtomics.monotonic, UnsafeAtomics.device)
    return nothing
end
# An integer's two parts, and the integer that a pair of sums of them stands for: the second sum, which is signed,
# in the upper half of the 64 bits.
@inline shared_parts(r::Int64, low::Int32) = ((r & ((Int64(1) << low) - 1)) % UInt32, (r >> low) % UInt32)
@inline shared_sum(v::Int64, low::Int32) = ((v >> 32) << low) + (v & 0xffffffff)
@inline function shared_add!(p, r::Int64, low::Int32)
    q = reinterpret(Core.LLVMPtr{UInt32,3}, p)
    a, b = shared_parts(r, low)
    local_add!(q, a)
    local_add!(q + 4, b)
    return nothing
end
@inline grid_add!(q, l, r::Int64) = (UnsafeAtomics.modify!(pointer(q, l), +, r, UnsafeAtomics.monotonic, UnsafeAtomics.device); nothing)

# `add_integers!` into the box or the grid. A scale is a power of two, so what follows from the value
# is exact, and the integers are the same on both ways.
@generated function atomic_add!(t::TileSums{W,N,<:ScaledNodes{L,S}}, x, I::NTuple{N,Int}) where {W,N,L,S}
    in_box = foldr((d, e) -> :((I[$d] - t.origin[$d] - 1) + $(W[d]) * $e), 1:N; init = 0)
    integers, shared, grid = Expr[], Expr[], Expr[]
    for k in 1:S
        y, r = Symbol(:y, k), Symbol(:r, k)
        push!(integers, :($y = v[$k] * t.nodes.scale[$k]), :($r = round($y)))
        parts = L == 1 ? (k => r,) : (k => r, S + k => :(round(($y - $r) * t.nodes.nodes.limb)))
        for (a, value) in parts
            i = Symbol(:i, a)
            push!(integers, :($i = unsafe_trunc(Int64, $value)))
            push!(shared, :(shared_add!(p + $(8 * prod(W) * (a - 1)), $i, t.low)))
            push!(grid, :(grid_add!(q[$a], l, $i)))
        end
    end
    return quote
        $(Expr(:meta, :inline))
        v = scalars(x)
        $(integers...)
        if t.inside
            p = t.sums + 8 * $in_box
            $(shared...)
        else
            q = t.nodes.nodes.q
            l = dense_index(t.nodes, I)
            $(grid...)
        end
        return nothing
    end
end

# Particle `i`'s components `CS`, the `m`th of them into the `m`th box of the shared sums at `p`.
@generated function add_tile_components!(J::NTuple{3,ScaledNodes{L,S}}, p, origin::NTuple{N,Int}, inside, low, ::Val{W}, ::Val{CS}, s, i, ax, b, sx,
                                         quantities, full) where {L,S,N,W,CS}
    adds = [:(@inline add_component!(TileSums{$W}(J[$C], p + $(8 * prod(W) * S * L * (m - 1)), origin, inside, low), Val($C), s, i, ax, b, sx,
                                     quantities[$C], full)) for (m, C) in enumerate(CS)]
    return Expr(:block, Expr(:meta, :inline), adds..., :(return nothing))
end

# Shared sum `v` of array `a` (from 0: the arrays of the first of the components `CS`, then the next one's) to node `I` of the grid's.
@generated function flush_sum!(J::NTuple{3,ScaledNodes{L,S}}, ::Val{CS}, a::Int, I, v::Int64) where {L,S,CS}
    adds = [:(a == $(k - 1 + S * L * (m - 1)) && grid_add!(J[$C].nodes.q[$k], dense_index(J[$C], I), v)) for (m, C) in enumerate(CS) for k in 1:(S * L)]
    return Expr(:block, Expr(:meta, :inline), adds..., :(return nothing))
end

# Whether the frame of a particle, from node `b` on, of `P + 1` nodes per axis and one more where it is `full`,
# lies in the `W` nodes behind `box`.
@inline in_box(b, full, box, W, P) = all(map((x, f, o, m) -> (x > o) & (x + P + f <= o + m), b, full, box, W))

"The workgroups that take `cap` slots: one per tile, and as many as it takes to cover the slots with `K` each, and one."
tile_groups(ntiles, cap, K) = ntiles + cld(cap, K) + 1

"""
    group_slots(start, q, cap, K) -> (; tile, first, count)

The slots `first .+ (0:(count - 1))`, at most `K`, that workgroup `q` takes, and the tile whose box it keeps, 0 for
none. The first workgroups take a tile each. One with more than `K` slots is cut into equal pieces, the others of
which go to the workgroups after them: the `j`th of these (from 0) is anchored at slot `j·K + 1`, and a tile has
enough of the anchors for its pieces. Those anchored behind the sorted slots divide the slots there (particles added
since the sort, and free slots) between them. So the launch's size does not depend on the particles.
"""
@inline function group_slots(start, q::Int32, cap::Int32, K::Int32)
    nt = length(start) % Int32 - Int32(1)
    behind = @inbounds start[nt + Int32(1)]
    t, j = q, q - nt - Int32(1)
    if j >= Int32(0) && j * K + Int32(1) < behind                # the tile that holds slot j·K + 1
        lo, hi = Int32(1), nt
        while lo < hi
            mid = (lo + hi + Int32(1)) >> 1
            below = @inbounds start[mid] <= j * K + Int32(1)
            lo = ifelse(below, mid, lo)
            hi = ifelse(below, hi, mid - Int32(1))
        end
        t = lo
    end
    if t <= nt
        @inbounds own, stop = start[t], start[t + Int32(1)]
        n = stop - own
        pieces = cld(n, K)
        h = ifelse(j < Int32(0), Int32(0), j - cld(own - Int32(1), K) + Int32(1))
        h < pieces || return (; tile = Int32(0), first = own, count = Int32(0))
        len = cld(n, pieces)
        return (; tile = t, first = own + h * len, count = min(len, n - h * len))
    end
    first = behind + (j - cld(behind - Int32(1), K)) * K
    return (; tile = Int32(0), first, count = clamp(cap + Int32(1) - first, Int32(0), K))
end

# One axis of a particle whose old and new stencils start on the same node, on their `P + 1` nodes: `flux_axis_frame`
# without its last node, on which both weights are zero.
@inline function staying_axis(shape::Shape, stagger::Stagger, δ, δ0)
    f, w1 = @inline shape_weights(shape, stagger, δ)
    _, w0 = @inline shape_weights(shape, stagger, δ0)
    return (f, w0, w1)
end
@inline staying_axes(s::Species{N}, i, shape, st::NTuple{N,Stagger}) where {N} =
    map((stg, δ, δ0) -> (@inline; staying_axis(shape, stg, δ, δ0)), st, particle_offset(s, i, Val(N)), old_position(s, i)[2])

# Particle `i` with the stencil axes `ax` into the box or the grid.
@inline function add_tile_particle!(J, p, box, has_box, low, vW::Val{W}, vC, s::Species{N}, i, shape::Shape{P}, g, sx, quantities, ax, reaches, full) where {W,N,P}
    b = map((c, a) -> Int(c + a[1] + g), particle_cell(s, i, Val(N)), ax)
    @inline add_tile_components!(J, p, box, has_box && in_box(b, reaches, box, W, P), low, vW, vC, s, i, ax, b, sx, quantities, full)
    return nothing
end

# Workgroups of `G` work items, each with at most `most` slots and `M` shared sums: a box of `W` nodes per axis for each integer of the components
# `CS`. `origin` is the field index before the box's first node for the first tile. A workgroup first adds its
# particles whose old and new stencils start on the same nodes, on `P + 1` nodes per axis, and lists the others, which it
# then adds on `P + 2` nodes. Most particles cross no node in a step, but in most warps of a GPU one of 32 does, and
# with one path for both every warp would go through the adds of the larger stencil, 144 instead of 54 at order 2
# (N = 3). Which path a particle takes depends on the particle alone, so its values do not depend on the launch.
@kernel function flux_tiles_kernel!(targets, s::Species{N}, shape::Shape{P}, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, g::Int32, sx, quantities,
                                    flags, @Const(start), tiles::NTuple{N,Int}, origin::NTuple{N,Int}, most::Int32, low::Int32, ::Val{B},
                                    vW::Val{W}, vC::Val{CS}, ::Val{M}, ::Val{G}) where {N,P,B,W,CS,M,G}
    q = @index(Group, Linear) % Int32
    w = @index(Local, Linear) % Int32
    sums = @localmem Int64 (M,)
    crossing = @localmem UInt16 (TILE_SLOTS,)
    ncrossing = @localmem UInt32 (1,)
    slots = group_slots(start, q, capacity(s) % Int32, most)
    has_box = slots.tile > Int32(0)
    j = has_box ? w : (M + 1) % Int32
    while j <= M % Int32
        @inbounds sums[j] = 0
        j += G % Int32
    end
    if w == Int32(1)
        @inbounds ncrossing[1] = 0
    end
    @synchronize
    J = map(loaded, targets)
    box = box_origin(Int(slots.tile), tiles, origin, B)
    k = w
    while k <= slots.count
        i = slots.first + k - Int32(1)
        @inbounds if s.status[i] == ALIVE
            flag_long_move!(flags, s, i, n)
            if takes(J[1], s, i)
                if any(particle_full(s, i, shape, st, n))
                    l = first(UnsafeAtomics.modify!(pointer(ncrossing), +, UInt32(1), UnsafeAtomics.monotonic, UnsafeAtomics.device))
                    crossing[l + 1] = k % UInt16
                else
                    add_tile_particle!(J, pointer(sums), box, has_box, low, vW, vC, s, i, shape, g, sx, quantities, staying_axes(s, i, shape, st),
                                       map(_ -> false, st), map(_ -> true, st))
                end
            end
        end
        k += G % Int32
    end
    @synchronize
    k = w
    while k <= (@inbounds ncrossing[1])
        i = slots.first + (@inbounds crossing[k]) % Int32 - Int32(1)
        full = particle_full(s, i, shape, st, n)
        add_tile_particle!(J, pointer(sums), box, has_box, low, vW, vC, s, i, shape, g, sx, quantities, particle_axes(s, i, shape, st, n), full, full)
        k += G % Int32
    end
    @synchronize
    j = has_box ? w : (M + 1) % Int32
    while j <= M % Int32
        v = @inbounds sums[j]
        if v != 0
            a, node = divrem(j - Int32(1), prod(W) % Int32)
            flush_sum!(J, vC, Int(a), map(+, box, cartesian_cell(Int(node) + 1, W)), shared_sum(v, low))
        end
        j += G % Int32
    end
end

# The adds of every particle into the integer sums: one work item per particle, or tile by tile.
launch_sums!(_, nodes, s, shape, st, grid, ws, sx, quantities, workgroupsize) =
    launch_flux!(nodes, s, shape, st, grid, ws, sx, quantities, workgroupsize)
function launch_sums!(bins::TiledBins{B}, nodes, s::Species{N,T}, shape, st, grid, ws, sx, quantities, workgroupsize) where {B,N,T}
    check_workspace(ws, s, grid)
    origin, W = tile_box(bins, shape, st, guards(grid), ws.tiles.shift[])
    bytes = component_bytes(prod(W), B, T)
    tiles = ntiles(bins, nbins(bins, grid.n))
    items = workgroupsize === nothing ? tile_items(N) : max(Int(prod(workgroupsize)), 2)
    K, low = group_size(capacity(s))
    groups = tile_groups(prod(tiles), capacity(s), K)
    launch(vC::Val{CS}) where {CS} = launcher(flux_tiles_kernel!, get_backend(s), items)(nodes, s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx, quantities, ws.flags,
                                                                     ws.tiles.start, tiles, origin, Int32(K), Int32(low), Val(B), Val(W), vC,
                                                                     Val(bytes ÷ 8 * length(CS)), Val(items); ndrange = items * groups)
    # one launch for the three components where their boxes fit: it forms the particles' weights once
    3 * bytes <= TILE_BYTES ? launch(Val((1, 2, 3))) : foreach(launch, (Val((1,)), Val((2,)), Val((3,))))
    return nothing
end
