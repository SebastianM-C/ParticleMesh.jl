# The Reference() flux tile by tile (WP-122): the particles of a tile of B^N bins, which the sort put
# next to each other (`TiledBins`), are added by one workgroup into integer sums in its shared memory,
# which then go to the grid's sums (flux_sums.jl) with one add per node. Where many particles share a
# node that replaces most of the grid's atomic adds, which limit the plain kernel in Float32.
#
# Which particles a workgroup takes, and where its box lies on the grid, matter for the speed alone. The
# tiles' ranges and the slots behind them cover every slot once whatever has moved since the sort, a
# particle whose stencil leaves its tile's box adds to the grid's sums itself, and every value becomes
# its integers before the kernel looks at where they go.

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

"""
    TileSums{W}(nodes, sums, origin, inside)

Component `nodes` (a `ScaledNodes`) as a tile's workgroup adds to it: `sums` points at the component's
integers in shared memory, a box of `W` nodes per axis whose first node is `origin .+ 1`. The integers of a
value go there where the particle's stencil is `inside` the box, and to the grid's sums otherwise.
"""
struct TileSums{W,N,J<:ScaledNodes,P}
    nodes::J
    sums::P
    origin::NTuple{N,Int}
    inside::Bool
end
TileSums{W}(nodes::J, sums::P, origin::NTuple{N,Int}, inside) where {W,N,J,P} = TileSums{W,N,J,P}(nodes, sums, origin, inside)

# A 64-bit add in shared memory as two of 32 bits, the second with the carry that the first one's old
# value tells: exact in any order.
@inline function shared_add!(p, r::Int64)
    q = reinterpret(Core.LLVMPtr{UInt32,3}, p)
    lo, hi = r % UInt32, (r >> 32) % UInt32
    old = first(UnsafeAtomics.modify!(q, +, lo, UnsafeAtomics.monotonic, UnsafeAtomics.device))
    UnsafeAtomics.modify!(q + 4, +, hi + UInt32((old + lo) < lo), UnsafeAtomics.monotonic, UnsafeAtomics.device)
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
            push!(shared, :(shared_add!(p + $(8 * prod(W) * (a - 1)), $i)))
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
@generated function add_tile_components!(J::NTuple{3,ScaledNodes{L,S}}, p, origin::NTuple{N,Int}, inside, ::Val{W}, ::Val{CS}, s, i, ax, b, sx,
                                         quantities, full) where {L,S,N,W,CS}
    adds = [:(@inline add_component!(TileSums{$W}(J[$C], p + $(8 * prod(W) * S * L * (m - 1)), origin, inside), Val($C), s, i, ax, b, sx,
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

# The `k`th slot of tile `t`: its own, from the last sort, then its share of the slots behind the sorted ones
# (particles added since, and free slots), which the tiles divide between them. `tile_slots` counts them.
@inline function tile_slots(start, t, cap)
    @inbounds own, stop, behind = Int(start[t]), Int(start[t + 1]), Int(start[length(start)])
    share = cld(cap + 1 - behind, length(start) - 1)
    tail = behind + (t - 1) * share
    return (; own, tail, nown = stop - own, count = stop - own + clamp(cap + 1 - tail, 0, share))
end
@inline tile_slot(r, k) = k <= r.nown ? r.own + k - 1 : r.tail + k - r.nown - 1

# One workgroup per tile, of `G` work items; `M` shared sums, a box of `W` nodes per axis for each integer of the
# components `CS`. `origin` is the field index before the box's first node for the first tile. A tile to which the sort
# gave no particle leaves its box alone, zeros and flush included: its share of the slots behind adds to the grid.
@kernel function flux_tiles_kernel!(targets, s::Species{N}, shape::Shape{P}, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, g::Int32, sx, quantities,
                                    flags, @Const(start), tiles::NTuple{N,Int}, origin::NTuple{N,Int}, ::Val{B}, ::Val{W}, vC::Val{CS}, ::Val{M},
                                    ::Val{G}) where {N,P,B,W,CS,M,G}
    t = @index(Group, Linear)
    w = @index(Local, Linear)
    sums = @localmem Int64 (M,)
    slots = tile_slots(start, t, capacity(s))
    used = slots.nown > 0
    j = used ? w : M + 1
    while j <= M
        @inbounds sums[j] = 0
        j += G
    end
    @synchronize
    J = map(loaded, targets)
    box = box_origin(t, tiles, origin, B)
    k = w
    while k <= slots.count
        i = tile_slot(slots, k)
        @inbounds if s.status[i] == ALIVE
            flag_long_move!(flags, s, i, n)
            if takes(J[1], s, i)
                ax = particle_axes(s, i, shape, st, n)
                full = particle_full(s, i, shape, st, n)
                b = map((c, a) -> Int(c + a[1] + g), particle_cell(s, i, Val(N)), ax)
                add_tile_components!(J, pointer(sums), box, used && in_box(b, full, box, W, P), Val(W), vC, s, i, ax, b, sx, quantities, full)
            end
        end
        k += G
    end
    @synchronize
    j = used ? w : M + 1
    while j <= M
        v = @inbounds sums[j]
        a, node = (j - 1) ÷ prod(W), (j - 1) % prod(W)
        v == 0 || flush_sum!(J, vC, a, map(+, box, cartesian_cell(node + 1, W)), v)
        j += G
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
    launch(vC::Val{CS}) where {CS} = launcher(flux_tiles_kernel!, get_backend(s), items)(nodes, s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx, quantities, ws.flags,
                                                                     ws.tiles.start, tiles, origin, Val(B), Val(W), vC, Val(bytes ÷ 8 * length(CS)),
                                                                     Val(items); ndrange = items * prod(tiles))
    # one launch for the three components where their boxes fit: it forms the particles' weights once
    3 * bytes <= TILE_BYTES ? launch(Val((1, 2, 3))) : foreach(launch, (Val((1,)), Val((2,)), Val((3,))))
    return nothing
end
