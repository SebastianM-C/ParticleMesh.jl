# A mirror plane at the lower face of an axis: a box that is symmetric about a plane is computed on
# one side of it. The plane is the axis' first node (coordinate 0), and the box beyond it is the
# mirror image of the box: a particle at (z, u_d) stands for itself and for the particle of the same
# weight at (−z, −u_d). A density of such pairs is even in z, a flux of them along the axis is odd,
# and one across it even. On the staggers of a Yee layout, with ρ on the nodes, the even fields sit
# at `Node()` along the axis and the odd ones at `Center()`, so the stagger says the parity, and the
# functions below take it from there. The axis' upper face is not periodic either: nothing lies
# beyond it, so the guards there are zero, and what a particle deposits into them is dropped.
#
# These passes come beside the periodic ones of `guards.jl`: the fill after `fill_guards!`, over
# whatever that copied across the seam, the fold before `fold_guards!`, which then finds zeros.

@inline mirror_image(::Node, x) = x
@inline mirror_image(::Center, x) = -x
# The interior index of the image of guard k = 1…g below the plane (guard k at the array index
# g + 1 − k): the node k above the plane's own, the k-th cell centre.
@inline mirror_source(::Node, k::Int, g::Int) = g + 1 + k
@inline mirror_source(::Center, k::Int, g::Int) = g + k

@inline at_index(I::CartesianIndex{N}, ::Val{d}, i::Int) where {N,d} = CartesianIndex(ntuple(e -> e == d ? i : I[e], Val(N)))

@kernel function fill_mirror_kernel!(a, vd::Val{d}, stagger, nd::Int, g::Int) where {d}
    I = @index(Global, Cartesian)
    k = I[d]
    @inbounds if k <= g
        a[at_index(I, vd, g + 1 - k)] = mirror_image(stagger, a[at_index(I, vd, mirror_source(stagger, k, g))])
    else
        a[at_index(I, vd, nd + k)] = zero(eltype(a))
    end
end

@kernel function fold_mirror_kernel!(a, vd::Val{d}, stagger, nd::Int, g::Int) where {d}
    I = @index(Global, Cartesian)
    k = I[d]
    @inbounds if k <= g
        a[at_index(I, vd, mirror_source(stagger, k, g))] += mirror_image(stagger, a[at_index(I, vd, g + 1 - k)])
        a[at_index(I, vd, g + 1 - k)] = zero(eltype(a))
    else
        a[at_index(I, vd, nd + k)] = zero(eltype(a))
    end
end

# The nodes on the plane take the deposit of a particle and that of its image, which are equal there.
@kernel function double_plane_kernel!(a, vd::Val{d}, g::Int) where {d}
    I = at_index(@index(Global, Cartesian), vd, g + 1)
    @inbounds a[I] += a[I]
end

function mirror_pass!(kernel, a, grid::PeriodicGrid{N}, vd::Val{d}, stagger::NTuple{N,Stagger}, workgroupsize) where {N,d}
    g, n = guards(grid), grid.n[d]
    n > g || throw(ArgumentError("a mirrored axis needs more cells than its $g guard cells, got $n"))
    range = ntuple(e -> e == d ? 2g : size(a, e), Val(N))
    launcher(kernel, get_backend(a), workgroupsize)(a, vd, stagger[d], n, g; ndrange = range)
    return a
end

"""
    fill_mirror!(a, grid, Val(d), stagger; workgroupsize = nothing) -> a

The guards along axis `d` of a field `a` on `stagger` (one `Stagger` per axis) with a mirror plane at the axis' first node:
below the plane the mirror image of the interior, even where the field is at `Node()` along the
axis and odd where it is at `Center()`, and zero past the upper face. Over the whole extent of the other axes,
guards included, so it comes after `fill_guards!`.
"""
function fill_mirror!(a::AbstractArray{<:Any,N}, grid::PeriodicGrid{N}, vd::Val, stagger::NTuple{N,Stagger}; workgroupsize = nothing) where {N}
    check_guarded(a, grid)
    return guards(grid) == 0 ? a : mirror_pass!(fill_mirror_kernel!, a, grid, vd, stagger, workgroupsize)
end

"""
    fold_mirror!(a, grid, Val(d), stagger; workgroupsize = nothing) -> a

Add to a deposited field `a` on `stagger` what the mirror images of its particles deposit, the mirror plane at the first
node of axis `d`, and zero the guards along `d`: the deposits below the plane go to their images
above it, with the sign of [`fill_mirror!`](@ref), the nodes on the plane count twice, and the deposits past the upper face are
dropped. Before `fold_guards!`. With the plane's nodes weighted by one half, their share of the
half box, it is the adjoint of the fill (T-1590).
"""
function fold_mirror!(a::AbstractArray{<:Any,N}, grid::PeriodicGrid{N}, vd::Val{d}, stagger::NTuple{N,Stagger}; workgroupsize = nothing) where {N,d}
    check_guarded(a, grid)
    guards(grid) == 0 || mirror_pass!(fold_mirror_kernel!, a, grid, vd, stagger, workgroupsize)
    stagger[d] isa Node &&
        launcher(double_plane_kernel!, get_backend(a), workgroupsize)(a, vd, guards(grid); ndrange = ntuple(e -> e == d ? 1 : size(a, e), Val(N)))
    return a
end

"""
    mirrored_place(c, δ) -> (c′, δ′)

The image of the place (cell `c`, offset `δ` in [0, 1)) of one axis at the mirror plane at its first node: `c − 1 + δ`
cells above the plane become as many below it, the offset again in [0, 1).
"""
@inline function mirrored_place(c::Int32, δ::T) where {T}
    δ′ = one(T) - δ
    up = δ′ >= one(T)
    return (Int32(1) - c + Int32(up), ifelse(up, δ′ - one(T), δ′))
end

# A particle that crossed a face of axis d in this step has a cell that jumped across the periodic
# seam. Below the plane, its image has come up through it: the slot becomes the image, with the
# image's old place (below the plane, cell 0), from which the flux deposition takes the move. Past
# the upper face it is gone.
@kernel function mirror_species_kernel!(s, ::Val{d}, nd::Int32) where {d}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        c, c0 = s.cell[d][i], old_cells(s)[d][i]
        if c - c0 > Int32(1)
            c′, δ′ = mirrored_place(c - nd, s.offset[d][i])
            c0′, δ0′ = mirrored_place(c0, old_offsets(s)[d][i])
            s.cell[d][i] = c′
            s.offset[d][i] = δ′
            old_cells(s)[d][i] = c0′
            old_offsets(s)[d][i] = δ0′
            s.u[d][i] = -s.u[d][i]
        elseif c0 - c > Int32(1)
            s.status[i] = FREE
        end
    end
end

"""
    mirror_species!(s, grid, Val(d); workgroupsize = nothing) -> s

After a push that stored the old positions (`store_old_position!`) and moved every particle by less than one cell, wrapped
periodically: replace each particle that went through the mirror plane at the first node of axis
`d` by its image, its old position included, and retire each that left through the upper face. Before
`deposit_flux!`, which then gives the flux of the pair on both sides of the plane (`fold_mirror!`),
so the charge is conserved at the plane to roundoff (T-1592).
"""
function mirror_species!(s::Species{N}, grid::PeriodicGrid{N}, vd::Val{d}; workgroupsize = nothing) where {N,d}
    grid.n[d] >= 3 || throw(ArgumentError("a mirrored axis needs at least 3 cells, got $(grid.n[d])"))
    launcher(mirror_species_kernel!, get_backend(s), workgroupsize)(s, vd, Int32(grid.n[d]); ndrange = capacity(s))
    return s
end
