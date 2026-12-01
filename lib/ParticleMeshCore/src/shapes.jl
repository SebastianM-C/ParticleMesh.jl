"""
    Shape{P}()

B-spline shape function of order `P` (1: cloud in cell, 2: quadratic, the A2 default). The order
is type-level configuration, so kernels specialize on it. Order 0 (nearest grid point) has
weights and a reach for a gather only: it is the linear shape's lower order along a field
component's staggered axes in a Galerkin gather (WP-070); no deposition takes it.
"""
struct Shape{P} end
const Linear = Shape{1}()
const Quadratic = Shape{2}()
order(::Shape{P}) where {P} = P

"Guard cells needed on each side for any stagger: the stencil reach of the shape."
guard_width(::Shape{P}) where {P} = P

"""
Where the nodes of a field sit within a cell: `Node()` at the left cell edge (offset 0),
`Center()` at the cell centre (offset 1/2).
"""
abstract type Stagger end
struct Node <: Stagger end
struct Center <: Stagger end

"""
    unrolled_foldl(op, init, t::Tuple)

`op(…op(op(init, t[1]), t[2])…, t[end])`: the order of `foldl(op, t; init)`, written out and inlined.
Base folds a tuple through `afoldl`, which a device compiler leaves as a call once the terms are
large (duals): the call passes them through the stack, so every term is a local-memory store and
load (WP-091's push kernel).
"""
@generated function unrolled_foldl(op, init, t::Tuple)
    ex = :init
    for i in 1:fieldcount(t)
        ex = :(op($ex, t[$i]))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
"The product of a tuple's entries left to right, as `prod` of a tuple, through `unrolled_foldl`."
@inline unrolled_prod(t::Tuple) = unrolled_foldl(*, first(t), Base.tail(t))

@inline stagger_offset(::Node, ::Type{T}) where {T} = zero(T)
@inline stagger_offset(::Center, ::Type{T}) where {T} = one(T) / 2

"""
    shape_weights(shape, stagger, δ) -> (f::Int32, w::NTuple{P+1})

Weights of a particle at in-cell offset `δ ∈ [0, 1)` of cell `c` on the nodes `c + f + k`,
`k = 0:P`, of a field with the given stagger. The weights sum to one (partition of unity).

The pairs (order 1, `Node`) and (order 2, `Center`) have a stencil independent of `δ`; the
other two need `floor` of the offset, which is the only place a `Dual` offset meets an integer.
"""
# Order 0: the one node nearest to the particle, weight one. On `Center()` it is the cell's own
# centre for every offset; on `Node()` the nearer cell edge (the right one from δ = 1/2 on).
@inline shape_weights(::Shape{0}, ::Center, δ::T) where {T} = (Int32(0), (one(T),))
@inline shape_weights(::Shape{0}, ::Node, δ::T) where {T} = (floor(Int32, δ + one(T) / 2), (one(T),))

@inline function shape_weights(::Shape{1}, ::Node, δ::T) where {T}
    return (Int32(0), (one(T) - δ, δ))
end

@inline function shape_weights(::Shape{1}, s::Stagger, δ::T) where {T}
    u = δ - stagger_offset(s, T)
    f = floor(Int32, u)
    ξ = u - T(f)
    return (f, (one(T) - ξ, ξ))
end

@inline function quadratic_weights(ξ::T) where {T}
    h = one(T) / 2
    a = h - ξ
    b = h + ξ
    return (a * a / 2, T(3) / 4 - ξ * ξ, b * b / 2)
end

@inline function shape_weights(::Shape{2}, ::Center, δ::T) where {T}
    return (Int32(-1), quadratic_weights(δ - one(T) / 2))
end

@inline function shape_weights(::Shape{2}, s::Stagger, δ::T) where {T}
    u = δ - stagger_offset(s, T)
    b = floor(Int32, u + one(T) / 2)
    return (b - Int32(1), quadratic_weights(u - T(b)))
end

"""
    shape_slopes(shape, stagger, δ) -> (f::Int32, dw::NTuple{P+1})

The derivatives `∂w[k]/∂δ` of the weights of `shape_weights(shape, stagger, δ)` on the same nodes
`c + f + k` (the first node `f` is piecewise constant in `δ`): `(0,)` at order 0 (a gather's
nearest point, piecewise constant), `(-1, 1)` at order 1 and
`(ξ - 1/2, -2ξ, ξ + 1/2)` at order 2, with `ξ` the argument of the quadratic weights. They sum to
zero, as the weights sum to one. The hand-written reverse rules read them (WP-077); duals give the
same numbers through `shape_weights` (T-1060).
"""
@inline function shape_slopes(::Shape{0}, s::Stagger, δ::T) where {T}
    f, _ = shape_weights(Shape{0}(), s, δ)
    return (f, (zero(T),))
end

@inline function shape_slopes(::Shape{1}, s::Stagger, δ::T) where {T}
    f, _ = shape_weights(Shape{1}(), s, δ)
    return (f, (-one(T), one(T)))
end

@inline quadratic_slopes(ξ::T) where {T} = (ξ - one(T) / 2, -2 * ξ, ξ + one(T) / 2)

@inline shape_slopes(::Shape{2}, ::Center, δ::T) where {T} = (Int32(-1), quadratic_slopes(δ - one(T) / 2))

@inline function shape_slopes(::Shape{2}, s::Stagger, δ::T) where {T}
    u = δ - stagger_offset(s, T)
    b = floor(Int32, u + one(T) / 2)
    return (b - Int32(1), quadratic_slopes(u - T(b)))
end

"""
    stencil_reach(shape, stagger) -> (lo, hi)

For any offset in `[0, 1)`, the nodes touched by a particle in cell `c` lie in `c+lo:c+hi`.
"""
stencil_reach(::Shape{0}, ::Center) = (0, 0)
stencil_reach(::Shape{0}, ::Node) = (0, 1)
stencil_reach(::Shape{1}, ::Node) = (0, 1)
stencil_reach(::Shape{1}, ::Center) = (-1, 1)
stencil_reach(::Shape{2}, ::Center) = (-1, 1)
stencil_reach(::Shape{2}, ::Node) = (-1, 2)

"""
    advance(cell, δ, Δ, n) -> (cell′, δ′)

Move a particle by `Δ` cells on a periodic axis of `n` cells: the offset stays in `[0, 1)`,
including the case where `δ + Δ` is a tiny negative number and `δ + Δ - floor(δ + Δ)` rounds up
to one; the cell wraps periodically. Exact when `Δ` is a dyadic fraction representable in `T`.
"""
@inline function advance(cell::Int32, δ::T, Δ::T, n::Int32) where {T}
    y = δ + Δ
    k = floor(Int32, y)
    δ′ = y - T(k)
    up = δ′ >= one(T)
    δ′ = ifelse(up, δ′ - one(T), δ′)
    k += Int32(up)
    return (mod1(cell + k, n), δ′)
end

# N axes: one shape for every axis, one stagger per axis.

"""
    shape_weights(shape, stagger::NTuple{N,Stagger}, δ::NTuple{N,T}) -> NTuple{N,(f, w)}

The 1D weights of each axis: `(f_d, w_d) = shape_weights(shape, stagger[d], δ[d])`. The weight of
node `c + f + k - 1` (per axis) is the tensor product `w_1[k_1] · w_2[k_2]`, multiplied in that
order; [`tensor_weights`](@ref) lists them.
"""
@inline shape_weights(shape::Shape, st::NTuple{N,Stagger}, δ::NTuple{N,T}) where {N,T} =
    map((s, x) -> (@inline; shape_weights(shape, s, x)), st, δ)      # `map`: a mixed stagger tuple is heterogeneous

"""
    tensor_weights(shape, stagger::NTuple{2,Stagger}, δ::NTuple{2,T}) -> ((f1, f2), W)

The first node per axis and the `(P+1)²` tensor-product weights, column-major
(`W[k1 + (P+1)(k2-1)] = w1[k1] · w2[k2]`), bitwise the products the 2D kernels form. They sum to
one (T-262).
"""
@inline function tensor_weights(shape::Shape{P}, st::NTuple{2,Stagger}, δ::NTuple{2,T}) where {P,T}
    (f1, w1), (f2, w2) = shape_weights(shape, st, δ)
    W = ntuple(k -> w1[(k - 1) % (P + 1) + 1] * w2[(k - 1) ÷ (P + 1) + 1], Val((P + 1) * (P + 1)))
    return ((f1, f2), W)
end

"Per axis, the `(lo, hi)` of [`stencil_reach`](@ref) for that axis' stagger."
stencil_reach(shape::Shape, st::NTuple{N,Stagger}) where {N} = map(s -> stencil_reach(shape, s), st)

"""
    advance(cell::NTuple{N,Int32}, δ::NTuple{N,T}, Δ::NTuple{N,T}, n::NTuple{N,Int32}) -> (cell′, δ′)

[`advance`](@ref) applied per axis: each offset stays in `[0, 1)` and each cell wraps on its own
periodic axis, so a diagonal move through a corner wraps both. On periodic axes this wrap is the
single-device particle exchange.
"""
@inline function advance(cell::NTuple{N,Int32}, δ::NTuple{N,T}, Δ::NTuple{N,T}, n::NTuple{N,Int32}) where {N,T}
    r = ntuple(d -> (@inline; advance(cell[d], δ[d], Δ[d], n[d])), Val(N))
    return (ntuple(d -> r[d][1], Val(N)), ntuple(d -> r[d][2], Val(N)))
end
