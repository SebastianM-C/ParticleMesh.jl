# Charge-conserving flux deposition (Esirkepov's scheme) over N = 1, 2, 3: the per-axis weights, the
# position before the step, a particle's stencil per component, the atomic Fast() path and the
# one public method. The Reference() path is in flux_reference.jl.

"""
    flux_reach(shape, stagger) -> (lo, hi)

The nodes a particle's flux stencil can touch, relative to its current cell: the union of the
stencils at the old and the new position, for a move of less than one cell. One node wider than
`stencil_reach` on each side.
"""
@inline function flux_reach(shape::Shape, stagger::Stagger)
    lo, hi = stencil_reach(shape, stagger)
    return (Int32(lo - 1), Int32(hi + 1))
end

# The number of nodes of the flux stencil, hi - lo + 1 of `flux_reach`, as a static value.
@inline flux_width(::Shape{1}, ::Node) = Val(4)
@inline flux_width(::Shape{1}, ::Center) = Val(5)
@inline flux_width(::Shape{2}, ::Center) = Val(5)
@inline flux_width(::Shape{2}, ::Node) = Val(6)

"""
    flux_guard_width(shape, stagger)

Guard cells `deposit_flux!` needs on each side: `max(-lo, hi)` of `flux_reach`. One more than
`guard_width(shape)` for every pair but order 2 at `Center()`, where it is 2.
"""
function flux_guard_width(shape::Shape, stagger::Stagger)
    lo, hi = flux_reach(shape, stagger)
    return Int(max(-lo, hi))
end

"""
    flux_axis_weights(shape, stagger, c, δ, c0, δ0, n) -> (lo, Wo, Wn)

One axis of a particle's flux stencil: the old and new shape weights on the `M` nodes
`c + lo + m - 1`, `m = 1:M`, of `flux_reach` (zero where a stencil does not reach), with the
current cell `c` as the frame; the old cell `c0` is at most one cell away, periodically on `n`.
"""
@inline function flux_axis_weights(shape::Shape, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32)
    lo, _ = flux_reach(shape, stagger)
    return (lo, flux_axis_weights_at(shape, stagger, c, δ, c0, δ0, n, lo, flux_width(shape, stagger))...)
end

# The old and new weights `(Wo, Wn)` of one axis on the `M` nodes `c + first + m - 1`, `first`
# relative to the particle's current cell `c`.
@inline function flux_axis_weights_at(shape::Shape, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32, first::Int32,
                                      M::Val)
    f1, w1 = shape_weights(shape, stagger, δ)
    f0, w0 = shape_weights(shape, stagger, δ0)
    e = mod(c0 - c + Int32(1), n) - Int32(1)           # the old cell relative to the new one: -1, 0 or 1
    Wn = ntuple(m -> pick(w1, first + Int32(m - 1) - f1), M)
    Wo = ntuple(m -> pick(w0, first + Int32(m - 1) - e - f0), M)
    return (Wo, Wn)
end

# The bins' flux reach needs the guards of `flux_guard_width` for bins of the flux's shape and
# stagger, and one more where a bin's shift does not fit the flux's stagger (`deposit_reach`).
function check_bin_guards(grid, reach)
    gw = maximum(r -> max(-r[1], r[2]), reach)
    guards(grid) >= gw ||
        throw(ArgumentError("the Reference() deposit_flux! with these bins needs $gw guard cells, the grid has $(guards(grid)); " *
                            "NodeBins of the flux's own shape and stagger need no more than the cells"))
    return nothing
end

"""
    flux_bin_reach(bins, shape, stagger, d) -> (lo, hi)

The nodes a particle's flux stencil can touch on axis `d`, relative to its bin (`NodeBins` or
`CellBins`, whose bin is the cell): `deposit_reach` one node wider on each side, for a move of
less than one cell. `flux_reach` for `CellBins()`; at order 2 on `Node()` with the bins of that
shape and stagger, 5 nodes where a cell's are 6.
"""
@inline function flux_bin_reach(bins, shape::Shape, stagger::Stagger, d::Int)
    lo, hi = deposit_reach(bins, shape, stagger, d)
    return (lo - Int32(1), hi + Int32(1))
end

# The number of nodes of `flux_bin_reach` as a static value.
@inline flux_bin_width(::CellBins, shape::Shape, stagger::Stagger, d::Int) = flux_width(shape, stagger)
@inline flux_bin_width(b::NodeBins, shape::Shape{P}, stagger::Stagger, d::Int) where {P} =
    b.shape === shape && b.stagger[d] === stagger ? Val(P + 3) : Val(_width(flux_width(shape, stagger)) + _width(bin_hmax(b, d)))

"""
    flux_axis_frame(shape::Shape{P}, stagger, c, δ, c0, δ0, n) -> (f, Wo, Wn)

One axis of a particle's flux stencil in the particle's own frame: the old and new shape weights
on the `P + 2` nodes `c + f + m - 1`, `m = 1:P+2`, the union of the old and the new stencil
(zero where one does not reach), with `f` the first node of either relative to the current cell
`c`. The old cell `c0` is at most one cell away, periodically on `n`, so the two stencils' first
nodes differ by at most one. On the nodes the two frames share, the weights are those of
`flux_axis_weights`, which are zero on every other node of the cell's frame.
"""
@inline function flux_axis_frame(shape::Shape{P}, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32) where {P}
    f1, w1 = shape_weights(shape, stagger, δ)
    fo, w0 = shape_weights(shape, stagger, δ0)
    f0 = fo + mod(c0 - c + Int32(1), n) - Int32(1)     # the old stencil's first node relative to the current cell
    f = min(f1, f0)
    Wn = ntuple(m -> pick(w1, f + Int32(m - 1) - f1), Val(P + 2))
    Wo = ntuple(m -> pick(w0, f + Int32(m - 1) - f0), Val(P + 2))
    return (f, Wo, Wn)
end

"""
    flux_axis_slopes(shape::Shape{P}, stagger, c, δ, c0, δ0, n) -> (dWo, dWn)

The derivatives of `flux_axis_frame`'s weights on the same `P + 2` nodes: `dWo[m] = ∂Wo[m]/∂δ0`
and `dWn[m] = ∂Wn[m]/∂δ` (`shape_slopes` placed as the weights are), each zero where its
stencil does not reach. The reverse rules of the flux deposition read them (WP-077).
"""
@inline function flux_axis_slopes(shape::Shape{P}, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32) where {P}
    f1, d1 = shape_slopes(shape, stagger, δ)
    fo, d0 = shape_slopes(shape, stagger, δ0)
    f0 = fo + mod(c0 - c + Int32(1), n) - Int32(1)
    f = min(f1, f0)
    dWn = ntuple(m -> pick(d1, f + Int32(m - 1) - f1), Val(P + 2))
    dWo = ntuple(m -> pick(d0, f + Int32(m - 1) - f0), Val(P + 2))
    return (dWo, dWn)
end

# Running sums of a tuple, each one the serial left-to-right sum of its prefix (so every entry
# is the same bits as a sequential prefix sum), with the length static.
@inline function prefix_sums(t::NTuple{M,T}) where {M,T}
    return ntuple(Val(M)) do k
        acc = t[1]
        for m in 2:k
            acc += t[m]
        end
        acc
    end
end

"""
    flux_guard_width(shape, stagger::NTuple{N,Stagger}) -> NTuple{N,Int}

The guard cells `deposit_flux!` needs on each side, per axis: `flux_guard_width(shape, stagger[d])`.
The grid's one guard width must be at least the largest of them.
"""
flux_guard_width(shape::Shape, st::NTuple{N,Stagger}) where {N} = map(s -> flux_guard_width(shape, s), st)

# The position before the step.

"""
    flux_extras(T, N)

The species extras `deposit_flux!` reads the position before the step from, as a module declares
them (`Species(...; extras = merge(flux_extras(T, N), more))`): one cell and one offset per axis,
named the same at every `N`, `old_cell_d = Int32` and `old_offset_d = T` for `d = 1:N`, the cells
first (`(old_cell_1 = Int32, old_cell_2 = Int32, old_offset_1 = T, old_offset_2 = T)` at `N = 2`).
A module writes them through [`store_old_position!`](@ref) and reads them through
[`old_cells`](@ref), [`old_offsets`](@ref) or `old_position`, so the names are in this file only.
The `Int32` and `T` extras reuse the sort's core permutation buffers, so they add no scratch.
"""
function flux_extras(::Type{T}, N::Integer) where {T}
    1 <= N <= 3 || throw(ArgumentError("deposit_flux! is implemented for N = 1, 2 and 3, not N = $N"))
    return NamedTuple{flux_extra_names(Val(Int(N)))}((ntuple(_ -> Int32, N)..., ntuple(_ -> T, N)...))
end

# The names of `flux_extras` at `N` axes.
flux_extra_names(::Val{1}) = (:old_cell_1, :old_offset_1)
flux_extra_names(::Val{2}) = (:old_cell_1, :old_cell_2, :old_offset_1, :old_offset_2)
flux_extra_names(::Val{3}) = (:old_cell_1, :old_cell_2, :old_cell_3, :old_offset_1, :old_offset_2, :old_offset_3)

"""
    old_cells(species) -> NTuple{N}, old_offsets(species) -> NTuple{N}

The arrays of the position before the step, one per axis: the extras of [`flux_extras`](@ref).
Callable on the host and in a kernel.
"""
@inline old_cells(s::Species{N}) where {N} = old_cells(s.extras, Val(N))
@inline old_cells(x::NamedTuple, ::Val{1}) = (x.old_cell_1,)
@inline old_cells(x::NamedTuple, ::Val{2}) = (x.old_cell_1, x.old_cell_2)
@inline old_cells(x::NamedTuple, ::Val{3}) = (x.old_cell_1, x.old_cell_2, x.old_cell_3)
@inline old_offsets(s::Species{N}) where {N} = old_offsets(s.extras, Val(N))
@inline old_offsets(x::NamedTuple, ::Val{1}) = (x.old_offset_1,)
@inline old_offsets(x::NamedTuple, ::Val{2}) = (x.old_offset_1, x.old_offset_2)
@inline old_offsets(x::NamedTuple, ::Val{3}) = (x.old_offset_1, x.old_offset_2, x.old_offset_3)
@doc (@doc old_cells) old_offsets

has_flux_extras(s::Species{N}) where {N} = all(k -> haskey(s.extras, k), flux_extra_names(Val(N)))

"The position of particle `i` before the step, `(cell, offset)`, each one value per axis. Device-callable."
@inline old_position(s::Species, i) = (map(a -> @inbounds(a[i]), old_cells(s)), map(a -> @inbounds(a[i]), old_offsets(s)))

"""
    store_old_position!(species, i, cell::NTuple{N,Int32}, offset::NTuple{N})

Store `(cell, offset)` as particle `i`'s position before the step, where `deposit_flux!` reads it.
Device-callable: a module's push calls it per particle before it moves the particle.
"""
@inline function store_old_position!(s::Species{N}, i, c::NTuple{N,Int32}, δ::NTuple{N,Any}) where {N}
    map((a, v) -> (@inbounds a[i] = v; nothing), old_cells(s), c)
    map((a, v) -> (@inbounds a[i] = v; nothing), old_offsets(s), δ)
    return nothing
end

# The frame of a stencil.

"""
    CellFrame(), ParticleFrame(), BinFrame(bins)

The node range of a particle's flux stencil per axis. `CellFrame()`: the `M` nodes of `flux_reach`
around the particle's current cell (6 at order 2 on nodes), the same for every particle of a cell.
`BinFrame(bins)`: the `M` nodes of `flux_bin_reach` around the particle's bin (`NodeBins` or
`CellBins`), the same for every particle of a bin, which the `Reference()` patch needs; with
`CellBins()` it is `CellFrame()`, the same bits, and with `NodeBins` of the flux's shape and ρ's
stagger 5 nodes per axis at order 2 on nodes where the cell's frame has 6. `ParticleFrame()`: the
`P + 2` nodes of the union of the particle's old and new stencil (`flux_axis_frame`, 4 at order 2),
which `Fast()` adds in.

Along its own axis a component of the current has one node fewer than the frame: the prefix sum of
the weight changes on the last node is the sum of all of them, zero up to roundoff, and has no
node of its own, as in PIConGPU, WarpX and Smilei. The one exception is the cell's or bin's frame
at `N = 2`, which keeps that closing column (`closing`): the recorded bits of the 2D `Reference()`
runs hold its roundoff, and leaving it out changes them (A4).
"""
struct CellFrame end
struct ParticleFrame end
struct BinFrame{B}
    bins::B
end
@doc (@doc CellFrame) ParticleFrame
@doc (@doc CellFrame) BinFrame

"Whether a component keeps the closing column of its own axis in `frame` at `N` axes, as a static value."
@inline closing(::ParticleFrame, ::Val{N}) where {N} = Val(false)
@inline closing(::Union{CellFrame,BinFrame}, ::Val{N}) where {N} = Val(N == 2)

@inline axis_frame(::CellFrame, shape, stagger, c, δ, c0, δ0, n, d) = flux_axis_weights(shape, stagger, c, δ, c0, δ0, n)
@inline axis_frame(::ParticleFrame, shape, stagger, c, δ, c0, δ0, n, d) = flux_axis_frame(shape, stagger, c, δ, c0, δ0, n)
@inline function axis_frame(fr::BinFrame, shape, stagger, c, δ, c0, δ0, n, d)
    lo, _ = flux_bin_reach(fr.bins, shape, stagger, d)
    h = bin_shift(fr.bins, d, δ)                                    # the bin is the cell c + h
    return (lo, flux_axis_weights_at(shape, stagger, c, δ, c0, δ0, n, h + lo, flux_bin_width(fr.bins, shape, stagger, d))...)
end

"""
    flux_axes(frame, shape, stagger::NTuple{N}, c, δ, c0, δ0, n) -> NTuple{N}

Every axis of a particle's flux stencil in `frame`: per axis `(lo, Wo, Wn)`, the frame's first
node relative to the current cell and the old and new 1D shape weights on the frame's nodes
(`axis_frame`). The current position is `(c, δ)`, the old one `(c0, δ0)`, at most one cell away
per axis, periodically on `n`. Each axis is written out: the staggers are a tuple of distinct
types, which an index by a closure's argument would not infer.
"""
@inline flux_axes(fr, shape, st::NTuple{1,Stagger}, c, δ, c0, δ0, n) =
    (axis_frame(fr, shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1], 1),)
@inline flux_axes(fr, shape, st::NTuple{2,Stagger}, c, δ, c0, δ0, n) =
    (axis_frame(fr, shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1], 1), axis_frame(fr, shape, st[2], c[2], δ[2], c0[2], δ0[2], n[2], 2))
@inline flux_axes(fr, shape, st::NTuple{3,Stagger}, c, δ, c0, δ0, n) =
    (axis_frame(fr, shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1], 1), axis_frame(fr, shape, st[2], c[2], δ[2], c0[2], δ0[2], n[2], 2),
     axis_frame(fr, shape, st[3], c[3], δ[3], c0[3], δ0[3], n[3], 3))

# Flag particle `i` whose cell is more than one cell from its old position's cell on an axis
# (`long_move`, `FLAG_SHORT_MOVE`): the flux stencil takes the old cell as -1, 0 or 1 from the new.
@inline function flag_long_move!(flags, s::Species{N}, i, n::NTuple{N,Int32}) where {N}
    flags === nothing && return nothing
    flag!(flags, FLAG_SHORT_MOVE, long_move(particle_cell(s, i, Val(N)), old_position(s, i)[1], n))
    return nothing
end

"The flux stencil's axes of particle `i` of a species in `frame` (`flux_axes` at its current and old position)."
@inline function particle_axes(frame, s::Species{N}, i, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}) where {N}
    c0, δ0 = old_position(s, i)
    return flux_axes(frame, shape, st, particle_cell(s, i, Val(N)), particle_offset(s, i, Val(N)), c0, δ0, n)
end

# The components.

"""
    Along{C}(), Across()

The two kinds of component of the current at `N` resolved axes (`flux_kind(Val(C), Val(N))` for
component `C` of 3). `Along{C}()`, `C ≤ N`, runs along the resolved axis `C` and is Esirkepov's:
with `S0_d`, `S1_d` the old and new 1D shape weights of axis `d` on the frame's nodes,
`ΔS_d = S1_d - S0_d`, `A_d = (S0_d + S1_d)/2` and `P_C` the prefix sums of `ΔS_C` in increasing
node order, its value on the node `(m_C; the others)` is `(-(q·w·sx_C)·P_C[m_C])` times the weight
across the other axes: 1 at `N = 1`, `A_o` at `N = 2`, and `A_a·A_b + ΔS_a·(ΔS_b/12)` at `N = 3`
(`a < b`), which expands to Esirkepov's `S0_a·S0_b + (ΔS_a·S0_b + S0_a·ΔS_b)/2 + ΔS_a·ΔS_b/3`.
`Across()`, `C > N`, is out of the resolved space and carries the module's quantity `Q(species, i)`
(`q·w·u/γ` for a current): `Q·A_1` at `N = 1` and `(Q·A_1)·A_2 + ((Q·ΔS_1)/12)·ΔS_2` at `N = 2`,
Esirkepov's out-of-plane weight, which is not the average of the old and new products.

Each axis' factor is scaled once and every value is one expression of them (`flux_values`), the
same in every frame and in every launch that forms it, so a particle's value on a node is the
same bits wherever it is formed (T-840, T-944, T-1312).
"""
struct Along{C} end
struct Across end
@doc (@doc Along) Across
@inline flux_kind(::Val{C}, ::Val{N}) where {C,N} = C <= N ? Along{C}() : Across()

"An unset keyword: `deposit_flux!` takes no quantity for a component along a resolved axis."
struct NoQuantity end

# The two axes other than `C` at N = 3, in increasing order.
@inline transverse_axes(::Val{1}) = (2, 3)
@inline transverse_axes(::Val{2}) = (1, 3)
@inline transverse_axes(::Val{3}) = (1, 2)

@inline averages(Wo, Wn) = map((a, b) -> (a + b) / 2, Wo, Wn)
@inline changes(Wo, Wn) = map(-, Wn, Wo)

# The prefix sums of a component along its own axis: all of them, or without the closing one.
@inline own_prefix(::Val{true}, D) = prefix_sums(D)
@inline own_prefix(::Val{false}, D) = Base.front(prefix_sums(D))

"""
    flux_parts(kind, s, i, axes, sx, quantity, closing) -> Tuple of tuples

The per-axis factors that component `kind` (`Along{C}()` or `Across()`) of particle `i`'s flux is
made of, from the `axes` of its stencil (`flux_axes`), each scaled once: [`flux_factors`](@ref)
with the component's scale `flux_scale(kind, s, i, sx, quantity)`, `-(q·w·sx_C)` for `Along{C}()`
and `Q = quantity(s, i)` for `Across()`.
"""
@inline flux_parts(kind, s, i, ax, sx, quantity, closing::Val) = flux_factors(kind, ax, flux_scale(kind, s, i, sx, quantity), closing)

"The scale of component `kind` of particle `i`'s flux: `-(q·w·sx_C)` for `Along{C}()`, `quantity(s, i)` for `Across()`."
@inline flux_scale(::Along{C}, s, i, sx, quantity) where {C} = @inbounds -(s.q * s.w[i] * sx[C])
@inline flux_scale(::Across, s, i, sx, quantity) = quantity(s, i)

"""
    flux_factors(kind, axes, k, closing) -> Tuple of tuples

The per-axis factors of component `kind` with the scale `k` applied once: for `Along{C}()` the
scaled prefix sums `k·P_C` (with the closing column or without it, `closing`), followed by nothing
at `N = 1`, `A_o` at `N = 2` and `A_a`, `A_b`, `ΔS_a`, `ΔS_b/12` at `N = 3`; for `Across()` `k·A_1`
at `N = 1` and `k·A_1`, `A_2`, `(k·ΔS_1)/12`, `ΔS_2` at `N = 2`. Each factor is linear in one
axis' weights `(Wo, Wn)` and every term of [`flux_values`](@ref) takes one factor per axis, so the
values are linear in each axis' weights and in `k` (the pullback, `flux_pullback!`, reads them so).
"""
@inline function flux_factors(::Along{C}, ax::NTuple{N,Any}, k, closing::Val) where {C,N}
    _, Wo, Wn = ax[C]
    p = map(x -> k * x, own_prefix(closing, changes(Wo, Wn)))
    return (p, transverse_parts(Val(C), ax)...)
end
@inline transverse_parts(::Val, ax::NTuple{1,Any}) = ()
@inline function transverse_parts(::Val{C}, ax::NTuple{2,Any}) where {C}
    _, Wo, Wn = ax[3 - C]
    return (averages(Wo, Wn),)
end
@inline function transverse_parts(vC::Val, ax::NTuple{3,Any})
    a, b = transverse_axes(vC)
    _, Woa, Wna = ax[a]
    _, Wob, Wnb = ax[b]
    return (averages(Woa, Wna), averages(Wob, Wnb), changes(Woa, Wna), map((x, y) -> (x - y) / 12, Wnb, Wob))
end
@inline function flux_factors(::Across, ax::NTuple{1,Any}, Q, closing::Val)
    _, Wo, Wn = ax[1]
    return (map(x -> Q * x, averages(Wo, Wn)),)
end
@inline function flux_factors(::Across, ax::NTuple{2,Any}, Q, closing::Val)
    (_, Wo1, Wn1), (_, Wo2, Wn2) = ax
    return (map(x -> Q * x, averages(Wo1, Wn1)), averages(Wo2, Wn2), map(x -> Q * x / 12, changes(Wo1, Wn1)), changes(Wo2, Wn2))
end

"""
    flux_terms(kind::Type, N) -> Tuple of NTuple{N,Int}

The values of component `kind` (`flux_values`) as a sum of terms, each the outer product of one of
its `flux_parts` per axis: per term, the index of its part on each axis, in axis order. `Along{C}`:
`P_C ⊗ A_o` at `N = 2` and `P_C ⊗ A_a ⊗ A_b + P_C ⊗ ΔS_a ⊗ (ΔS_b/12)` at `N = 3`; `Across`:
`(Q·A_1) ⊗ A_2 + ((Q·ΔS_1)/12) ⊗ ΔS_2` at `N = 2`. `flux_values` forms the same sum in its own
order (at `N = 3` the factor across the component first); the pullback reads the terms.
"""
flux_terms(::Type{Along{C}}, N::Int) where {C} =
    N == 1 ? ((1,),) : N == 2 ? (C == 1 ? ((1, 2),) : ((2, 1),)) :
    (ntuple(d -> d == C ? 1 : d == transverse_axes(Val(C))[1] ? 2 : 3, 3), ntuple(d -> d == C ? 1 : d == transverse_axes(Val(C))[1] ? 4 : 5, 3))
flux_terms(::Type{Across}, N::Int) = N == 1 ? ((1,),) : ((1, 2), (3, 4))

# The node counts per axis of a component, from the lengths of its parts.
value_dims(::Type{Along{C}}, lens::NTuple{1,Int}) where {C} = lens
value_dims(::Type{Along{C}}, lens::NTuple{2,Int}) where {C} = C == 1 ? (lens[1], lens[2]) : (lens[2], lens[1])
function value_dims(::Type{Along{C}}, lens::NTuple{5,Int}) where {C}
    a, b = transverse_axes(Val(C))
    return ntuple(d -> d == C ? lens[1] : d == a ? lens[2] : lens[3], 3)
end
value_dims(::Type{Across}, lens::NTuple{1,Int}) = lens
value_dims(::Type{Across}, lens::NTuple{4,Int}) = (lens[1], lens[2])

# The expression of a component's value on node `m` of its frame, from its parts by name. A product
# across two axes is formed once per pair of nodes (`shared`, the statements that define them).
value_expr(::Type{<:Along}, lens::NTuple{1,Int}, m, shared) = :(parts[1][$(m[1])])
value_expr(::Type{Along{C}}, lens::NTuple{2,Int}, m, shared) where {C} =
    C == 1 ? :(parts[1][$(m[1])] * parts[2][$(m[2])]) : :(parts[2][$(m[1])] * parts[1][$(m[2])])    # the factors in axis order
function value_expr(::Type{Along{C}}, lens::NTuple{5,Int}, m, shared) where {C}
    a, b = transverse_axes(Val(C))
    t = Symbol(:t_, m[a], :_, m[b])
    any(p -> first(p) === t, shared) ||
        push!(shared, t => :($t = parts[2][$(m[a])] * parts[3][$(m[b])] + parts[4][$(m[a])] * parts[5][$(m[b])]))
    return :(parts[1][$(m[C])] * $t)
end
value_expr(::Type{Across}, lens::NTuple{1,Int}, m, shared) = :(parts[1][$(m[1])])
value_expr(::Type{Across}, lens::NTuple{4,Int}, m, shared) =
    :(parts[1][$(m[1])] * parts[2][$(m[2])] + parts[3][$(m[1])] * parts[4][$(m[2])])

function values_code(kind, parts, K0, Ks)
    lens = map(fieldcount, Tuple(parts.parameters))
    ci = CartesianIndices(value_dims(kind, lens))
    shared = Pair{Symbol,Expr}[]
    entries = [value_expr(kind, lens, Tuple(ci[l]), shared) for l in (K0 + 1):(Ks === nothing ? length(ci) : K0 + Ks)]
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(map(last, shared)...)
            ($(entries...),)
        end
    end
end

"""
    flux_values(kind, parts) -> NTuple
    flux_values(kind, parts, Val(K0), Val(Ks)) -> NTuple{Ks}

The values of component `kind` from its `flux_parts`, column-major over the component's nodes
(`flux_dims`, axis 1 fastest): all of them, or the values `K0 + 1 : K0 + Ks`. Straight-line code,
one expression per value (`Along`, `Across`), with every product across two axes formed once.
"""
@generated flux_values(kind::Union{Along,Across}, parts::Tuple) = values_code(kind, parts, 0, nothing)
@generated flux_values(kind::Union{Along,Across}, parts::Tuple, ::Val{K0}, ::Val{Ks}) where {K0,Ks} = values_code(kind, parts, K0, Ks)

"The node counts per axis of component `kind` with these `flux_parts`, a constant of their types."
@generated flux_dims(kind::Union{Along,Across}, parts::Tuple) = :($(value_dims(kind, map(fieldcount, Tuple(parts.parameters)))))

"""
    flux_dims(Val(C), M::NTuple{N,Int}, closing::Bool) -> NTuple{N,Int}

The node counts per axis of component `C` on a frame of `M` nodes per axis: `M`, and one fewer
along the component's own axis unless the frame keeps the closing column (`closing`).
"""
flux_dims(::Val{C}, M::NTuple{N,Int}, closing::Bool) where {C,N} = ntuple(d -> M[d] - (d == C && !closing), N)

"""
    flux_stencil(s, i, shape, stagger::NTuple{N}, n::NTuple{N,Int32}, sx::NTuple{N}, quantities::NTuple{3},
                 frame = CellFrame()) -> (lo, dims, (jx, jy, jz))

The device-level flux of particle `i` in `frame`: its contributions to the nodes
`cell .+ lo .+ m .- 1` of Jx, Jy and Jz, each a tuple listed column-major over the component's
`dims[C]` nodes per axis (`m_d = 1:dims[C][d]`). `quantities[C]` is the module's quantity of a
component out of the resolved space (`Across()`), unused for the others; `sx[d] = Δx_d/Δt`; the
particle's old cell is at most one cell away per axis, periodically on `n`. On the nodes two frames
share, a particle's contributions are the same bits in both (the wider frame's extra nodes before
the particle's first have `ΔS = 0`, so its prefix sums there are exact zeros); the wider frame's
other nodes hold zeros, and along a component's own axis the prefix sum of all `ΔS` (T-840).
"""
@inline function flux_stencil(s::Species{N}, i, shape::Shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, sx::NTuple{N,Any},
                              quantities::NTuple{3,Any}, frame = CellFrame()) where {N}
    ax = particle_axes(frame, s, i, shape, st, n)
    cl = closing(frame, Val(N))
    px = flux_parts(flux_kind(Val(1), Val(N)), s, i, ax, sx, quantities[1], cl)
    py = flux_parts(flux_kind(Val(2), Val(N)), s, i, ax, sx, quantities[2], cl)
    pz = flux_parts(flux_kind(Val(3), Val(N)), s, i, ax, sx, quantities[3], cl)
    kx, ky, kz = flux_kind(Val(1), Val(N)), flux_kind(Val(2), Val(N)), flux_kind(Val(3), Val(N))
    return (map(first, ax), (flux_dims(kx, px), flux_dims(ky, py), flux_dims(kz, pz)),
            (flux_values(kx, px), flux_values(ky, py), flux_values(kz, pz)))
end

# The Fast() path: atomic adds, one work item per particle in its own frame.

# `J[I...] += x`, atomic and relaxed (`:monotonic`): nothing reads `J` before the kernel ends, so
# the adds need atomicity and no ordering, and Atomix's default sequentially consistent adds
# stalled the kernel on memory barriers (Nsight Compute on an RTX 5090: 28 barrier stall cycles per
# issued instruction, the top reason). A dense array (`Array` and the GPU device arrays) adds
# through its element's pointer with UnsafeAtomics, the operation `Atomix.@atomic` itself ends in,
# minus Atomix's `GC.@preserve` of the array: on the GPU that preserve puts the by-value device
# array on the stack, and Enzyme moves such stack slots to device malloc in the reverse pass of
# the kernel, once per work item and step (WP-050, #526; the device heap then runs out within a
# few steps). The kernel's caller holds `J`, so no root is needed. Other arrays go through Atomix.
@inline function atomic_add!(J::DenseArray{T,N}, x, I::NTuple{N,Int}) where {T,N}
    UnsafeAtomics.modify!(pointer(J, dense_index(J, I)), +, convert(T, x), UnsafeAtomics.monotonic, UnsafeAtomics.device)
    return nothing
end
Base.@propagate_inbounds atomic_add!(J, x, I::NTuple{N,Int}) where {N} = (Atomix.@atomic :monotonic J[I...] += x; nothing)

@inline dense_index(J, I::NTuple{1,Int}) = I[1]
@inline dense_index(J, I::NTuple{2,Int}) = I[1] + (I[2] - 1) * size(J, 1)
@inline dense_index(J, I::NTuple{3,Int}) = I[1] + ((I[2] - 1) + (I[3] - 1) * size(J, 2)) * size(J, 1)

# Atomic adds of the column-major block `v` of `D` nodes per axis at the field index `b`. The adds
# are written out, not left to a loop, so that a reverse-mode AD of the kernel (Enzyme) keeps their
# addresses in its fixed-size tape instead of allocating device memory per work item and step
# (WP-050); the same adds in the same order. With `full` and `Val(G)`, the add of a node on the last
# plane of a guarded axis `d ∈ G` is made only where `full[d]`: `atomic_component!` passes the
# axes whose last node may lie outside the particle's stencils (`fast_flux_kept`).
@generated function atomic_add_block!(J, v::NTuple{K,Any}, b::NTuple{N,Int}, ::Val{D}, full::NTuple{N,Bool} = ntuple(_ -> true, Val(N)),
                                      ::Val{G} = Val(())) where {K,N,D,G}
    ci = CartesianIndices(D)
    length(ci) == K || return :(throw(ArgumentError("a block of $K values on the nodes $D")))
    adds = map(1:K) do k
        add = :(atomic_add!(J, v[$k], ($((:(b[$d] + $(ci[k][d] - 1)) for d in 1:N)...),)))
        conds = [:(full[$d]) for d in G if ci[k][d] == D[d]]
        isempty(conds) ? add : :(if $(foldl((a, c) -> :($a && $c), conds)); $add; end)
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(adds...)
        end
        return nothing
    end
end

# The axes of a component whose frame has the particle frame's P + 2 nodes: the ones across it for
# a component along an axis (its own axis holds the P + 1 prefix sums), all of them for one across.
@generated guarded_axes(::Along{C}, ::Val{N}) where {C,N} = :(Val($(Tuple(d for d in 1:N if d != C))))
@generated guarded_axes(::Across, ::Val{N}) where {N} = :(Val($(ntuple(identity, N))))

"""
    fast_flux_full(shape, stagger, c, δ, c0, δ0, n) -> Bool

Whether a particle's old and new stencils along one axis start on different nodes, so that its
own frame's `P + 2` nodes (`flux_axis_frame`) are all reached. Where they start on the same node,
the frame's last node is outside both: its old and new weights are zero by construction, not by
value, and so are their changes and averages and every flux value formed from them across that
axis, for every displacement near this one (so their derivatives are zero too).
"""
@inline function fast_flux_full(shape::Shape, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32)
    f1, _ = shape_weights(shape, stagger, δ)
    fo, _ = shape_weights(shape, stagger, δ0)
    return f1 != fo + mod(c0 - c + Int32(1), n) - Int32(1)
end

"`fast_flux_full` of particle `i` along each axis, at its current and old position."
@inline function particle_full(s::Species{N}, i, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}) where {N}
    c0, δ0 = old_position(s, i)
    return map((stg, c, δ, a, b, m) -> fast_flux_full(shape, stg, c, δ, a, b, m), st, particle_cell(s, i, Val(N)), particle_offset(s, i, Val(N)),
               c0, δ0, n)
end

"""
    fast_flux_kept(component::Int, dims::NTuple{N,Int}, full::NTuple{N,Bool}) -> Vector{Bool}

Which of a component's values the `Fast()` path adds, column-major over its `dims` nodes in the
particle's frame, for a particle with `particle_full` = `full`: every value but those on the last
node of an axis across the component (all axes for a component out of the resolved space,
`component > N`) along which the particle reaches only `P + 1` nodes. Those are exact zeros
(T-1390), so leaving them out gives the same sums: a particle that crosses no node boundary of its
stencil makes `3(P + 1)³` adds at `N = 3`, 81 of the frame's 144 at order 2. The host's form of the
kernel's test, for the tests.
"""
function fast_flux_kept(component::Int, dims::NTuple{N,Int}, full::NTuple{N,Bool}) where {N}
    G = component <= N ? Tuple(d for d in 1:N if d != component) : ntuple(identity, N)
    return [all(d -> full[d] || Tuple(m)[d] != dims[d], G) for m in CartesianIndices(dims)]
end

@inline function atomic_component!(J, vC::Val, s::Species{N}, i, ax, b, sx, quantity, full) where {N}
    kind = flux_kind(vC, Val(N))
    parts = flux_parts(kind, s, i, ax, sx, quantity, Val(false))
    atomic_add_block!(J, flux_values(kind, parts), b, Val(flux_dims(kind, parts)), full, guarded_axes(kind, Val(N)))
    return nothing
end

# One work item per particle, in the particle's frame: with W = P + 2 nodes per axis, W - 1 + 2W
# values at N = 1, 2(W - 1)W + W² at N = 2 (40 at order 2, against 108 in the cell's frame) and
# 3(W - 1)W² at N = 3 (144 at order 2), of which a particle adds those that are not zero by
# construction (`fast_flux_kept`): 3(W - 1)³ at N = 3 (81) when it crosses no node boundary of its
# stencil, the usual case below the Courant limit (WP-106; the 3D step 1.4 to 1.9 times faster on an
# RTX 5090, `scripts/fast3d/fast3d.jl`).
@kernel function flux_atomic_kernel!(Jx, Jy, Jz, s, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, g::Int32, sx, quantities,
                                     flags) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        flag_long_move!(flags, s, i, n)
        ax = particle_axes(ParticleFrame(), s, i, shape, st, n)
        full = particle_full(s, i, shape, st, n)
        b = map((c, a) -> Int(c + a[1] + g), particle_cell(s, i, Val(N)), ax)
        atomic_component!(Jx, Val(1), s, i, ax, b, sx, quantities[1], full)
        atomic_component!(Jy, Val(2), s, i, ax, b, sx, quantities[2], full)
        atomic_component!(Jz, Val(3), s, i, ax, b, sx, quantities[3], full)
    end
end

"""
    deposit_flux!(mode, Jx, Jy, Jz, species::Species{N}, shape, stagger, grid, ws;
                  dt, quantity_y, quantity_z, workgroupsize = nothing, components = nothing, planes = nothing)

Add the charge-conserving current of one step of every alive particle (Esirkepov's scheme) into
the three fields `Jx`, `Jy`, `Jz` (arrays with ρ's layout and guards), from the position before
the step, read from the extras of [`flux_extras`](@ref)`(T, N)`, to the current one. One method
for `N = 1`, 2 and 3. `stagger` is ρ's, one `Stagger` per axis (at `N = 1` the `Stagger` itself is
taken too), and every shape weight of all three components is evaluated at it.

Layout: `J_d[j]` of a resolved axis `d ≤ N` is the face half a cell along axis `d` from ρ's node
`j`, stored at ρ's index `j` (for ρ on nodes, `Jx` at `(Center(), Node(), …)` and cyclically; at
`N = 1` with ρ at `Center()` it is `Node()` index `j + 1`). A component of an axis that is not
resolved (`Jy`, `Jz` at `N = 1`, `Jz` at `N = 2`) sits on ρ's nodes and carries the module's
`quantity_y(species, i)`, `quantity_z(species, i)` (isbits device callables, as `deposit!`'s
quantity; `q·w·u/γ` for a current). A quantity is required for each such component and refused
for a resolved one (`ArgumentError`). The per-particle weights are those of [`Along`](@ref) and
[`Across`](@ref): along a resolved axis `-(q·w·Δx_d/dt)` times the prefix sum of the change of the
shape weights of that axis, times the weight across the other resolved axes; out of the resolved
space the quantity times Esirkepov's weight over the resolved axes (the average of the old and
new weights at `N = 1`).

With ρ from `deposit!` with the same shape and stagger before and after the step, discrete
continuity `(ρ_new - ρ_old)/dt + Σ_{d ≤ N} (J_d[j] - J_d[j - e_d])/Δx_d = 0` holds at every node to
roundoff (T-110, T-300, T-940); `Σ J_d = Σ q·w·Δ_d/dt` with `Δ_d` the displacement and the sum of an
unresolved component is the sum of its quantity (T-112, T-301, T-309, T-941); a particle at rest
deposits exactly zero along every resolved axis (T-115, T-308, T-941); the flux of fewer resolved
axes is the flux of more with no move along the others (T-304, T-942). The flux is linear in the
weights (A3), with exact `Dual` partials (T-114, T-305, T-948).

Preconditions: every particle moved less than one cell per axis since the old position was
stored, seams, edges and corners included (a displacement of a cell or more is outside the
contract; one that ends more than one cell from the old cell, which the stencil cannot hold, sets
the workspace's `:short_move` flag, [`PRECONDITIONS`](@ref)); at least 3 cells per axis; at least
`maximum(flux_guard_width(shape, stagger))` guard cells (checked). The guard convention is
`deposit!`'s: the contributions that cross a seam land in the guards, and `fold_guards!` on each
of the three fields moves them into the interior.

`Fast()` needs no sort: it adds with relaxed atomics, one work item per particle, in the
particle's frame (`ParticleFrame()`), so it differs from `Reference()` per node by roundoff
(T-113, T-302, T-944). It leaves out the adds of values that are zero by construction, on the
frame's last node across an axis along which the particle's old and new stencils start on the
same node (`fast_flux_kept`): the same sums, with 81 of 144 adds at `N = 3` and order 2 for a
particle that crosses no node boundary of its stencil (T-1390). For element types without atomics it sorts the species itself and runs
`Reference()` (`effective_mode`, #196, T-345); a caller that sorts anyway passes
`effective_mode(mode, T)`.

`Reference()` needs `sort_by_cell!` after the move (the segments are by the current bin,
`ws.bins`; the extras follow the sort; a segment's slot that is not alive or not in the segment's
bin sets the workspace's `:sorted` flag) and a workspace built with `Workspace(species, grid; flux =
(shape, stagger))`. It is one algorithm at every `N`, bitwise across reruns, thread counts, launch
shapes, patch layouts and the split into launches (T-113, T-303, T-945, T-1312): one work item per
bin sums the values of its particles' stencils in the bin's frame (`BinFrame`) in slot order, from
zero, in registers, and writes them once into the bin's patch; one work item per node then adds
the patches of the bins whose frame holds the node, in increasing column-major linear bin index,
from zero, and adds the sum to the field. The patch holds all three components at `N ≤ 2` and one
component at a time at `N = 3` (`flux_patch_groups`). What one launch of the per-bin kernel sums
is a choice of cost only: `components` of the three per launch (1, 2 or 3; by default all that the
patch holds at once, so 3 at `N ≤ 2` and 1 at `N = 3`, the only value there), or, with `planes`, one
component per launch in groups of `planes` slabs of the frame's last axis (the default at `N = 3`,
where it takes as many slabs as fit `FLUX_PATCH_BYTES`: a wide element type does not keep a whole
component in registers). `Fast()` ignores both, except where it falls back to `Reference()`.
"""
function deposit_flux!(mode, Jx::AbstractArray{T,N}, Jy::AbstractArray{T,N}, Jz::AbstractArray{T,N}, s::Species{N}, shape::Shape,
                       stagger::Union{Stagger,Tuple{Vararg{Stagger}}}, grid::PeriodicGrid{N}, ws::Workspace;
                       dt, quantity_y = NoQuantity(), quantity_z = NoQuantity(), workgroupsize = nothing, components = nothing,
                       planes = nothing) where {T,N}
    st = flux_staggers(stagger, Val(N))
    quantities = flux_quantities(Val(N), quantity_y, quantity_z)
    has_flux_extras(s) ||
        throw(ArgumentError("deposit_flux! at N = $N reads the old position from the extras of flux_extras(T, $N): $(flux_extra_names(Val(N)))"))
    gw = maximum(flux_guard_width(shape, st))
    guards(grid) >= gw ||
        throw(ArgumentError("deposit_flux! needs $gw guard cells for this shape and stagger, the grid has $(guards(grid))"))
    all(>=(3), grid.n) || throw(ArgumentError("deposit_flux! needs at least 3 cells per axis"))
    check_launch_split(Val(N), components, planes)
    sx = map(h -> h / dt, grid.dx)
    fallback_sort!(mode, T, s, grid, ws, workgroupsize)
    _deposit_flux!(effective_mode(mode, T), (Jx, Jy, Jz), s, shape, st, grid, ws, sx, quantities, workgroupsize, components, planes)
    return Jx, Jy, Jz
end

"ρ's stagger per axis, as `deposit_flux!` takes it: one `Stagger` per axis, or the `Stagger` itself at N = 1."
flux_staggers(st::NTuple{N,Stagger}, ::Val{N}) where {N} = st
flux_staggers(st::Stagger, ::Val{1}) = (st,)
flux_staggers(st, ::Val{N}) where {N} = throw(ArgumentError("the flux at N = $N takes ρ's stagger, one Stagger per axis, got $st"))

# The quantity per component: none along a resolved axis, the module's for the others.
function flux_quantities(::Val{N}, quantity_y, quantity_z) where {N}
    q = (NoQuantity(), quantity_y, quantity_z)
    names = ("", "quantity_y", "quantity_z")
    for C in 2:3
        C <= N && !(q[C] isa NoQuantity) &&
            throw(ArgumentError("deposit_flux! at N = $N takes no $(names[C]): J$("xyz"[C]) is along a resolved axis, from Esirkepov's decomposition"))
        C > N && q[C] isa NoQuantity &&
            throw(ArgumentError("deposit_flux! at N = $N needs $(names[C]): J$("xyz"[C]) is out of the resolved space and carries a quantity of the module"))
    end
    return q
end

function _deposit_flux!(::Fast, J, s::Species{N}, shape, st, grid, ws, sx, quantities, workgroupsize, components, planes) where {N}
    launcher(flux_atomic_kernel!, get_backend(s), workgroupsize)(J..., s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx, quantities,
                                                                ws.flags; ndrange = capacity(s))
    return J
end
