# Charge-conserving flux deposition (Esirkepov's scheme) over N = 1, 2, 3: the per-axis weights, the
# position before the step, a particle's stencil per component, the kernel of both modes and the
# one public method. The integer sums that Reference() adds into are in flux_sums.jl.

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

"""
    flux_guard_width(shape, stagger)

Guard cells `deposit_flux!` needs on each side: `max(-lo, hi)` of `flux_reach`. One more than
`guard_width(shape)` for every pair but order 2 at `Center()`, where it is 2.
"""
function flux_guard_width(shape::Shape, stagger::Stagger)
    lo, hi = flux_reach(shape, stagger)
    return Int(max(-lo, hi))
end

# The old cell relative to the new one along a periodic axis of `n` cells: -1, 0 or 1, and one of them for a
# move outside the contract too (`flag_long_move!`), so that no stencil leaves the guards.
@inline function cell_step(c0::Int32, c::Int32, n::Int32)
    d = c0 - c
    return ifelse(d == n - Int32(1), Int32(-1), ifelse(d == Int32(1) - n, Int32(1), clamp(d, Int32(-1), Int32(1))))
end

# The `P + 1` values `w` of a stencil on the `P + 2` nodes of the particle's frame, which starts one node before
# the stencil where that is `late`. By selects: an index computed from the particle would put the tuple on a GPU's
# stack, up to 110 loads from it per particle and component with 4 partials (WP-127).
@inline on_frame(w::NTuple{M,T}, late::Bool) where {M,T} =
    (ifelse(late, zero(T), w[1]), ntuple(m -> ifelse(late, w[m], w[m + 1]), Val(M - 1))..., ifelse(late, w[M], zero(T)))

"""
    flux_axis_frame(shape::Shape{P}, stagger, c, δ, c0, δ0, n) -> (f, Wo, Wn)

One axis of a particle's flux stencil in the particle's own frame: the old and new shape weights
on the `P + 2` nodes `c + f + m - 1`, `m = 1:P+2`, the union of the old and the new stencil
(zero where one does not reach), with `f` the first node of either relative to the current cell
`c`. The old cell `c0` is at most one cell away, periodically on `n`, so the two stencils' first
nodes differ by at most one.
"""
@inline function flux_axis_frame(shape::Shape{P}, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32) where {P}
    f1, w1 = shape_weights(shape, stagger, δ)
    fo, w0 = shape_weights(shape, stagger, δ0)
    f0 = fo + cell_step(c0, c, n)                      # the old stencil's first node relative to the current cell
    f = min(f1, f0)
    return (f, on_frame(w0, f0 > f), on_frame(w1, f1 > f))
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
    f0 = fo + cell_step(c0, c, n)
    f = min(f1, f0)
    return (on_frame(d0, f0 > f), on_frame(d1, f1 > f))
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

# The axes of a stencil.

"""
    flux_axes(shape, stagger::NTuple{N}, c, δ, c0, δ0, n) -> NTuple{N}

Every axis of a particle's flux stencil in the particle's own frame: per axis `(f, Wo, Wn)`, the
frame's first node relative to the current cell and the old and new 1D shape weights on its `P + 2`
nodes (`flux_axis_frame`). The current position is `(c, δ)`, the old one `(c0, δ0)`, at most one
cell away per axis, periodically on `n`. Along its own axis a component of the current has one node
fewer than the frame: the prefix sum of the weight changes on the last node is the sum of all of
them, zero up to roundoff, and has no node of its own, as in PIConGPU, WarpX and Smilei.
Each axis is written out: the staggers are a tuple of distinct types, which an index by a closure's
argument would not infer.
"""
@inline flux_axes(shape, st::NTuple{1,Stagger}, c, δ, c0, δ0, n) = (flux_axis_frame(shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1]),)
@inline flux_axes(shape, st::NTuple{2,Stagger}, c, δ, c0, δ0, n) =
    (flux_axis_frame(shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1]), flux_axis_frame(shape, st[2], c[2], δ[2], c0[2], δ0[2], n[2]))
@inline flux_axes(shape, st::NTuple{3,Stagger}, c, δ, c0, δ0, n) =
    (flux_axis_frame(shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1]), flux_axis_frame(shape, st[2], c[2], δ[2], c0[2], δ0[2], n[2]),
     flux_axis_frame(shape, st[3], c[3], δ[3], c0[3], δ0[3], n[3]))

# Flag particle `i` whose cell is more than one cell from its old position's cell on an axis
# (`long_move`, `FLAG_SHORT_MOVE`): the flux stencil takes the old cell as -1, 0 or 1 from the new.
@inline function flag_long_move!(flags, s::Species{N}, i, n::NTuple{N,Int32}) where {N}
    flags === nothing && return nothing
    flag!(flags, FLAG_SHORT_MOVE, long_move(particle_cell(s, i, Val(N)), old_position(s, i)[1], n))
    return nothing
end

"The flux stencil's axes of particle `i` of a species (`flux_axes` at its current and old position)."
@inline function particle_axes(s::Species{N}, i, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}) where {N}
    c0, δ0 = old_position(s, i)
    return flux_axes(shape, st, particle_cell(s, i, Val(N)), particle_offset(s, i, Val(N)), c0, δ0, n)
end

# The components.

"""
    Along{C}(), Across()

The two kinds of component of the current at `N` resolved axes (`flux_kind(Val(C), Val(N))` for
component `C` of 3). `Along{C}()`, `C ≤ N`, runs along the resolved axis `C` and is Esirkepov's:
with `S0_d`, `S1_d` the old and new 1D shape weights of axis `d` on the particle's frame's nodes,
`ΔS_d = S1_d - S0_d`, `A_d = (S0_d + S1_d)/2` and `P_C` the prefix sums of `ΔS_C` in increasing
node order, its value on the node `(m_C; the others)` is `(-(q·w·sx_C)·P_C[m_C])` times the weight
across the other axes: 1 at `N = 1`, `A_o` at `N = 2`, and `A_a·A_b + ΔS_a·(ΔS_b/12)` at `N = 3`
(`a < b`), which expands to Esirkepov's `S0_a·S0_b + (ΔS_a·S0_b + S0_a·ΔS_b)/2 + ΔS_a·ΔS_b/3`.
`Across()`, `C > N`, is out of the resolved space and carries the module's quantity `Q(species, i)`
(`q·w·u/γ` for a current): `Q·A_1` at `N = 1` and `(Q·A_1)·A_2 + ((Q·ΔS_1)/12)·ΔS_2` at `N = 2`,
Esirkepov's out-of-plane weight, which is not the average of the old and new products.

Each axis' factor is scaled once and every value is one expression of them (`flux_values`).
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

# The prefix sums of a component along its own axis, without the last, the sum of all changes.
@inline own_prefix(D) = Base.front(prefix_sums(D))

"""
    flux_parts(kind, s, i, axes, sx, quantity) -> Tuple of tuples

The per-axis factors that component `kind` (`Along{C}()` or `Across()`) of particle `i`'s flux is
made of, from the `axes` of its stencil (`flux_axes`), each scaled once: [`flux_factors`](@ref)
with the component's scale `flux_scale(kind, s, i, sx, quantity)`, `-(q·w·sx_C)` for `Along{C}()`
and `Q = quantity(s, i)` for `Across()`.
"""
@inline flux_parts(kind, s, i, ax, sx, quantity) = flux_factors(kind, ax, flux_scale(kind, s, i, sx, quantity))

"The scale of component `kind` of particle `i`'s flux: `-(q·w·sx_C)` for `Along{C}()`, `quantity(s, i)` for `Across()`."
@inline flux_scale(::Along{C}, s, i, sx, quantity) where {C} = @inbounds -(s.q * s.w[i] * sx[C])
@inline flux_scale(::Across, s, i, sx, quantity) = quantity(s, i)

"""
    flux_factors(kind, axes, k) -> Tuple of tuples

The per-axis factors of component `kind` with the scale `k` applied once: for `Along{C}()` the
scaled prefix sums `k·P_C` (all but the last, the sum of all changes), followed by nothing
at `N = 1`, `A_o` at `N = 2` and `A_a`, `A_b`, `ΔS_a`, `ΔS_b/12` at `N = 3`; for `Across()` `k·A_1`
at `N = 1` and `k·A_1`, `A_2`, `(k·ΔS_1)/12`, `ΔS_2` at `N = 2`. Each factor is linear in one
axis' weights `(Wo, Wn)` and every term of [`flux_values`](@ref) takes one factor per axis, so the
values are linear in each axis' weights and in `k` (the pullback, `flux_pullback!`, reads them so).
"""
@inline function flux_factors(::Along{C}, ax::NTuple{N,Any}, k) where {C,N}
    _, Wo, Wn = ax[C]
    p = map(x -> k * x, own_prefix(changes(Wo, Wn)))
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
@inline function flux_factors(::Across, ax::NTuple{1,Any}, Q)
    _, Wo, Wn = ax[1]
    return (map(x -> Q * x, averages(Wo, Wn)),)
end
@inline function flux_factors(::Across, ax::NTuple{2,Any}, Q)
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

"""
    flux_values(kind, parts) -> NTuple

The values of component `kind` from its `flux_parts`, column-major over the component's nodes
(`flux_dims`, axis 1 fastest). Straight-line code, one expression per value (`Along`, `Across`),
with every product across two axes formed once.
"""
@generated function flux_values(kind::Union{Along,Across}, parts::Tuple)
    lens = map(fieldcount, Tuple(parts.parameters))
    shared = Pair{Symbol,Expr}[]
    entries = [value_expr(kind, lens, Tuple(m), shared) for m in CartesianIndices(value_dims(kind, lens))]
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(map(last, shared)...)
            ($(vec(entries)...),)
        end
    end
end

"The node counts per axis of component `kind` with these `flux_parts`, a constant of their types."
@generated flux_dims(kind::Union{Along,Across}, parts::Tuple) = :($(value_dims(kind, map(fieldcount, Tuple(parts.parameters)))))

"""
    flux_stencil(s, i, shape, stagger::NTuple{N}, n::NTuple{N,Int32}, sx::NTuple{N}, quantities::NTuple{3}) -> (lo, dims, (jx, jy, jz))

The device-level flux of particle `i`: its contributions to the nodes `cell .+ lo .+ m .- 1` of
Jx, Jy and Jz, each a tuple listed column-major over the component's `dims[C]` nodes per axis
(`m_d = 1:dims[C][d]`). `quantities[C]` is the module's quantity of a component out of the resolved
space (`Across()`), unused for the others; `sx[d] = Δx_d/Δt`; the particle's old cell is at most one
cell away per axis, periodically on `n`.
"""
@inline function flux_stencil(s::Species{N}, i, shape::Shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, sx::NTuple{N,Any},
                              quantities::NTuple{3,Any}) where {N}
    ax = particle_axes(s, i, shape, st, n)
    kx, ky, kz = flux_kind(Val(1), Val(N)), flux_kind(Val(2), Val(N)), flux_kind(Val(3), Val(N))
    px = flux_parts(kx, s, i, ax, sx, quantities[1])
    py = flux_parts(ky, s, i, ax, sx, quantities[2])
    pz = flux_parts(kz, s, i, ax, sx, quantities[3])
    return (map(first, ax), (flux_dims(kx, px), flux_dims(ky, py), flux_dims(kz, pz)),
            (flux_values(kx, px), flux_values(ky, py), flux_values(kz, pz)))
end

# The kernel of both modes: atomic adds, one work item per particle in its own frame, into the
# fields (`Fast()`) or into integer sums (`Reference()`, flux_sums.jl).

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

"""
    add_values!(J, kind, parts, b, full)

Atomic adds of component `kind`'s values ([`flux_values`](@ref)) at the field index `b` of their first node, that of a
node on the last plane of an axis `d` only where `full[d]` (`flux_kept`). The values of one line along the
component's own axis are formed and added before those of the next line, so that few of them are in registers at a
time: formed all first, those of 4 partials did not fit a GPU's (WP-127). The adds are written out, not left to
a loop, so that a reverse-mode AD of the kernel (Enzyme) keeps their addresses in its fixed-size tape instead of
allocating device memory per work item and step (WP-050).
"""
@generated function add_values!(J, kind::Union{Along,Across}, parts::Tuple, b::NTuple{N,Int}, full::NTuple{N,Bool}) where {N}
    lens = map(fieldcount, Tuple(parts.parameters))
    D = value_dims(kind, lens)
    own = kind <: Along ? kind.parameters[1] : 1
    across = filter(!=(own), 1:N)
    only_where(conds, ex) = isempty(conds) ? ex : :(if $(foldl((a, c) -> :($a && $c), conds)); $ex; end)
    lines = map(vec(collect(CartesianIndices(D[across])))) do l
        shared = Pair{Symbol,Expr}[]
        adds = map(1:D[own]) do o
            m = ntuple(d -> d == own ? o : l[findfirst(==(d), across)], N)
            value = value_expr(kind, lens, m, shared)
            only_where(o == D[own] ? [:(full[$own])] : [], :(atomic_add!(J, $value, ($((:(b[$d] + $(m[d] - 1)) for d in 1:N)...),))))
        end
        only_where([:(full[$d]) for (k, d) in enumerate(across) if l[k] == D[d]], Expr(:block, map(last, shared)..., adds...))
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(lines...)
        end
        return nothing
    end
end

"""
    flux_full(shape, stagger, c, δ, c0, δ0, n) -> Bool

Whether a particle's old and new stencils along one axis start on different nodes, so that its
own frame's `P + 2` nodes (`flux_axis_frame`) are all reached. Where they start on the same node,
the frame's last node is outside both: its old and new weights are zero by construction, not by
value, for every displacement near this one (so their derivatives are zero too), and so is every
flux value across that axis there. Along the component's own axis the last value is then the sum of
all weight changes, zero up to roundoff, the one that the frame's end leaves out already.
"""
@inline function flux_full(shape::Shape, stagger::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32)
    f1, _ = shape_weights(shape, stagger, δ)
    fo, _ = shape_weights(shape, stagger, δ0)
    return f1 != fo + cell_step(c0, c, n)
end

"`flux_full` of particle `i` along each axis, at its current and old position."
@inline function particle_full(s::Species{N}, i, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}) where {N}
    c0, δ0 = old_position(s, i)
    return map((stg, c, δ, a, b, m) -> (@inline; flux_full(shape, stg, c, δ, a, b, m)), st, particle_cell(s, i, Val(N)),
               particle_offset(s, i, Val(N)), c0, δ0, n)
end

"""
    flux_kept(dims::NTuple{N,Int}, full::NTuple{N,Bool}) -> Vector{Bool}

Which of a component's values `deposit_flux!` adds, column-major over its `dims` nodes in the
particle's frame, for a particle with `particle_full` = `full`: every value but those on the last
node of an axis along which the particle reaches only `P + 1` nodes. Those are exact zeros across
the component and roundoff along it (`flux_full`), so a particle that crosses no node boundary of its
stencil makes `3·P·(P + 1)²` adds at `N = 3`, 54 of the frame's 144 at order 2 (T-1390). The host's
form of the kernel's test, for the tests.
"""
flux_kept(dims::NTuple{N,Int}, full::NTuple{N,Bool}) where {N} =
    vec([all(d -> full[d] || m[d] != dims[d], 1:N) for m in CartesianIndices(dims)])

@inline function add_component!(J, vC::Val, s::Species{N}, i, ax, b, sx, quantity, full) where {N}
    kind = flux_kind(vC, Val(N))
    add_values!(J, kind, flux_parts(kind, s, i, ax, sx, quantity), b, full)
    return nothing
end

# One work item per particle, in the particle's frame: with W = P + 2 nodes per axis, W - 1 + 2W
# values at N = 1, 2(W - 1)W + W² at N = 2 (40 at order 2) and 3(W - 1)W² at N = 3 (144 at order 2),
# of which a particle adds those of `flux_kept`: 3(W - 2)(W - 1)² at N = 3 (54) when it crosses no
# node boundary of its stencil, the usual case below the Courant limit (WP-106, WP-116).
@kernel function flux_kernel!(targets, s, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, g::Int32, sx, quantities, flags) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        flag_long_move!(flags, s, i, n)
        J = map(loaded, targets)
        if takes(J[1], s, i)
            ax = particle_axes(s, i, shape, st, n)
            full = particle_full(s, i, shape, st, n)
            b = map((c, a) -> Int(c + a[1] + g), particle_cell(s, i, Val(N)), ax)
            add_component!(J[1], Val(1), s, i, ax, b, sx, quantities[1], full)
            add_component!(J[2], Val(2), s, i, ax, b, sx, quantities[2], full)
            add_component!(J[3], Val(3), s, i, ax, b, sx, quantities[3], full)
        end
    end
end

# What the kernel adds into: a field as it is (`Fast()`), which takes every particle.
@inline loaded(J::AbstractArray) = J
@inline takes(::AbstractArray, s, i) = true

"""
    deposit_flux!(mode, Jx, Jy, Jz, species::Species{N}, shape, stagger, grid, ws;
                  dt, quantity_y, quantity_z, overwrite = false, workgroupsize = nothing)
    deposit_flux!(mode, Jx, Jy, Jz, species::Tuple, shape, stagger, grid, workspaces::Tuple; ...)

Add the charge-conserving current of one step of every alive particle (Esirkepov's scheme) into
the three fields `Jx`, `Jy`, `Jz` (arrays with ρ's layout and guards), from the position before
the step, read from the extras of [`flux_extras`](@ref)`(T, N)`, to the current one. One method
for `N = 1`, 2 and 3. `stagger` is ρ's, one `Stagger` per axis (at `N = 1` the `Stagger` itself is
taken too), and every shape weight of all three components is evaluated at it. With `overwrite = true` the
fields hold the current alone afterwards, whatever they held before: the bits of filling them with zeros first,
which `Reference()` saves together with the read of the zeros (WP-131).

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

Both modes run one kernel, one work item per particle in the particle's own frame, that adds with
relaxed atomics, and neither needs a sort. They leave out the values that are zero on the frame's
last node along an axis on which the particle's old and new stencils start on the same node
(`flux_kept`): 54 of 144 adds at `N = 3` and order 2 for a particle that crosses no node boundary of
its stencil (T-1390).

`Fast()` adds the values as they are, so its sums depend on the order of the adds by roundoff. An
element type without atomics (`Dual`) runs `Reference()` instead (`effective_mode`).

`Reference()` rounds every value to an integer on a power-of-two scale and adds the integers
([`FluxSums`](@ref), which the workspace holds with `flux = true`), so that the current is the same
bits for every order of the adds and of the particles: across reruns, thread counts, launch shapes
and sorts (T-113, T-303, T-945, T-1491). The scale comes from a bound over the species' particles,
taken before the adds, that no sum can overflow; the integers then become floats once per node and are
added to the field. So `Reference()` differs from `Fast()` per node by roundoff (T-113, T-302, T-944).
The scale is one per component and partial: the values are resolved to `2^-60` times the slots of
the largest particle's bound, so in `Float32` the nodes around particles much lighter than the heaviest
(or with partials that much smaller) lose digits: more than about `10^6` times lighter with `2^12` slots, `10^4`
times with `2^20`. Particles with very unequal weights are better split by weight and deposited in separate calls.

A tuple of species, with their workspaces, is deposited as one: `Fast()` adds them one after another, and
`Reference()` takes the scales from all of them (the largest bound, and the sum of their slots), adds them all into
the first workspace's integers and turns those into floats once instead of once per species. The current is
then that of one species with all the particles, bit for bit (T-1634); it differs from the sum of separate
deposits by roundoff, that of the heaviest species: a call for each species resolves a light one by its own bound.
With a workspace whose bins are [`TiledBins`](@ref) the integers of a tile's particles are summed in a
workgroup's shared memory first (flux_tiles.jl, WP-122), with the default work items in a workgroup or
`workgroupsize` of them (at least two): the same sums, but for a device's choice of fused multiply-adds, which may differ
between the two kernels (T-1560). `Fast()` adds to the grid with any bins.
It takes `Float32`, `Float64` and `ForwardDiff.Dual`s of them. A particle with a weight or an offset that is not
finite makes all three components of the call's current `NaN` at every node, one with such a quantity the component
of that quantity, and a partial that is not finite that partial alone; each sets the `:finite` flag of the species'
workspace ([`PRECONDITIONS`](@ref)).
"""
deposit_flux!(mode, Jx::AbstractArray{T,N}, Jy::AbstractArray{T,N}, Jz::AbstractArray{T,N}, s::Species{N}, shape::Shape,
              stagger::Union{Stagger,Tuple{Vararg{Stagger}}}, grid::PeriodicGrid{N}, ws::Workspace; kw...) where {T,N} =
    deposit_flux!(mode, Jx, Jy, Jz, (s,), shape, stagger, grid, (ws,); kw...)
function deposit_flux!(mode, Jx::AbstractArray{T,N}, Jy::AbstractArray{T,N}, Jz::AbstractArray{T,N}, species::Tuple{Vararg{Species{N},M}},
                       shape::Shape, stagger::Union{Stagger,Tuple{Vararg{Stagger}}}, grid::PeriodicGrid{N}, ws::Tuple{Vararg{Workspace,M}};
                       dt, quantity_y = NoQuantity(), quantity_z = NoQuantity(), overwrite::Bool = false, workgroupsize = nothing) where {T,N,M}
    st = flux_staggers(stagger, Val(N))
    quantities = flux_quantities(Val(N), quantity_y, quantity_z)
    all(has_flux_extras, species) ||
        throw(ArgumentError("deposit_flux! at N = $N reads the old position from the extras of flux_extras(T, $N): $(flux_extra_names(Val(N)))"))
    gw = maximum(flux_guard_width(shape, st))
    guards(grid) >= gw ||
        throw(ArgumentError("deposit_flux! needs $gw guard cells for this shape and stagger, the grid has $(guards(grid))"))
    all(>=(3), grid.n) || throw(ArgumentError("deposit_flux! needs at least 3 cells per axis"))
    sx = map(h -> h / dt, grid.dx)
    M == 0 && overwrite && zero_fields!((Jx, Jy, Jz))
    M == 0 || _deposit_flux!(effective_mode(mode, T), (Jx, Jy, Jz), species, shape, st, grid, ws, sx, quantities, overwrite, workgroupsize)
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

# The adds of every particle into `targets`, three fields or the integer sums of three components.
launch_flux!(targets, s, shape, st, grid, ws, sx, quantities, workgroupsize) =
    launcher(flux_kernel!, get_backend(s), workgroupsize)(targets, s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx, quantities, ws.flags;
                                                          ndrange = capacity(s))

function _deposit_flux!(::Fast, J, species, shape, st, grid, wss, sx, quantities, overwrite, workgroupsize)
    overwrite && zero_fields!(J)
    return map((s, ws) -> launch_flux!(J, s, shape, st, grid, ws, sx, quantities, workgroupsize), species, wss)
end
zero_fields!(J::Tuple) = foreach(a -> fill!(a, zero(eltype(a))), J)
