# The pullbacks of the transfers (WP-077): the reverse-mode adjoints of `deposit!`, `gather!`,
# `deposit_flux!` (N = 1 to 3) and the sort, written by hand as plain kernels. Each adds the adjoint
# of its transfer into a shadow species (and, for the gather, a shadow field), from the adjoint of
# what the transfer wrote. The extension on EnzymeCore registers them as Enzyme's reverse rules,
# so that Enzyme runs these kernels instead of differentiating the transfers' own kernels.

"""
    pullback_quantity!(s̄, quantity, s, i, q̄)

The device-level pullback of a deposited quantity: add the adjoint of `q̄·quantity(s, i)` with
respect to the arrays of species `s` into the shadow species `s̄` (a species of the same layout
holding adjoints) at slot `i`. The engine defines it for `ChargeWeight()` (`s̄.w[i] += q·q̄`); a
module that deposits a quantity of its own defines a method for it next to the quantity, so that
the reverse rules of `deposit!` and `deposit_flux!` can take it (WP-077). It writes slot `i`
only, so the pullback kernels need no atomics for it.
"""
function pullback_quantity! end

@inline function pullback_quantity!(s̄, ::ChargeWeight, s, i, q̄)
    @inbounds s̄.w[i] += s.q * q̄
    return nothing
end

"Whether `quantity` has a `pullback_quantity!` method for these species types (a host check before a pullback launches)."
has_pullback(quantity, s̄, s) = hasmethod(pullback_quantity!, Tuple{typeof(s̄),typeof(quantity),typeof(s),Int,eltype(s)})

function check_pullback(quantity, s̄, s)
    has_pullback(quantity, s̄, s) ||
        throw(ArgumentError("no pullback_quantity! method for the quantity $(typeof(quantity)): define one next to the quantity " *
                            "for the reverse rules of deposit! and deposit_flux! (WP-077)"))
    return nothing
end

as_staggers(st::Stagger) = (st,)
as_staggers(st::Tuple) = st

"One shape per axis: `shape` on every axis, or the per-axis shapes of a gather as given."
@inline axis_shapes(shape::Shape, ::Val{N}) where {N} = ntuple(_ -> shape, Val(N))
@inline axis_shapes(shape::NTuple{N,Shape}, ::Val{N}) where {N} = shape

"""
    gather_slopes_at(a, c::NTuple{N,Int32}, δ::NTuple{N,T}, shape, stagger::NTuple{N}, g) -> NTuple{N,T}

The derivatives of `gather_at(a, c, δ, shape, stagger, g)` with respect to each offset `δ_d`: the
field read with the tensor-product weights in which axis `d`'s weights are replaced by their
`shape_slopes`. `shape` is one shape or one per axis, as for `gather_at`.
"""
@inline function gather_slopes_at(a, c::NTuple{N,Int32}, δ::NTuple{N,T}, shape, stagger::NTuple{N,Stagger},
                                  g::Int32) where {N,T}
    sh = axis_shapes(shape, Val(N))
    fw = map((h, s, x) -> (@inline; shape_weights(h, s, x)), sh, stagger, δ)
    dw = map((h, s, x) -> (@inline; shape_slopes(h, s, x)), sh, stagger, δ)
    acc = ntuple(_ -> zero(T), Val(N))
    @inbounds for K in CartesianIndices(map(h -> Base.OneTo(order(h) + 1), sh))
        k = Tuple(K)
        v = a[ntuple(d -> c[d] + fw[d][1] + g + Int32(k[d] - 1), Val(N))...]
        t = ntuple(d -> unrolled_prod(ntuple(e -> e == d ? dw[e][2][k[e]] : fw[e][2][k[e]], Val(N))) * v, Val(N))
        acc = map(+, acc, t)
    end
    return acc
end

@inline function add_offsets!(s̄, i, v::NTuple{N}) where {N}
    ntuple(d -> (@inbounds s̄.offset[d][i] += v[d]; nothing), Val(N))
    return nothing
end

@kernel function deposit_pullback_kernel!(s̄, @Const(ρ̄), s, quantity, shape, stagger::NTuple{N,Stagger}, g::Int32) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        c = particle_cell(s, i, Val(N))
        δ = particle_offset(s, i, Val(N))
        pullback_quantity!(s̄, quantity, s, i, gather_at(ρ̄, c, δ, shape, stagger, g))
        qv = quantity(s, i)
        add_offsets!(s̄, i, map(x -> qv * x, gather_slopes_at(ρ̄, c, δ, shape, stagger, g)))
    end
end

"""
    deposit_pullback!(s̄, ρ̄, species, shape, stagger, grid; quantity = ChargeWeight(), workgroupsize = nothing)

The pullback of `deposit!(mode, ρ, species, shape, stagger, grid, ws; quantity)` in either mode:
with `ρ̄` the adjoint of `ρ` (guards included, as the deposit writes them), add into the shadow
species `s̄`, for every alive particle `i`, the adjoint of its quantity (`pullback_quantity!` of
`ρ̄` gathered at the particle, the transpose of the deposit) and of its offsets (the quantity
times `ρ̄` gathered with the shape's slopes along each axis). `ρ̄` is left as it is: the deposit
adds into `ρ`. One work item per particle writing its own slots, so the result does not depend on
the launch shape or the thread count. N = 1, 2 and 3.

Guards: the pullback reads `ρ̄` where `Fast()` (and `Reference()` with `CellBins`) writes. With
`NodeBins`, a `Reference()` deposit writes some contributions into the guard on the other side,
the periodic image of the same node, so the pullback is its transpose only for an adjoint that is
equal on a guard and its image, as the adjoint of [`fold_guards!`](@ref) is (a step folds after
depositing); a loss that reads the unfolded guards directly gets the cell-bin transpose.
"""
function deposit_pullback!(s̄::Species{N}, ρ̄::AbstractArray, s::Species{N}, shape::Shape, stagger, grid::PeriodicGrid{N};
                           quantity = ChargeWeight(), workgroupsize = nothing) where {N}
    check_pullback(quantity, s̄, s)
    launcher(deposit_pullback_kernel!, get_backend(s), workgroupsize)(s̄, ρ̄, s, quantity, shape, as_staggers(stagger), Int32(guards(grid));
                                                                     ndrange = capacity(s))
    return s̄
end

@kernel function gather_pullback_kernel!(ā, s̄, ō, @Const(a), s, shape, stagger::NTuple{N,Stagger}, g::Int32) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        o = ō[i]
        ō[i] = zero(o)
        c = particle_cell(s, i, Val(N))
        δ = particle_offset(s, i, Val(N))
        if !(ā isa Nothing)
            sh = axis_shapes(shape, Val(N))
            fw = map((h, st, x) -> shape_weights(h, st, x), sh, stagger, δ)
            for K in CartesianIndices(map(h -> Base.OneTo(order(h) + 1), sh))
                k = Tuple(K)
                idx = CartesianIndex(ntuple(d -> Int(c[d] + fw[d][1] + g) + k[d] - 1, Val(N)))
                Atomix.@atomic ā[idx] += o * tensor_weight(fw, k)
            end
        end
        s̄ isa Nothing || add_offsets!(s̄, i, map(x -> o * x, gather_slopes_at(a, c, δ, shape, stagger, g)))
    end
end

"""
    gather_pullback!(ā, s̄, ō, a, species, shape, stagger, grid; workgroupsize = nothing)

The pullback of `gather!(out, a, species, shape, stagger, grid)`: with `ō` the adjoint of `out`,
for every alive particle `i` add `ō[i]` times its shape weights into the shadow field `ā` (the
transpose of the gather, a deposit into the guards, by atomics), add `ō[i]` times `a` gathered
with the shape's slopes into the offsets of the shadow species `s̄`, and zero `ō[i]`, which the
gather overwrote. Either `ā` or `s̄` may be `nothing` (no adjoint wanted). The atomic adds make
`ā` depend on their order by roundoff. N = 1, 2 and 3; `shape` is one shape or, for N ≥ 2, one per
axis, as `gather!` takes it (a Galerkin gather, WP-070; `Shape{0}`'s slopes are zero).
"""
function gather_pullback!(ā, s̄, ō::AbstractVector, a::AbstractArray, s::Species{N}, shape::Union{Shape,NTuple{N,Shape}}, stagger,
                          grid::PeriodicGrid{N};
                          workgroupsize = nothing) where {N}
    launcher(gather_pullback_kernel!, get_backend(s), workgroupsize)(ā, s̄, ō, a, s, shape, as_staggers(stagger), Int32(guards(grid));
                                                                    ndrange = capacity(s))
    return ō
end

# The flux pullback. Each component of the flux is linear in its scale `k` (`flux_scale`) and in each
# axis' weights `(Wo, Wn)` (`flux_factors`), so its derivative with respect to the new offset of
# axis `d` is the same component with that axis' weights replaced by `(0, dWn)`, and with respect
# to the old offset by `(dWo, 0)` (`flux_axis_slopes`), at N = 1, 2 and 3 alike.

"""
    axis_contractions(G, f::NTuple{N,Tuple}, b::NTuple{N,Int}, Val(D)) -> NTuple{N,Tuple}

The contractions of `G` on the block of `D` nodes per axis at the field index `b` with the outer
product of the factors `f` (one per axis, `length(f[d]) == D[d]`) on every axis but one: entry `m`
of the `d`th is `Σ G[b + I - 1]·Π_{e ≠ d} f[e][I_e]` over the block's indices `I` with `I_d = m`,
summed column-major, the products in increasing `e`. So `Σ_m f[d][m]·g[d][m]` is `G` read on the
whole product for every `d`, and the same with `f[d]` replaced by its derivative is the
derivative of that read along axis `d`. Written out.
"""
@generated function axis_contractions(G, f::NTuple{N,Tuple}, b::NTuple{N,Int}, ::Val{D}) where {N,D}
    ci = CartesianIndices(D)
    gather(I) = :(G[$((:(b[$d] + $(I[d] - 1)) for d in 1:N)...)])
    weight(I, d) = foldl((x, y) -> :($x * $y), [:(f[$e][$(I[e])]) for e in 1:N if e != d])
    term(I, d) = N == 1 ? gather(I) : :($(weight(I, d)) * $(gather(I)))
    per_axis = map(1:N) do d
        entries = map(1:D[d]) do m
            Is = [Tuple(I) for I in ci if I[d] == m]
            foldl((x, y) -> :($x + $y), [term(I, d) for I in Is])
        end
        :(($(entries...),))
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds return ($(per_axis...),)
    end
end

"`Σ_k u[k]·v[k]`, in increasing `k`."
@inline dot_tuple(u::NTuple{M,Any}, v::NTuple{M,Any}) where {M} = foldl(+, map(*, u, v))

"The factors of each term of component `kind` (`flux_terms`), one per axis in axis order, from its parts."
@generated function term_factors(kind::Union{Along,Across}, parts::Tuple, ::Val{N}) where {N}
    terms = flux_terms(kind, N)
    return :(($((:(($((:(parts[$j]) for j in t)...),)) for t in terms)...),))
end

# The axis with its weights replaced by their derivatives with respect to the new offset, `(0, dWn)`,
# or the old one, `(dWo, 0)`.
@inline new_slopes((f, Wo, Wn), (dWo, dWn)) = (f, map(zero, dWn), dWn)
@inline old_slopes((f, Wo, Wn), (dWo, dWn)) = (f, dWo, map(zero, dWo))

"`(f(Val(1)), …, f(Val(N)))`, each axis a static value."
@inline per_axis(f::F, ::Val{1}) where {F} = (f(Val(1)),)
@inline per_axis(f::F, ::Val{2}) where {F} = (f(Val(1)), f(Val(2)))
@inline per_axis(f::F, ::Val{3}) where {F} = (f(Val(1)), f(Val(2)), f(Val(3)))

# The read of `G` on the component with axis `d`'s weights replaced by their slopes (`replace`,
# `new_slopes` or `old_slopes`): Σ over the terms of its factor on axis `d` against the term's
# contraction on the other axes.
@inline function axis_read(kind, replace::R, ax::NTuple{N,Any}, sl, gs, ::Val{d}, ::Type{T}) where {R,N,d,T}
    ax′ = Base.setindex(ax, replace(ax[d], sl[d]), d)
    fs = term_factors(kind, flux_factors(kind, ax′, one(T), Val(false)), Val(N))
    return foldl(+, map((f, g) -> dot_tuple(f[d], g[d]), fs, gs))
end

"""
    component_pullback(G, Val(C), ax, sl, b, T) -> (U, n::NTuple{N}, o::NTuple{N})

For component `C` of a particle's flux in its own frame (`ParticleFrame()`, no closing column, as
`Fast()` adds it), with `G` its field's adjoint, the frame's axes `ax` and their slopes `sl`: the
read `U` of `G` on the component's values at scale one (`flux_factors`), and its derivatives with
respect to each axis' new offset (`n`) and old offset (`o`), the same read with that axis' weights
replaced by their slopes. The values are a sum of outer products (`flux_terms`), linear in each
axis' factor, so each term contracts `G` once on all axes but one (`axis_contractions`) and every
read along that axis is a dot product with it. The component is `k·U` for its scale `k`.
"""
@inline function component_pullback(G, vC::Val, ax::NTuple{N,Any}, sl::NTuple{N,Any}, b::NTuple{N,Int}, ::Type{T}) where {N,T}
    kind = flux_kind(vC, Val(N))
    parts = flux_factors(kind, ax, one(T), Val(false))
    dims = Val(flux_dims(kind, parts))
    fs = term_factors(kind, parts, Val(N))
    gs = map(f -> axis_contractions(G, f, b, dims), fs)
    U = foldl(+, map((f, g) -> dot_tuple(f[1], g[1]), fs, gs))
    n = per_axis(vd -> axis_read(kind, new_slopes, ax, sl, gs, vd, T), Val(N))
    o = per_axis(vd -> axis_read(kind, old_slopes, ax, sl, gs, vd, T), Val(N))
    return U, n, o
end

# The adjoint of a component's scale: `-(sx_C·U)` into the weight for `Along{C}()` (summed over the
# components first), `U` into the module's quantity for `Across()`.
@inline weight_adjoint(::Along{C}, U, sx) where {C} = -(sx[C] * U)
@inline quantity_pullback!(s̄, ::Along, s, i, quantity, U) = nothing
@inline quantity_pullback!(s̄, ::Across, s, i, quantity, U) = pullback_quantity!(s̄, quantity, s, i, U)

# The first N entries of a tuple of three, each by a literal index (the kinds are of distinct types).
@inline resolved(t::NTuple{3,Any}, ::Val{1}) = (t[1],)
@inline resolved(t::NTuple{3,Any}, ::Val{2}) = (t[1], t[2])
@inline resolved(t::NTuple{3,Any}, ::Val{3}) = t

@inline function add_old_offsets!(s̄, i, v::NTuple{N}) where {N}
    map((a, x) -> (@inbounds a[i] += x; nothing), old_offsets(s̄), v)
    return nothing
end

# One work item per particle, in its own frame: the three components' contractions and their
# derivatives (`component_pullback`), summed into the particle's slots of the shadow species.
@kernel function flux_pullback_kernel!(s̄, @Const(J̄x), @Const(J̄y), @Const(J̄z), s, shape, st::NTuple{N,Stagger}, n::NTuple{N,Int32}, g::Int32,
                                       sx, quantities) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        T = eltype(s.w)
        c, δ = particle_cell(s, i, Val(N)), particle_offset(s, i, Val(N))
        c0, δ0 = old_position(s, i)
        ax = particle_axes(ParticleFrame(), s, i, shape, st, n)
        sl = map((h, a, x, a0, x0, m) -> flux_axis_slopes(shape, h, a, x, a0, x0, m), st, c, δ, c0, δ0, n)
        b = map((a, f) -> Int(a + f[1] + g), c, ax)
        kinds = (flux_kind(Val(1), Val(N)), flux_kind(Val(2), Val(N)), flux_kind(Val(3), Val(N)))
        rs = (component_pullback(J̄x, Val(1), ax, sl, b, T), component_pullback(J̄y, Val(2), ax, sl, b, T),
              component_pullback(J̄z, Val(3), ax, sl, b, T))
        ks = map((kind, q) -> flux_scale(kind, s, i, sx, q), kinds, quantities)
        pullback_quantity!(s̄, ChargeWeight(), s, i, foldl(+, map((kind, r) -> weight_adjoint(kind, r[1], sx), resolved(kinds, Val(N)), resolved(rs, Val(N)))))
        map((kind, q, r) -> quantity_pullback!(s̄, kind, s, i, q, r[1]), kinds, quantities, rs)
        add_offsets!(s̄, i, ntuple(d -> foldl(+, map((k, r) -> k * r[2][d], ks, rs)), Val(N)))
        add_old_offsets!(s̄, i, ntuple(d -> foldl(+, map((k, r) -> k * r[3][d], ks, rs)), Val(N)))
    end
end

"""
    flux_pullback!(s̄, J̄x, J̄y, J̄z, species, shape, stagger, grid; dt, quantity_y, quantity_z, workgroupsize = nothing)

The pullback of `deposit_flux!(mode, Jx, Jy, Jz, species, shape, stagger, grid, ws; dt, quantity_y,
quantity_z)` at N = 1, 2 and 3, in either mode: with `J̄x`, `J̄y`, `J̄z` the adjoints of the three
fields (guards included), add into the shadow species `s̄`, for every alive particle, the adjoints
of its weight, of the deposited transverse quantities (through `pullback_quantity!`), of its current offsets and of its old offsets (`s̄`'s extras of `flux_extras`).
One kernel at every `N`, on the forward's own parts ([`Along`](@ref), [`Across`](@ref),
`flux_factors`): it reads `J̄` on Esirkepov's values along the move in the particle's frame (the
frame of the `Fast()` path, whose left-out column has zero derivative, as its weight changes sum to
zero) and on the same values with one axis' weights replaced by their derivatives
(`flux_axis_slopes`), as each value is linear in each axis' weights. The `J̄` are left as they are:
the deposition adds. One work item per particle writing its own slots. The cells and the old cells
are integers and take no adjoint; the derivative is that of the stencil within the cells the
particle has (piecewise smooth in the positions, as the shape functions are).

Guards: the pullback reads `J̄` where `Fast()` (and `Reference()` with `CellBins`) writes. With
`NodeBins`, a `Reference()` deposit writes some contributions into the guard on the other side,
the periodic image of the same node, so the pullback is its transpose only for an adjoint that is
equal on a guard and its image, as the adjoint of [`fold_guards!`](@ref) is (a step folds after
depositing); a loss that reads the unfolded guards directly gets the cell-bin transpose.

The quantities are `deposit_flux!`'s: one for each component out of the resolved space, none for
the others (checked alike). `components` and `planes`, the `Reference()` path's split into
launches, take no part: the pullback reads `J̄` per particle.
"""
function flux_pullback!(s̄::Species{N}, J̄x, J̄y, J̄z, s::Species{N}, shape::Shape, stagger::Union{Stagger,Tuple{Vararg{Stagger}}},
                        grid::PeriodicGrid{N}; dt, quantity_y = NoQuantity(), quantity_z = NoQuantity(), workgroupsize = nothing,
                        components = nothing, planes = nothing) where {N}
    st = flux_staggers(stagger, Val(N))
    quantities = flux_quantities(Val(N), quantity_y, quantity_z)
    foreach(q -> q isa NoQuantity || check_pullback(q, s̄, s), quantities)
    sx = map(h -> h / dt, grid.dx)                            # as deposit_flux! forms it
    launcher(flux_pullback_kernel!, get_backend(s), workgroupsize)(s̄, J̄x, J̄y, J̄z, s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx,
                                                                  quantities; ndrange = capacity(s))
    return s̄
end

@kernel function scatter_perm_kernel!(dst, @Const(src), @Const(perm))
    i = @index(Global, Linear)
    @inbounds dst[perm[i]] = src[i]
end

"""
    sort_pullback!(s̄, perm; workgroupsize = nothing)

The pullback of a sort that gathered every array of a species by `perm` (slot `i` took what slot
`perm[i]` held; `ws.perm` after `sort_by_cell!` or `resort_by_cell!`): every floating-point array
of the shadow species `s̄`, the extras included, is scattered back, `ā[perm[i]] = ā′[i]`, the
inverse permutation (the transpose of a permutation). Integer arrays carry no adjoint and stay.
"""
function sort_pullback!(s̄::Species, perm::AbstractVector{<:Integer}; workgroupsize = nothing)
    arrays = Iterators.filter(a -> eltype(a) <: AbstractFloat, species_arrays(s̄))
    isempty(arrays) && return s̄
    tmp = similar(first(arrays))
    backend = get_backend(perm)
    for a in arrays
        b = eltype(a) === eltype(tmp) ? tmp : similar(a)
        launcher(scatter_perm_kernel!, backend, workgroupsize)(b, a, perm; ndrange = length(perm))
        copyto!(a, b)
    end
    return s̄
end
