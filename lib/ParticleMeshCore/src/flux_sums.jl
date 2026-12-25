# The Reference() path of the flux deposition (WP-116): the particles' values are added to the nodes
# as 64-bit integers. Integer addition is associative, so the sums are the same bits in any order.
#
# A value x becomes round(x·2^k). With 2^h ≥ the slots of the species deposited together and b ≥ |x| for
# every value of every particle, no sum on a node exceeds 2^h·b, so a k with 2^k·2^h·b ≤ 2^62 cannot
# overflow, whatever the particles do. Each component has one k per scalar of the element type (the value, and each partial
# of a Dual), from the largest exponent of a bound per particle, which a launch before the adds leaves
# on the device: no host reads it (§0.4). A value is then resolved to at least 2^(h - 60) of the largest
# bound, 2^-37 at 2^23 slots, against the 2^-24 of a Float32's own rounding; particles far lighter or
# slower than the largest keep fewer digits of their own. A Float64 does not fit that, so its rounding
# remainder goes into a second integer.

# The scalars of an element type: the number itself. The extension on ForwardDiff adds the Duals.

"The scalars of `x`, of type `scalar_type(typeof(x))`: `x` itself, or a `Dual`'s value and partials."
@inline scalars(x::Union{Float32,Float64}) = (x,)
"The number of type `T` with these `scalars`."
@inline from_scalars(::Type{T}, v::Tuple{T}) where {T<:Union{Float32,Float64}} = v[1]
scalar_count(::Type{<:Union{Float32,Float64}}) = 1
scalar_type(::Type{T}) where {T<:Union{Float32,Float64}} = T
scalar_type(::Type{T}) where {T} =
    throw(ArgumentError("the Reference() deposit_flux! adds Float32, Float64 and ForwardDiff.Duals of them as integers, not $T"))

"""
    FluxSums(species, grid), FluxSums(backend, T, grid)

The integer sums that the `Reference()` [`deposit_flux!`](@ref) adds into, for species of element type `T`
on `grid`: per component of the current and scalar of `T` one `Int64` array of a field's size, two
for a `Float64` (`T = Dual{Tag,V,P}` has `P + 1` scalars of type `V`), and the exponents of the bounds the scales
come from. A [`Workspace`](@ref) holds one (`flux = true`). A deposit overwrites it, so the workspaces
of several species may share one (`flux = sums`); species deposited in one call add into one.
"""
struct FluxSums{K,A<:AbstractArray{Int64},B<:AbstractVector{Int32}}
    q::NTuple{3,NTuple{K,A}}
    exponents::B
end
FluxSums(s::Species{N,T}, grid::PeriodicGrid{N}) where {N,T} = FluxSums(get_backend(s), T, grid)
function FluxSums(backend, ::Type{T}, grid::PeriodicGrid{N}) where {T,N}
    L = limbs(scalar_type(T))
    S = scalar_count(T)
    arrays(_) = ntuple(_ -> field(backend, Int64, grid), S * L)
    return FluxSums(ntuple(arrays, 3), KernelAbstractions.zeros(backend, Int32, (4 - N) * S))
end
sum_bytes(::Nothing) = 0
sum_bytes(f::FluxSums) = sum(q -> sum(sizeof, q), f.q) + sizeof(f.exponents)

# The integers per scalar.
limbs(::Type{Float32}) = 1
limbs(::Type{Float64}) = 2

# Powers of two by their bits. The biased exponent of a non-negative number below 2^(e - bias + 1);
# `exponent_top` for Inf and NaN.
exponent_top(::Type{R}) where {R} = (Base.exponent_mask(R) >> Base.significand_bits(R)) % Int32
bias(::Type{R}) where {R} = Int32(Base.exponent_bias(R))
@inline biased_exponent(x::R) where {R} = ((reinterpret(Unsigned, x) & Base.exponent_mask(R)) >> Base.significand_bits(R)) % Int32
@inline power_of_two(::Type{R}, k::Int32) where {R} =
    reinterpret(R, ((k + bias(R)) % Base.uinttype(R)) << Base.significand_bits(R))

"""
    IntegerNodes{L}(q, dims, exponents, first, top, limb, flags)

One component's integer sums as the kernels take them: its arrays `q` (the scalars' first integers,
then with `L = 2` their second), a field's size `dims`, the bounds' `exponents`, of which `first + 1`
is that of its value, `top`, the scale's exponent plus the bound's biased one, `limb`, what the
rounding remainder is multiplied with for the second integer, and `flags`, the precondition flags of the
species that is added (or `nothing`). `loaded` reads the scales.
"""
struct IntegerNodes{L,N,Q<:Tuple,B,R,FG}
    q::Q
    dims::NTuple{N,Int}
    exponents::B
    first::Int32
    top::Int32
    limb::R
    flags::FG
    IntegerNodes{L}(q::Q, dims::NTuple{N,Int}, exponents::B, first, top, limb::R, flags::FG) where {L,N,Q,B,R,FG} =
        new{L,N,Q,B,R,FG}(q, dims, exponents, first, top, limb, flags)
end
Adapt.adapt_structure(to, J::IntegerNodes{L}) where {L} =
    IntegerNodes{L}(Adapt.adapt(to, J.q), J.dims, Adapt.adapt(to, J.exponents), J.first, J.top, J.limb, Adapt.adapt(to, J.flags))

struct ScaledNodes{L,S,N,Q,B,R,FG}
    nodes::IntegerNodes{L,N,Q,B,R,FG}
    scale::NTuple{S,R}
end
Base.size(J::ScaledNodes, d) = J.nodes.dims[d]

# The scales, from the bounds' exponents; NaN where a bound is not finite. The limits keep a power of
# two and its inverse normal numbers.
@inline function loaded(J::IntegerNodes{L,N,Q,B,R}) where {L,N,Q,B,R}
    scale = ntuple(Val(fieldcount(Q) ÷ L)) do k
        e = @inbounds J.exponents[J.first + k]
        ifelse(e == exponent_top(R), R(NaN), power_of_two(R, clamp(J.top - e, Int32(1) - bias(R), bias(R) - Int32(1))))
    end
    return ScaledNodes(J, scale)
end

"""
    add_integers!(J::ScaledNodes, x, I)

Add the value `x` to node `I`: each of its scalars times its scale, rounded to an integer, and with
two integers per scalar the rounding remainder times `limb`, rounded, too. Written out, as the
kernel forms up to 144 of these per particle.
"""
@generated function add_integers!(J::ScaledNodes{L,S,N}, x, I::NTuple{N,Int}) where {L,S,N}
    add(m, v) = :(UnsafeAtomics.modify!(pointer(q[$m], l), +, unsafe_trunc(Int64, $v), UnsafeAtomics.monotonic, UnsafeAtomics.device))
    adds = Expr[]
    for k in 1:S
        y, r = Symbol(:y, k), Symbol(:r, k)
        push!(adds, :($y = v[$k] * J.scale[$k]), :($r = round($y)), add(k, r))
        L == 2 && push!(adds, add(S + k, :(round(($y - $r) * J.nodes.limb))))
    end
    return quote
        $(Expr(:meta, :inline))
        q = J.nodes.q
        v = scalars(x)
        l = dense_index(J, I)
        $(adds...)
        return nothing
    end
end
@inline atomic_add!(J::ScaledNodes{L,S,N}, x, I::NTuple{N,Int}) where {L,S,N} = add_integers!(J, x, I)

# The value of node `l`'s sums.
@inline function node_value(J::ScaledNodes{L,S}, ::Type{T}, l) where {L,S,T}
    R = scalar_type(T)
    q = J.nodes.q
    return from_scalars(T, ntuple(Val(S)) do k
        a = R(@inbounds q[k][l])
        (L == 2 ? a + R(@inbounds q[S + k][l]) / J.nodes.limb : a) / J.scale[k]
    end)
end

# The bounds of a component's values, one per scalar, from its scale `x` (the charge q·w per unit
# Δx/Δt, or the module's quantity): the weights multiply it by at most 2, and a partial has the
# partial of `x` and `x` times the weights' partials, each at most twice the sum of the |partials| of
# the offsets (`slopes`, which holds those of Δx/Δt relative to it too).
@inline function scalar_bounds(x, slopes::Tuple)
    v = scalars(x)
    a = 2 * abs(v[1])
    return (a, map((dv, dδ) -> 2 * abs(dv) + a * dδ, Base.tail(v), slopes)...)
end
@inline slopes_of(x) = map(abs, Base.tail(scalars(x)))
@inline sum_slopes(xs::Tuple, slopes) = foldl((a, x) -> map(+, a, slopes_of(x)), xs; init = slopes)

# Particle `i`'s: those of its charge, then those of each of its `quantities`, in one tuple.
@inline function particle_bounds(s::Species{N}, i, quantities::Tuple, step_slopes) where {N}
    slopes = sum_slopes((particle_offset(s, i, Val(N))..., old_position(s, i)[2]...), step_slopes)
    return (scalar_bounds(@inbounds(s.q * s.w[i]), slopes)..., quantity_bounds(s, i, slopes, quantities)...)
end
@inline quantity_bounds(s, i, slopes, ::Tuple{}) = ()
@inline quantity_bounds(s, i, slopes, quantities::Tuple) =
    (scalar_bounds(convert(eltype(s.w), quantities[1](s, i)), slopes)..., quantity_bounds(s, i, slopes, Base.tail(quantities))...)

# The largest exponent of each bound over the species, and the species' flag `:finite` where a bound is
# not finite. Each of the `items` work items takes every `items`th slot, so that neighbours read neighbouring slots, and raises the few shared exponents
# once: with one atomic per particle they all queued on one cache line.
const BOUND_ITEMS = 2^16
@kernel function flux_bounds_kernel!(exponents, s::Species{N,T}, quantities::Tuple, step_slopes, items::Int32, flags) where {N,T}
    i = @index(Global, Linear) % Int32
    e = ntuple(_ -> Int32(0), Val((4 - N) * scalar_count(T)))
    @inbounds while i <= capacity(s)
        if s.status[i] == ALIVE
            e = map((a, x) -> max(a, biased_exponent(x)), e, particle_bounds(s, i, quantities, step_slopes))
        end
        i += items
    end
    flag!(flags, FLAG_FINITE, any(==(exponent_top(scalar_type(T))), e))
    raise_exponents!(exponents, e)
end
@inline function raise_exponents!(exponents, e::NTuple{K,Int32}) where {K}
    ntuple(Val(K)) do k
        @inbounds UnsafeAtomics.modify!(pointer(exponents, k), max, e[k], UnsafeAtomics.monotonic, UnsafeAtomics.device)
        nothing
    end
    return nothing
end

# Whether particle `i` can be added. Its bound covers the weight and the quantities; an offset that is
# not finite is found here, makes every bound not finite as well and sets the species' flag `:finite`.
@inline function takes(J::ScaledNodes{L,S,N,Q,B,R}, s, i) where {L,S,N,Q,B,R}
    x = foldl(+, map(a -> foldl(+, scalars(a)), (particle_offset(s, i, Val(N))..., old_position(s, i)[2]...)))
    ok = isfinite(x)
    ok || raise_all!(J.nodes.exponents, exponent_top(R))
    flag!(J.nodes.flags, FLAG_FINITE, !ok)
    return ok
end
@inline function raise_all!(exponents, e::Int32)
    @inbounds for l in 1:length(exponents)
        exponents[l] = e
    end
    return nothing
end

# One work item per node: a component's sums as numbers, added to its field, or to zero in its place
# (`overwrite`), which reads no field. The sum with zero stays, for the sign of a zero. A bound that is not
# finite makes them NaN. One component per launch: as one kernel for all three it took 4.3 ms instead
# of 0.65 ms with 4 partials (4.2 million nodes in Float32, RTX 5090).
@kernel function flux_from_sums_kernel!(J, sums, overwrite::Val)
    l = @index(Global, Linear)
    nodes = loaded(sums)
    @inbounds J[l] = held(J, l, overwrite) + node_value(nodes, eltype(J), l)
end
@inline held(J, l, ::Val{false}) = @inbounds J[l]
@inline held(J, l, ::Val{true}) = zero(eltype(J))

# The component's sums for its kernels: `extent` is Δx_C/Δt along a resolved axis, one for a
# quantity, whose exponents are the `j`th.
function integer_nodes(f::FluxSums, ::Type{T}, C::Int, j::Int, extent, h::Int, dims, flags = nothing) where {T}
    R = scalar_type(T)
    top = 60 - h + bias(R) - (j == 0 ? exponent(first(scalars(extent))) : -1)
    return IntegerNodes{limbs(R)}(f.q[C], dims, f.exponents, Int32(j * scalar_count(T)), Int32(top), exp2(R(62 - h)), flags)
end

function check_flux_sums(f, ::Type{T}, dims) where {T}
    f === nothing && throw(ArgumentError("the Reference() deposit_flux! needs the workspace's integer sums: Workspace(species, grid; flux = true)"))
    length(f.q[1]) == scalar_count(T) * limbs(scalar_type(T)) && size(f.q[1][1]) == dims && length(f.exponents) == (4 - length(dims)) * scalar_count(T) ||
        throw(ArgumentError("the workspace's integer sums were built for another grid or element type than the fields' (size $dims, $T)"))
    return nothing
end

# The species of one call share the scales and the integers: a launch per species for the bounds and for the
# adds, one per component for the floats.
function _deposit_flux!(::Reference, J, species::Tuple{Vararg{Species{N,T}}}, shape, st, grid, wss, sx, quantities, overwrite, workgroupsize) where {N,T}
    dims = size(J[1])
    f = first(wss).flux
    check_flux_sums(f, T, dims)
    launch(k) = launcher(k, get_backend(J[1]), workgroupsize)
    fill!(f.exponents, Int32(0))
    across = Base.tail(quantities)[N:2]
    step_slopes = relative_slopes(map(x -> convert(T, x), sx))    # a plain dt has no partials
    map(species, wss) do s, ws
        items = min(capacity(s), BOUND_ITEMS)
        launch(flux_bounds_kernel!)(f.exponents, s, across, step_slopes, Int32(items), ws.flags; ndrange = items)
    end
    foreach(q -> foreach(a -> fill!(a, Int64(0)), q), f.q)
    h = Base.top_set_bit(sum(capacity, species) - 1)
    nodes(flags) = ntuple(C -> C <= N ? integer_nodes(f, T, C, 0, sx[C], h, dims, flags) :
                               integer_nodes(f, T, C, C - N, one(T), h, dims, flags), Val(3))
    map((s, ws) -> launch_sums!(ws.bins, nodes(ws.flags), s, shape, st, grid, ws, sx, quantities, workgroupsize), species, wss)
    to_floats(over::Val) = map((a, sums) -> launch(flux_from_sums_kernel!)(a, sums, over; ndrange = length(a)), J, nodes(nothing))
    overwrite ? to_floats(Val(true)) : to_floats(Val(false))
    return J
end

# The largest |partial| of the Δx_d/Δt, relative to them, per partial.
relative_slopes(sx::Tuple) = mapreduce(x -> map(d -> abs(d / first(scalars(x))), Base.tail(scalars(x))), (a, b) -> map(max, a, b), sx)
