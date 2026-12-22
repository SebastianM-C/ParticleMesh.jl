# A prototype of a deterministic flux deposit at N = 2 and 3 without patches: the particles' values are
# added to the nodes as 64-bit integers (fixed point) with relaxed atomics. Integer addition is
# associative, so the sums are the same bits in any order: across reruns, thread counts, launch
# shapes and particle orders. The engine's Reference() gets its bits from a full sort of every step
# and per-bin patches in memory instead (`flux_reference.jl`).
#
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl check                       # CPU: against the engine's Reference, bits across orders
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl time <cpu|cuda> <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl trapped <cpu|cuda> <run dir> [key=value ...]   # the trapped 3D case's whole step
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl table <run dir>...          # one row per run and deposit
#
# Fixed point. A value x becomes round(x·2^e), an Int64. The exponent comes from a bound on the
# values: with b ≥ |x| for every value of every particle and `cap` particle slots, no node's sum
# exceeds cap·b, so 2^e = 2^62/(cap·b), rounded down to a power of two, cannot overflow, whatever
# the particles do. The bound is one device reduction per deposit: 2·|q·w|·Δx/Δt for the value, and
# for each partial of a Dual the same with the partials of the weight and of the two offsets (`Bound`;
# Δx/Δt itself is taken as a constant). At 2^23 slots a value is then resolved to between 2^-39 and
# 2^-38 of the bound, one scale for all particles: slow particles, whose values lie far below the
# bound, and light ones next to a heavy one keep fewer digits (a Float32's own rounding is 2^-24).
# A Float64 does not fit one Int64 at its own precision: `limbs = 2` adds the rounding remainder
# into a second one, for up to 2^24 slots.
#
# Deposits compared (each fills J from zero and folds the guards):
#
# - `reference`: the engine's Reference() (on a sorted species; the sort is timed separately);
# - `fast`: the engine's Fast(), float atomics, one work item per particle;
# - `fast54`: the same kernel without the adds of the closing prefix sum of a particle that crosses
#   no node boundary along the component's own axis. That sum is of all the weight changes, zero up
#   to roundoff, which the engine leaves out of the frame's end already (`CellFrame`'s docstring):
#   54 adds instead of 81 for a particle that crosses no node boundary;
# - `particle`: `fast54` with the fixed-point sums;
# - `bin`: one work item per bin. The particles whose old and new stencils are both the bin's 3³
#   nodes are summed in registers, 18 values per component, and added to the nodes once per bin;
#   every other particle (it crossed a node boundary, or it left the bin since the last sort) adds
#   its own values. The register sums are floats in slot order, converted once per node: the same
#   bits on a rerun, but not for another order of the slots. `binint` sums integers there and has
#   the bits of `particle` in any order; `bin3` and `binint3` take one component per launch.
#
# Keys of `time` (defaults): cells=128 ppc=2x2x2 float=32 partials=0 limbs=1 reps=10 at=20 stale=0
# deposits=reference,fast,fast54,particle,bin. `stale` steps are pushed after the last sort before
# the deposits are timed, so that `bin` meets particles that left their bins (Reference is then
# left out: it needs the sort).

const PROGRAM_ARGS_FIXED = copy(ARGS)
const CMD_FIXED = isempty(ARGS) ? "check" : ARGS[1]
empty!(ARGS)
push!(ARGS, "none")   # fast3d.jl's own command: none of its branches runs
include(joinpath(@__DIR__, "fast3d.jl"))
if CMD_FIXED in ("time", "trapped") && length(PROGRAM_ARGS_FIXED) >= 2 && PROGRAM_ARGS_FIXED[2] == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
end
using ForwardDiff: ForwardDiff, Dual, Partials, value, partials
using Random: MersenneTwister, randperm
const UA = PMC.UnsafeAtomics
const Adapt = PMC.Adapt

# --- fixed point -----------------------------------------------------------------------------------

@inline scalars(x::AbstractFloat) = (x,)
@generated scalars(x::Dual{Tag,V,P}) where {Tag,V,P} = :($(Expr(:meta, :inline)); (value(x), $((:(partials(x, $k)) for k in 1:P)...)))
@inline from_scalars(::Type{T}, v::NTuple{1,Any}) where {T<:AbstractFloat} = v[1]
@inline from_scalars(::Type{Dual{Tag,V,P}}, v::Tuple) where {Tag,V,P} = Dual{Tag,V,P}(v[1], Partials{P,V}(Base.tail(v)))
nscalars(::Type{T}) where {T<:AbstractFloat} = 1
nscalars(::Type{Dual{Tag,V,P}}) where {Tag,V,P} = P + 1
scalartype(::Type{T}) where {T<:AbstractFloat} = T
scalartype(::Type{Dual{Tag,V,P}}) where {Tag,V,P} = V

"The fixed-point form of values of one component: a power of two per scalar (value, partials) and `L` Int64 limbs each."
struct Fixed{L,S,R}
    scale::NTuple{S,R}
    Fixed{L}(scale::NTuple{S,R}) where {L,S,R} = new{L,S,R}(scale)
end
# The second limb's unit is 2^-39 of the first's: the remainder is at most half a unit, so 2^24
# particles stay within 2^62.
const LIMB = 39
@inline to_int(y) = unsafe_trunc(Int64, y)
# Written out per scalar, first limbs first: the per-bin kernel forms up to 54 of these per particle.
@generated function (f::Fixed{L,S,R})(x) where {L,S,R}
    ex = Expr(:block, Expr(:meta, :inline), :(r = scalars(x)))
    hi, lo = Expr[], Expr[]
    for k in 1:S
        y, h = Symbol(:y, k), Symbol(:h, k)
        push!(ex.args, :($y = r[$k] * f.scale[$k]), :($h = round($y)))
        push!(hi, :(to_int($h)))
        push!(lo, :(to_int(round(($y - $h) * $(R(Int64(1) << LIMB))))))
    end
    push!(ex.args, Expr(:tuple, hi..., (L == 2 ? lo : Expr[])...))
    return ex
end
@inline to_value(f::Fixed{1,S,R}, ::Type{T}, v::NTuple{S,Int64}) where {S,R,T} = from_scalars(T, map((i, a) -> R(i) / a, v, f.scale))
@inline function to_value(f::Fixed{2,S,R}, ::Type{T}, v::Tuple) where {S,R,T}
    return from_scalars(T, ntuple(k -> (R(v[k]) + R(v[S + k]) / R(Int64(1) << LIMB)) / f.scale[k], Val(S)))
end

# The bounds of particle `i`'s flux values, one tuple of a bound per scalar for the components along
# the resolved axes (per unit Δx/Δt) and one per component across them (its quantity), as the header says.
struct Bound{S,Q<:Tuple,N}
    s::S
    quantities::Q      # of the components out of the resolved space
end
Bound(s::Species{N}, q::Q) where {N,Q} = Bound{typeof(s),Q,N}(s, q)
Adapt.adapt_structure(to, b::Bound{S,Q,N}) where {S,Q,N} = (s = Adapt.adapt(to, b.s); Bound{typeof(s),Q,N}(s, b.quantities))
@inline function scalar_bounds(x, slopes::Tuple)
    k = scalars(x)
    a = 2 * abs(k[1])
    return (a, map((dk, dδ) -> 2 * abs(dk) + a * dδ, Base.tail(k), slopes)...)
end
@inline tuple_add2(a::Tuple, b::Tuple) = map(+, a, b)
@inline tuple_max(a::Tuple, b::Tuple) = map(max, a, b)
@inline tuple_max2(a::Tuple, b::Tuple) = map(tuple_max, a, b)
@inline function (b::Bound{S,Q,N})(i) where {S,Q,N}
    s = b.s
    _, δ0 = PMC.old_position(s, i)
    δ = PMC.particle_offset(s, i, Val(N))
    slopes = reduce(tuple_add2, map(x -> map(abs, Base.tail(scalars(x))), (δ..., δ0...)))
    t = (scalar_bounds(@inbounds(s.q * s.w[i]), slopes), map(q -> scalar_bounds(q(s, i), slopes), b.quantities)...)
    return @inbounds(s.status[i]) == PMC.ALIVE ? t : map(x -> map(zero, x), t)
end

"The module's quantity per component: none along a resolved axis."
quantities(::Val{N}) where {N} = (nt = PME.transverse_currents(Val(N)); PMC.flux_quantities(Val(N), get(nt, :quantity_y, PMC.NoQuantity()), get(nt, :quantity_z, PMC.NoQuantity())))

"The bound of the flux values per component, a tuple of one per scalar, over the species `ss`: one device reduction each."
function value_bounds(ss::Tuple, sx::NTuple{N,Any}) where {N}
    T = eltype(ss[1].w)
    R = scalartype(T)
    q = quantities(Val(N))[(N + 1):3]
    z = ntuple(_ -> ntuple(_ -> zero(R), Val(nscalars(T))), Val(4 - N))
    b = mapreduce(s -> PMC.AK.mapreduce(Bound(s, q), tuple_max2, 1:PMC.capacity(s); backend = get_backend(s), init = z, neutral = z), tuple_max2, ss)
    all(x -> all(isfinite, x), b) || error("a non-finite weight, momentum, offset or partial")
    return ntuple(C -> C <= N ? map(bk -> bk * R(ForwardDiff.value(sx[C])), b[1]) : b[C - N + 1], Val(3))
end

"The largest power of two, at most a quarter of `floatmax`, for which `2^h` values within the bound `m` sum to at most 2^62."
fixed_scale(m::R, h) where {R} = iszero(m) ? one(R) : R(exp2(min(62 - h - (exponent(m) + 1), exponent(floatmax(R)) - 1)))

"The fixed-point form per component for the species as they are (one, or a tuple that shares the sums)."
fixed_forms(s::Species, sx, vL::Val) = fixed_forms((s,), sx, vL)
function fixed_forms(ss::Tuple, sx, ::Val{L}) where {L}
    h = ceil(Int, log2(sum(PMC.capacity, ss)))
    L == 1 || h <= 24 || error("the second limb's sums hold for up to 2^24 slots, not 2^$h")
    return map(m -> Fixed{L}(map(mk -> fixed_scale(mk, h), m)), value_bounds(ss, sx))
end

"The integer sums of one component: one Int64 array of J's size per scalar and limb. The engine's `atomic_add!` adds into it."
struct FixedSum{N,Q<:Tuple,F}
    q::Q
    f::F
    dims::NTuple{N,Int}
end
Adapt.@adapt_structure FixedSum
Base.size(J::FixedSum, d) = J.dims[d]

@generated function add_ints!(J::FixedSum{N}, v::NTuple{M,Int64}, I::NTuple{N,Int}) where {N,M}
    adds = (:(UA.modify!(pointer(J.q[$m], l), +, v[$m], UA.monotonic, UA.device)) for m in 1:M)
    return quote
        $(Expr(:meta, :inline))
        l = PMC.dense_index(J, I)
        $(adds...)
        return nothing
    end
end
@inline PMC.atomic_add!(J::FixedSum{N}, x, I::NTuple{N,Int}) where {N} = add_ints!(J, J.f(x), I)

@kernel function to_field_kernel!(J, q, f)
    I = @index(Global, Linear)
    @inbounds J[I] += to_value(f, eltype(J), map(a -> a[I], q))
end

# --- one work item per particle ----------------------------------------------------------------------

# The engine's `atomic_component!` with the closing prefix sum guarded too: on the component's own
# axis the frame's last sum is added only where the particle crossed a node boundary along it.
@inline function add_component!(J, vC::Val, s, i, ax, b, sx, quantity, full::NTuple{N,Bool}) where {N}
    kind = PMC.flux_kind(vC, Val(N))
    parts = PMC.flux_parts(kind, s, i, ax, sx, quantity, Val(false))
    PMC.atomic_add_block!(J, PMC.flux_values(kind, parts), b, Val(PMC.flux_dims(kind, parts)), full, Val(ntuple(identity, Val(N))))
    return nothing
end

# From slot `first` on: with `sorted_count` the particles that came since the last sort.
@kernel function particle_kernel!(J, s, shape, st, n::NTuple{N,Int32}, g::Int32, sx, qs, first::Int32) where {N}
    i = @index(Global, Linear)
    @inbounds if i >= first && s.status[i] == PMC.ALIVE
        ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
        full = PMC.particle_full(s, i, shape, st, n)
        b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(N)), ax)
        add_component!(J[1], Val(1), s, i, ax, b, sx, qs[1], full)
        add_component!(J[2], Val(2), s, i, ax, b, sx, qs[2], full)
        add_component!(J[3], Val(3), s, i, ax, b, sx, qs[3], full)
    end
end

# --- one work item per bin ---------------------------------------------------------------------------

# One axis of a particle whose old and new stencils are the same P + 1 nodes: their old and new weights.
@inline function core_axis(shape, stg, δ, δ0)
    f, w1 = PMC.shape_weights(shape, stg, δ)
    _, w0 = PMC.shape_weights(shape, stg, δ0)
    return (f, w0, w1)
end
@inline function core_axes(s, i, shape, st::NTuple{N,Any}) where {N}
    _, δ0 = PMC.old_position(s, i)
    return map((stg, a, b) -> core_axis(shape, stg, a, b), st, PMC.particle_offset(s, i, Val(N)), δ0)
end
# The nodes of component `C` for such a particle: P + 1 per axis, P along the component's own.
core_dims(C, N, P) = ntuple(d -> d == C ? P : P + 1, N)

# The register sums of the components `CS` (18 nodes each at N = 3 and order 2): of the fixed-point values
# (`Val(:int)`, any order of the bin's particles gives the same bits) or of the values themselves
# in slot order (`Val(:float)`, one conversion per node and bin instead of one per particle; the
# same bits for the same slot order, which no launch shape or thread count changes).
@generated add_int_tuples(a::NTuple{M,Int64}, b::NTuple{M,Int64}) where {M} = :($(Expr(:meta, :inline)); ($((:(a[$m] + b[$m]) for m in 1:M)...),))
@generated function core_zeros(::J, ::Type{T}, ::Val{A}, ::Val{CS}, ::PMC.Shape{P}, ::Val{N}) where {J<:Tuple,T,A,CS,P,N}
    z = A === :int ? Expr(:tuple, (Int64(0) for _ in 1:fieldcount(fieldtype(fieldtype(J, 1), :q)))...) : :(zero(T))
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, (Expr(:tuple, (z for _ in 1:prod(core_dims(C, N, P)))...) for C in CS)...))
end
@generated function core_add(acc, J, s, i, ax::NTuple{N,Any}, sx, qs, ::Val{A}, ::Val{CS}) where {N,A,CS}
    ex = Expr(:block, Expr(:meta, :inline))
    out = Expr(:tuple)
    for (j, C) in enumerate(CS)
        K = fieldcount(fieldtype(acc, j))
        kind = PMC.flux_kind(Val(C), Val(N))
        v, a, f = Symbol(:v, C), Symbol(:a, C), Symbol(:f, C)
        push!(ex.args, :($v = PMC.flux_values($kind, PMC.flux_parts($kind, s, i, ax, sx, qs[$C], Val(false)))), :($a = acc[$j]), :($f = J[$C].f))
        push!(out.args, Expr(:tuple, (A === :int ? :(add_int_tuples($a[$k], $f($v[$k]))) : :($a[$k] + $v[$k]) for k in 1:K)...))
    end
    push!(ex.args, out)
    return ex
end
@generated function core_store!(J, acc, b::NTuple{N,Int}, ::Val{CS}, ::PMC.Shape{P}) where {N,CS,P}
    adds = Expr[]
    for (j, C) in enumerate(CS), (k, m) in enumerate(CartesianIndices(core_dims(C, N, P)))
        push!(adds, :(store_sum!(J[$C], acc[$j][$k], ($((:(b[$d] + $(m[d] - 1)) for d in 1:N)...),))))
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(adds...)
        end
        return nothing
    end
end
@inline store_sum!(J, v::Tuple, I) = add_ints!(J, v, I)
@inline store_sum!(J, v, I) = PMC.atomic_add!(J, v, I)
@generated function add_components!(J, s, i, ax, b, sx, qs, full, ::Val{CS}) where {CS}
    return quote
        $(Expr(:meta, :inline))
        $((:(add_component!(J[$C], Val($C), s, i, ax, b, sx, qs[$C], full)) for C in CS)...)
        return nothing
    end
end

# The particles of a bin in chunks of 32: first the ones inside the bin's 3³ nodes into registers,
# the others remembered in a mask; then one add per node; then the others one by one. The second
# loop keeps a GPU warp from walking the long path in every iteration because of one lane.
# Bin `L`'s index per axis, from 0.
@inline unlinear0(L::Int32, nb::NTuple{2,Int32}) = (z = L - Int32(1); (z % nb[1], z ÷ nb[1]))
@inline unlinear0(L::Int32, nb::NTuple{3,Int32}) = (z = L - Int32(1); a = z % nb[1]; z = z ÷ nb[1]; (a, z % nb[2], z ÷ nb[2]))
@kernel function bin_kernel!(J, s, @Const(seg_start), @Const(seg_stop), shape, st, bins, n::NTuple{N,Int32}, nb, g::Int32, lo, sx, qs, vA, vCS) where {N}
    L = Int32(@index(Global, Linear))
    T = eltype(s.w)
    @inbounds i0, i1 = seg_start[L], seg_stop[L]
    while i0 <= i1
        acc = core_zeros(J, T, vA, vCS, shape, Val(N))
        hit = false
        others = UInt32(0)
        @inbounds for k in Int32(0):min(Int32(31), i1 - i0)
            i = i0 + k
            if s.status[i] == PMC.ALIVE
                full = PMC.particle_full(s, i, shape, st, n)
                if !any(full) && PMC.linear_cell(PMC.particle_bin(bins, s, i, nb), nb) == L
                    acc = core_add(acc, J, s, i, core_axes(s, i, shape, st), sx, qs, vA, vCS)
                    hit = true
                else
                    others |= UInt32(1) << k
                end
            end
        end
        if hit
            core_store!(J, acc, map((b, l) -> Int(b + Int32(1) + l + g), unlinear0(L, nb), lo), vCS, shape)
        end
        @inbounds while others != UInt32(0)
            i = i0 + Int32(trailing_zeros(others))
            others &= others - UInt32(1)
            full = PMC.particle_full(s, i, shape, st, n)
            ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
            b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(N)), ax)
            add_components!(J, s, i, ax, b, sx, qs, full, vCS)
        end
        i0 += Int32(32)
    end
end

# --- the deposits ------------------------------------------------------------------------------------

struct FixedScratch{Q}
    q::Q       # per component a tuple of Int64 arrays
end
function FixedScratch(J, ::Val{L}) where {L}
    m = L * nscalars(eltype(J[1]))
    return FixedScratch(map(a -> ntuple(_ -> similar(a, Int64), m), J))
end
scratch_bytes(fs::FixedScratch) = sum(q -> sum(sizeof, q), fs.q)

common(st) = (; s = only(st.species), shape = st.numerics.shape, stg = PME.rho_stagger(Val(ndims(st))), n = Int32.(st.grid.n), g = Int32(PMC.guards(st.grid)),
              sx = map(h -> h / st.dt, PMC.cellsize(st.grid)))

"The particles that the last sort put into the segments (an empty bin's segment ends at 0, so the last bin's end does not tell)."
sorted_count(ws) = Int(maximum(ws.seg_stop))

"""
Species `s` added into the `sums` (one per component: `FixedSum`s, or the fields for float
atomics): `how` is `:particle`, `:int` or `:float` (`bin_kernel!` with those register sums on the
segments of the workspace's last sort, with `tail` the slots behind them per particle), `groups`
the components per launch of the last two.
"""
function add_species!(sums, s::Species{N}, ws, st, how; groups = ((1, 2, 3),), tail = false, workgroupsize = nothing) where {N}
    shape, stg, n, g, qs = st.numerics.shape, PME.rho_stagger(Val(N)), Int32.(st.grid.n), Int32(PMC.guards(st.grid)), quantities(Val(N))
    sx = map(h -> h / st.dt, PMC.cellsize(st.grid))
    be = get_backend(s)
    if how === :particle
        particle_kernel!(be)(sums, s, shape, stg, n, g, sx, qs, Int32(1); ndrange = PMC.capacity(s), workgroupsize)
    else
        nb = Int32.(PMC.nbins(ws.bins, st.grid.n))
        lo = ntuple(d -> PMC.deposit_reach(ws.bins, shape, stg[d], d)[1], N)
        for G in groups
            bin_kernel!(be)(sums, s, ws.seg_start, ws.seg_stop, shape, stg, ws.bins, n, nb, g, lo, sx, qs, Val(how), Val(G); ndrange = prod(nb), workgroupsize)
        end
        tail && particle_kernel!(be)(sums, s, shape, stg, n, g, sx, qs, Int32(sorted_count(ws) + 1); ndrange = PMC.capacity(s), workgroupsize)
    end
    return nothing
end

"""
`J` from zero, folded, by fixed-point sums of the state's one species (`how` and the keywords as
`add_species!`). The guards are folded on the integers, so that a value counts the same whether it
lands in a guard or in its periodic image.
"""
function deposit_fixed!(J, fs::FixedScratch, st, how, vL::Val; kw...)
    s, ws = only(st.species), only(st.ws)
    be = get_backend(s)
    forms = fixed_forms(s, common(st).sx, vL)
    foreach(q -> foreach(a -> fill!(a, Int64(0)), q), fs.q)
    add_species!(map((q, f, a) -> FixedSum(q, f, size(a)), fs.q, forms, J), s, ws, st, how; kw...)
    foreach(q -> foreach(a -> PMC.fold_guards!(a, st.grid), q), fs.q)
    zeroJ!(J)
    foreach((a, q, f) -> to_field_kernel!(be)(a, q, f; ndrange = length(a)), J, fs.q, forms)
    return J
end

function deposit_fast54!(J, st)
    zeroJ!(J)
    add_species!(J, only(st.species), only(st.ws), st, :particle)
    foreach(a -> PMC.fold_guards!(a, st.grid), J)
    return J
end

function deposit_engine!(J, st, mode)
    zeroJ!(J)
    deposit_flux!(mode, J..., only(st.species), st.numerics.shape, PME.rho_stagger(Val(ndims(st))), st.grid, only(st.ws); dt = st.dt,
                  PME.transverse_currents(Val(ndims(st)))...)
    foreach(a -> PMC.fold_guards!(a, st.grid), J)
    return J
end

zeroJ!(J) = foreach(x -> fill!(x, zero(eltype(x))), J)
newJ(st) = map(similar, (st.fields.Jx, st.fields.Jy, st.fields.Jz))

# --- the states ----------------------------------------------------------------------------------------

struct FixedTag end
"`fast3d.jl`'s uniform plasma, with `P` partials: of the density, the thermal speed and further sums of the two (synthetic directions)."
function plasma_state(cells::NTuple{N,Int}, ppc, at, be, ::Type{V}, P) where {N,V}
    T = P == 0 ? V : Dual{FixedTag,V,P}
    seed(x, j) = P == 0 ? V(x) : Dual{FixedTag}(V(x), ntuple(k -> V(k == j ? 1 : k > 2 ? 1 / k : 0), P)...)
    dx = 2π / 32
    dt = 0.95 / sqrt(N / dx^2)
    v = seed(0.05, 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), seed(0.072, 1), zero(T), ntuple(d -> Int(d == 1), N), ppc, (zero(T), zero(T), zero(T)), (v, v, v), 1)
    prob = EMProblem("fixed-$(join(cells, 'x'))", ntuple(k -> T(cells[k] * dx), N), cells, T(dt), at + 1, (e,), 1, ntuple(d -> Int(d == 1), N))
    st = EMState(prob, numerics(parse_variant("reference")); record = (), backend = be)
    p = params(prob)
    initialize!(st, p)
    for k in 1:at
        step!(st, p, k; observer = nothing)
    end
    sync(be)
    return st, p
end

"The push of one step without the sort: the particles move, the workspace's segments stay those of the last sort."
function push_only!(st)
    (; s, n, g) = common(st)
    be = get_backend(s)
    dt_dx = map(h -> st.dt / h, st.grid.dx)
    PMC.launcher(PME.push_kernel!, be, nothing)(s, PME.particle_fields(st), st.numerics.pusher, PME.read_shape(st.numerics), g, s.q / s.m * st.dt / 2,
                                                dt_dx, n; ndrange = PMC.capacity(s))
    sync(be)
    return st
end

function permute_species!(s, p)
    for a in (s.cell..., s.offset..., s.u..., s.w, s.status, values(s.extras)...)
        h = Array(a)
        copyto!(a, h[p])
    end
    return s
end

# --- the check -----------------------------------------------------------------------------------------

comps(a) = stack(x -> collect(Float64, scalars(x)), vec(Array(a)))      # scalar × node
"Per scalar (value, partials) the largest |a - b| over the three components, relative to the largest |b|."
function reldiffs(A, B)
    d = map((a, b) -> vec(maximum(abs, comps(a) .- comps(b); dims = 2)), A, B)
    m = map(b -> vec(maximum(abs, comps(b); dims = 2)), B)
    return reduce((x, y) -> max.(x, y), d) ./ max.(reduce((x, y) -> max.(x, y), m), floatmin(Float64))
end
same_bits(A, B) = all(map((a, b) -> isequal(comps(a), comps(b)), A, B))

N_of(::Species{N}) where {N} = N

"What a deposit of fixed-point sums may differ by: one limb resolves 2^-38 of the bound, not a Float64's eps."
tolerance(::Type{V}, L) where {V} = V === Float64 && L == 1 ? 1e-10 : 100 * Float64(eps(V))

"Per component the largest |value| and |partial| of the flux values, formed on the host particle by particle."
function largest_values(st)
    (; s, shape, stg, n, sx) = common(st)
    vN = Val(ndims(st))
    qs = quantities(vN)
    return ntuple(Val(3)) do C
        kind = PMC.flux_kind(Val(C), vN)
        mapreduce((a, b) -> max.(a, b), 1:PMC.capacity(s)) do i
            v = PMC.flux_values(kind, PMC.flux_parts(kind, s, i, PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, stg, n), sx, qs[C], Val(false)))
            mapreduce(x -> collect(Float64, map(abs, scalars(x))), (a, b) -> max.(a, b), v)
        end
    end
end

"Whether every flux value is within its bound, and the scale lets a full node of such values come within a factor 4 of 2^62 and not past it."
function bound_holds(st, vL)
    s, sx = only(st.species), common(st).sx
    return all(zip(largest_values(st), value_bounds((s,), sx), fixed_forms(s, sx, vL))) do (v, b, f)
        all(((vk, bk, a),) -> vk <= bk && (iszero(bk) || 2.0^60 <= PMC.capacity(s) * Float64(bk) * Float64(a) <= 2.0^62), zip(v, b, f.scale))
    end
end

"Cells, particles per cell and axis, float type, partials and limbs."
const CHECK_CASES = (((12, 10, 9), (2, 2, 2), Float32, 0, 1), ((12, 10, 9), (1, 1, 1), Float64, 0, 1), ((12, 10, 9), (2, 1, 1), Float64, 0, 2),
                     ((10, 9, 8), (2, 1, 1), Float32, 3, 1), ((24, 20), (7, 7), Float32, 0, 1), ((16, 14), (2, 2), Float64, 2, 2))

"""
    check_cases(cases = CHECK_CASES) -> Vector of named tuples

On small states on the CPU, for the deposits by fixed-point sums:

- `fast54`, `fixed`: the largest difference of `fast54`, and of `particle`, `binint` and `bin`, from
  the engine's `Reference()`, over value and partials, relative; `fixed` also with weights so small
  that the scale reaches its limit, and of `bin` from `particle` on the states of `stale`;
- the same bits of `particle` and `binint` against each other (`as_bin`), on a rerun (`rerun`, `bin` too),
  with the components in three launches and other workgroup sizes (`split`), with particles that
  left their bins since the sort or came behind the sorted ones (`stale`), with every other slot
  dead against the same slots at weight zero (`dead`), and after a random permutation of the slots
  (`permuted`);
- `bound`: `bound_holds`; `fullest`: the particles of the fullest bin (`bin_kernel!` takes 32 at a time).
"""
function check_cases(cases = CHECK_CASES)
    out = NamedTuple[]
    for (cells, ppc, V, P, L) in cases
        st, _ = plasma_state(cells, ppc, 4, CPU(), V, P)
        s, ws, vL = only(st.species), only(st.ws), Val(L)
        Jr, J54, Jp, Jb, Jx = ntuple(_ -> newJ(st), 5)
        fs = FixedScratch(Jr, vL)
        fixed!(J, how; kw...) = deposit_fixed!(J, fs, st, how, vL; kw...)
        diff(A, B) = maximum(reldiffs(A, B))
        bound = bound_holds(st, vL)
        fullest = maximum(Array(ws.seg_stop) .- Array(ws.seg_start)) + 1
        deposit_engine!(Jr, st, Reference())
        P == 0 ? deposit_fast54!(J54, st) : foreach(copyto!, J54, Jr)     # no float atomics on duals
        fixed!(Jp, :particle)
        fixed!(Jb, :int)
        as_bin = same_bits(Jp, Jb)
        rerun = same_bits(Jb, fixed!(Jx, :int))
        split = same_bits(Jb, fixed!(Jx, :int; groups = PER_COMPONENT, workgroupsize = 5)) && same_bits(Jp, fixed!(Jx, :particle; workgroupsize = 7))
        d54, dfix = diff(J54, Jr), max(diff(Jp, Jr), diff(Jb, Jr))
        fixed!(Jb, :float)
        rerun &= same_bits(Jb, fixed!(Jx, :float))
        dfix = max(dfix, diff(Jb, Jr))
        w = copy(s.w)
        s.w .*= V(1e-24)
        deposit_engine!(Jr, st, Reference())
        dfix = max(dfix, diff(fixed!(Jx, :particle), Jr))
        copyto!(s.w, w)
        for _ in 1:3
            push_only!(st)
        end
        fixed!(Jp, :particle)
        stale = same_bits(Jp, fixed!(Jx, :int))
        dfix = max(dfix, diff(fixed!(Jx, :float), Jp))
        status = Array(s.status)
        some(drop) = copyto!(s.status, ifelse.(drop, zero(eltype(status)), status))
        odd = isodd.(eachindex(status))
        some(odd)
        fixed!(Jp, :particle)
        dead = same_bits(Jp, fixed!(Jx, :int))
        copyto!(s.status, status)
        copyto!(s.w, ifelse.(odd, zero(eltype(w)), Array(w)))
        dead &= same_bits(Jp, fixed!(Jx, :particle))
        copyto!(s.w, w)
        # the last plane's particles behind the sorted ones, their bins empty in the segments
        some(Array(s.cell[N_of(s)]) .>= cells[end] - 1)
        PMC.sort_by_cell!(s, st.grid, ws)
        fill!(s.status, PMC.ALIVE)
        fixed!(Jp, :particle)
        stale &= sorted_count(ws) < PMC.capacity(s) && same_bits(Jp, fixed!(Jx, :int; tail = true))
        dfix = max(dfix, diff(fixed!(Jx, :float; tail = true), Jp))
        permute_species!(s, randperm(MersenneTwister(1), PMC.capacity(s)))
        permuted = same_bits(Jp, fixed!(Jx, :particle))
        push!(out, (; name = "$(join(cells, '×')) cells, $(prod(ppc)) per cell, $V, $P partials, $L limb$(L == 1 ? "" : "s")", V, L, fast54 = d54, fixed = dfix,
                    bound, as_bin, rerun, split, stale, dead, permuted, fullest))
    end
    return out
end

function check()
    ok = true
    for c in check_cases()
        e = eps(c.V)
        good = c.fast54 < 100e && c.fixed < tolerance(c.V, c.L) && c.bound && c.as_bin && c.rerun && c.split && c.stale && c.dead && c.permuted
        ok &= good
        println("fixed check: $(c.name), at most $(c.fullest) in a bin: vs engine Reference fast54 $(round(c.fast54 / e; sigdigits = 3)) eps, fixed $(round(c.fixed / e; sigdigits = 3)) eps; ",
                "bound $(c.bound); bitwise: per bin $(c.as_bin), rerun $(c.rerun), other launches $(c.split), stale sort $(c.stale), dead slots $(c.dead), permuted $(c.permuted): ", good ? "ok" : "FAIL")
    end
    ok || error("fixed.jl check failed")
    return ok
end

# --- the times ----------------------------------------------------------------------------------------

const PER_COMPONENT = ((1,), (2,), (3,))
"The deposits by bins: the register sums and the components per launch."
const BIN_DEPOSITS = Dict("bin" => (:float, ((1, 2, 3),)), "bin3" => (:float, PER_COMPONENT), "binint" => (:int, ((1, 2, 3),)), "binint3" => (:int, PER_COMPONENT))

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

"Time the deposits of `names` on a state; `res` gets `<name>_ms` and, per fixed-point deposit, its difference from the first deposit."
function time_deposits!(res, st, names, be, reps, vL::Val{L}) where {L}
    J = Dict(d => newJ(st) for d in names)
    fs = any(startswith("bin"), names) || "particle" in names ? FixedScratch(first(values(J)), vL) : nothing
    fs === nothing || (res["fixed_scratch_MB"] = scratch_bytes(fs) / 1e6)
    ws = only(st.ws)
    res["reference_patch_MB"] = sizeof(ws.flux_patch) / 1e6
    for d in names
        f = d == "reference" ? () -> deposit_engine!(J[d], st, Reference()) :
            d == "fast" ? () -> deposit_engine!(J[d], st, Fast()) :
            d == "fast54" ? () -> deposit_fast54!(J[d], st) :
            d == "particle" ? () -> deposit_fixed!(J[d], fs, st, :particle, vL) :
            haskey(BIN_DEPOSITS, d) ? () -> deposit_fixed!(J[d], fs, st, BIN_DEPOSITS[d][1], vL; groups = BIN_DEPOSITS[d][2]) : error("deposit $d")
        res["$(d)_ms"] = time_ms(f, be, reps)
        println("fixed.jl: $d $(round(res["$(d)_ms"]; digits = 3)) ms"); flush(stdout)
    end
    fs === nothing || (res["bound_ms"] = time_ms(() -> fixed_forms(only(st.species), common(st).sx, vL), be, reps))
    for d in names[2:end]
        res["$(d)_vs_$(names[1])"] = reldiffs(J[d], J[names[1]])
    end
    for d in filter(d -> d == "particle" || haskey(BIN_DEPOSITS, d), names)
        again = d == "particle" ? deposit_fixed!(newJ(st), fs, st, :particle, vL) : deposit_fixed!(newJ(st), fs, st, BIN_DEPOSITS[d][1], vL; groups = BIN_DEPOSITS[d][2])
        res["$(d)_rerun_bitwise"] = same_bits(J[d], again)
    end
    return res
end

function time_fixed(backend_name, dir, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))     # its length is N
    c = parse(Int, get(kv, "cells", "128"))
    V = get(kv, "float", "32") == "64" ? Float64 : Float32
    P, L, reps, at, stale = (parse(Int, get(kv, k, d)) for (k, d) in (("partials", "0"), ("limbs", "1"), ("reps", "10"), ("at", "20"), ("stale", "0")))
    names = String.(split(get(kv, "deposits", "reference,fast,fast54,particle,bin"), ','))
    st, _ = plasma_state(map(_ -> c, ppc), ppc, at, be, V, P)
    for _ in 1:stale
        push_only!(st)
    end
    stale > 0 && (names = filter(!=("reference"), names))
    P > 0 && (names = filter(d -> !(d in ("fast", "fast54")), names))   # no float atomics on duals
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    res = Dict{String,Any}("cells" => fill(c, length(ppc)), "ppc" => collect(ppc), "float" => string(V), "partials" => P, "limbs" => L,
                           "particles" => alive_count(only(st.species)), "at" => at, "stale" => stale, "reps" => reps, "gpu" => gpu)
    time_deposits!(res, st, names, be, reps, Val(L))
    if stale == 0
        res["sort_ms"] = time_ms(() -> PMC.sort_by_cell!(only(st.species), st.grid, only(st.ws)), be, reps)
    end
    mkpath(dir)
    open(io -> TOML.print(io, res), joinpath(dir, "result.toml"), "w")
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => basename(normpath(dir)),
        "generator" => "scripts/fast3d/fixed.jl", "args" => join(PROGRAM_ARGS_FIXED, ' '), "backend" => backend_name, "gpu" => gpu,
        "float" => string(V), "outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(dir, "result.toml")))))
    foreach(k -> println("fixed.jl: ", k, " = ", res[k]), sort(collect(keys(res))))
    return res
end

# --- the whole step of the trapped 3D case ---------------------------------------------------------------

# The module sorts a species at every window shift. With `SORT_AT_SHIFT[] == false` the prototype's
# step leaves that sort out too: the shift's retired slots stay empty until the periodic sort.
const SORT_AT_SHIFT = Ref(true)
if CMD_FIXED == "trapped"
    @eval using Wakefields: TRAPPED_3D_CASE, budget3, trapped3d_capacity, trapped3d_start, trapped_energy3, trapped_energy, trapped_problem, trapped_point, start_of, TCASE
    @eval function PME.sort_after_shift!(st::EMState, s, ws)
        SORT_AT_SHIFT[] && PMC.sort_by_cell!(s, st.grid, ws)
        return nothing
    end
end

"`reference`: the module's step. `<how>-sort<K>`, `<how>-shift`: the step below, `how` one of fast (the engine's `Fast()` deposit), fast54, particle, bin, bin3, sorted every K steps or at the window's shifts only."
function parse_step(v)
    v == "reference" && return (; name = v, how = :reference, groups = ((1, 2, 3),), every = 0)
    m = match(r"^(fast54|fast|particle|bin3|bin)-(?:sort(\d+)|shift)$", v)
    m === nothing && error("step $v")
    how = startswith(m[1], "bin") ? :float : Symbol(m[1])
    return (; name = String(v), how, groups = m[1] == "bin3" ? PER_COMPONENT : ((1, 2, 3),), every = m[2] === nothing ? 0 : parse(Int, m[2]))
end

"The module's `step!` (Reference mode) without its sorts and with the deposit of `v`; `times` as `variant_step!`'s."
function fixed_step!(st, p, k, v, fs, vL; times = nothing)
    (; numerics, grid, fields, dt) = st
    be = get_backend(st.ρ)
    n, g = Int32.(grid.n), Int32(PMC.guards(grid))
    dt_dx = map(h -> dt / h, grid.dx)
    window = PME.window_frame(st)
    ss, wss = PME.deposited_species(st), PME.deposited_workspaces(st)
    st.fresh[] = false
    SORT_AT_SHIFT[] = v.every == 0
    phase!(times, :push, be) do
        PME.sharpen_gather!(st)
        PME.ionize!(PME.ionization_frame(st), st, p, k)
    end
    v.every > 0 && (k - 1) % v.every == 0 && phase!(() -> foreach((s, ws) -> PMC.sort_by_cell!(s, grid, ws), ss, wss), times, :sort, be)
    phase!(times, :push, be) do
        pf = PME.particle_fields(st)
        for s in ss
            PME.push_kernel!(be)(s, pf, numerics.pusher, PME.read_shape(numerics), g, s.q / s.m * dt / 2, dt_dx, n; ndrange = PMC.capacity(s))
        end
        PME.retire_x!(window, st)
    end
    phase!(times, :deposit, be) do
        J = (fields.Jx, fields.Jy, fields.Jz)
        zeroJ!(J)
        if v.how === :fast
            foreach((s, ws) -> deposit_flux!(Fast(), J..., s, numerics.shape, PME.rho_stagger(Val(ndims(st))), grid, ws; dt, PME.transverse_currents(Val(ndims(st)))...), ss, wss)
        elseif v.how === :fast54
            foreach((s, ws) -> add_species!(J, s, ws, st, :particle), ss, wss)
        else
            forms = fixed_forms(ss, map(h -> h / dt, PMC.cellsize(grid)), vL)
            foreach(q -> foreach(a -> fill!(a, Int64(0)), q), fs.q)
            sums = map((q, f, a) -> FixedSum(q, f, size(a)), fs.q, forms, J)
            foreach((s, ws) -> add_species!(sums, s, ws, st, v.how; v.groups, tail = true), ss, wss)
            foreach((a, q, f) -> to_field_kernel!(be)(a, q, f; ndrange = length(a)), J, fs.q, forms)
        end
        for a in J
            PME.zero_x_edges!(window, a)
            PMC.fold_guards!(a, grid)
        end
        PME.filter_current!(numerics.filter, fields, grid, st.ρ; edges = window)
    end
    phase!(times, :fields, be) do
        PME.retire_open!(PME.open_absorbers(st), st)
        PME.solve_fields!(numerics.solver, fields, grid, dt, st.modifiers, p, k)
    end
    phase!(() -> PME.advance_window!(window, st, p, k), times, :window, be)
    return st
end

"""
The trapped 3D case (WP-084; `ppl` cells per λ₀, `rows` transverse cells), or with `axes=2` the 2D
one (WP-065; `ny` its transverse refinement), run to the end once per step variant: the split of
`split` synchronized steps from step `at` on, ms per step over the rest of the run after them, the
objective J with its partials, and with `partials=4` duals of the four free parameters. `at` must
lie behind the first shift of the window, so that every kernel has compiled before the clock
starts. Keys (defaults): steps=reference,particle-sort4,bin-sort4 axes=3 partials=0 float=32
ppl=16 rows=128 ny=1 t_end=300 at=600 split=20. Float64 takes two limbs.
"""
function trapped(backend_name, dir, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    P = parse(Int, get(kv, "partials", "0"))
    ppl, rows, at, nsplit, N, ny = (parse(Int, get(kv, k, d)) for (k, d) in (("ppl", "16"), ("rows", "128"), ("at", "600"), ("split", "20"), ("axes", "3"), ("ny", "1")))
    V = get(kv, "float", "32") == "64" ? Float64 : Float32
    vL = Val(V === Float64 ? 2 : 1)
    t_end = parse(Float64, get(kv, "t_end", "300"))
    θ0 = [TCASE.x0[i] for i in TCASE.free]
    θ = P == 0 ? V.(θ0) : [Dual{FixedTag}(V(θ0[j]), ntuple(i -> V(i == j), P)...) for j in eachindex(θ0)]
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    res = Dict{String,Any}("ppl" => ppl, "rows" => rows, "axes" => N, "ny" => ny, "float" => string(V), "partials" => P, "gpu" => gpu, "at" => at, "split" => nsplit)
    mkpath(dir)
    for v in parse_step.(split(get(kv, "steps", "reference,particle-sort4,bin-sort4"), ','))
        SORT_AT_SHIFT[] = true
        start() = N == 3 ? trapped3d_start(θ; backend = be, ppl, rows, capacity = trapped3d_capacity(ppl), t_end, energy = V(budget3()), float = V) :
                  start_of(trapped_problem(trapped_point(θ)...; ppl, ny, t_end, float = V); ppl, ny, backend = be)
        st, p, prob = start()
        nsteps = prob.nsteps
        fs = v.how in (:reference, :fast, :fast54) ? nothing : FixedScratch((st.fields.Jx, st.fields.Jy, st.fields.Jz), vL)
        one!(k; times = nothing) = v.how === :reference ? (times === nothing ? step!(st, p, k; observer = nothing) : reference_split!(st, p, k, times)) :
                                   fixed_step!(st, p, k, v, fs, vL; times)
        for k in 1:(at - 1)
            one!(k)
        end
        sync(be)
        times = Dict(ph => 0.0 for ph in (:sort, :push, :deposit, :fields, :window))
        for k in at:(at + nsplit - 1)
            one!(k; times)
        end
        sync(be)
        t2 = time_ns()
        for k in (at + nsplit):nsteps
            one!(k)
        end
        sync(be)
        t3 = time_ns()
        SORT_AT_SHIFT[] = true
        J = N == 3 ? trapped_energy3(st) : trapped_energy(st)
        r = Dict{String,Any}("ms_per_step" => (t3 - t2) / 1e6 / (nsteps - at - nsplit + 1), "J" => collect(Float64, scalars(J)),
                             "alive" => [count(==(PMC.ALIVE), Array(s.status)) for s in PME.deposited_species(st)], "capacity" => [PMC.capacity(s) for s in PME.deposited_species(st)],
                             "births_delayed" => PME.ionization_lost(st),       # births that found no free slot (a long sort period fills the buffer)
                             "patch_MB" => sum(ws -> sizeof(ws.flux_patch) / 1e6, PME.deposited_workspaces(st)),
                             "scratch_MB" => fs === nothing ? 0.0 : scratch_bytes(fs) / 1e6,
                             "split_ms" => Dict(String(ph) => 1e3 * t / nsplit for (ph, t) in times), "steps" => nsteps)
        res[v.name] = r
        println("fixed.jl trapped: $(v.name): $(round(r["ms_per_step"]; digits = 3)) ms per step, split ",
                join(("$ph $(round(x; digits = 2))" for (ph, x) in r["split_ms"]), ", "), ", J ", r["J"], ", alive ", r["alive"])
        flush(stdout)
        open(io -> TOML.print(io, res), joinpath(dir, "result.toml"), "w")
        st = p = fs = nothing
        release(be)
    end
    write_manifest(dir; root = REPO, extra = Dict{String,Any}("run_id" => basename(normpath(dir)), "generator" => "scripts/fast3d/fixed.jl",
        "args" => join(PROGRAM_ARGS_FIXED, ' '), "backend" => backend_name, "gpu" => gpu, "float" => P == 0 ? string(V) : "Dual{$V,$P}",
        "outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(dir, "result.toml")))))
    return res
end

"The module's step with its phases timed: `step!`'s calls in its order."
function reference_split!(st, p, k, times)
    (; numerics, grid, fields, dt) = st
    be = get_backend(st.ρ)
    n, g = Int32.(grid.n), Int32(PMC.guards(grid))
    dt_dx = map(h -> dt / h, grid.dx)
    window = PME.window_frame(st)
    ss, wss = PME.deposited_species(st), PME.deposited_workspaces(st)
    st.fresh[] = false
    phase!(times, :push, be) do
        PME.sharpen_gather!(st)
        PME.ionize!(PME.ionization_frame(st), st, p, k)
        pf = PME.particle_fields(st)
        for s in ss
            PME.push_kernel!(be)(s, pf, numerics.pusher, PME.read_shape(numerics), g, s.q / s.m * dt / 2, dt_dx, n; ndrange = PMC.capacity(s))
        end
        PME.retire_x!(window, st)
    end
    phase!(() -> foreach((s, ws) -> PMC.sort_by_cell!(s, grid, ws), ss, wss), times, :sort, be)
    phase!(times, :deposit, be) do
        J = (fields.Jx, fields.Jy, fields.Jz)
        zeroJ!(J)
        foreach((s, ws) -> deposit_flux!(Reference(), J..., s, numerics.shape, PME.rho_stagger(Val(ndims(st))), grid, ws; dt, PME.transverse_currents(Val(ndims(st)))...), ss, wss)
        for a in J
            PME.zero_x_edges!(window, a)
            PMC.fold_guards!(a, grid)
        end
        PME.filter_current!(numerics.filter, fields, grid, st.ρ; edges = window)
    end
    phase!(times, :fields, be) do
        PME.retire_open!(PME.open_absorbers(st), st)
        PME.solve_fields!(numerics.solver, fields, grid, dt, st.modifiers, p, k)
    end
    phase!(() -> PME.advance_window!(window, st, p, k), times, :window, be)
    return st
end

"The type of a run: `Float32`, `Dual{Float32,4}`."
run_type(r) = r["partials"] == 0 ? r["float"] : "Dual{$(r["float"]),$(r["partials"])}"

"One row per run directory of `time`, then one per step variant of each run directory of `trapped`."
function fixed_table(dirs)
    trapped_runs = filter(d -> haskey(TOML.parsefile(joinpath(d, "result.toml")), "ppl"), dirs)
    deposits_table(setdiff(dirs, trapped_runs))
    isempty(trapped_runs) || println()
    trapped_table(trapped_runs)
    return nothing
end

function trapped_table(dirs)
    isempty(dirs) && return nothing
    phases = ("push", "sort", "window", "deposit", "fields")
    println("| case | type | step | ", join(phases, " | "), " | sum | times faster | run, ms per step | J, rel. to reference | births delayed |")
    println("|", repeat("---|", 8 + length(phases)))
    ms(x) = string(round(x; digits = 2))
    total(v) = sum(v["split_ms"][ph] for ph in phases)
    for d in dirs
        r = TOML.parsefile(joinpath(d, "result.toml"))
        steps = sort!(filter(k -> r[k] isa Dict, collect(keys(r))); by = k -> (k != "reference", total(r[k])))
        for k in steps
            v = r[k]
            ref = get(r, "reference", nothing)
            speed = ref === nothing ? "" : string(round(total(ref) / total(v); digits = 1))
            # the largest relative difference over J and its partials
            dJ = ref === nothing || k == "reference" ? "" : string(round(maximum(abs.(v["J"] .- ref["J"]) ./ abs.(ref["J"])); sigdigits = 2))
            println("| $(r["axes"])D | $(run_type(r)) | $k | ", join((ms(v["split_ms"][ph]) for ph in phases), " | "), " | $(ms(total(v))) | $speed | ",
                    "$(ms(v["ms_per_step"])) | $dJ | $(v["births_delayed"]) |")
        end
    end
    return nothing
end

function deposits_table(dirs)
    isempty(dirs) && return nothing
    runs = [TOML.parsefile(joinpath(d, "result.toml")) for d in dirs]
    # the columns that at least one of the runs has
    ds = filter(k -> any(r -> haskey(r, "$(k)_ms"), runs), ["reference", "fast", "fast54", "particle", "bin", "bin3", "binint", "binint3"])
    println("| cells | type | per cell | stale steps | sort ms | ", join(ds, " ms | "), " ms | reruns bitwise |")
    println("|", repeat("---|", 6 + length(ds)))
    for r in runs
        ms(k) = haskey(r, k) ? string(round(r[k]; digits = 2)) : ""
        println("| $(length(r["ppc"]))D | $(run_type(r)) | $(prod(r["ppc"])) | $(r["stale"]) | $(ms("sort_ms")) | ", join(map(k -> ms("$(k)_ms"), ds), " | "), " | $(all(k -> !endswith(k, "_rerun_bitwise") || r[k], keys(r))) |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if CMD_FIXED == "check"
        check()
    elseif CMD_FIXED == "time"
        time_fixed(PROGRAM_ARGS_FIXED[2], PROGRAM_ARGS_FIXED[3], parse_kv(PROGRAM_ARGS_FIXED[4:end]))
    elseif CMD_FIXED == "trapped"
        trapped(PROGRAM_ARGS_FIXED[2], PROGRAM_ARGS_FIXED[3], parse_kv(PROGRAM_ARGS_FIXED[4:end]))
    elseif CMD_FIXED == "table"
        fixed_table(PROGRAM_ARGS_FIXED[2:end])
    else
        error("fixed.jl: check, time, trapped or table")
    end
end
