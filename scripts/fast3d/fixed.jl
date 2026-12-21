# A prototype of a deterministic flux deposit at N = 3 without patches: the particles' values are
# added to the nodes as 64-bit integers (fixed point) with relaxed atomics. Integer addition is
# associative, so the sums are the same bits in any order: across reruns, thread counts, launch
# shapes and particle orders. The engine's Reference() gets its bits from a full sort of every step
# and per-bin patches in memory instead (`flux_reference.jl`).
#
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl check                       # CPU: against the engine's Reference, bits across orders
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl time <cpu|cuda> <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/fixed.jl table <run dir>...          # one row per run and deposit
#
# Fixed point. A value x becomes round(x·2^e), an Int64. The exponent comes from a bound on the
# values: with b ≥ |x| for every value of every particle and `cap` particle slots, no node's sum
# exceeds cap·b, so 2^e = 2^62/(cap·b), rounded down to a power of two, cannot overflow, whatever
# the particles do. At 2^23 slots a value is then resolved to 2^-39 of the largest one, against the
# 2^-24 of a Float32's own rounding. The bound is one device reduction per deposit: 2·|q·w|·Δx/Δt for the value, and for each partial of a Dual the same with the partials of the
# weight and of the two offsets (`Bound`). A Float64 does not fit one Int64 at its own precision:
# `limbs = 2` adds the rounding remainder into a second one.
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
#   its own values. The same bits as `particle`, for any order of the particles.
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
if CMD_FIXED == "time" && length(PROGRAM_ARGS_FIXED) >= 2 && PROGRAM_ARGS_FIXED[2] == "cuda"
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
# The second limb's unit is 2^-39 of the first's: the remainder is at most half a unit, so 2^23
# particles stay below 2^61.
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

"A bound of the values of a particle's flux per unit Δx/Δt, one per scalar: `tangents` as the header says."
struct Bound{Q}
    q::Q
end
@inline function (b::Bound)(w, status, δ::Vararg{Any,6})
    k = scalars(b.q * w)
    a = 2 * abs(k[1])
    slopes = map((x...) -> +(map(abs, x)...), map(x -> Base.tail(scalars(x)), δ)...)
    t = (a, map((dk, dδ) -> 2 * abs(dk) + a * dδ, Base.tail(k), slopes)...)
    return status == PMC.ALIVE ? t : map(zero, t)
end
@inline tuple_max(a::Tuple, b::Tuple) = map(max, a, b)

"The fixed-point form per component for the species as it is: one device reduction."
function fixed_forms(s, sx, ::Val{L}) where {L}
    T = eltype(s.w)
    z = ntuple(_ -> zero(scalartype(T)), Val(nscalars(T)))
    b = mapreduce(Bound(s.q), tuple_max, s.w, s.status, s.offset..., PMC.old_offsets(s)...; init = z)
    h = ceil(Int, log2(PMC.capacity(s)))
    all(isfinite, b) || error("a non-finite weight, offset or partial")
    return map(sx) do x
        scale = map(b) do bk
            m = bk * scalartype(T)(ForwardDiff.value(x))
            iszero(m) ? one(m) : oftype(m, exp2(62 - h - (exponent(m) + 1)))
        end
        Fixed{L}(scale)
    end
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
@inline function add_component!(J, vC::Val, s, i, ax, b, sx, full::NTuple{3,Bool})
    kind = PMC.flux_kind(vC, Val(3))
    parts = PMC.flux_parts(kind, s, i, ax, sx, PMC.NoQuantity(), Val(false))
    PMC.atomic_add_block!(J, PMC.flux_values(kind, parts), b, Val(PMC.flux_dims(kind, parts)), full, Val((1, 2, 3)))
    return nothing
end

@kernel function particle_kernel!(J, s, shape, st, n, g::Int32, sx)
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
        full = PMC.particle_full(s, i, shape, st, n)
        b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(3)), ax)
        add_component!(J[1], Val(1), s, i, ax, b, sx, full)
        add_component!(J[2], Val(2), s, i, ax, b, sx, full)
        add_component!(J[3], Val(3), s, i, ax, b, sx, full)
    end
end

# --- one work item per bin ---------------------------------------------------------------------------

# One axis of a particle whose old and new stencils are the same P + 1 nodes: their old and new weights.
@inline function core_axis(shape, stg, δ, δ0)
    f, w1 = PMC.shape_weights(shape, stg, δ)
    _, w0 = PMC.shape_weights(shape, stg, δ0)
    return (f, w0, w1)
end
@inline function core_axes(s, i, shape, st)
    _, δ0 = PMC.old_position(s, i)
    return map((stg, a, b) -> core_axis(shape, stg, a, b), st, PMC.particle_offset(s, i, Val(3)), δ0)
end

# The register sums of the components `CS` (18 nodes each at order 2): of the fixed-point values
# (`Val(:int)`, any order of the bin's particles gives the same bits) or of the values themselves
# in slot order (`Val(:float)`, one conversion per node and bin instead of one per particle; the
# same bits for the same slot order, which no launch shape or thread count changes).
@generated add_int_tuples(a::NTuple{M,Int64}, b::NTuple{M,Int64}) where {M} = :($(Expr(:meta, :inline)); ($((:(a[$m] + b[$m]) for m in 1:M)...),))
@generated function core_zeros(::J, ::Type{T}, ::Val{A}, ::Val{CS}, ::Val{K}) where {J<:Tuple,T,A,CS,K}
    z = A === :int ? Expr(:tuple, (Int64(0) for _ in 1:fieldcount(fieldtype(fieldtype(J, 1), :q)))...) : :(zero(T))
    nodes = Expr(:tuple, (z for _ in 1:K)...)
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, (nodes for _ in CS)...))
end
@generated function core_add(acc, J, s, i, ax, sx, ::Val{A}, ::Val{CS}) where {A,CS}
    ex = Expr(:block, Expr(:meta, :inline))
    out = Expr(:tuple)
    for (j, C) in enumerate(CS)
        K = fieldcount(fieldtype(acc, j))
        kind = PMC.Along{C}()
        v, a, f = Symbol(:v, C), Symbol(:a, C), Symbol(:f, C)
        push!(ex.args, :($v = PMC.flux_values($kind, PMC.flux_parts($kind, s, i, ax, sx, PMC.NoQuantity(), Val(false)))), :($a = acc[$j]), :($f = J[$C].f))
        push!(out.args, Expr(:tuple, (A === :int ? :(add_int_tuples($a[$k], $f($v[$k]))) : :($a[$k] + $v[$k]) for k in 1:K)...))
    end
    push!(ex.args, out)
    return ex
end
@generated function core_store!(J, acc, b::NTuple{3,Int}, ::Val{CS}, ::Val{P}) where {CS,P}
    adds = Expr[]
    for (j, C) in enumerate(CS), (k, m) in enumerate(CartesianIndices(ntuple(d -> d == C ? P : P + 1, 3)))
        push!(adds, :(store_sum!(J[$C], acc[$j][$k], (b[1] + $(m[1] - 1), b[2] + $(m[2] - 1), b[3] + $(m[3] - 1)))))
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
@generated function add_components!(J, s, i, ax, b, sx, full, ::Val{CS}) where {CS}
    return quote
        $(Expr(:meta, :inline))
        $((:(add_component!(J[$C], Val($C), s, i, ax, b, sx, full)) for C in CS)...)
        return nothing
    end
end

# The particles of a bin in chunks of 32: first the ones inside the bin's 3³ nodes into registers,
# the others remembered in a mask; then one add per node; then the others one by one. The second
# loop keeps a GPU warp from walking the long path in every iteration because of one lane.
@kernel function bin_kernel!(J, s, @Const(seg_start), @Const(seg_stop), shape::PMC.Shape{P}, st, bins, n, nb, g::Int32, lo, sx, vA, vCS, vK) where {P}
    L = Int32(@index(Global, Linear))
    T = eltype(s.w)
    @inbounds i0, i1 = seg_start[L], seg_stop[L]
    while i0 <= i1
        acc = core_zeros(J, T, vA, vCS, vK)
        hit = false
        others = UInt32(0)
        @inbounds for k in Int32(0):min(Int32(31), i1 - i0)
            i = i0 + k
            if s.status[i] == PMC.ALIVE
                full = PMC.particle_full(s, i, shape, st, n)
                if !(full[1] | full[2] | full[3]) && PMC.linear_cell(PMC.particle_bin(bins, s, i, nb), nb) == L
                    acc = core_add(acc, J, s, i, core_axes(s, i, shape, st), sx, vA, vCS)
                    hit = true
                else
                    others |= UInt32(1) << k
                end
            end
        end
        if hit
            z = L - Int32(1)
            b1 = z % nb[1]
            z = z ÷ nb[1]
            B = (b1, z % nb[2], z ÷ nb[2])
            core_store!(J, acc, map((b, l) -> Int(b + Int32(1) + l + g), B, lo), vCS, Val(P))
        end
        @inbounds while others != UInt32(0)
            i = i0 + Int32(trailing_zeros(others))
            others &= others - UInt32(1)
            full = PMC.particle_full(s, i, shape, st, n)
            ax = PMC.particle_axes(PMC.ParticleFrame(), s, i, shape, st, n)
            b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(3)), ax)
            add_components!(J, s, i, ax, b, sx, full, vCS)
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

common(st) = (; s = only(st.species), shape = st.numerics.shape, stg = PME.rho_stagger(Val(3)), n = Int32.(st.grid.n), g = Int32(PMC.guards(st.grid)),
              sx = map(h -> h / st.dt, PMC.cellsize(st.grid)))

"""
`J` from zero, folded, by fixed-point sums: `how` is `:particle`, `:int` or `:float` (`bin_kernel!`
with those register sums), `groups` the components per launch of the last two. The guards are folded on the integers, so that a value counts the same
whether it lands in a guard or in its periodic image.
"""
function deposit_fixed!(J, fs::FixedScratch, st, how, vL::Val; groups = ((1, 2, 3),))
    (; s, shape, stg, n, g, sx) = common(st)
    be = get_backend(s)
    forms = fixed_forms(s, sx, vL)
    foreach(q -> foreach(a -> fill!(a, Int64(0)), q), fs.q)
    sums = map((q, f, a) -> FixedSum(q, f, size(a)), fs.q, forms, J)
    if how === :particle
        particle_kernel!(be)(sums, s, shape, stg, n, g, sx; ndrange = PMC.capacity(s))
    else
        ws = only(st.ws)
        nb = Int32.(PMC.nbins(ws.bins, st.grid.n))
        lo = ntuple(d -> PMC.deposit_reach(ws.bins, shape, stg[d], d)[1], 3)
        P = PMC.order(shape)
        for G in groups
            bin_kernel!(be)(sums, s, ws.seg_start, ws.seg_stop, shape, stg, ws.bins, n, nb, g, lo, sx, Val(how), Val(G), Val(P * (P + 1)^2);
                            ndrange = prod(nb))
        end
    end
    foreach(q -> foreach(a -> PMC.fold_guards!(a, st.grid), q), fs.q)
    zeroJ!(J)
    foreach((a, q, f) -> to_field_kernel!(be)(a, q, f; ndrange = length(a)), J, fs.q, forms)
    return J
end

function deposit_fast54!(J, st)
    (; s, shape, stg, n, g, sx) = common(st)
    zeroJ!(J)
    particle_kernel!(get_backend(s))(J, s, shape, stg, n, g, sx; ndrange = PMC.capacity(s))
    foreach(a -> PMC.fold_guards!(a, st.grid), J)
    return J
end

function deposit_engine!(J, st, mode)
    zeroJ!(J)
    deposit_flux!(mode, J..., only(st.species), st.numerics.shape, PME.rho_stagger(Val(3)), st.grid, only(st.ws); dt = st.dt)
    foreach(a -> PMC.fold_guards!(a, st.grid), J)
    return J
end

zeroJ!(J) = foreach(x -> fill!(x, zero(eltype(x))), J)
newJ(st) = map(similar, (st.fields.Jx, st.fields.Jy, st.fields.Jz))

# --- the states ----------------------------------------------------------------------------------------

struct FixedTag end
"`fast3d.jl`'s uniform plasma, with `P` partials: of the density, the thermal speed and further sums of the two (synthetic directions)."
function plasma_state(cells, ppc, at, be, ::Type{V}, P) where {V}
    T = P == 0 ? V : Dual{FixedTag,V,P}
    seed(x, j) = P == 0 ? V(x) : Dual{FixedTag}(V(x), ntuple(k -> V(k == j ? 1 : k > 2 ? 1 / k : 0), P)...)
    dx = 2π / 32
    dt = 0.95 / sqrt(3 / dx^2)
    v = seed(0.05, 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), seed(0.072, 1), zero(T), (1, 0, 0), ppc, (zero(T), zero(T), zero(T)), (v, v, v), 1)
    prob = EMProblem("fixed-$(join(cells, 'x'))", ntuple(k -> T(cells[k] * dx), 3), cells, T(dt), at + 1, (e,), 1, (1, 0, 0))
    st = EMState(prob, numerics(parse_variant("reference")); record = (), backend = be)
    p = params(prob)
    initialize!(st, p)
    for k in 1:at
        variant_step!(st, p, k, parse_variant("reference"))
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

"""
    check_cases() -> Vector of named tuples

On small states on the CPU: the differences of `fast54` and the fixed-point sums from the engine's
`Reference()` (largest over value and partials, relative; `eps` of the element type), and whether
the fixed-point sums have the same bits per particle and per bin, on a rerun, with the components
in three launches, after a random permutation of the particle slots, and with particles that left
their bins since the sort.
"""
function check_cases()
    out = NamedTuple[]
    for (cells, ppc, V, P, L) in (((12, 10, 9), (2, 2, 2), Float32, 0, 1), ((12, 10, 9), (1, 1, 1), Float64, 0, 1), ((12, 10, 9), (2, 1, 1), Float64, 0, 2),
                                  ((10, 9, 8), (2, 1, 1), Float32, 4, 1))
        st, _ = plasma_state(cells, ppc, 4, CPU(), V, P)
        s = only(st.species)
        Jr, J54, Jp, Jb, Jx = ntuple(_ -> newJ(st), 5)
        fs = FixedScratch(Jr, Val(L))
        deposit_engine!(Jr, st, Reference())
        P == 0 ? deposit_fast54!(J54, st) : foreach(copyto!, J54, Jr)     # no float atomics on duals
        deposit_fixed!(Jp, fs, st, :particle, Val(L))
        deposit_fixed!(Jb, fs, st, :int, Val(L))
        as_bin = same_bits(Jp, Jb)
        rerun = same_bits(Jb, deposit_fixed!(Jx, fs, st, :int, Val(L)))
        split = same_bits(Jb, deposit_fixed!(Jx, fs, st, :int, Val(L); groups = ((1,), (2,), (3,))))
        deposit_fixed!(Jb, fs, st, :float, Val(L))
        d54, dfix = maximum(reldiffs(J54, Jr)), max(maximum(reldiffs(Jp, Jr)), maximum(reldiffs(Jb, Jr)))
        rerun &= same_bits(Jb, deposit_fixed!(Jx, fs, st, :float, Val(L)))
        for _ in 1:3
            push_only!(st)
        end
        deposit_fixed!(Jp, fs, st, :particle, Val(L))
        stale = same_bits(Jp, deposit_fixed!(Jx, fs, st, :int, Val(L)))
        permute_species!(s, randperm(MersenneTwister(1), PMC.capacity(s)))
        permuted = same_bits(Jp, deposit_fixed!(Jx, fs, st, :particle, Val(L)))
        push!(out, (; name = "$(join(cells, '×')) cells, $(prod(ppc)) per cell, $V, $P partials, $L limb$(L == 1 ? "" : "s")", V, fast54 = d54, fixed = dfix,
                    as_bin, rerun, split, stale, permuted))
    end
    return out
end

function check()
    ok = true
    for c in check_cases()
        e = eps(c.V)
        good = c.fast54 < 100e && c.fixed < max(100e, 1e-10) && c.as_bin && c.rerun && c.split && c.stale && c.permuted
        ok &= good
        println("fixed check: $(c.name): vs engine Reference fast54 $(round(c.fast54 / e; sigdigits = 3)) eps, fixed $(round(c.fixed / e; sigdigits = 3)) eps; ",
                "bitwise: per bin $(c.as_bin), rerun $(c.rerun), three launches $(c.split), stale sort $(c.stale), permuted $(c.permuted): ", good ? "ok" : "FAIL")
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
    c = parse(Int, get(kv, "cells", "128"))
    ppc = Tuple(parse.(Int, split(get(kv, "ppc", "2x2x2"), 'x')))
    V = get(kv, "float", "32") == "64" ? Float64 : Float32
    P, L, reps, at, stale = (parse(Int, get(kv, k, d)) for (k, d) in (("partials", "0"), ("limbs", "1"), ("reps", "10"), ("at", "20"), ("stale", "0")))
    names = String.(split(get(kv, "deposits", "reference,fast,fast54,particle,bin"), ','))
    st, _ = plasma_state((c, c, c), ppc, at, be, V, P)
    for _ in 1:stale
        push_only!(st)
    end
    stale > 0 && (names = filter(!=("reference"), names))
    P > 0 && (names = filter(d -> !(d in ("fast", "fast54")), names))   # no float atomics on duals
    gpu = be isa CPU ? "none" : string(CUDACore.name(CUDACore.device()))
    res = Dict{String,Any}("cells" => [c, c, c], "ppc" => collect(ppc), "float" => string(V), "partials" => P, "limbs" => L,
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

"One row per run directory of `time`."
function fixed_table(dirs)
    ds = ("reference", "fast", "fast54", "particle", "bin", "bin3", "binint", "binint3")
    println("| type | per cell | stale steps | sort ms | ", join(ds, " ms | "), " ms | reruns bitwise |")
    println("|", repeat("---|", 5 + length(ds)))
    for d in dirs
        r = TOML.parsefile(joinpath(d, "result.toml"))
        ms(k) = haskey(r, k) ? string(round(r[k]; digits = 2)) : ""
        t = r["partials"] == 0 ? r["float"] : "Dual{$(r["float"]),$(r["partials"])}"
        println("| $t | $(prod(r["ppc"])) | $(r["stale"]) | $(ms("sort_ms")) | ", join(map(k -> ms("$(k)_ms"), ds), " | "), " | $(all(k -> !endswith(k, "_rerun_bitwise") || r[k], keys(r))) |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if CMD_FIXED == "check"
        check()
    elseif CMD_FIXED == "time"
        time_fixed(PROGRAM_ARGS_FIXED[2], PROGRAM_ARGS_FIXED[3], parse_kv(PROGRAM_ARGS_FIXED[4:end]))
    elseif CMD_FIXED == "table"
        fixed_table(PROGRAM_ARGS_FIXED[2:end])
    else
        error("fixed.jl: check, time or table")
    end
end
