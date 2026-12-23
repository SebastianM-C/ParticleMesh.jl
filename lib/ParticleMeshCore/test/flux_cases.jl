# The computations of the flux tests (T-110 to T-117), shared by flux.jl and by
# the digest driver (scripts/digest/digest.jl). Needs setup.jl,
# helpers.jl, digest.jl and engine_cases.jl.

"q·w·u_z, the second transverse quantity of the flux tests (`ChargeUy` is in engine_cases.jl)."
struct ChargeUz end
@inline (::ChargeUz)(s, i) = s.q * s.w[i] * s.u[3][i]

"The engine's placeholder for the quantity of a component along a resolved axis."
const NQ = ParticleMeshCore.NoQuantity()
"The quantities of the three components in the 1D flux tests, as `ParticleMeshCore.flux_stencil` takes them."
const Q1 = (NQ, ChargeUy(), ChargeUz())

"Store the current position of every slot as the old one, as a module does before its push."
function store_old!(s)
    foreach(copyto!, old_cells(s), s.cell)
    foreach(copyto!, old_offsets(s), s.offset)
    return s
end

"""
    moved_species(T, grid, np; seed, maxstep = 9/10, dead = ())

`test_species` with the old-position extras of `flux_extras(T, 1)` and `u_y`, `u_z` in [-1, 1): the old position is
stored, then every alive particle moves by a displacement in `(-maxstep, maxstep)` cells (a
`Dual` displacement for `Dual` types) through the engine's `advance`, so many particles cross a
cell face and those in the first and last cell cross the periodic seam; `maxstep = 0` leaves
every particle at rest. `dead` slots are freed before the move.
"""
function moved_species(::Type{T}, grid, np; seed, maxstep = 9 / 10, dead = ()) where {T}
    s = test_species(T, grid, np; seed, extras = flux_extras(T, 1))
    n = Int32(ncells(grid))
    state = UInt64(seed) * 0x9e3779b97f4a7c15 + 0x2545f4914f6cdd1d
    nextu() = (state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state >> 11) / 2.0^53)
    for i in 1:np
        s.u[2][i] = seeded(T, cos(1.7i + seed))
        s.u[3][i] = seeded(T, sin(0.9i + seed))
    end
    for i in dead
        s.status[i] = ParticleMeshCore.FREE
    end
    store_old!(s)
    maxstep == 0 && return s                    # at rest: no displacement, not even in the partials
    for i in 1:np
        Δ = seeded(T, maxstep * (2nextu() - 1))
        c, δ = ParticleMeshCore.advance(s.cell[1][i], s.offset[1][i], Δ, n)
        s.cell[1][i] = c
        s.offset[1][i] = δ
    end
    return s
end

"A copy of `s` without extras whose positions are the old ones (for depositing ρ_old)."
function at_old_positions(s::Species{N}) where {N}
    T = eltype(s)
    o = Species(backend, T, capacity(s); q = s.q, m = s.m, N)
    foreach(copyto!, o.cell, old_cells(s))
    foreach(copyto!, o.offset, old_offsets(s))
    foreach(copyto!, o.u, s.u)
    copyto!(o.w, s.w)
    copyto!(o.status, s.status)
    copyto!(o.count, s.count)
    return o
end

"ρ of `s` in `mode` on `grid` and the backend `be`, sorting a private copy's workspace first when the mode needs it; guards not folded."
function charge(mode, s, shape, stagger, grid; be = CPU())
    T = eltype(s)
    ws = Workspace(s, grid)
    effective_mode(mode, T) isa Reference && on(be, sort_by_cell!, s, grid, ws)
    return on(be, deposit!, mode, field(backend, T, grid), s, shape, stagger, grid, ws)
end

"""
    continuity_case(T, mode, shape, stagger; n, np, seed, dt, sort_between, workgroupsize, be)

One step of `moved_species` on `n` cells: ρ at the old positions, then, after a sort when the
mode needs it or `sort_between` asks for it, ρ at the new positions and the flux. Returns the
unfolded fields and the grid, as host arrays; the engine calls run on `be`.
"""
function continuity_case(::Type{T}, mode, shape, stagger; n = 10, np = 400, seed = 3, dt = basetype(T)(1 // 4),
                         sort_between = true, workgroupsize = nothing, dead = (40, 41, 300), be = CPU(), bins = CellBins(),
                         maxstep = 9 / 10) where {T}
    grid = PeriodicGrid(n, basetype(T)(1 // 2), flux_guard_width(shape, stagger))
    s = moved_species(T, grid, np; seed, dead, maxstep)
    ρold = charge(Reference(), at_old_positions(s), shape, stagger, grid; be)
    ws = Workspace(s, grid; bins, flux = true)
    (sort_between || effective_mode(mode, T) isa Reference) && on(be, sort_by_cell!, s, grid, ws; workgroupsize)
    ρnew = on(be, deposit!, mode, field(backend, T, grid), s, shape, stagger, grid, ws)
    Jx, Jy, Jz = field(backend, T, grid), field(backend, T, grid), field(backend, T, grid)
    on(be, deposit_flux!, mode, Jx, Jy, Jz, s, shape, stagger, grid, ws; dt = T(dt), quantity_y = ChargeUy(), quantity_z = ChargeUz(),
       workgroupsize)
    return (; ρold, ρnew, Jx, Jy, Jz, grid, s, ws, dt = T(dt))
end

"Fold the guards of every field of a continuity case (in place, on `be`) and return it."
function folded(c; be = CPU())
    foreach(a -> on(be, fold_guards!, a, c.grid), (c.ρold, c.ρnew, c.Jx, c.Jy, c.Jz))
    return c
end

"""
    continuity_residual(c) -> ratio

max over interior nodes of |(ρ_new - ρ_old)/Δt + (Jx[j] - Jx[j-1])/Δx| / (eps·max|ρ|/Δt), on a
folded case: the discrete continuity of T-110 in units of its bound.
"""
function continuity_residual(c)
    (; grid, dt) = c
    g, n = guards(grid), ncells(grid)
    div = staggered_divergence(c.Jx, grid)
    ρmax = max(maximum(absmax, c.ρold), maximum(absmax, c.ρnew))
    ε = base_eps(eltype(c.Jx))
    return maximum(absdiff((c.ρnew[g + j] - c.ρold[g + j]) / dt, -div[j]) for j in 1:n) / (ε * ρmax / value_of(dt))
end

"The type of the exact sums of values of type `T`."
exact_type(::Type{<:AbstractFloat}) = BigFloat
exact_type(::Type{Dual{Tag,V,P}}) where {Tag,V,P} = Dual{Tag,BigFloat,P}

"""
    flux_by_hand(s::Species{N}, shape, st, grid, dt, quantities) -> (; J, A, M, K, zeros_ok, tail, skipped, full_ok)

The flux of the alive particles summed on the host from the engine's per-particle values
(`ParticleMeshCore.flux_stencil`), per component and node, unfolded: `J` the exact sum (`BigFloat`)
of the values the deposit adds (`flux_kept`), `A` the sum of their magnitudes, `M` the sum over the
particles whose frame holds the node of the particle's largest |value| of the component (the scale of
the values' own roundoff on a device: near a cancellation of the prefix sum a value carries the
roundoff of the particle's scale, not its own), `K` the number of adds. Of the values it leaves out:
`skipped` their number, `zeros_ok` whether those on the last node across the component are exact
zeros, `tail` the largest one along the component's own axis in units of `eps·|q·w·Δx_C/Δt|`.
`full_ok`: whether `particle_full` is, for every particle, the axes along which the old and the new
stencil start on different nodes, the nodes taken here as whole indices modulo the cells.
"""
function flux_by_hand(s::Species{N}, shape, st, grid, dt, quantities) where {N}
    T, F, PM = eltype(s), basetype(eltype(s)), ParticleMeshCore
    n, g = Int32.(grid.n), guards(grid)
    sx = map(h -> h / dt, grid.dx)
    sz = grid.n .+ 2g
    J = ntuple(_ -> zeros(exact_type(T), sz), 3)
    A, M = ntuple(_ -> zeros(F, sz), 3), ntuple(_ -> zeros(F, sz), 3)
    K = ntuple(_ -> zeros(Int, sz), 3)
    zeros_ok, full_ok, tail, skipped = true, true, 0.0, 0
    for i in 1:capacity(s)
        s.status[i] == PM.ALIVE || continue
        lo, dims, vals = PM.flux_stencil(s, i, shape, st, n, sx, quantities)
        full = full_by_hand(s, i, shape, st, n)
        full_ok &= PM.particle_full(s, i, shape, st, n) == full
        c = PM.particle_cell(s, i, Val(N))
        for C in 1:3
            kept = PM.flux_kept(dims[C], full)
            largest = maximum(absmax, vals[C])
            for (k, m) in enumerate(CartesianIndices(dims[C]))
                I = CartesianIndex(ntuple(d -> Int(c[d] + lo[d] + g) + m[d] - 1, N))
                v = vals[C][k]
                M[C][I] += largest
                if kept[k]
                    J[C][I] += v
                    A[C][I] += absmax(v)
                    K[C][I] += 1
                    continue
                end
                skipped += 1
                if all(d -> d == C || full[d] || m[d] != dims[C][d], 1:N)     # left out along the component's own axis alone
                    tail = max(tail, absmax(v) / (eps(F) * absmax(s.q * s.w[i] * sx[C])))
                else
                    zeros_ok &= iszero(v)
                end
            end
        end
    end
    return (; J, A, M, K, zeros_ok, tail, skipped, full_ok)
end

"The axes along which particle `i`'s old and new stencils start on different nodes, compared as whole indices modulo the cells `n`."
function full_by_hand(s::Species{N}, i, shape, st, n) where {N}
    PM = ParticleMeshCore
    c, δ = PM.particle_cell(s, i, Val(N)), PM.particle_offset(s, i, Val(N))
    c0, δ0 = PM.old_position(s, i)
    return ntuple(Val(N)) do d
        f1, _ = PM.shape_weights(shape, st[d], δ[d])
        fo, _ = PM.shape_weights(shape, st[d], δ0[d])
        mod((Int(c[d]) + Int(f1)) - (Int(c0[d]) + Int(fo)), Int(n[d])) != 0
    end
end

"""
    integer_step(s, grid, dt, quantities) -> (hx, hy, hz)

Per component, at most the value of one unit of the integers that `Reference()` adds for the species `s`:
with `2^h ≥ capacity`, `2^(h - 60)` times the largest bound `2|x|` of a particle, `x` the scale of its
values (`q·w·Δx_C/Δt`, or the module's quantity). For `Float64` a second integer resolves `2^(h - 62)`
of that.
"""
function integer_step(s::Species{N}, grid, dt, quantities) where {N}
    h = ceil(Int, log2(capacity(s)))
    sx = map(d -> value_of(d / dt), grid.dx)
    alive = [i for i in 1:capacity(s) if s.status[i] == ParticleMeshCore.ALIVE]
    largest = ntuple(C -> maximum(i -> Float64(abs(value_of(C <= N ? s.q * s.w[i] * sx[C] : quantities[C](s, i)))), alive), 3)
    return map(x -> 2x * exp2(h - 60) * (basetype(eltype(s)) === Float64 ? exp2(h - 62) : 1.0), largest)
end

"""
    mode_difference(cR, cF, shape, st, quantities) -> ratio

The largest per-node difference of the unfolded `Reference()` and `Fast()` flux of two runs of one case, in
units of `eps·A + K·u/2`: `A` the sum of the magnitudes added there and `K` their number (`flux_by_hand`), `u`
the unit of `Reference()`'s integers (`integer_step`), which tells where a node holds only values far below
the largest particle's. `Inf` where a node that no particle adds to is not zero in both.
"""
function mode_difference(cR, cF, shape, st, quantities)
    H = flux_by_hand(cR.s, shape, st, cR.grid, cR.dt, quantities)
    u = integer_step(cR.s, cR.grid, cR.dt, quantities)
    return maximum(zip((cR.Jx, cR.Jy, cR.Jz), (cF.Jx, cF.Jy, cF.Jz), H.A, H.K, u)) do (jr, jf, a, k, u)
        maximum(I -> k[I] == 0 ? (iszero(jr[I]) && iszero(jf[I]) ? 0.0 : Inf) :
                     iszero(jr[I]) && iszero(jf[I]) ? 0.0 : absdiff(jr[I], jf[I]) / (eps(eltype(a)) * Float64(a[I]) + k[I] * u / 2), eachindex(a))
    end
end

"The function a statically dispatched call of optimized code goes to, by name."
invoked_name(x::Core.MethodInstance) = x.def isa Method ? x.def.name : Symbol(x.def)
invoked_name(x::Core.CodeInstance) = invoked_name(x.def isa Core.MethodInstance ? x.def : x.def.def)
invoked_name(x) = Symbol(string(x))

"The function a `:call` of optimized code names: Julia 1.13 writes a `GlobalRef` there, 1.14 the binding it resolved to."
called(f::GlobalRef) = getglobal(f.mod, f.name)
called(f::Core.BindingPartition) = f.restriction
called(f) = f

"""
    stencil_calls(T, shape, st::NTuple{N}, quantities) -> Vector{Symbol}

The calls the optimized code of `flux_stencil` for a species of `N` axes leaves out of line for the
element type `T`: the callees of its `:invoke` statements, and `:dynamic` for every call that is not a
builtin. The error paths are left out, which are the invocations that never return (the throw of
a checked index, whose name differs between Julia versions) and the `InexactError` of a
conversion to `Int32`; the kernels call the stencil under `@inbounds`.
"""
function stencil_calls(::Type{T}, shape, st::NTuple{N,Any}, quantities) where {T,N}
    s = Species(backend, T, 4; q = -1, m = 1, N, extras = flux_extras(T, N))
    types = typeof.((s, 1, shape, st, ntuple(_ -> Int32(8), N), ntuple(_ -> one(T), N), quantities))
    ci, _ = only(code_typed(ParticleMeshCore.flux_stencil, types; optimize = true))
    calls = Symbol[]
    for (i, stmt) in enumerate(ci.code)
        e = stmt isa Expr && stmt.head === :(=) ? stmt.args[2] : stmt
        e isa Expr || continue
        if e.head === :invoke
            name = invoked_name(e.args[1])
            ci.ssavaluetypes[i] === Union{} || name === :InexactError || push!(calls, name)
        elseif e.head === :call
            f = called(e.args[1])
            f isa Core.Builtin || f isa Core.IntrinsicFunction || push!(calls, :dynamic)
        end
    end
    return calls
end

"""
    flux_digests(be = CPU(); wgs = WG_SIZES) -> Vector{String}

`"flux|type|order,stagger|workgroupsize|digest"` of Jx, Jy and Jz of the Reference continuity
case, for every element type, shape, stagger and launch shape `wgs`, on the backend `be`.
"""
function flux_digests(be = CPU(); wgs = WG_SIZES)
    lines = String[]
    for T in TYPES, wg in wgs, shape in SHAPES, stagger in STAGGERS
        c = continuity_case(T, Reference(), shape, stagger; workgroupsize = wg, be)
        push!(lines, "flux|$(type_label(T))|$(order(shape)),$(nameof(typeof(stagger)))|$wg|$(fnv_digest(c.Jx, c.Jy, c.Jz))")
    end
    return lines
end

"""
    flux_functional(Δ, mode, seed; shape, stagger)

T-116's smooth functional of the flux, Σ_a φ_a·Jx_a with φ_a = sin(0.9a) + 1/3, as a function of
one displacement `Δ` shared by every particle (Float64 or a `Dual` of it). The particles start
in cell 3 at offsets `0.7 ± ε` for ε = 10^-1, ..., 10^-7, so with Δ = 0.3 their end points lie
on both sides of the face between cells 3 and 4, as close as 10^-7; the weights come from
`seed` (common random numbers across evaluations).
"""
function flux_functional(Δ, mode, seed; shape, stagger)
    T = typeof(Δ)
    grid = PeriodicGrid(8, 1 / 2, flux_guard_width(shape, stagger))
    εs = [10.0^(-k) for k in 1:7]
    offsets = vcat(0.7 .- εs, 0.7 .+ εs)
    np = length(offsets)
    s = Species(backend, T, np + 2; q = -1, m = 1, extras = flux_extras(T, 1))
    state = UInt64(seed)
    nextu() = (state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state >> 11) / 2.0^53)
    n = Int32(ncells(grid))
    for (i, δ0) in enumerate(offsets)
        s.extras.old_cell_1[i] = Int32(3)
        s.extras.old_offset_1[i] = T(δ0)
        s.w[i] = T(1 / 2 + nextu())
        s.status[i] = ParticleMeshCore.ALIVE
        c, δ = ParticleMeshCore.advance(Int32(3), T(δ0), Δ, n)
        s.cell[1][i] = c
        s.offset[1][i] = δ
    end
    fill!(s.count, Int32(np))
    ws = Workspace(s, grid; flux = true)
    effective_mode(mode, T) isa Reference && sort_by_cell!(s, grid, ws)
    Jx, Jy, Jz = field(backend, T, grid), field(backend, T, grid), field(backend, T, grid)
    deposit_flux!(mode, Jx, Jy, Jz, s, shape, stagger, grid, ws; dt = T(1 / 4), quantity_y = ChargeUy(), quantity_z = ChargeUz())
    fold_guards!(Jx, grid)
    return sum((sin(0.9a) + 1 / 3) * Jx[a] for a in eachindex(Jx))
end
