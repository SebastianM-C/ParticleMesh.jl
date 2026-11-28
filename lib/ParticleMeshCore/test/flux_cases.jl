# The computations of the flux tests (T-110 to T-117), shared by flux.jl and by
# threads_worker.jl, which repeats the Reference-mode ones with 1 and 4 threads. Needs setup.jl,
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
    ws = Workspace(s, grid; bins, flux = (shape, stagger))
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

"""
    flux_abs(c, shape, stagger) -> (Ax, Ay, Az)

Per face and node, the scale of T-113's bound, on the host from the engine's per-particle stencil
(`ParticleMeshCore.flux_stencil`): the sum over the particles of the particle's |contribution|
there, and of its `tail_scale` on a face past its own frame where its cell frame holds the prefix
sum of all its weight changes. `Fast()` adds in the particle's frame and leaves that face out, and
the value there is roundoff of `q·w·Δx/Δt` whatever the size of the move (`flux_abs_2d` at `N = 2`
and `flux_abs_3d` at `N = 3` count every node outside the particle's frame so).
"""
function flux_abs(c, shape, stagger)
    (; grid, s, dt) = c
    T = eltype(s)
    A = ntuple(_ -> zeros(basetype(T), length(c.Jx)), 3)
    n, g = Int32(ncells(grid)), guards(grid)
    sx = (cellsize(grid) / dt,)
    for i in 1:capacity(s)
        s.status[i] == ParticleMeshCore.ALIVE || continue
        lo, _, J = ParticleMeshCore.flux_stencil(s, i, shape, (stagger,), (n,), sx, Q1)
        lp, ext, _ = ParticleMeshCore.flux_stencil(s, i, shape, (stagger,), (n,), sx, Q1, ParticleMeshCore.ParticleFrame())
        for (d, j) in enumerate(J)
            m = tail_scale(s, i, sx, d, j)
            for k in eachindex(j)
                shared = 0 <= lo[1] + k - 1 - lp[1] < ext[d][1]      # the node is in the particle's own frame too
                A[d][s.cell[1][i] + lo[1] + k - 1 + g] += shared ? absmax(j[k]) : iszero(j[k]) ? zero(m) : m
            end
        end
    end
    return A
end

"""
    tail_scale(s, i, sx, C, values) -> scale

What a node of a bin's frame outside particle `i`'s own frame counts with in a per-node roundoff
bound of component `C`: the particle's largest |value|, and for a component along a resolved axis
at least `|q·w·Δx_C/Δt|`. There the frame holds the prefix sum of all the particle's weight
changes times that factor, roundoff of it however small the move is, while the particle's values
shrink with the move (at a move of 10⁻⁶ cells the tail measured 5·10⁵ eps of the largest value).
"""
tail_scale(s::Species{N}, i, sx, C, values) where {N} =
    C <= N ? max(maximum(absmax, values), absmax(s.q * s.w[i] * sx[C])) : maximum(absmax, values)

"The function a statically dispatched call of optimized code goes to, by name."
invoked_name(x::Core.MethodInstance) = x.def isa Method ? x.def.name : Symbol(x.def)
invoked_name(x::Core.CodeInstance) = invoked_name(x.def isa Core.MethodInstance ? x.def : x.def.def)
invoked_name(x) = Symbol(string(x))

"The function a `:call` of optimized code names: Julia 1.13 writes a `GlobalRef` there, 1.14 the binding it resolved to."
called(f::GlobalRef) = getglobal(f.mod, f.name)
called(f::Core.BindingPartition) = f.restriction
called(f) = f

"""
    stencil_calls(T, shape, st::NTuple{N}, frame, quantities) -> Vector{Symbol}

The calls the optimized code of `flux_stencil` for a species of `N` axes in `frame` (the cell's, Reference(), or the
particle's, Fast()) leaves out of line for the element type `T`: the callees of its `:invoke` statements, and `:dynamic` for every call that is not a
builtin. The error paths are left out, which are the invocations that never return (the throw of
a checked index, whose name differs between Julia versions) and the `InexactError` of a
conversion to `Int32`; the kernels call the stencil under `@inbounds`.
"""
function stencil_calls(::Type{T}, shape, st::NTuple{N,Any}, frame, quantities) where {T,N}
    s = Species(backend, T, 4; q = -1, m = 1, N, extras = flux_extras(T, N))
    types = typeof.((s, 1, shape, st, ntuple(_ -> Int32(8), N), ntuple(_ -> one(T), N), quantities, frame))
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

"The shift of particle `i`'s bin from its cell per axis, in which `frame` places its first node."
frame_shift(::Any, s::Species{N}, i) where {N} = ntuple(_ -> 0, N)
frame_shift(fr::ParticleMeshCore.BinFrame, s::Species{N}, i) where {N} = ntuple(d -> Int(ParticleMeshCore.bin_shift(fr.bins, d, s.offset[d][i])), N)

"The frame of `bins` for the engine's patch (`CellFrame()` for cells)."
bin_frame(bins) = ParticleMeshCore.bin_frame(bins)

"""
    particle_values(s, i, shape, st, n, sx, quantities, frame) -> ((lo, D, v), (lo, D, v), (lo, D, v))

Per component, the engine's values of particle `i` on its nodes in `frame` (`flux_stencil`): the
first node relative to the particle's cell, the node counts per axis and the values, axis 1
fastest. The engine gives a bin frame's first node relative to the bin, the cell shifted by
`bin_shift`.
"""
function particle_values(s, i, shape, st, n, sx, quantities, frame)
    h = frame_shift(frame, s, i)
    lo, D, v = ParticleMeshCore.flux_stencil(s, i, shape, st, n, sx, quantities, frame)
    return ntuple(C -> (Int.(lo) .+ h, D[C], v[C]), 3)
end

"""
    bound_values(s, i, shape, st, n, sx, quantities, frame, lo, D, v) -> (ax, ay, az)

Per component, the magnitudes that particle `i`'s values `v` in `frame` (first node `lo` relative
to its bin, `D` nodes per axis) add to the scale of a per-node roundoff bound: the |value| on a
node of the particle's own frame, and the particle's `tail_scale` on every other node of `frame`,
where the value is zero or roundoff (the prefix sum of all its weight changes along the
component's own axis). `flux_abs_2d` and `flux_abs_3d` count the same.
"""
function bound_values(s, i, shape, st, n, sx, quantities, frame, lo, D, v)
    h = frame_shift(frame, s, i)
    lp, Dp, _ = ParticleMeshCore.flux_stencil(s, i, shape, st, n, sx, quantities, ParticleMeshCore.ParticleFrame())
    return ntuple(3) do C
        m = tail_scale(s, i, sx, C, v[C])
        ci = CartesianIndices(D[C])
        return ntuple(length(v[C])) do k
            shared = all(d -> 0 <= lo[d] + h[d] + ci[k][d] - 1 - lp[d] < Dp[C][d], eachindex(h))
            return shared ? absmax(v[C][k]) : m
        end
    end
end

"""
    reference_by_hand(c, shape, st::NTuple{N}, bins, quantities; bound = false) -> (Jx, Jy, Jz)

The Reference() flux of the case `c` (a species sorted by `bins` in the workspace `c.ws`, deposited
into fields of zeros) summed on the host in the order contract 13 states, from the engine's own
per-particle values (`flux_stencil` in the frame of `bins`): per bin, its particles' values in slot
order from zero; per node, the bins' sums in increasing column-major linear bin index from zero.
The engine's bits on the CPU backend. With `bound = true`, the sums of the particles'
`bound_values` on the same nodes instead, in the base type: the scale of a roundoff bound per node.
"""
function reference_by_hand(c, shape, st::NTuple{N,Any}, bins, quantities; bound = false) where {N}
    (; s, grid, ws, dt) = c
    T = bound ? basetype(eltype(s)) : eltype(s)
    n, g = Int32.(grid.n), guards(grid)
    sx = map(h -> h / dt, grid.dx)
    frame = bin_frame(bins)
    seg_start, seg_stop = Array(ws.seg_start), Array(ws.seg_stop)
    J = ntuple(_ -> field(backend, T, grid), 3)
    nb = ParticleMeshCore.nbins(bins, n)
    bins_ci = CartesianIndices(Int.(nb))
    for L in 1:prod(nb)
        seg_stop[L] >= seg_start[L] || continue
        b = Tuple(bins_ci[L])
        patch, lo, D = nothing, nothing, nothing
        for i in seg_start[L]:seg_stop[L]
            l, D, v = ParticleMeshCore.flux_stencil(s, i, shape, st, n, sx, quantities, frame)
            lo = Int.(l)
            bound && (v = bound_values(s, i, shape, st, n, sx, quantities, frame, lo, D, v))
            patch = patch === nothing ? map(vC -> map(x -> zero(T) + x, vC), v) : map((p, vC) -> map(+, p, vC), patch, v)
        end
        for C in 1:3, (k, K) in enumerate(CartesianIndices(D[C]))
            J[C][ntuple(d -> b[d] + lo[d] + K[d] - 1 + g, N)...] += patch[C][k]
        end
    end
    return J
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
    ws = Workspace(s, grid; flux = (shape, stagger))
    effective_mode(mode, T) isa Reference && sort_by_cell!(s, grid, ws)
    Jx, Jy, Jz = field(backend, T, grid), field(backend, T, grid), field(backend, T, grid)
    deposit_flux!(mode, Jx, Jy, Jz, s, shape, stagger, grid, ws; dt = T(1 / 4), quantity_y = ChargeUy(), quantity_z = ChargeUz())
    fold_guards!(Jx, grid)
    return sum((sin(0.9a) + 1 / 3) * Jx[a] for a in eachindex(Jx))
end
