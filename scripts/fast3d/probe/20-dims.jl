# The integer deposit three ways in 2D and 3D: the engine's (every particle adds to the grid), a work item per bin of
# the last sort (sums in registers) and a workgroup per tile of B^N cells (sums in shared memory). Only the launch
# that adds the particles is timed, for the plasma's electrons, right after a sort and in the three steps after it.
#
#   julia +1.13 --project=scripts <this file> <cpu|cuda> <engine checkout> <case> <float> <partials> [small]
#
# Cases: trapped2d (WP-065 at λ₀/32, ny = 2, step 1201 on), 2d16 and 2d4 (uniform plasma, 1024² at 16 and 2048² at 4
# electrons per cell), 3d8 (128³ at 8). Needs an engine from after #695.
const BACKEND, ENGINE, CASE = ARGS[1], ARGS[2], ARGS[3]
const V, NP, SMALL = ARGS[4] == "64" ? Float64 : Float32, parse(Int, ARGS[5]), length(ARGS) > 5
append!(empty!(ARGS), ["run", BACKEND])
include(joinpath(ENGINE, "scripts", "fast3d", "trapped.jl"))
using Wakefields: budget
const UA, Adapt = PMC.UnsafeAtomics, PMC.Adapt
const BE = BACKEND == "cuda" ? CUDABackend() : CPU()
const T = NP == 0 ? V : Dual{StepTag,V,NP}
const L = PMC.limbs(V)
const S = NP + 1
mysync() = KernelAbstractions.synchronize(BE)
function tm(f; n = SMALL ? 2 : 30)
    f(); mysync()
    ts = map(1:n) do _
        mysync(); t = time_ns(); f(); mysync(); (time_ns() - t) / 1e6
    end
    return round(sort(ts)[(n + 1) ÷ 2]; digits = 3)
end

# --- the states ----------------------------------------------------------------------------------------------------
seed(x, j) = NP == 0 ? V(x) : Dual{StepTag}(V(x), ntuple(k -> V(k == j ? 1 : k > 2 ? 1 / k : 0), NP)...)
function uniform_state(cells::NTuple{N,Int}, ppc) where {N}
    dx = 2π / 32
    v = seed(0.05, 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), seed(0.072, 1), zero(T), ntuple(d -> Int(d == 1), N), ppc, (zero(T), zero(T), zero(T)), (v, v, v), 1)
    prob = EMProblem("uniform", ntuple(k -> T(cells[k] * dx), N), cells, T(0.95 / sqrt(N / dx^2)), 100, (e,), 1, ntuple(d -> Int(d == 1), N))
    st = EMState(prob, EMNumerics(; shape = Quadratic, mode = Reference(), pusher = Boris(), solver = Yee(), current = Esirkepov(), sort_every = 4); record = (), backend = BE)
    p = params(prob)
    initialize!(st, p)
    return st, p, 20
end
function trapped_state2()
    θ = [NP == 0 ? V(TCASE.x0[i]) : Dual{StepTag}(V(TCASE.x0[i]), ntuple(m -> V(m == j), NP)...) for (j, i) in enumerate(TCASE.free)]
    # the energy in V too: with a Float64 one, Float32 duals run as Float64 duals
    ppl, ny = SMALL ? (8, 1) : (32, 2)
    prob = trapped_problem(trapped_point(θ)...; energy = V(budget()), ppl, ny, t_end = 300.0, float = V)
    st = EMState(prob, with_step(born_numerics(ppl, ny), parse_step("reference-sort4")); record = (), backend = BE)
    eltype(st.ρ) === T || error("the state is in $(eltype(st.ρ))")
    p = params(prob)
    initialize!(st, p)
    return st, p, SMALL ? 280 : 1200
end
function half!(st, p, k; sorts = true)                   # step k up to its current
    (; numerics, grid, dt) = st
    PME.sharpen_gather!(st)
    PME.ionize!(PME.ionization_frame(st), st, p, k)
    pf = PME.particle_fields(st)
    for s in PME.deposited_species(st)
        PMC.launcher(PME.push_kernel!, BE, nothing)(s, pf, numerics.pusher, PME.read_shape(numerics), Int32(PMC.guards(grid)), s.q / s.m * dt / 2,
                                                    map(h -> dt / h, grid.dx), Int32.(grid.n); ndrange = PMC.capacity(s))
    end
    PME.retire_x!(PME.window_frame(st), st)
    sorts && PME.sort_species!(st, k)
    return nothing
end
function finish!(st, p, k)                               # the rest of step k
    PME.current!(st.numerics.current, st)
    PME.retire_open!(PME.open_absorbers(st), st)
    PME.solve_fields!(st.numerics.solver, st.fields, st.grid, st.dt, st.modifiers, p, k)
    PME.advance_window!(PME.window_frame(st), st, p, k)
end
function gather_time(st)                                 # a kick with zero charge: reads the fields as the push does, changes nothing
    s = PME.deposited_species(st)[1]
    pf = PME.particle_fields(st)
    k = PMC.launcher(PME.kick_kernel!, BE, nothing)
    return tm(() -> k(s, pf, st.numerics.pusher, PME.read_shape(st.numerics), Int32(PMC.guards(st.grid)), zero(eltype(s)); ndrange = PMC.capacity(s)))
end

# --- the engine's launch -------------------------------------------------------------------------------------------
function fluxargs(st::EMState{N}) where {N}
    s, ws = PME.deposited_species(st)[1], PME.deposited_workspaces(st)[1]
    sts = PMC.flux_staggers(PME.rho_stagger(Val(N)), Val(N))
    q = PMC.flux_quantities(Val(N), get(PME.transverse_currents(Val(N)), :quantity_y, PMC.NoQuantity()), get(PME.transverse_currents(Val(N)), :quantity_z, PMC.NoQuantity()))
    sx = map(h -> h / st.dt, st.grid.dx)
    h = Base.top_set_bit(PMC.capacity(s) - 1)
    nodes = ntuple(C -> PMC.integer_nodes(ws.flux, T, C, max(C - N, 0), C <= N ? sx[C] : one(T), h, size(st.fields.Jx)), 3)
    return (; s, ws, sts, q, sx, nodes, grid = st.grid, shape = st.numerics.shape)
end
flux!(a) = PMC.launch_flux!(a.nodes, a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing)
exponents!(st, a) = PMC._deposit_flux!(Reference(), (st.fields.Jx, st.fields.Jy, st.fields.Jz), a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing)
zero!(a) = foreach(q -> foreach(x -> fill!(x, 0), q), a.ws.flux.q)
snapshot(a) = map(q -> map(Array, q), a.ws.flux.q)
common(a) = (a.nodes, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(PMC.guards(a.grid)), a.sx, a.q)
in_use(a) = Int(Array(a.s.count)[1])
# the values the two integers of a scalar stand for: with two the split between them depends on what was rounded
function differs(x, y)
    hi = [maximum(abs.(widen.(p) .- widen.(q))) for (a, b) in zip(x, y) for (p, q) in zip(a, b)]
    all(iszero, hi) && return "same integers"
    return "integers differ by at most $(Float64(maximum(hi))) of $(Float64(maximum(maximum(maximum(abs, p) for p in a) for a in x)))"
end
function report(name, a, ref, f)
    zero!(a); f(); mysync(); x = snapshot(a)
    println("  ", rpad(name, 44), lpad(tm(f), 8), " ms  ", differs(ref, x)); flush(stdout)
end

# --- the pieces of both others -------------------------------------------------------------------------------------
@inline node_base(s, i, ax::NTuple{N,Any}, g) where {N} = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(N)), ax)
@inline integer(y) = unsafe_trunc(Int64, y)
@inline grid_add!(p, l, r) = (UA.modify!(pointer(p, l), +, r, UA.monotonic, UA.device); nothing)
struct Part{KS,X}                                        # the scalars KS of a component's sums only
    J::X
end
Part{KS}(J::X) where {KS,X} = Part{KS,X}(J)
@generated function PMC.atomic_add!(t::Part{KS}, x, I::NTuple{N,Int}) where {KS,N}
    ex = Expr[]
    for k in KS
        push!(ex, :(y = v[$k] * t.J.scale[$k]), :(r = round(y)), :(grid_add!(q[$k], l, integer(r))))
        L == 2 && push!(ex, :(grid_add!(q[$(S + k)], l, integer(round((y - r) * t.J.nodes.limb)))))
    end
    return Expr(:block, Expr(:meta, :inline), :(q = t.J.nodes.q), :(l = PMC.dense_index(t.J, I)), :(v = PMC.scalars(x)), ex..., :(return nothing))
end
@generated one_by_one!(J, s, i, ax, b, sx, qs, full, ::Val{CS}, ::Val{KS}) where {CS,KS} =
    Expr(:block, Expr(:meta, :inline), [:(@inline PMC.add_component!(Part{$KS}(J[$C]), Val($C), s, i, ax, b, sx, qs[$C], full)) for C in CS]..., :(return nothing))
@kernel function list_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, @Const(list), i0::Int, vC::Val, vK::Val)
    w = @index(Global, Linear)
    i = list === nothing ? i0 + w : Int(@inbounds list[w])
    @inbounds if s.status[i] == PMC.ALIVE
        ax = @inline PMC.particle_axes(s, i, shape, st, n)
        @inline one_by_one!(map(PMC.loaded, targets), s, i, ax, node_base(s, i, ax, g), sx, qs, (@inline PMC.particle_full(s, i, shape, st, n)), vC, vK)
    end
end
const ALLC, ALLK = Val((1, 2, 3)), Val(ntuple(identity, S))
function tail!(a, sorted)                                # the slots behind those of the last sort: refills, births
    m = in_use(a) - sorted
    m > 0 && list_kernel!(BE)(common(a)..., nothing, sorted, ALLC, ALLK; ndrange = m)
end

# --- per bin -------------------------------------------------------------------------------------------------------
frame_dims(C, N) = ntuple(d -> d == C ? 3 : 4, N)        # order 2
inner(D) = [c for c in CartesianIndices(D) if !any(d -> c[d] == D[d], 1:length(D))]
@generated function acc_add(acc::NTuple{M,Int64}, J, vals::NTuple{K,Any}, ::Val{D}, ::Val{KS}) where {M,K,D,KS}
    lin, nd = LinearIndices(D), inner(D)
    ex, out, m = Expr[], Any[], 0
    for q in KS, (e, c) in enumerate(nd)
        y, r = Symbol(:y, q, :_, e), Symbol(:r, q, :_, e)
        push!(ex, :($y = PMC.scalars(vals[$(lin[c])])[$q] * J.scale[$q]), :($r = round($y)))
        push!(out, :(acc[$(m += 1)] + integer($r)))
        L == 2 && push!(out, :(acc[$(m += 1)] + integer(round(($y - $r) * J.nodes.limb))))
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(ex...); r = ($(out...),) end), :(return r))
end
@generated function acc_flush!(J, acc, b::NTuple{N,Int}, ::Val{D}, ::Val{KS}) where {N,D,KS}
    ex, m = Expr(:block, Expr(:meta, :inline)), 0
    for (e, c) in enumerate(inner(D))
        push!(ex.args, :($(Symbol(:l, e)) = PMC.dense_index(J, ($((:(b[$d] + $(c[d] - 1)) for d in 1:N)...),))))
    end
    for q in KS, e in eachindex(inner(D)), k in (L == 2 ? (q, S + q) : (q,))
        push!(ex.args, :(grid_add!(J.nodes.q[$k], $(Symbol(:l, e)), @inbounds(acc[$(m += 1)]))))
    end
    push!(ex.args, :(return nothing))
    return ex
end
@generated function cell_add(acc, J, s::Species{N}, i, ax, sx, qs, ::Val{CS}, vK::Val) where {N,CS}
    ex = [quote
              kind = PMC.flux_kind(Val($C), Val($N))
              $(Symbol(:r, m)) = @inline acc_add(acc[$m], J[$C], (@inline PMC.flux_values(kind, @inline PMC.flux_parts(kind, s, i, ax, sx, qs[$C]))), Val($(frame_dims(C, N))), vK)
          end for (m, C) in enumerate(CS)]
    return Expr(:block, Expr(:meta, :inline), ex..., :(return ($([Symbol(:r, m) for m in 1:length(CS)]...),)))
end
@generated cell_flush!(J, acc, b::NTuple{N,Int}, ::Val{CS}, vK::Val) where {N,CS} =
    Expr(:block, Expr(:meta, :inline), [:(@inline acc_flush!(J[$C], acc[$m], b, Val($(frame_dims(C, N))), vK)) for (m, C) in enumerate(CS)]..., :(return nothing))
@generated zero_acc(::Val{CS}, ::Val{KS}, ::Val{N}) where {CS,KS,N} = Tuple(ntuple(_ -> Int64(0), length(inner(frame_dims(C, N))) * length(KS) * L) for C in CS)
@inline bin_node(c0::Int, nb::NTuple{2,Int}, off) = (c0 % nb[1] + 1 + off[1], c0 ÷ nb[1] + 1 + off[2])
@inline bin_node(c0::Int, nb::NTuple{3,Int}, off) = (c0 % nb[1] + 1 + off[1], (c0 ÷ nb[1]) % nb[2] + 1 + off[2], c0 ÷ (nb[1] * nb[2]) + 1 + off[3])
@inline fits(s, j, ax, g, b0, shape, st, n) = (node_base(s, j, ax, g) == b0) & !any(@inline PMC.particle_full(s, j, shape, st, n))
@kernel function cell_kernel!(targets, s::Species{N}, shape, st, n, g::Int32, sx, qs, @Const(seg_start), @Const(seg_stop), nb, off, list, len, ::Val{LIST}, vC::Val, vK::Val) where {N,LIST}
    c = @index(Global, Linear)
    @inbounds begin
        j, stop = Int(seg_start[c]), Int(seg_stop[c])
        if j <= stop
            b0 = bin_node(c - 1, nb, off)
            J = map(PMC.loaded, targets)
            acc = zero_acc(vC, vK, Val(N))
            while j <= stop
                if s.status[j] == PMC.ALIVE
                    ax = @inline PMC.particle_axes(s, j, shape, st, n)
                    if fits(s, j, ax, g, b0, shape, st, n)
                        acc = @inline cell_add(acc, J, s, j, ax, sx, qs, vC, vK)
                    elseif LIST
                        list[last(UA.modify!(pointer(len), +, Int32(1), UA.monotonic, UA.device))] = j % Int32
                    end
                end
                j += 1
            end
            @inline cell_flush!(J, acc, b0, vC, vK)
        end
    end
end
@kernel function match_kernel!(out, s, shape, st, n, g::Int32, @Const(seg_start), @Const(seg_stop), nb, off)
    c = @index(Global, Linear)
    @inbounds begin
        b0, k, j = bin_node(c - 1, nb, off), Int32(0), Int(seg_start[c])
        while j <= Int(seg_stop[c])
            s.status[j] == PMC.ALIVE && (k += Int32(fits(s, j, PMC.particle_axes(s, j, shape, st, n), g, b0, shape, st, n)))
            j += 1
        end
        out[c] = k
    end
end
segments(a) = (a.ws.seg_start, a.ws.seg_stop, Int.(PMC.nbins(a.ws.bins, a.grid.n)))
# the bins' offset on the field, with the window's shifts since the sort: the one that most particles match
function bin_offset(a)
    ss, sp, nb = segments(a)
    g, out = PMC.guards(a.grid), KernelAbstractions.zeros(BE, Int32, prod(nb))
    best, most = map(_ -> 0, nb), -1
    for h in 0:4, lo in (-1, 0)
        off = ntuple(d -> g + lo - (d == 1 ? h : 0), length(nb))
        match_kernel!(BE)(out, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(g), ss, sp, nb, off; ndrange = prod(nb))
        f = sum(Int64, Array(out))
        f > most && ((best, most) = (off, f))
    end
    return best, most
end
const LEN = KernelAbstractions.zeros(BE, Int32, 1)
function cells!(a, off, sorted, sets)
    ss, sp, nb = segments(a)
    fill!(LEN, Int32(0))
    for (m, (CS, KS)) in enumerate(sets)
        cell_kernel!(BE)(common(a)..., ss, sp, nb, off, a.ws.perm, LEN, Val(m == 1), Val(CS), Val(KS); ndrange = prod(nb))
    end
    m = Int(Array(LEN)[1])
    m > 0 && list_kernel!(BE)(common(a)..., a.ws.perm, 0, ALLC, ALLK; ndrange = m)
    tail!(a, sorted)
end

# --- per tile ------------------------------------------------------------------------------------------------------
const PAD = 2                                            # nodes before the tile's first cell; the box is B + 4 nodes per axis
struct TileNodes{W,N,X,P}
    J::X
    p::P                                                 # this component's shared sums
    o::NTuple{N,Int}                                     # field index of the box's first node, less one
end
TileNodes{W}(J::X, p::P, o::NTuple{N,Int}) where {W,N,X,P} = TileNodes{W,N,X,P}(J, p, o)
# a 64-bit add as two of 32 bits, the low word's old value giving the carry: exact in any order
@inline function shared_add!(p, r::Int64)
    q = reinterpret(Core.LLVMPtr{UInt32,3}, p)
    lo, hi = r % UInt32, (r >> 32) % UInt32
    old = first(UA.modify!(q, +, lo, UA.monotonic, UA.device))
    UA.modify!(q + 4, +, hi + UInt32((old + lo) < lo), UA.monotonic, UA.device)
    return nothing
end
@generated function PMC.atomic_add!(t::TileNodes{W,N}, x, I::NTuple{N,Int}) where {W,N}
    l = foldr((d, e) -> :((I[$d] - t.o[$d] - 1) + $W * $e), 1:N; init = 0)
    ex = Expr[]
    for k in 1:S
        push!(ex, :(y = v[$k] * t.J.scale[$k]), :(r = round(y)), :(shared_add!(p + $(8 * W^N * (k - 1)), integer(r))))
        L == 2 && push!(ex, :(shared_add!(p + $(8 * W^N * (S + k - 1)), integer(round((y - r) * t.J.nodes.limb)))))
    end
    return Expr(:block, Expr(:meta, :inline), :(p = t.p + 8 * $l), :(v = PMC.scalars(x)), ex..., :(return nothing))
end
@generated function in_tile!(J, p, o::NTuple{N,Int}, ::Val{W}, ::Val{CS}, s, i, ax, b, sx, qs, full) where {N,W,CS}
    ex = [:(@inline PMC.add_component!(TileNodes{$W}(J[$C], p + $(8 * W^N * S * L * (m - 1)), o), Val($C), s, i, ax, b, sx, qs[$C], full)) for (m, C) in enumerate(CS)]
    return Expr(:block, Expr(:meta, :inline), ex..., :(return nothing))
end
@generated function flush_sum!(J, ::Val{CS}, a, I, v) where {CS}
    ex = [:(a == $(k - 1 + S * L * (m - 1)) && grid_add!(J[$C].nodes.q[$k], PMC.dense_index(J[$C], I), v)) for (m, C) in enumerate(CS) for k in 1:(S * L)]
    return Expr(:block, Expr(:meta, :inline), ex..., :(return nothing))
end
@inline box_node(l::Int, ::Val{W}, o::NTuple{2,Int}) where {W} = (o[1] + l % W + 1, o[2] + l ÷ W + 1)
@inline box_node(l::Int, ::Val{W}, o::NTuple{3,Int}) where {W} = (o[1] + l % W + 1, o[2] + (l ÷ W) % W + 1, o[3] + l ÷ W^2 + 1)
@kernel function tile_kernel!(targets, s::Species{N}, shape, st, n, g::Int32, sx, qs, @Const(tstart), @Const(tstop), nt::NTuple{N,Int}, shift::Int, ::Val{W}, ::Val{M}, vC::Val, ::Val{G}) where {N,W,M,G}
    t = @index(Group, Linear)
    w = @index(Local, Linear)
    sums = @localmem Int64 (M,)
    j = w
    while j <= M
        @inbounds sums[j] = 0
        j += G
    end
    @synchronize
    first0 = bin_node(t - 1, nt, map(_ -> -1, nt))       # the tile's index per axis, from 0
    o = ntuple(d -> first0[d] * (W - 4) + Int(g) - PAD - (d == 1 ? shift : 0), Val(N))
    J = map(PMC.loaded, targets)
    i = Int(@inbounds tstart[t]) + w - 1
    while i <= Int(@inbounds tstop[t])
        if (@inbounds s.status[i]) == PMC.ALIVE
            ax = @inline PMC.particle_axes(s, i, shape, st, n)
            full = @inline PMC.particle_full(s, i, shape, st, n)
            b = node_base(s, i, ax, g)
            if all(map((b, o, f) -> (b > o) & (b + 2 + f <= o + W), b, o, full))
                @inline in_tile!(J, pointer(sums), o, Val(W), vC, s, i, ax, b, sx, qs, full)
            else
                @inline one_by_one!(J, s, i, ax, b, sx, qs, full, vC, ALLK)
            end
        end
        i += G
    end
    @synchronize
    j = w - 1
    while j < M
        v = @inbounds sums[j + 1]
        v != 0 && @inline flush_sum!(J, vC, j ÷ W^N, box_node(j % W^N, Val(W), o), v)
        j += G
    end
end
# the particles in the order of their tiles, then of their cells in it; free slots last (on the host: not timed)
function tile_order!(a, B)
    s, n = a.s, Int64.(a.grid.n)
    N, nt = length(n), cld.(n, B)
    c, alive = map(x -> Int64.(Array(x)) .- 1, s.cell), Array(s.status) .== PMC.ALIVE
    index(v, m) = foldr((d, e) -> v[d] + m[d] * e, 1:N; init = 0)
    tile = [index(ntuple(d -> c[d][i] ÷ B, N), nt) for i in eachindex(alive)]
    key = [alive[i] ? tile[i] * B^N + index(ntuple(d -> c[d][i] % B, N), ntuple(_ -> B, N)) : typemax(Int64) for i in eachindex(alive)]
    perm = sortperm(key)
    copyto!(a.ws.perm, Int32.(perm))
    PMC.permute_species!(s, a.ws, nothing)
    tstart, tstop = ones(Int32, prod(nt)), zeros(Int32, prod(nt))
    for (i, q) in enumerate(perm)
        alive[q] || break
        t = tile[q] + 1
        tstop[t] == 0 && (tstart[t] = i)
        tstop[t] = i
    end
    onto(x) = copyto!(KernelAbstractions.allocate(BE, Int32, length(x)), x)
    return onto(tstart), onto(tstop), nt
end
function tiles!(a, (tstart, tstop, nt), B, comps, G, shift, sorted)
    W = B + 4
    for CS in comps
        tile_kernel!(BE, G)(common(a)..., tstart, tstop, nt, shift, Val(W), Val(W^length(nt) * S * L * length(CS)), Val(CS), Val(G); ndrange = G * length(tstart))
    end
    tail!(a, sorted)
end

# --- the runs ------------------------------------------------------------------------------------------------------
function next!(st, p, k, stale)
    stale == 0 && return nothing
    finish!(st, p, k + stale - 1); half!(st, p, k + stale; sorts = false)
end
moved(st, k, stale) = stale == 0 || PME.window_frame(st) === nothing || CASE != "trapped2d" ? 0 : Int(PME.window_shifts(st, k + stale - 1) - PME.window_shifts(st, k - 1))
function reference(st)
    a = fluxargs(st)
    exponents!(st, a); zero!(a); flux!(a); mysync()
    return a, snapshot(a)
end
all_k = ntuple(identity, S)
const CELL_SETS = NP == 0 ? ("one launch" => (((1, 2, 3), all_k),), "a launch per component" => ntuple(C -> ((C,), all_k), 3)) :
                  ("a launch per component" => ntuple(C -> ((C,), all_k), 3),
                   "a component in 2 launches" => (ntuple(C -> ((C,), (1, 2)), 3)..., ntuple(C -> ((C,), (3:S...,)), 3)...),
                   "a component in $S launches" => Tuple(((C,), (k,)) for C in 1:3 for k in 1:S))
const TILE_SETS = ("one launch" => ((1, 2, 3),), "a launch per component" => ((1,), (2,), (3,)))
function main()
    st, p, at = CASE == "trapped2d" ? trapped_state2() : CASE == "2d16" ? uniform_state(SMALL ? (32, 24) : (1024, 1024), (4, 4)) :
                CASE == "2d4" ? uniform_state(SMALL ? (32, 24) : (2048, 2048), (2, 2)) : uniform_state(SMALL ? (16, 12, 12) : (128, 128, 128), (2, 2, 2))
    run!(st, p, at; observer = nothing)
    k, N = at + 1, length(st.grid.n)
    println(CASE, " ", T, " on ", BACKEND == "cuda" ? CUDACore.name(CUDACore.device()) : "CPU", ": ", st.grid.n, " cells, alive ", alive_count.(PME.deposited_species(st)), ", slots ", PMC.capacity.(PME.deposited_species(st)))
    half!(st, p, k)
    sorted = in_use(fluxargs(st))
    for stale in 0:(SMALL ? 1 : 3)
        next!(st, p, k, stale)
        a, ref = reference(st)
        off, fit = bin_offset(a)
        occ = Array(a.ws.seg_stop) .- Array(a.ws.seg_start) .+ 1
        println("bins, $stale steps after the sort: ", round(sum(occ) / length(occ); digits = 2), " per bin, ", round(sum(occ) / count(>(0), occ); digits = 2), " per filled one, fit ", round(fit / sum(occ); digits = 3), ", behind the sorted ", in_use(a) - sorted)
        println("  gather and kick ", gather_time(st))
        report("engine", a, ref, () -> flux!(a))
        for (name, sets) in CELL_SETS
            report("bins, $name", a, ref, () -> cells!(a, off, sorted, sets))
        end
    end
    k += 3
    SMALL && (next!(st, p, k - 2, 1); next!(st, p, k - 1, 1))
    for (r, B) in enumerate(N == 2 ? (8, 16) : (4,))
        k += 1
        finish!(st, p, k - 1); half!(st, p, k; sorts = false)
        a = fluxargs(st)
        sorted = in_use(a)
        tl = tile_order!(a, B)
        occ = Array(tl[2]) .- Array(tl[1]) .+ 1
        println("tiles of $B: ", round(sum(occ) / count(>(0), occ); digits = 1), " per filled tile")
        for stale in 0:(SMALL ? 1 : 3)
            next!(st, p, k, stale)
            a, ref = reference(st)
            println(" $stale steps after the sort, gather and kick ", gather_time(st))
            report("engine, order of the tiles", a, ref, () -> flux!(a))
            for (name, comps) in TILE_SETS, G in (64, 128, 256)
                bytes = 8 * (B + 4)^N * S * L * length(comps[1])
                bytes <= 40_000 || continue
                report("tiles of $B, $name, $G items", a, ref, () -> tiles!(a, tl, B, comps, G, moved(st, k, stale), sorted))
            end
        end
        k += SMALL ? 1 : 3
    end
end
main()
