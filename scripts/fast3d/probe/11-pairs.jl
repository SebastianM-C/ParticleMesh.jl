# Fewer global adds: a work item takes G slots, and particles of the same stencil that cross no node boundary add
# their integers together before one atomic add. The slots are ordered so that groups of G from one bin come
# first (a host-made permutation here), then the rest.
@generated function pair_adds!(J, vals::NTuple{G,NTuple{K,Any}}, m::NTuple{G,Bool}, b, ::Val{D}, ::Val{S}, ::Val{conv}) where {G,K,D,S,conv}
    ci = CartesianIndices(D)
    ex = Expr(:block, Expr(:meta, :inline), :(q = J.nodes.q))
    for k in 1:K
        # nodes that need a crossing are the last ones of the axes with P + 2 nodes
        any(d -> D[d] == ci[k][d], 1:3) && continue
        push!(ex.args, :(l = PMC.dense_index(J, (b[1] + $(ci[k][1] - 1), b[2] + $(ci[k][2] - 1), b[3] + $(ci[k][3] - 1)))))
        for j in 1:S
            r = foldl((x, y) -> :($x + $y), [:(m[$p] ? $conv(scaled(J, PMC.scalars(vals[$p][$k]), $j)) : Int64(0)) for p in 1:G])
            push!(ex.args, :(UA.modify!(pointer(q[$j], l), +, $r, UA.monotonic, UA.device)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end
@inline function pair_component!(J, vC::Val, s, is::NTuple{G,Int}, axs, m, b, sx, qty, vS, vconv) where {G}
    kind = PMC.flux_kind(vC, Val(3))
    vals = ntuple(p -> PMC.flux_values(kind, PMC.flux_parts(kind, s, is[p], axs[p], sx, qty)), Val(G))
    parts = PMC.flux_parts(kind, s, is[1], axs[1], sx, qty)
    pair_adds!(J, vals, m, b, Val(PMC.flux_dims(kind, parts)), vS, vconv)
end
@kernel function pair_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, ::Val{G}, vS::Val, vconv::Val) where {G}
    w = @index(Global, Linear)
    @inbounds begin
        is = ntuple(p -> G * (w - 1) + p, Val(G))
        alive = map(i -> s.status[i] == PMC.ALIVE, is)
        if any(alive)
            J = map(PMC.loaded, targets)
            axs = map(i -> PMC.particle_axes(s, i, shape, st, n), is)
            full = map(i -> PMC.particle_full(s, i, shape, st, n), is)
            bs = map((i, ax) -> map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(3)), ax), is, axs)
            m = map((a, f, b) -> a & !(f[1] | f[2] | f[3]) & (b == bs[1]), alive, full, bs)
            pair = m[1] & m[2]
            if pair
                pair_component!(J[1], Val(1), s, is, axs, m, bs[1], sx, qs[1], vS, vconv)
                pair_component!(J[2], Val(2), s, is, axs, m, bs[1], sx, qs[2], vS, vconv)
                pair_component!(J[3], Val(3), s, is, axs, m, bs[1], sx, qs[3], vS, vconv)
            end
            # the others one by one, in one copy of the code
            rest = 0
            Base.Cartesian.@nexprs 4 p -> (p <= G && (rest |= (alive[min(p, G)] & !(pair & m[min(p, G)])) << (p - 1)))
            while rest != 0
                i = G * (w - 1) + trailing_zeros(rest) + 1
                rest &= rest - 1
                one_particle!(J, s, i, shape, st, n, g, sx, qs)
            end
        end
    end
end
@inline function one_particle!(J, s, i, shape, st, n, g, sx, qs)
    ax = PMC.particle_axes(s, i, shape, st, n)
    full = PMC.particle_full(s, i, shape, st, n)
    b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(3)), ax)
    PMC.add_component!(J[1], Val(1), s, i, ax, b, sx, qs[1], full)
    PMC.add_component!(J[2], Val(2), s, i, ax, b, sx, qs[2], full)
    PMC.add_component!(J[3], Val(3), s, i, ax, b, sx, qs[3], full)
    return nothing
end
function pair_order!(a, G)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    s, ws = a.s, a.ws
    alive, cap = alive_count(s), PMC.capacity(s)
    # today's bases, so that the pairs are those of a fresh sort on this deposit's stencils
    base = CUDA.zeros(Int64, cap)
    base_kernel!(CUDABackend())(base, s, a.shape, a.sts, Int32.(a.grid.n); ndrange = cap)
    k = Array(base)
    p1 = sortperm(k)                                     # stable; dead slots (typemax) last
    ks = k[p1]
    grouped, rest = Int32[], Int32[]
    i = 1
    while i <= alive
        j = i
        while j <= alive && ks[j] == ks[i]; j += 1; end
        full = ks[i] < 0 ? 0 : (j - i) ÷ G * G
        append!(grouped, view(p1, i:(i + full - 1))); append!(rest, view(p1, (i + full):(j - 1)))
        i = j
    end
    perm = vcat(grouped, rest, Int32.(p1[(alive + 1):cap]))
    copyto!(ws.perm, perm)
    PMC.permute_species!(s, ws, nothing)
    println("  groups of $G: ", round(length(grouped) / alive; digits = 3), " of the particles")
end
@kernel function base_kernel!(out, s, shape, st, n)
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        ax = PMC.particle_axes(s, i, shape, st, n)
        f = PMC.particle_full(s, i, shape, st, n)
        c = PMC.particle_cell(s, i, Val(3))
        v = (c[1] + ax[1][1] + 8) + 1024 * (Int64(c[2] + ax[2][1] + 8) + 1024 * Int64(c[3] + ax[3][1] + 8))
        out[i] = (f[1] | f[2] | f[3]) ? v - (Int64(1) << 40) : v          # crossing particles are not grouped
    else
        out[i] = typemax(Int64)
    end
end
function pairs!(a, G, S, conv)
    k = pair_kernel!(CUDABackend())
    k(a.nodes, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(PMC.guards(a.grid)), a.sx, a.q, Val(G), Val(S), Val(conv); ndrange = PMC.capacity(a.s) ÷ G)
end
for (name, a, S) in (("Float32", a0, 1), ("Dual4", a4, 5)), G in (2,)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    println(name); pair_order!(a, G)
    println("  engine kernel, this order ", tm(() -> flux!(a, a.nodes)))
    for conv in (:native, :splitint)
        zero!(a); pairs!(a, G, S, conv); x = snapshot(a)
        println("  groups of $G, $conv ", tm(() -> pairs!(a, G, S, conv)), "  same sums: ", same(ref, x), "  ", differs(ref, x))
    end
    flush(stdout)
end
