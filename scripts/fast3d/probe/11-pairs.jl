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
@generated function pair_component!(J, vC::Val, s, is::NTuple{G,Int}, axs, m, b, sx, qty, vS, vconv) where {G}
    ex = [:($(Symbol(:v, p)) = @inline PMC.flux_values(kind, @inline PMC.flux_parts(kind, s, is[$p], axs[$p], sx, qty))) for p in 1:G]
    return quote
        $(Expr(:meta, :inline))
        kind = PMC.flux_kind(vC, Val(3))
        $(ex...)
        parts = @inline PMC.flux_parts(kind, s, is[1], axs[1], sx, qty)
        @inline pair_adds!(J, ($([Symbol(:v, p) for p in 1:G]...),), m, b, Val(PMC.flux_dims(kind, parts)), vS, vconv)
        return nothing
    end
end
@inline node_base(s, i, ax, g) = @inbounds (Int(s.cell[1][i] + ax[1][1] + g), Int(s.cell[2][i] + ax[2][1] + g), Int(s.cell[3][i] + ax[3][1] + g))
@inline crosses(f) = f[1] | f[2] | f[3]
# pairs only: work item w takes slots 2w - 1 and 2w
@kernel function pair_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, vS::Val, vconv::Val)
    w = @index(Global, Linear)
    @inbounds begin
        i, j = 2w - 1, 2w
        ai, aj = s.status[i] == PMC.ALIVE, s.status[j] == PMC.ALIVE
        if ai | aj
            J = map(PMC.loaded, targets)
            pair = false
            if ai & aj
                axi, axj = (@inline PMC.particle_axes(s, i, shape, st, n)), (@inline PMC.particle_axes(s, j, shape, st, n))
                b = node_base(s, i, axi, g)
                pair = b == node_base(s, j, axj, g) && !(crosses(@inline PMC.particle_full(s, i, shape, st, n)) | crosses(@inline PMC.particle_full(s, j, shape, st, n)))
                if pair
                    @inline pair_component!(J[1], Val(1), s, (i, j), (axi, axj), (true, true), b, sx, qs[1], vS, vconv)
                    @inline pair_component!(J[2], Val(2), s, (i, j), (axi, axj), (true, true), b, sx, qs[2], vS, vconv)
                    @inline pair_component!(J[3], Val(3), s, (i, j), (axi, axj), (true, true), b, sx, qs[3], vS, vconv)
                end
            end
            if !pair                     # one by one, in one copy of the code
                k = i
                while k <= j
                    s.status[k] == PMC.ALIVE && @inline one_particle!(J, s, k, shape, st, n, g, sx, qs)
                    k += 1
                end
            end
        end
    end
end
@inline function one_particle!(J, s, i, shape, st, n, g, sx, qs)
    ax = @inline PMC.particle_axes(s, i, shape, st, n)
    full = @inline PMC.particle_full(s, i, shape, st, n)
    b = node_base(s, i, ax, g)
    @inline PMC.add_component!(J[1], Val(1), s, i, ax, b, sx, qs[1], full)
    @inline PMC.add_component!(J[2], Val(2), s, i, ax, b, sx, qs[2], full)
    @inline PMC.add_component!(J[3], Val(3), s, i, ax, b, sx, qs[3], full)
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
    k(a.nodes, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(PMC.guards(a.grid)), a.sx, a.q, Val(S), Val(conv); ndrange = PMC.capacity(a.s) ÷ G)
end
TABLES && for (name, a, S) in (("Float32", a0, 1), ("Dual4", a4, 5)), G in (2,)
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
TABLES && mixof("pairs F32", () -> pairs!(a0, 2, 1, :native))
TABLES && mixof("pairs Dual4", () -> pairs!(a4, 2, 5, :native))
