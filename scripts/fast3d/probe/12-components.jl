# One launch per component, which leaves each kernel a third of the code and fewer values to keep: the engine's
# deposit, and the pairs of 11-pairs.jl
@kernel function component_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, ::Val{C}) where {C}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        ax = @inline PMC.particle_axes(s, i, shape, st, n)
        full = @inline PMC.particle_full(s, i, shape, st, n)
        @inline PMC.add_component!(PMC.loaded(targets[C]), Val(C), s, i, ax, node_base(s, i, ax, g), sx, qs[C], full)
    end
end
@kernel function pair_component_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, ::Val{C}, vS::Val, vconv::Val) where {C}
    w = @index(Global, Linear)
    @inbounds begin
        i, j = 2w - 1, 2w
        ai, aj = s.status[i] == PMC.ALIVE, s.status[j] == PMC.ALIVE
        if ai | aj
            J = PMC.loaded(targets[C])
            pair = false
            if ai & aj
                axi, axj = (@inline PMC.particle_axes(s, i, shape, st, n)), (@inline PMC.particle_axes(s, j, shape, st, n))
                b = node_base(s, i, axi, g)
                pair = b == node_base(s, j, axj, g) && !(crosses(@inline PMC.particle_full(s, i, shape, st, n)) | crosses(@inline PMC.particle_full(s, j, shape, st, n)))
                pair && @inline pair_component!(J, Val(C), s, (i, j), (axi, axj), (true, true), b, sx, qs[C], vS, vconv)
            end
            if !pair
                k = i
                while k <= j
                    if s.status[k] == PMC.ALIVE
                        ax = @inline PMC.particle_axes(s, k, shape, st, n)
                        full = @inline PMC.particle_full(s, k, shape, st, n)
                        @inline PMC.add_component!(J, Val(C), s, k, ax, node_base(s, k, ax, g), sx, qs[C], full)
                    end
                    k += 1
                end
            end
        end
    end
end
common(a) = (a.nodes, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(PMC.guards(a.grid)), a.sx, a.q)
components!(a) = foreach(C -> component_kernel!(CUDABackend())(common(a)..., Val(C); ndrange = PMC.capacity(a.s)), 1:3)
component_pairs!(a, S, conv) = foreach(C -> pair_component_kernel!(CUDABackend())(common(a)..., Val(C), Val(S), Val(conv); ndrange = PMC.capacity(a.s) ÷ 2), 1:3)
TABLES && for (name, a, S) in (("Float32", a0, 1), ("Dual4", a4, 5))
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    println(name, " engine, sorted ", tm(() -> flux!(a, a.nodes)))
    zero!(a); components!(a); x = snapshot(a)
    println("  one launch per component, sorted ", tm(() -> components!(a)), "  same sums: ", same(ref, x), "  ", differs(ref, x))
    pair_order!(a, 2)
    for conv in (:native, :splitint)
        zero!(a); component_pairs!(a, S, conv); x = snapshot(a)
        println("  pairs, one launch per component, $conv ", tm(() -> component_pairs!(a, S, conv)), "  same sums: ", same(ref, x), "  ", differs(ref, x))
    end
    println("  gather+kick in the order of pairs ", push_kernel_time(S == 1 ? st0 : st4))
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    println("  gather+kick, sorted               ", push_kernel_time(S == 1 ? st0 : st4))
    flush(stdout)
end
