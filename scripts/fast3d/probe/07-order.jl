# The engine's own deposit and push for other orders of the same particles: today's (cell by cell), and
# one particle of every cell, then the next of every cell (WarpX's order for deposition), so that the 32 lanes of a warp
# add to neighbouring nodes instead of the same ones; bins are the engine's node bins.
function layer_order!(a; block = 0)        # block > 0: layers within blocks of that many bins
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    s, ws = a.s, a.ws
    alive, cap = alive_count(s), PMC.capacity(s)
    bin = Int64.(Array(ws.key)[1:alive] .÷ cap)            # sorted
    rank = zeros(Int64, alive)
    for i in 2:alive
        rank[i] = bin[i] == bin[i - 1] ? rank[i - 1] + 1 : 0
    end
    nb = prod(PMC.nbins(ws.bins, a.grid.n))
    key = block == 0 ? rank .* nb .+ bin : ((bin .÷ block) .* 4096 .+ min.(rank, 4095)) .* block .+ bin .% block
    perm = collect(Int32, 1:cap)
    perm[1:alive] = Int32.(Array(sortperm(CuArray(key))))
    copyto!(ws.perm, perm)
    PMC.permute_species!(s, ws, nothing)
    return maximum(rank)
end
function push_kernel_time(st)
    s = PME.deposited_species(st)[1]
    pf = PME.particle_fields(st)
    # a half kick, which reads the fields as the push does but moves nothing: with a charge of zero it changes no particle
    k = PMC.launcher(PME.kick_kernel!, CUDABackend(), nothing)
    return tm(() -> k(s, pf, st.numerics.pusher, PME.read_shape(st.numerics), Int32(PMC.guards(st.grid)), zero(eltype(s)); ndrange = PMC.capacity(s)))
end
function orders(a, st)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    println("cell by cell (engine)   deposit ", tm(() -> flux!(a, a.nodes)), "  gather+kick ", push_kernel_time(st))
    for block in (0, 32, 256, 4096)
        r = layer_order!(a; block)
        zero!(a); flux!(a, a.nodes); ok = same(ref, snapshot(a))
        println("layers, block $block (max per bin $(r + 1)) deposit ", tm(() -> flux!(a, a.nodes)), "  no adds ", tm(() -> flux!(a, map(Sink{:none}, a.nodes))),
                "  gather+kick ", push_kernel_time(st), "  same sums: ", ok)
    end
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
end
if TABLES
    println("Float32"); orders(a0, st0)
    println("Dual4"); orders(a4, st4)
end
