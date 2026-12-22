# what a sort moves: all arrays of every slot, without the old position, and only the slots in use
function gathers(a)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    src, dst = PMC.flat_arrays(PMC.species_data(a.s)), PMC.flat_arrays(a.ws.spare[])
    cap, alive = PMC.capacity(a.s), alive_count(a.s)
    g(m, n) = PMC.launcher(PMC.gather_all_kernel!, CUDABackend(), nothing)(dst[1:m], src[1:m], a.ws.perm; ndrange = n)
    println("sort_by_cell!            ", tm(() -> PMC.sort_by_cell!(a.s, a.grid, a.ws)))
    println("gather, 17 arrays, every slot ", tm(() -> g(17, cap)))
    println("gather, 11 arrays, every slot ", tm(() -> g(11, cap)))
    println("gather, 17 arrays, alive      ", tm(() -> g(17, alive)))
    println("gather, 11 arrays, alive      ", tm(() -> g(11, alive)))
end
println("Float32"); gathers(a0)
println("Dual4"); gathers(a4)
