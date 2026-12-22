# The deposit per cell (13-cells.jl) and per tile (04-tiles.jl, 10-shared.jl) against the engine's, in the trapped 3D
# case: right after a sort, and in the three steps that follow it without one, with the window's shifts
use_shared!(:lohi, :native)
exponents!(st, a) = PMC._deposit_flux!(Reference(), (st.fields.Jx, st.fields.Jy, st.fields.Jz), a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing)
in_use(a) = Int(Array(a.s.count)[1])
function report(name, a, ref, f)
    zero!(a); f(); mysync(); x = snapshot(a)
    println("  ", rpad(name, 34), tm(f), "  same sums: ", same(ref, x), "  ", differs(ref, x)); flush(stdout)
end
cell_sets(::Val{1}) = ("cells, one launch" => (((1, 2, 3), (1,)),), "cells, per component" => ntuple(C -> ((C,), (1,)), 3))
cell_sets(::Val{5}) = ("cells, per component" => ntuple(C -> ((C,), (1, 2, 3, 4, 5)), 3),
                       "cells, per component in 2 parts" => (ntuple(C -> ((C,), (1, 2)), 3)..., ntuple(C -> ((C,), (3, 4, 5)), 3)...))
tile_comps(S) = S == 1 ? ((1, 2, 3),) : ((1,), (2,), (3,))
linear!(a) = (b = merge(a, (; shape = PMC.Shape{1}())); flux!(b, b.nodes))
function stale!(st, p, k, S)
    sorted, shift = 0, 0
    for stale in 0:3
        if stale > 0
            finish!(st, p, k + stale - 1); half!(st, p, k + stale; sorts = false)
        end
        a = fluxargs(st)
        stale == 0 && (sorted = in_use(a))
        exponents!(st, a)
        zero!(a); flux!(a, a.nodes); mysync(); ref = snapshot(a)
        off, frac = bin_offset(a, sorted)
        println("S = $S, $stale steps after the sort: in use ", in_use(a), " (sorted ", sorted, "), bins' offset ", off, ", in their bin's stencil and not crossing ", round(frac; digits = 3))
        println("  ", rpad("engine", 34), tm(() -> flux!(a, a.nodes)), "   gather+kick ", push_kernel_time(st))
        for (name, sets) in cell_sets(Val(S)), conv in (:native, :splitint)
            report("$name, $conv", a, ref, () -> cells!(a, off, sorted, sets, conv))
            report("$name, list, $conv", a, ref, () -> lists!(a, off, sorted, sets, conv))
        end
        stale == 0 && println("  ", rpad("engine, linear shape (time only)", 34), tm(() -> linear!(a)))
    end
end
# the window's shifts between the current of step k and that of step k + stale
shifts(st, k, stale) = stale == 0 ? (0,) : (PME.window_shifts(st, k + stale - 1) - PME.window_shifts(st, k - 1),)
# the same for tiles: sorted by tile and cell instead at the engine's next sort, step k
function stale_tiles!(st, p, k, S; B = 4)
    finish!(st, p, k - 1); half!(st, p, k)
    a = fluxargs(st)
    sorted = in_use(a)
    println("S = $S, engine's order, gather+kick ", push_kernel_time(st))
    tl = tile_order!(a, B)
    for stale in 0:3
        if stale > 0
            finish!(st, p, k + stale - 1); half!(st, p, k + stale; sorts = false)
        end
        a = fluxargs(st)
        exponents!(st, a)
        zero!(a); flux!(a, a.nodes); mysync(); ref = snapshot(a)
        println("S = $S, $stale steps after the tile sort: in use ", in_use(a))
        println("  ", rpad("engine, tile order", 34), tm(() -> flux!(a, a.nodes)), "   gather+kick ", push_kernel_time(st))
        for G in (64, 128), shift in shifts(st, k, stale)
            report("tiles, $G threads, shift $shift", a, ref, () -> (tiles!(a, tl, B, S, tile_comps(S); threads = G, shift); tail!(a, sorted)))
        end
    end
end
for (S, st, p) in ((1, st0, p0), (5, st4, p4))
    stale!(st, p, 601, S)
    stale_tiles!(st, p, 605, S)
end
