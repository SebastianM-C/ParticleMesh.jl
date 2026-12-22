# Executed instructions of the deposits by class (sasscount.cpp), per electron, right after a sort
const COUNTS = ["smsp__sass_inst_executed", "smsp__sass_thread_inst_executed_pred_on", "smsp__sass_inst_executed_op_global_red", "smsp__sass_inst_executed_op_global_atom",
                "smsp__sass_inst_executed_op_shared_atom", "smsp__sass_inst_executed_op_global_ld", "smsp__sass_sectors_mem_global", "smsp__sass_l1tex_tags_mem_global",
                "smsp__sass_inst_executed_op_local"]
function counts(f, metric)
    f(); mysync()
    ctx = CUDA.context().handle
    out = zeros(Culonglong, 1)
    r = ccall((:sass_begin, "/w/prof/sasscount.so"), Cint, (Ptr{Cvoid}, Ptr{Cstring}, Cint), ctx, [metric], 1)
    r == 0 || return -1
    f(); mysync()
    r = ccall((:sass_end, "/w/prof/sasscount.so"), Cint, (Ptr{Cvoid}, Ptr{Culonglong}), ctx, out)
    return r == 0 ? Int(out[1]) : -1
end
for (S, st) in ((1, st0), (5, st4))
    a = fluxargs(st)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    exponents!(st, a)
    n = in_use(a)
    off = bin_offset(a, n)[1]
    sets = last(first(cell_sets(Val(S))))
    if S == 1       # a warp of the deposit per cell runs as long as the fullest of its 32 bins
        occ = max.(Array(a.ws.seg_stop) .- Array(a.ws.seg_start) .+ 1, 0)[1:prod(PMC.nbins(a.ws.bins, a.grid.n))]
        w = [maximum(view(occ, i:min(i + 31, length(occ)))) for i in 1:32:length(occ)]
        println("electrons per bin: mean ", round(sum(occ) / length(occ); digits = 2), ", most ", maximum(occ), ", empty bins ", round(count(==(0), occ) / length(occ); digits = 3),
                "; sum over warps of 32 times the fullest bin, over the electrons: ", round(32sum(w) / sum(occ); digits = 2))
    end
    fs = ["engine" => () -> flux!(a, a.nodes), "cells" => () -> cells!(a, off, n, sets, :native)]
    for (name, f) in fs
        println("S = $S, $name, ", n, " electrons; warps' instructions and sectors per 32 electrons, threads' instructions per electron")
        for m in COUNTS
            c = counts(f, m)
            println("  ", rpad(replace(m, "smsp__sass_" => ""), 32), c, "  ", round(c / n * (occursin("thread", m) ? 1 : 32); digits = 2))
        end
        flush(stdout)
    end
    tl = tile_order!(a, 4)
    println("S = $S, tiles")
    for m in COUNTS
        c = counts(() -> tiles!(a, tl, 4, S, tile_comps(S); threads = 64), m)
        println("  ", rpad(replace(m, "smsp__sass_" => ""), 32), c, "  ", round(c / n * (occursin("thread", m) ? 1 : 32); digits = 2))
    end
    PMC.sort_by_cell!(a.s, a.grid, a.ws); flush(stdout)
end
