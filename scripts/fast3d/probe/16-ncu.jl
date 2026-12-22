# Nsight Compute on the deposits (a host that allows hardware counters): started by ncu.sh with the files 01 to 14's
# definitions in /w/defs, only the launches inside the windows are profiled
append!(empty!(ARGS), ["run", "cuda"])
include("/w/pm/scripts/fast3d/trapped.jl")
using CUDA
using GPUDiagnostics: hw_counter_window
const UA = PMC.UnsafeAtomics
const Adapt = PMC.Adapt
const TABLES = false
foreach(include, sort(filter(endswith(".jl"), readdir("/w/defs"; join = true))))
for (S, st) in ((1, st0), (5, st4))
    a = fluxargs(st)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    exponents!(st, a)
    n = in_use(a)
    off = bin_offset(a, n)[1]
    sets = last(first(cell_sets(Val(S))))
    flux!(a, a.nodes); cells!(a, off, n, sets, :native); push_kernel_time(st); mysync()
    hw_counter_window(CUDABackend()) do
        flux!(a, a.nodes); cells!(a, off, n, sets, :native); mysync()
    end
    tl = tile_order!(a, 4)
    t!() = tiles!(a, tl, 4, S, tile_comps(S); threads = 64)
    t!(); mysync()
    hw_counter_window(CUDABackend()) do
        t!(); mysync()
    end
    println("S = $S done, $n electrons"); flush(stdout)
end
