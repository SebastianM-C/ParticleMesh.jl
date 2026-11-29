# The prototypes against the engine and against discrete continuity, on the CPU backend:
#
#   julia +1.13 -t 4 --project=scripts scripts/deposition/check.jl
#
# N = 2: the incremental sort gives the arrays, segments and count of `sort_by_cell!`; every
# deposition variant agrees with the engine's Reference `deposit_flux!` to roundoff and holds
# continuity. N = 3: the incremental sort against `sort_by_cell!`, continuity of every variant and
# of the engine's Reference `deposit_flux!` (by cells and by node bins), and their mutual agreement. The scatter form of
# the incremental sort is held to the same result at both N. The tile variants
# give the same bits for every work-group size. Prints one line per check and throws on a failure;
# scripts/deposition/test/runtests.jl runs the same checks as tests (T-1300 to T-1302).
include(joinpath(@__DIR__, "common.jl"))

const BE = CPU()

"Every check made so far: its name, the measured value (a difference, a residual, or `true` for a mismatch) and its bound."
const CHECKS = Tuple{String,Any,Any}[]
const VERBOSE = Ref(true)

function report(name, value, bound)
    ok = value <= bound
    VERBOSE[] && println(rpad(name, 74), ok ? "ok    " : "FAILED", "  ", value isa Bool ? "" : string(Float32(value)))
    push!(CHECKS, (name, value, bound))
    return ok
end

function check_sort(s, grid, ws, label)
    b = IncrementalSort(s, grid)
    e = copy_species(s)
    we = PMC.Workspace(e, grid)
    PMC.sort_by_cell!(e, grid, we)
    incremental_sort!(b, s, grid, ws.seg_start, ws.seg_stop)
    count = PMC.alive_count(e)
    alive = 1:count
    arrays = all(((x, y),) -> Array(x)[alive] == Array(y)[alive], zip(species_arrays(b.dst), species_arrays(e)))
    ok = arrays && same(b.dst.status, e.status) && same(b.seg_start, we.seg_start) && same(b.seg_stop, we.seg_stop) &&
         PMC.alive_count(b.dst) == count
    report("$label incremental sort == sort_by_cell! ($count alive)", !ok, false)
    b2 = ScatterSort(s, grid)
    scatter_sort!(b2, s, grid, ws.seg_start, ws.seg_stop)
    arrays = all(((x, y),) -> Array(x)[alive] == Array(y)[alive], zip(species_arrays(b2.dst), species_arrays(e)))
    ok = arrays && same(b2.dst.status, e.status) && same(b2.seg_start, we.seg_start) && same(b2.seg_stop, we.seg_stop) &&
         PMC.alive_count(b2.dst) == count
    report("$label incremental sort, scatter form == sort_by_cell!", !ok, false)
    b3 = PermSort(s, grid)
    perm_sort!(b3, s, grid, ws.seg_start, ws.seg_stop)
    arrays = all(((x, y),) -> Array(x)[alive] == Array(y)[alive], zip(species_arrays(b3.dst), species_arrays(e)))
    ok = arrays && same(b3.dst.status, e.status) && same(b3.seg_start, we.seg_start) && same(b3.seg_stop, we.seg_stop) &&
         PMC.alive_count(b3.dst) == count && Array(b3.perm)[alive] == Array(we.perm)[alive]
    report("$label incremental sort, permutation form == sort_by_cell!", !ok, false)
    wk = PMC.Workspace(s, grid)
    perm_by_key_sort!(wk, s, grid)
    report("$label sort! of the keys and decode == the engine's sortperm!", Array(wk.perm) != Array(we.perm), false)
    incremental_sort!(b, s, grid, ws.seg_start, ws.seg_stop; copy_back = true)      # leaves `s` sorted, its segments in `ws`
    return nothing
end

function check(::Type{T}, N; n, ppc, tol) where {T}
    label = "N = $N $(T <: Dual ? "Dual{$(base_type(T)),3}" : string(T))"
    shape = PMC.Quadratic
    st = ntuple(_ -> PMC.Node(), N)
    V = base_type(T)
    grid = PMC.PeriodicGrid(n, ntuple(d -> T(V(0.3) * d), N), 3)
    dt = T(V(0.1))
    sx = map(h -> h / dt, grid.dx)
    qz = N == 2 ? MomentumZ() : nothing
    s = synthetic_species(BE, T, grid; ppc, fill = 0.8)
    ws = N == 2 ? PMC.Workspace(s, grid; flux = (shape, st)) : PMC.Workspace(s, grid)
    PMC.sort_by_cell!(s, grid, ws)
    move!(s, grid; dmax = 0.99, kill = 0.05)
    check_sort(s, grid, ws, label)
    J() = zero_fields(BE, T, grid)
    seg = (ws.seg_start, ws.seg_stop)
    variants = Pair{String,Any}[]
    if T <: AbstractFloat
        push!(variants, "atomics, cell frame" => deposit_atomic!(J(), s, CellFrame(), shape, st, grid, sx, qz))
        push!(variants, "atomics, minimal frame" => deposit_atomic!(J(), s, MinFrame(), shape, st, grid, sx, qz))
    end
    for (S, frame) in ((1, CellFrame()), (1, MinFrame()), (2, MinFrame()), (4, MinFrame()), (8, MinFrame()))
        tb = TileBuffers(BE, T, grid, shape, st, S)
        a = deposit_tiles!(J(), tb, s, frame, shape, st, grid, seg..., sx, qz)
        push!(variants, "tiles S = $S, $(nameof(typeof(frame)))" => a)
        bits = all((1, 7)) do wg
            b = deposit_tiles!(J(), tb, s, frame, shape, st, grid, seg..., sx, qz; workgroupsize = wg)
            all(map(same, a, b))
        end
        report("$label tiles S = $S $(nameof(typeof(frame))): same bits for work-groups 1, 7, default", !bits, false)
    end
    for S in (5, 8)
        a = deposit_coloured!(J(), s, MinFrame(), shape, st, grid, seg..., sx, qz, S)
        b = deposit_coloured!(J(), s, MinFrame(), shape, st, grid, seg..., sx, qz, S; workgroupsize = 3)
        push!(variants, "coloured tiles S = $S" => a)
        report("$label coloured tiles S = $S: same bits for work-groups 3, default", !all(map(same, a, b)), false)
    end
    if N == 2
        ref = J()
        PMC.deposit_flux!(PMC.Reference(), ref..., s, shape, st, grid, ws; dt, quantity_z = qz)
        report("$label engine Reference: continuity", continuity_residual(ref, s, shape, st, grid, dt), tol)
        push!(variants, "patch, engine stencil" => deposit_patch!(J(), s, engine_stencil, shape, st, grid, ws, sx, qz))
        push!(variants, "patch, factored stencil" => deposit_patch!(J(), s, factored_stencil, shape, st, grid, ws, sx, qz))
        push!(variants, "patch, one component per launch" => deposit_patch!(J(), s, :split, shape, st, grid, ws, sx, qz))
        report("$label patch with the engine's stencil == engine (bits)", !all(map(same, variants[end - 2][2], ref)), false)
    else
        ref = variants[1][2]
        push!(variants, "patch in registers, cell binning" => deposit_patch3!(J(), patch3_buffer(BE, T, grid, shape, st), s, shape, st, grid, seg..., sx))
        stc = ntuple(_ -> PMC.Center(), 3)                       # nearest-node binning: the shifted species at `Center()`
        sh = half_cell_shifted(s, grid)
        wsh = PMC.Workspace(sh, grid)
        PMC.sort_by_cell!(sh, grid, wsh)
        a = deposit_patch3!(J(), patch3_buffer(BE, T, grid, shape, stc), sh, shape, stc, grid, wsh.seg_start, wsh.seg_stop, sx)
        report("$label patch in registers, nearest-node binning: continuity", continuity_residual(a, s, shape, st, grid, dt), tol)
        report("$label patch in registers, nearest-node binning: against $(variants[1][1]), folded",
               field_difference(folded_host(a, grid), folded_host(ref, grid)), tol)
        for layers in (1, 2, 5)                                  # the straight-line stencil: the same sums in the same order, fewer per launch
            b = deposit_patch3_slabs!(J(), patch3_buffer(BE, T, grid, shape, stc), sh, shape, stc, grid, wsh.seg_start, wsh.seg_stop, sx, layers)
            report("$label patch in registers, nearest-node binning, straight-line stencil, $(layers == 5 ? "all" : layers) planes per launch: same bits",
                   !all(map(same, a, b)), false)
        end
        for (tag, bins) in (("by cells", PMC.CellBins()), ("by node bins", PMC.NodeBins(shape, st))), planes in (nothing, 1)
            se = copy_species(s)
            we = PMC.Workspace(se, grid; flux = (shape, st), bins)
            PMC.sort_by_cell!(se, grid, we)
            e = PMC.deposit_flux!(PMC.Reference(), J()..., se, shape, st, grid, we; dt, planes)
            name = "engine Reference, $tag, $(planes === nothing ? "default planes" : "1 plane") per launch"
            report("$label $name: continuity", continuity_residual(e, s, shape, st, grid, dt), tol)
            report("$label $name: against $(variants[1][1]), folded", field_difference(folded_host(e, grid), folded_host(ref, grid)), tol)
            tag == "by node bins" && planes === nothing &&
                report("$label $name: against the prototype's patch, nearest-node binning, folded",
                       field_difference(folded_host(e, grid), folded_host(a, grid)), tol)
        end
        let c = variants[end][2]
            b = deposit_patch3_slabs!(J(), patch3_buffer(BE, T, grid, shape, st), s, shape, st, grid, seg..., sx, 2)
            report("$label patch in registers, cell binning, straight-line stencil, 2 planes per launch: same bits", !all(map(same, c, b)), false)
        end
    end
    for (k, (name, a)) in enumerate(variants)
        report("$label $name: continuity", continuity_residual(a, s, shape, st, grid, dt), tol)
        (N == 2 || k > 1) && report("$label $name: against $(N == 2 ? "the engine" : variants[1][1])", field_difference(a, ref), tol)   # at N = 3 the first variant is the reference
    end
    return nothing
end

"The element types of the checks and their bounds on a residual or a difference."
const TOLERANCES = ((Float32, 2f-4), (Float64, 1e-12), (Dual{Nothing,Float32,3}, 2f-4))

"All checks of one element type at N = 2 and N = 3 on the grids of the study; returns the entries they added to `CHECKS`."
function check_all(::Type{T}, tol) where {T}
    k = length(CHECKS)
    check(T, 2; n = (37, 23), ppc = 5, tol)
    check(T, 3; n = (13, 11, 9), ppc = 3, tol)
    return CHECKS[(k + 1):end]
end

if abspath(PROGRAM_FILE) == @__FILE__()
    foreach(((T, tol),) -> check_all(T, tol), TOLERANCES)
    failed = [name for (name, value, bound) in CHECKS if !(value <= bound)]
    isempty(failed) || error("$(length(failed)) of $(length(CHECKS)) checks failed:\n" * join(failed, "\n"))
    println("all $(length(CHECKS)) checks passed")
end
