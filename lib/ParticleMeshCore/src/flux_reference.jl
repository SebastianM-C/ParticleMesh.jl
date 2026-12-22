# The Reference() path of the flux deposition, one algorithm over N = 1, 2, 3: per-bin patches,
# then a per-node reduction (the mechanism measured in reports/wp-020-flux-2d.md against per-node
# recomputation and per-particle scratch).

"The per-axis stencil width of the flux in the frame of a bin (`flux_bin_width`) as plain integers."
flux_widths(shape::Shape, st::NTuple{1,Stagger}, bins = CellBins()) = (_valof(flux_bin_width(bins, shape, st[1], 1)),)
flux_widths(shape::Shape, st::NTuple{2,Stagger}, bins = CellBins()) =
    (_valof(flux_bin_width(bins, shape, st[1], 1)), _valof(flux_bin_width(bins, shape, st[2], 2)))
flux_widths(shape::Shape, st::NTuple{3,Stagger}, bins = CellBins()) =
    (_valof(flux_bin_width(bins, shape, st[1], 1)), _valof(flux_bin_width(bins, shape, st[2], 2)), _valof(flux_bin_width(bins, shape, st[3], 3)))
_valof(::Val{V}) where {V} = V

"The frame of a workspace's bins: the cell's for `CellBins()`, the bin's otherwise."
bin_frame(::CellBins) = CellFrame()
bin_frame(bins) = BinFrame(bins)

"""
    flux_patch_groups(Val(N)) -> Tuple of component tuples

The components whose values a bin's flux patch holds at once: all three at `N = 1` and `N = 2`,
where a launch of the per-bin kernel can then sum all of them in one pass over the bin's
particles, and one at a time at `N = 3`, where one component's patch (100 to 180 values per bin at
order 2) is already most of a state's memory (#557).
"""
flux_patch_groups(::Val) = ((1, 2, 3),)
flux_patch_groups(::Val{3}) = ((1,), (2,), (3,))

"The node counts per axis of the three components in the frame of `bins` (`flux_dims`)."
function flux_patch_dims(shape::Shape, st::NTuple{N,Stagger}, bins = CellBins()) where {N}
    M = flux_widths(shape, st, bins)
    cl = closing(bin_frame(bins), Val(N)) === Val(true)
    return (flux_dims(Val(1), M, cl), flux_dims(Val(2), M, cl), flux_dims(Val(3), M, cl))
end

"""
    flux_patch_values(shape, stagger::NTuple{N,Stagger}, bins = CellBins())

Values of `T` per linear bin in the flux patch of `Workspace(species, grid; flux = (shape,
stagger), bins)`: those of the components the patch holds at once (`flux_patch_groups`), each on
its nodes of the bin's frame (`flux_bin_reach`, `flux_dims`). At `N = 1`, `3M - 1` (14 at order 2
on nodes by `NodeBins` of that shape and stagger); at `N = 2`, `3·M₁·M₂` (75 there, 108 by cell);
at `N = 3` the largest component's, `(M₁ - 1)·M₂·M₃` and cyclically (100 there, 180 by cell).
"""
function flux_patch_values(shape::Shape, st::NTuple{N,Stagger}, bins = CellBins()) where {N}
    D = flux_patch_dims(shape, st, bins)
    return max(map(G -> sum(map(C -> prod(D[C]), G)), flux_patch_groups(Val(N)))...)
end
flux_patch_values(shape::Shape, st, bins = CellBins()) = throw(ArgumentError("flux scratch takes ρ's stagger, one per axis, got $st"))

"""
    StencilMajor(), CellMajor()

The two storage orders of the flux patches of a workspace, with `K` values per bin
(`flux_patch_values`) and `n` bins. `StencilMajor()` is a `K × n` array, a bin's values one
contiguous column (`patch[k, bin]`); `CellMajor()` is `n × K`, one stencil entry of neighbouring
bins at neighbouring addresses (`patch[bin, k]`). The deposited current has the same bits with
either (T-803).
"""
struct StencilMajor end
struct CellMajor end

"""
    flux_patch_layout(backend)

The storage order of the flux patches that `Workspace(species, grid; flux)` takes on `backend`:
`StencilMajor()` on the CPU backend, where the patch kernel costs 1.4 to 2.7 times less with it
than with `CellMajor()` on a 2D run of 14336 cells at 4 particles per cell
(`reports/wp-061-flux-deposition-cost.md`), and `CellMajor()` on every other backend, the order
WP-020 chose for a GPU; no GPU measurement of one against the other exists.
"""
flux_patch_layout(::CPU) = StencilMajor()
flux_patch_layout(::KernelAbstractions.Backend) = CellMajor()

"The size of the patch array of `values` values per bin and `bins` bins in a layout."
flux_patch_size(::StencilMajor, values, bins) = (values, bins)
flux_patch_size(::CellMajor, values, bins) = (bins, values)

"The index pair of value `k` of linear bin `L` in a layout."
@inline patch_index(::StencilMajor, k, L) = (k, L)
@inline patch_index(::CellMajor, k, L) = (L, k)

"Elementwise sum of two tuples of one length."
@inline tuple_add(a::NTuple{K,Any}, b::NTuple{K,Any}) where {K} = ntuple(k -> a[k] + b[k], Val(K))

# What one launch of the per-bin kernel sums is a static tuple `R` of ranges `(C, off, K0, Ks)`: the
# values `K0 + 1 : K0 + Ks` of component `C` (column-major over its nodes), which the patch holds
# from its value `off + 1` on. The three helpers below are written out per range.

# One register tuple of zeros per range.
@generated function patch_zeros(::Type{T}, ::Val{R}) where {T,R}
    return :(($((:(($((:(zero(T)) for _ in 1:r[4])...),)) for r in R)...),))
end

# The accumulators plus the values of one particle's stencil, range by range.
@generated function patch_add(acc, s::Species{N}, i, ax, sx, quantities, cl, ::Val{R}) where {N,R}
    terms = map(enumerate(R)) do (j, (C, _, K0, Ks))
        kind = flux_kind(Val(C), Val(N))
        :(tuple_add(acc[$j], flux_values($kind, flux_parts($kind, s, i, ax, sx, quantities[$C], cl), Val($K0), Val($Ks))))
    end
    return quote
        $(Expr(:meta, :inline))
        ($(terms...),)
    end
end

# Every accumulator of bin `L` into its place in the patch.
@generated function patch_write!(patch, layout, acc, L, ::Val{R}) where {R}
    loops = map(enumerate(R)) do (j, (_, off, K0, Ks))
        quote
            a = acc[$j]
            for k in 1:$Ks
                patch[patch_index(layout, $(off + K0) + k, L)...] = a[k]
            end
        end
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(loops...)
        end
        return nothing
    end
end

# One work item per linear bin (cell, for `CellBins()`): its particles in slot order, each value of
# the launch's ranges `R` summed from zero in a register tuple and written once into the bin's
# patch. An empty bin writes zeros. A value is the same bits whichever launch forms it: the same
# particles in the same order, each the same arithmetic (`flux_values`).
@kernel function flux_patch_kernel!(patch, s, @Const(seg_start), @Const(seg_stop), shape, st, frame, n, sx, quantities, layout, cl,
                                    vR::Val{R}, flags, bins, nb) where {R}
    L = Int32(@index(Global, Linear))
    T = eltype(patch)
    acc = patch_zeros(T, vR)
    bad = (false, false)
    @inbounds for i in seg_start[L]:seg_stop[L]
        bad = map(|, bad, segment_bad(flags, s, i, L, bins, n, nb))
        acc = patch_add(acc, s, i, particle_axes(frame, s, i, shape, st, n), sx, quantities, cl, vR)
    end
    patch_write!(patch, layout, acc, L, vR)
    flag!(flags, FLAG_SORTED, bad[1])
    flag!(flags, FLAG_SHORT_MOVE, bad[2])
end

# The preconditions of slot `i` of bin `L`'s segment (`PRECONDITIONS`), as (`:sorted`, `:short_move`):
# not alive or not in bin `L`, and its cell more than one cell from the old one. The work item
# stores each once, after its segment. Nothing with the checks off (`flags === nothing`), so the
# kernel then reads nothing more than the deposit does.
@inline segment_bad(::Nothing, s::Species{N}, i, L::Int32, bins, n::NTuple{N,Int32}, nb::NTuple{N,Int32}) where {N} = (false, false)
@inline function segment_bad(flags, s::Species{N}, i, L::Int32, bins, n::NTuple{N,Int32}, nb::NTuple{N,Int32}) where {N}
    @inbounds alive = s.status[i] == ALIVE
    return ((!alive) | (linear_cell(particle_bin(bins, s, i, nb), nb) != L), long_move(particle_cell(s, i, Val(N)), old_position(s, i)[1], n))
end

# What one launch of the per-node kernel adds is a static tuple `DS` of `(D, off)` per component of
# the launch: the component's node counts per axis in the bin's frame and the place of its values
# in the patch. The two helpers below are written out per component.

# The largest node count per axis among the components `DS`, as a constant.
flux_hull(DS::Tuple) = ntuple(d -> maximum(x -> x[1][d], DS), length(DS[1][1]))
@generated flux_hull(::Val{DS}) where {DS} = Int32.(flux_hull(DS))

# The accumulators plus the value of bin `L` at the frame's node `r` (per axis, from 1), per
# component. A component whose frame is narrower than the hull along an axis skips the bins that
# hold the node only in the wider frames.
@generated function reduce_add(acc, patch, layout, r::NTuple{N,Int32}, L::Int32, ::Val{DS}) where {N,DS}
    H = flux_hull(DS)
    terms = map(enumerate(DS)) do (c, (D, off))
        value = :(acc[$c] + patch[patch_index(layout, Int32($off) + linear_cell(r, $(Int32.(D))), L)...])
        narrow = [d for d in 1:N if D[d] < H[d]]
        isempty(narrow) ? value : :($(foldl((a, b) -> :($a && $b), [:(r[$d] <= Int32($(D[d]))) for d in narrow])) ? $value : acc[$c])
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds ($(terms...),)
    end
end

# One work item per node (guards included), for the components `J` of one launch: the patches of
# the bins whose frame holds the node, in increasing column-major linear bin index, each
# component summed from zero and added to its field. `lo` is the frame's first node relative to
# its bin and `nb` are the bins per axis. A component's sum is over the same bins in the same
# order whichever components share the launch.
@kernel function flux_reduce_kernel!(J::NTuple{C,Any}, @Const(patch), layout, nb::NTuple{N,Int32}, g::Int32, lo::NTuple{N,Int32},
                                     vDS::Val{DS}) where {C,N,DS}
    I = @index(Global, Cartesian)
    T = eltype(patch)
    H = flux_hull(vDS)
    j = ntuple(d -> Int32(I[d]) - g - lo[d], Val(N))
    acc = ntuple(_ -> zero(T), Val(C))
    @inbounds for B in CartesianIndices(ntuple(d -> max(Int32(1), j[d] - H[d] + Int32(1)):min(nb[d], j[d]), Val(N)))
        b = ntuple(d -> Int32(B[d]), Val(N))
        acc = reduce_add(acc, patch, layout, ntuple(d -> j[d] - b[d] + Int32(1), Val(N)), linear_cell(b, nb), vDS)
    end
    map((Jc, a) -> (@inbounds Jc[I] += a; nothing), J, acc)
end

"""
    FLUX_PATCH_BYTES

The bytes of accumulators one work item of the `Reference()` flux patch holds where a component is
split into slabs (`planes`; the default at `N = 3`): the slabs of a launch are as many as fit (at
least one). 800 bytes: on an RTX 4090 at 64³ cells and 8 particles per cell, by `NodeBins` at order
2 (100 values per component), all five planes in one launch were the fastest for Float32 and
Float64 (400 and 800 bytes) and two planes per launch for `Dual{Float32,3}` (800 bytes; all five,
1600 bytes, took 2.9 times as long), in the prototype of the deposition study
(`scripts/deposition/proto.jl` on the branch `claude/project-thread-5h7lt1`; one run, not
reviewed). Not measured on the CPU backend.
"""
const FLUX_PATCH_BYTES = 800

"The slabs of the frame's last axis per launch of the patch kernel: `planes`, or as many as fit `FLUX_PATCH_BYTES`."
flux_planes(::Type{T}, plane::Int, total::Int, ::Nothing) where {T} = clamp(FLUX_PATCH_BYTES ÷ (sizeof(T) * plane), 1, total)
flux_planes(::Type{T}, plane::Int, total::Int, planes::Integer) where {T} = clamp(Int(planes), 1, total)

"""
    flux_components(components, G = (1, 2, 3)) -> Tuple of component tuples

The components of the group `G` that each launch of the patch kernel sums: `components` per
launch, in order, or all of the group by default (`nothing`). For the three components
`((1, 2, 3),)`, `((1, 2), (3,))` or `((1,), (2,), (3,))`. The bits are the same for every choice
(T-1191). One benchmark run each at N = 2, on a 4-thread CPU and an RTX 5090
(`git show 1333cd0:scripts/sort/flux_split_bench.jl`), found all three in one launch the fastest
or within a few percent of it, for Float32, Float64 and duals up to `Dual{Float64,2}`, in the
periodic box and the moving window, so no backend or type splits by default.
"""
function flux_components(components, G::Tuple = (1, 2, 3))
    components === nothing || components isa Integer && !(components isa Bool) && 1 <= components <= 3 ||
        throw(ArgumentError("components = $(repr(components)): 1, 2 or 3 components of the flux per launch, or nothing"))
    c = components === nothing ? length(G) : Int(components)
    c <= length(G) ||
        throw(ArgumentError("components = $c: the flux patch holds $(length(G)) component$(length(G) == 1 ? "" : "s") at a time here (flux_patch_groups)"))
    return Tuple(Tuple(G[a:min(a + c - 1, length(G))]) for a in 1:c:length(G))
end

# The keywords that split the Reference() path into launches, checked before anything runs.
function check_launch_split(::Val{N}, components, planes) where {N}
    foreach(G -> flux_components(components, G), flux_patch_groups(Val(N)))
    planes === nothing || planes isa Integer && !(planes isa Bool) && planes >= 1 ||
        throw(ArgumentError("planes: a positive integer or nothing, got $(repr(planes))"))
    planes === nothing || components === nothing || components == 1 ||
        throw(ArgumentError("planes splits one component per launch: components = $components cannot be given with it"))
    return nothing
end

"""
    flux_launches(T, Val(N), G, offsets, dims, components, planes) -> Vector of launches

The launches of the patch kernel for the components `G` that the patch holds together, each a
tuple of ranges `(C, off, K0, Ks)` (the values `K0 + 1 : K0 + Ks` of component `C`, whose values
start after `off` in the patch): `components` whole components per launch, or, with `planes` (and
by default at `N = 3`), one component per launch in groups of slabs of the frame's last axis
(`flux_planes`). Every launch forms the same values of the same particles in the same order, so
the bits do not depend on the split.
"""
function flux_launches(::Type{T}, ::Val{N}, G, offsets, dims, components, planes) where {T,N}
    whole(C, off) = (C, off, 0, prod(dims[C]))
    if planes === nothing && N < 3
        return [map(C -> whole(C, offsets[findfirst(==(C), G)]), CS) for CS in flux_components(components, G)]
    end
    launches = NTuple{1,NTuple{4,Int}}[]
    for (C, off) in zip(G, offsets)
        D = dims[C]
        plane = prod(D[1:(N - 1)])
        step = flux_planes(T, plane, D[N], planes)
        for a in 1:step:D[N]
            push!(launches, ((C, off, (a - 1) * plane, min(step, D[N] - a + 1) * plane),))
        end
    end
    return launches
end

"""
    flux_plan(T, Val(N), dims, components, planes) -> Tuple of (launches, reduces)

What the `Reference()` path runs, per group of components that the patch holds together
(`flux_patch_groups`), in order: the launches of the patch kernel (`flux_launches`, as a tuple) and
then one launch of the per-node kernel for the group, `(C, D, off)` per component with its node
counts `D` and with `off` where its values start in the patch. `dims` are the components' node
counts (`flux_patch_dims`).
"""
function flux_plan(::Type{T}, vN::Val{N}, dims, components, planes) where {T,N}
    return map(flux_patch_groups(vN)) do G
        offsets = cumsum((0, map(C -> prod(dims[C]), Base.front(G))...))
        return (Tuple(flux_launches(T, vN, G, offsets, dims, components, planes)), map((C, off) -> (C, dims[C], off), G, offsets))
    end
end

# The default split is a function of the element type, the number of axes and the components'
# node counts, which are constants where the driver is compiled (they follow from the types of
# the shape, the staggers and the bins). Declared foldable, the plan is evaluated there, and every
# launch of the default path is dispatched statically (T-374, T-1317). A split given by keyword is
# known at run time only: one dynamic dispatch on its plan.
Base.@assume_effects :foldable default_flux_plan(::Type{T}, vN::Val, dims::NTuple{3,Tuple}) where {T} = flux_plan(T, vN, dims, nothing, nothing)
@inline flux_plan_for(::Type{T}, vN::Val, dims, ::Nothing, ::Nothing) where {T} = default_flux_plan(T, vN, dims)
flux_plan_for(::Type{T}, vN::Val, dims, components, planes) where {T} = flux_plan(T, vN, dims, components, planes)

# The plan `P` in order: per group its launches of the per-bin kernel, then its reduction. The
# plan is a static parameter, so the calls are written out one after the other with the ranges of
# every launch as constants (no loop over launches of different types, no recursion).
@generated function run_flux_plan!(::Val{P}, J, c) where {P}
    ex = Expr(:block)
    first = true
    for (launches, reduces) in P
        for R in launches
            # the precondition flags in the first launch only: every launch reads the same slots
            push!(ex.args, first ? :(launch_flux_patch!(Val($R), c, c.flags)) : :(launch_flux_patch!(Val($R), c, nothing)))
            first = false
        end
        Js = Expr(:tuple, (:(J[$C]) for (C, _, _) in reduces)...)
        push!(ex.args, :(launch_flux_reduce!($Js, Val($(map(r -> (r[2], r[3]), reduces))), c)))
    end
    push!(ex.args, :(return nothing))
    return ex
end

# One launch of the per-bin kernel for the ranges `R`, each `(C, off, K0, Ks)`.
function launch_flux_patch!(vR::Val, c, flags)
    item_launcher(flux_patch_kernel!, c.backend, c.workgroupsize)(c.ws.flux_patch, c.s, c.ws.seg_start, c.ws.seg_stop, c.shape, c.st, c.frame,
                                                                  c.n, c.sx, c.quantities, c.ws.flux_layout, c.cl, vR, flags, c.ws.bins,
                                                                  c.nb; ndrange = prod(c.nb))
    return nothing
end

# The reduction of the components `J` that the patch holds together, `(D, off)` per component in `DS`.
function launch_flux_reduce!(J::Tuple, vDS::Val, c)
    launcher(flux_reduce_kernel!, c.backend, c.workgroupsize)(J, c.ws.flux_patch, c.ws.flux_layout, c.nb, c.g, c.lo, vDS; ndrange = size(J[1]))
    return nothing
end

function _deposit_flux!(::Reference, J, s::Species{N}, shape, st, grid, ws, sx, quantities, workgroupsize, components, planes) where {N}
    T = eltype(s)
    check_workspace(ws, s, grid)
    ws.flux == (shape, st) ||
        throw(ArgumentError("the Reference() deposit_flux! needs Workspace(species, grid; flux = (shape, stagger)) for this " *
                            "shape and stagger, $((shape, st)); the workspace was built with flux = $(ws.flux)"))
    nb = Int32.(nbins(ws.bins, grid.n))
    need = flux_patch_values(shape, st, ws.bins)
    size(ws.flux_patch) == flux_patch_size(ws.flux_layout, need, prod(nb)) ||
        throw(ArgumentError("the Reference() deposit_flux! needs Workspace(species, grid; flux = (shape, stagger)) for this " *
                            "shape and stagger: $need values per bin in the layout $(ws.flux_layout), the workspace's patch array " *
                            "is $(size(ws.flux_patch))"))
    backend = get_backend(s)
    n = Int32.(grid.n)
    g = Int32(guards(grid))
    r = ntuple(d -> flux_bin_reach(ws.bins, shape, st[d], d), N)
    check_bin_guards(grid, guard_reach(ws.bins, r))
    lo = map(first, r)
    frame = bin_frame(ws.bins)
    cl = closing(frame, Val(N))
    dims = flux_patch_dims(shape, st, ws.bins)
    plan = flux_plan_for(T, Val(N), dims, components, planes)
    run_flux_plan!(Val(plan), J, (; backend, workgroupsize, ws, s, shape, st, frame, n, nb, g, lo, sx, quantities, cl, flags = ws.flags))
    return J
end
