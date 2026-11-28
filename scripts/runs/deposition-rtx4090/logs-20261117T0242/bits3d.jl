# Which bits differ between the first 3D register patch and the straight-line one, per backend and element type.
include("/workspace/ParticleMesh.jl/scripts/engine2d/common.jl")
include("/workspace/ParticleMesh.jl/scripts/deposition/common.jl")
const NAME = ARGS[1]
if NAME == "cuda"
    @eval using CUDACore: CUDACore, CUDABackend
    @eval const BE = CUDABackend()
else
    const BE = CPU()
end
words(a::Array{T}) where {T} = reinterpret(base_type(T) == Float32 ? UInt32 : UInt64, a)
val(a) = ForwardDiff.value.(a)
par(a::Array{<:Dual}, k) = map(x -> ForwardDiff.partials(x)[k], a)
npart(::Type{<:AbstractFloat}) = 0
npart(::Type{Dual{G,V,P}}) where {G,V,P} = P
function cmp(name, a, b, ::Type{T}) where {T}
    sameall = all(map((x, y) -> words(x) == words(y), a, b))
    samev = all(map((x, y) -> words(val(x)) == words(val(y)), a, b))
    dv = maximum(map((x, y) -> maximum(abs, val(x) .- val(y)), a, b)) / maximum(map(y -> maximum(abs, val(y)), b))
    P = npart(T)
    dp = P == 0 ? 0.0 : maximum(map((x, y) -> maximum(k -> maximum(abs, par(x, k) .- par(y, k)), 1:P), a, b)) / maximum(map(y -> maximum(k -> maximum(abs, par(y, k)), 1:P), b))
    nd = sum(map((x, y) -> count(words(x) .!= words(y)), a, b))
    tot = sum(map(x -> length(words(x)), a))
    println(rpad(name, 58), " all bits equal: ", sameall, "  value bits equal: ", samev, "  max dvalue/max: ", dv, "  max dpartial/max: ", dp, "  words differing: ", nd, " of ", tot)
end
function main(::Type{T}, n) where {T}
    V = base_type(T)
    shape = PMC.Quadratic
    stp = ntuple(_ -> PMC.Center(), 3)
    grid = PMC.PeriodicGrid(n, ntuple(_ -> T(V(0.2)), 3), 3)
    dt = T(V(0.1))
    sx = map(h -> h / dt, grid.dx)
    s = synthetic_species(BE, T, grid; ppc = 8)
    ws = PMC.Workspace(s, grid)
    PMC.sort_by_cell!(s, grid, ws)
    move!(s, grid; dmax = 0.5)
    PMC.sort_by_cell!(s, grid, ws)
    sp = half_cell_shifted(s, grid)
    wsp = PMC.Workspace(sp, grid)
    PMC.sort_by_cell!(sp, grid, wsp)
    patch = patch3_buffer(BE, T, grid, shape, stp)
    host(f) = map(Array, f)
    slabs(l) = host(deposit_patch3_slabs!(zero_fields(BE, T, grid), patch, sp, shape, stp, grid, wsp.seg_start, wsp.seg_stop, sx, l))
    full = host(deposit_patch3!(zero_fields(BE, T, grid), patch, sp, shape, stp, grid, wsp.seg_start, wsp.seg_stop, sx))
    full2 = host(deposit_patch3!(zero_fields(BE, T, grid), patch, sp, shape, stp, grid, wsp.seg_start, wsp.seg_stop, sx))
    res = Dict(l => slabs(l) for l in (5, 3, 2, 1))
    println(NAME, " ", T, " ", n)
    cmp("first patch, a second call vs the first", full2, full, T)
    cmp("straight-line, all planes vs the first patch", res[5], full, T)
    for l in (3, 2, 1)
        cmp("straight-line, $l planes vs all planes", res[l], res[5], T)
    end
    cmp("straight-line, 2 planes, a second call vs the first", slabs(2), res[2], T)
end
for T in (Float32, Float64, Dual{Nothing,Float32,3})
    main(T, (32, 32, 32))
end
