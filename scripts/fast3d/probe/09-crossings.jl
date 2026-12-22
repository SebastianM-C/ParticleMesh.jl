# Particles that cross a node boundary add on more nodes than the 54, and a warp issues an add for a node when any
# of its 32 lanes needs it. How many add instructions a warp issues, and the kernel's time without the crossings' adds
# (wrong sums, the same work otherwise).
@inline PMC.atomic_add_block!(s::Sink{:stay}, v::NTuple{K,Any}, b::NTuple{3,Int}, D::Val, full::NTuple{3,Bool}) where {K} =
    PMC.atomic_add_block!(s.J, v, b, D, (false, false, false))
@inline PMC.atomic_add_block!(s::Sink{:staysplit}, v::NTuple{K,Any}, b::NTuple{3,Int}, D::Val, full::NTuple{3,Bool}) where {K} =
    PMC.atomic_add_block!(Sink{:split}(s.J), v, b, D, (false, false, false))
@kernel function full_kernel!(out, s, shape, st, n)
    i = @index(Global, Linear)
    @inbounds out[i] = s.status[i] == PMC.ALIVE ? (f = PMC.particle_full(s, i, shape, st, n); UInt8(1) + 0x02 * f[1] + 0x04 * f[2] + 0x08 * f[3]) : 0x00
end
function crossings(a)
    out = CUDA.zeros(UInt8, PMC.capacity(a.s))
    full_kernel!(CUDABackend())(out, a.s, a.shape, a.sts, Int32.(a.grid.n); ndrange = length(out))
    m = Array(out)
    # a component's nodes by the axes they need: along C its last value and across its last node
    dims(C) = ntuple(d -> d == C ? 3 : 4, 3)
    masks = [sum(ntuple(d -> I[d] == dims(C)[d] ? 1 << d : 0, 3)) for C in 1:3 for I in CartesianIndices(dims(C))]
    lanes = instr = warps = 0
    hist = zeros(Int, 4)
    for w in 1:32:length(m)
        x = view(m, w:min(w + 31, length(m)))
        any(!iszero, x) || continue
        warps += 1
        for mask in masks
            c = count(y -> y != 0 && (y & mask) == mask, x)
            lanes += c
            instr += c > 0
        end
    end
    al = count(!iszero, m)
    for y in m
        y == 0 || (hist[count_ones(y >> 1) + 1] += 1)
    end
    println("crossing 0, 1, 2, 3 axes: ", round.(hist ./ al; digits = 4), "; adds per particle ", round(lanes / al; digits = 2),
            "; add instructions per warp ", round(instr / warps; digits = 1), " (54 without crossings); lanes used ", round(lanes / (32instr); digits = 3))
end
for (name, a, S) in (("Float32", a0, 1), ("Dual4", a4, 5))
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    println(name); crossings(a)
    for K in (:same, :stay, :staysplit)
        println(rpad("sink $K", 17), tm(() -> flux!(a, map(Sink{K}, a.nodes))))
    end
    println("adds only        ", tm(() -> adds_only!(a, S)))
end
