# Is the conversion of a Float32 to a 64-bit integer a limit? The same integer from two 32-bit conversions
# (:split), and no conversion at all (:bits, which cannot give the sums)
as(::Type{T}, p) where {T} = reinterpret(Core.LLVMPtr{T,1}, p)
@inline one_add!(::Val{:i32}, p, r) = (UA.modify!(as(Int32, p), +, r % Int32, UA.monotonic, UA.device); nothing)
@inline one_add!(::Val{:f32}, p, r) = (UA.modify!(as(Float32, p), +, Float32(r), UA.monotonic, UA.device); nothing)
@inline function splitint(y::Float32)
    hi = trunc(y * 2.0f0^-31)
    lo = round(muladd(-(2.0f0^31), hi, y))
    return (Int64(unsafe_trunc(Int32, hi)) << 31) + Int64(unsafe_trunc(Int32, lo))
end
@inline scaled(J, v, k) = v[k] * J.scale[k]
@inline function PMC.atomic_add!(s::Sink{:split}, x, I::NTuple{3,Int})
    J = s.J
    v = PMC.scalars(x)
    l = PMC.dense_index(J, I)
    ntuple(k -> (UA.modify!(pointer(J.nodes.q[k], l), +, splitint(scaled(J, v, k)), UA.monotonic, UA.device); nothing), Val(length(v)))
    return nothing
end
@inline mixsplit(J, v) = foldl(xor, ntuple(j -> splitint(scaled(J, v, j)), Val(length(v))))
@inline mixbits(J, v) = Int64(foldl(xor, ntuple(j -> reinterpret(Int32, scaled(J, v, j)), Val(length(v)))))
for (K, f) in ((:nonesplit, :mixsplit), (:bits, :mixbits))
    @eval @generated function PMC.atomic_add_block!(s::Sink{$(QuoteNode(K))}, v::NTuple{K,Any}, b::NTuple{3,Int}, ::Val{D}, full::NTuple{3,Bool}) where {K,D}
        ci = CartesianIndices(D)
        ex = map(1:K) do k
            up = :(acc = xor(acc, $$(QuoteNode(f))(s.J, PMC.scalars(v[$k]))))
            c = [:(full[$d]) for d in 1:3 if ci[k][d] == D[d]]
            isempty(c) ? up : :(if $(foldl((a, c) -> :($a && $c), c)); $up; end)
        end
        return quote
            $(Expr(:meta, :inline))
            acc = Int64(b[1])
            @inbounds begin $(ex...) end
            acc == 0x7123456789abcdef % Int64 && unsafe_store!(pointer(s.J.nodes.q[1], 1), acc)
            return nothing
        end
    end
end
let ok = true
    for _ in 1:10^6
        y = reinterpret(Float32, (rand(UInt32) & 0x807fffff) | (rand(UInt32(90):UInt32(188)) << 23))
        ok &= splitint(y) == unsafe_trunc(Int64, round(y))
    end
    println("split conversion equals the engine's on 10^6 values below 2^62: ", ok)
end
function converts(a, S)
    PMC.sort_by_cell!(a.s, a.grid, a.ws)
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    zero!(a); flux!(a, map(Sink{:split}, a.nodes)); println("split: same sums ", same(ref, snapshot(a)))
    println("engine           ", tm(() -> flux!(a, a.nodes)))
    for K in (:split, :none, :nonesplit, :bits, :half, :i32, :f32)
        println(rpad("sink $K", 17), tm(() -> flux!(a, map(Sink{K}, a.nodes))))
    end
    println("adds only        ", tm(() -> adds_only!(a, S)))
    flush(stdout)
end
println("Float32"); converts(a0, 1)
println("Dual4"); converts(a4, 5)
