# The tile's shared sums with 32-bit atomics: a 64-bit add as two, the low word's old value giving the carry (exact in
# any order); and only the low word (wrong sums), what one 32-bit add per value would cost
const SHARED = Ref(:lohi)
low32(p) = reinterpret(Core.LLVMPtr{UInt32,3}, p)
@inline function shared_add!(::Val{:lohi}, p, r::Int64)
    q = low32(p)
    lo, hi = r % UInt32, (r >> 32) % UInt32
    old = CUDA.atomic_add!(q, lo)
    CUDA.atomic_add!(q + 4, hi + ((old + lo) < lo))
    return nothing
end
@inline shared_add!(::Val{:low}, p, r::Int64) = (CUDA.atomic_add!(low32(p), r % UInt32); nothing)
@inline shared_add!(::Val{:zero}, p, r::Int64) = (r == 0x7123456789abcdef % Int64 && CUDA.atomic_add!(low32(p), 0x00000001); nothing)
# generated, so that nothing is left to call: a call that is not inlined copies the kernel's arguments to the stack
function use_shared!(K, conv)
    @eval @generated function PMC.atomic_add!(t::TileNodes{B,W}, x, I::NTuple{3,Int}) where {B,W}
        S = sizeof(x) ÷ sizeof(Float32)
        kind, conv = $(QuoteNode(K)), $(QuoteNode(conv))
        ex = [:(shared_add!(Val($(QuoteNode(kind))), p + $(8 * W^3 * (k - 1)), $conv(v[$k] * t.J.scale[$k]))) for k in 1:S]
        return Expr(:block, Expr(:meta, :inline), :(p = t.p + 8 * ((I[1] - t.o[1] - 1) + $W * ((I[2] - t.o[2] - 1) + $W * (I[3] - t.o[3] - 1)))),
                    :(v = PMC.scalars(x)), ex..., :(return nothing))
    end
end
@inline native(y) = unsafe_trunc(Int64, round(y))
function differs(x, y)
    d = maximum(maximum(maximum(abs.(widen.(Array(p)) .- widen.(Array(q)))) for (p, q) in zip(a, b)) for (a, b) in zip(x, y))
    m = maximum(maximum(maximum(abs, Array(p)) for p in a) for a in x)
    return "largest difference $(Float64(d)) of $(Float64(m))"
end
function shared_table(a, S, comps, K; Bs, threads)
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    for B in Bs
        tl = tile_order!(a, B)
        for G in threads
            zero!(a); Base.invokelatest(tiles!, a, tl, B, S, comps; threads = G)
            x = snapshot(a)
            println("  $K, B = $B, $G threads ", Base.invokelatest(tm, () -> tiles!(a, tl, B, S, comps; threads = G)), "  same sums: ", same(ref, x), "  ", differs(ref, x))
        end
    end
end
TABLES && for K in (:lohi, :low), conv in (:native, :splitint)
    use_shared!(K, conv)
    println("$K $conv Float32"); Base.invokelatest(shared_table, a0, 1, ((1, 2, 3),), K; Bs = (4, 6), threads = (64, 128))
    println("$K $conv Dual4"); Base.invokelatest(shared_table, a4, 5, ((1,), (2,), (3,)), K; Bs = (4, 6), threads = (64, 128))
    flush(stdout)
end
