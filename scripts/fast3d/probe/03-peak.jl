# how many atomic adds per second the card takes, by the pattern of a warp's 32 addresses
@kernel function peak_kernel!(q::AbstractVector{T}, ::Val{K}, stride::Int, share::Int, L::Int) where {T,K}
    i = @index(Global, Linear) - 1
    lane = (i % 32) ÷ share
    w = i ÷ 32
    Base.Cartesian.@nexprs 32 k -> begin
        l = ((w * 32 + 1031 * 32 * k) * stride + lane * stride) % L
        K === :atomic ? (UA.modify!(pointer(q, l + 1), +, one(T), UA.monotonic, UA.device); nothing) : (@inbounds q[l + 1] = one(T))
    end
end
for T in (Int64, Int32, Float32), (name, L) in (("fits L2", 2^21), ("larger than L2", 2^26))
    q = CUDA.zeros(T, L)
    N = 2^22
    for (pat, stride, share) in (("neighbours", 1, 1), ("one sector each", 32 ÷ sizeof(T), 1), ("4 lanes per address", 1, 4), ("one address", 1, 32))
        ms = tm(() -> peak_kernel!(CUDABackend())(q, Val(:atomic), stride, share, L; ndrange = N))[1]
        println(rpad("$T $name", 26), rpad(pat, 22), ms, " ms ", round(32N / ms / 1e6; digits = 1), " G adds/s")
    end
    ms = tm(() -> peak_kernel!(CUDABackend())(q, Val(:store), 1, 1, L; ndrange = N))[1]
    println(rpad("$T $name", 26), rpad("plain stores", 22), ms, " ms ", round(32N / ms / 1e6; digits = 1), " G/s")
end
