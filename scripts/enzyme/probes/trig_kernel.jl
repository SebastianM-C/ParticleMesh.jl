# #622: Float32 `sin`, `cos` and `sincos` inside a KernelAbstractions kernel against each other, the
# host and the correctly rounded value, and the value of ForwardDiff's `sin`/`cos` of a Dual (which
# goes through `sincos`), with and without split_trig.jl, on this script's backend (PM_BACKEND=cuda).
#     JULIA_LOAD_PATH=@:<repo>:@stdlib julia +1.13 --project=lib/ParticleMeshElectromagnetic/test scripts/enzyme/probes/trig_kernel.jl
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "..", "split_trig.jl"))
using Random: Xoshiro
struct FDTag end
struct SplitTag end
split_trig!(SplitTag)
D(::Type{T}, x) where {T} = ForwardDiff.Dual{T}(x, one(x))
@kernel function trig_kernel!(o, @Const(x))
    i = @index(Global, Linear)
    @inbounds begin
        y = x[i]
        s, c = sincos(y)
        o[1, i] = sin(y); o[2, i] = s; o[3, i] = ForwardDiff.value(sin(D(FDTag, y))); o[4, i] = ForwardDiff.value(sin(D(SplitTag, y)))
        o[5, i] = cos(y); o[6, i] = c; o[7, i] = ForwardDiff.value(cos(D(FDTag, y))); o[8, i] = ForwardDiff.value(cos(D(SplitTag, y)))
    end
end
be = backend()
n = 10^6
xs = rand(Xoshiro(1), Float32, n) .* 4f0 .- 2f0
x = KernelAbstractions.allocate(be, Float32, n); copyto!(x, xs)
o = KernelAbstractions.allocate(be, Float32, 8, n)
trig_kernel!(be)(o, x; ndrange = n); sync()
a = Array(o)
names = ("sin", "sincos[1]", "value(sin(Dual))", "value(sin(Dual)) split", "cos", "sincos[2]", "value(cos(Dual))", "value(cos(Dual)) split")
println("backend $be, $n Float32 values in [-2, 2)")
for (r, f, ref) in ((1:4, sin, Float32.(sin.(Float64.(xs)))), (5:8, cos, Float32.(cos.(Float64.(xs)))))
    host = f.(xs)
    for j in r
        ulp = maximum(abs.(Float64.(a[j, :]) .- f.(Float64.(xs))) ./ eps.(ref))
        @printf("  %-24s differs from kernel %s in %7d, from host in %7d; correctly rounded %7d; max error %.3f ulp\n",
                names[j], names[first(r)], count(a[j, :] .!= a[first(r), :]), count(a[j, :] .!= host), count(a[j, :] .== ref), ulp)
    end
end
