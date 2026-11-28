# #622: ForwardDiff computes the value of `sin` and `cos` of a Dual through `sincos` of its value,
# and in a kernel `sincos` is not `sin` (on the CPU's POCL backend 9 % of Float32 values differ by
# an ulp: `scripts/enzyme/probes/trig_kernel.jl`), so a Dual run does not follow the Float32 run
# that the reverse pass differentiates. `split_trig!(Tag)` gives the Duals of the driver's own tag
# `sin` and `cos` of their value instead (the partials unchanged); only that tag is touched.
using ForwardDiff
function split_trig!(::Type{Tag}) where {Tag}
    @eval begin
        @inline function Base.sin(d::ForwardDiff.Dual{$Tag})
            x = ForwardDiff.value(d)
            return ForwardDiff.Dual{$Tag}(sin(x), cos(x) * ForwardDiff.partials(d))
        end
        @inline function Base.cos(d::ForwardDiff.Dual{$Tag})
            x = ForwardDiff.value(d)
            return ForwardDiff.Dual{$Tag}(cos(x), -sin(x) * ForwardDiff.partials(d))
        end
        @inline Base.sincos(d::ForwardDiff.Dual{$Tag}) = (sin(d), cos(d))
    end
    return nothing
end
