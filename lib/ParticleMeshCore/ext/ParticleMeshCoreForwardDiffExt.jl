"""
    ParticleMeshCoreForwardDiffExt

`ForwardDiff.Dual`s in the `Reference()` flux deposition, which adds every value as integers (WP-116):
the scalars of a dual number, its value and its partials, each of which gets sums and a scale of its own.
"""
module ParticleMeshCoreForwardDiffExt

import ParticleMeshCore: scalars, from_scalars, scalar_count, scalar_type
using ForwardDiff: Dual, Partials, value, partials

const Float = Union{Float32,Float64}

@inline scalars(x::Dual{<:Any,<:Float}) = (value(x), partials(x).values...)
@inline from_scalars(::Type{Dual{Tag,V,P}}, v::Tuple) where {Tag,V<:Float,P} = Dual{Tag,V,P}(v[1], Partials{P,V}(Base.tail(v)))
scalar_count(::Type{Dual{Tag,V,P}}) where {Tag,V<:Float,P} = P + 1
scalar_type(::Type{<:Dual{<:Any,V}}) where {V<:Float} = V

end
