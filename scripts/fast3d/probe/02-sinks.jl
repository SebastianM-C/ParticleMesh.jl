struct Sink{K,J}
    J::J
end
Sink{K}(J::X) where {K,X} = Sink{K,X}(J)
Adapt.adapt_structure(to, s::Sink{K}) where {K} = Sink{K}(Adapt.adapt(to, s.J))
@inline PMC.loaded(s::Sink{K}) where {K} = Sink{K}(PMC.loaded(s.J))
@inline PMC.takes(s::Sink, sp, i) = PMC.takes(s.J, sp, i)
as(::Type{T}, p) where {T} = reinterpret(CUDA.LLVMPtr{T,1}, p)
@inline toint(J, v, k) = unsafe_trunc(Int64, round(v[k] * J.scale[k]))
@inline one_add!(::Val{:store}, p, r) = unsafe_store!(p, r)
@inline one_add!(::Val{:i32}, p, r) = (UA.modify!(as(Int32, p), +, r % Int32, UA.monotonic, UA.device); nothing)
@inline one_add!(::Val{:f32}, p, r) = (UA.modify!(as(Float32, p), +, Float32(r), UA.monotonic, UA.device); nothing)
@inline one_add!(::Val, p, r) = (UA.modify!(p, +, r, UA.monotonic, UA.device); nothing)
@inline function PMC.atomic_add!(s::Sink{K}, x, I::NTuple{3,Int}) where {K}
    J = s.J
    v = PMC.scalars(x)
    l = PMC.dense_index(J, I)
    ntuple(k -> (one_add!(Val(K), pointer(J.nodes.q[k], l), toint(J, v, k)); nothing), Val(length(v)))
    return nothing
end
# :none forms every integer and adds none: they are combined and stored only if they equal a number that does not occur
@generated function PMC.atomic_add_block!(s::Sink{:none}, v::NTuple{K,Any}, b::NTuple{3,Int}, ::Val{D}, full::NTuple{3,Bool}) where {K,D}
    ci = CartesianIndices(D)
    ex = map(1:K) do k
        up = :(acc = xor(acc, foldl(xor, ntuple(j -> toint(s.J, PMC.scalars(v[$k]), j), Val(length(s.J.scale))))))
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
# :half adds every second node along x: the count of adds that two sums per 64-bit word would leave
@generated function PMC.atomic_add_block!(s::Sink{:half}, v::NTuple{K,Any}, b::NTuple{3,Int}, ::Val{D}, full::NTuple{3,Bool}) where {K,D}
    ci = CartesianIndices(D)
    ex = map(1:K) do k
        up = isodd(ci[k][1]) && k + 1 <= K && ci[k][1] < D[1] ? :(PMC.atomic_add!(s, v[$k] + v[$(k + 1)], ($((:(b[$d] + $(ci[k][d] - 1)) for d in 1:3)...),))) :
             isodd(ci[k][1]) ? :(PMC.atomic_add!(s, v[$k], ($((:(b[$d] + $(ci[k][d] - 1)) for d in 1:3)...),))) : nothing
        c = [:(full[$d]) for d in 1:3 if ci[k][d] == D[d]]
        isempty(c) || up === nothing ? up : :(if $(foldl((a, c) -> :($a && $c), c)); $up; end)
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin $(ex...) end
        return nothing
    end
end
# the adds alone: the 54 nodes of a particle that stays in its cell, one added to each scalar, no weights
@kernel function adds_only_kernel!(q, s, dims, g::Int32, ::Val{S}) where {S}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == PMC.ALIVE
        c = (s.cell[1][i] + g - 1, s.cell[2][i] + g - 1, s.cell[3][i] + g - 1)
        Base.Cartesian.@nexprs 2 a -> Base.Cartesian.@nexprs 3 b -> Base.Cartesian.@nexprs 3 d -> begin
            lx = (c[1] + a - 1) + dims[1] * ((c[2] + b - 2) + dims[2] * (c[3] + d - 2))
            ly = (c[1] + b - 1) + dims[1] * ((c[2] + a - 2) + dims[2] * (c[3] + d - 2))
            lz = (c[1] + b - 1) + dims[1] * ((c[2] + d - 2) + dims[2] * (c[3] + a - 2))
            ntuple(k -> (UA.modify!(pointer(q[1][k], lx), +, Int64(1), UA.monotonic, UA.device); nothing), Val(S))
            ntuple(k -> (UA.modify!(pointer(q[2][k], ly), +, Int64(1), UA.monotonic, UA.device); nothing), Val(S))
            ntuple(k -> (UA.modify!(pointer(q[3][k], lz), +, Int64(1), UA.monotonic, UA.device); nothing), Val(S))
        end
    end
end
adds_only!(a, S) = adds_only_kernel!(CUDABackend())(a.ws.flux.q, a.s, size(a.ws.flux.q[1][1]), Int32(PMC.guards(a.grid)), Val(S); ndrange = PMC.capacity(a.s))
function sinks(a, S)
    println("engine           ", tm(() -> flux!(a, a.nodes)))
    for K in (:same, :none, :store, :i32, :f32, :half)
        println(rpad("sink $K", 17), tm(() -> flux!(a, map(Sink{K}, a.nodes))))
    end
    println("adds only        ", tm(() -> adds_only!(a, S)))
end
sinks(a0, 1)
