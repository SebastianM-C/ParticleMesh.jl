# WP-106 and WP-116, the adds of the flux kernel, which leaves out the values that are zero by construction or
# along the component's own axis by roundoff: T-1390 to T-1392 (T-1392 reruns T-1390 on CUDA, gpu.jl). The
# species, grids and quantities are flux_n.jl's (`flux_grid_n`, `flux_species_n`, `flux_keywords`,
# `stencil_quantities`).

const PMC_ = ParticleMeshCore

"A field that counts the atomic adds into each node (Fast()'s kernel adds through `atomic_add!`)."
struct AddCounter{T,N,A<:AbstractArray{T,N},C<:AbstractArray{Int,N}} <: AbstractArray{T,N}
    a::A
    n::C
end
AddCounter(a::Array) = AddCounter(a, zeros(Int, size(a)))
Base.size(J::AddCounter) = size(J.a)
Base.getindex(J::AddCounter, I::Int...) = J.a[I...]
KernelAbstractions.get_backend(::AddCounter) = CPU()
PMC_.Adapt.adapt_structure(to, J::AddCounter) = AddCounter(PMC_.Adapt.adapt(to, J.a), PMC_.Adapt.adapt(to, J.n))
function PMC_.atomic_add!(J::AddCounter, x, I::NTuple{N,Int}) where {N}
    PMC_.Atomix.@atomic J.a[I...] += x
    PMC_.Atomix.@atomic J.n[I...] += 1
    return nothing
end

"The kernel of both modes (`flux_kernel!`) on the CPU into fields that count its adds per node."
function counted_flux(s::Species{N}, shape, st, grid, sx, quantities) where {N}
    J = ntuple(_ -> AddCounter(Array(field(backend, eltype(s), grid))), 3)
    PMC_.flux_kernel!(CPU())(J, s, shape, st, Int32.(grid.n), Int32(guards(grid)), sx, quantities, nothing; ndrange = capacity(s))
    return J
end

"T-1390's checks on `be`: the left-out values are zeros and roundoff, and Fast() is the exact sum of the others to roundoff."
function body_T1390(be)
    for N in (1, 2, 3), T in (Float32, Float64), shape in SHAPES, st1 in STAGGERS
        vN = Val(N)
        st = staggers(vN, st1)
        grid = flux_grid_n(vN, T)
        s = flux_species_n(vN, T, grid)
        dt = T(1 // 4)
        H = flux_by_hand(s, shape, st, grid, dt, stencil_quantities(vN))
        @test H.skipped > 0            # the species has particles that cross no node boundary of their stencil
        @test H.zeros_ok               # every value left out across the component is an exact zero
        @test record!("T-1390 tail", T, H.tail) <= tolC("T-1390", "C_tail")     # and along it the sum of all weight changes
        @test H.full_ok                # particle_full: the stencils' first nodes, compared modulo the cells
        if be isa CPU
            # the kernel itself makes the adds flux_kept names, node by node, and no others
            Jc = counted_flux(s, shape, st, grid, map(h -> h / dt, grid.dx), stencil_quantities(vN))
            @test map(j -> j.n, Jc) == H.K
        end
        J = ntuple(_ -> field(backend, T, grid), 3)
        on(be, deposit_flux!, Fast(), J..., s, shape, st, grid, Workspace(s, grid); dt, flux_keywords(vN)...)
        # the roundoff of a sum in any order, and on a device the values' own (its contractions into fma), which near a
        # cancellation of the prefix sums is the particle's scale's: per node against eps·Σ (each particle's largest |value|)
        worst = maximum(zip(J, H.J, H.M)) do (j, h, m)
            maximum(I -> iszero(m[I]) ? (iszero(j[I]) ? 0.0 : Inf) : Float64(abs(j[I] - h[I]) / (eps(T) * m[I])), eachindex(h))
        end
        @test record!("T-1390", T, worst, be) <= tolC("T-1390")
        @test all(Jc -> any(!iszero, Jc), J)
    end
end

@testset "T-1390 the flux kernel leaves out only values that are zero by construction or the roundoff sum of all weight changes along the component's axis, and Fast() is the sum of the others, N = 1, 2 and 3, orders 1 and 2, both staggers [A4, WP-106, WP-116]" begin
    body_T1390(CPU())
end

@testset "T-1391 the kernel's adds are the values of flux_values that flux_kept names, each at its node, and a particle that crosses no node boundary of its stencil makes 3P(P + 1)^2 adds at N = 3 (54 of 144 at order 2), 21 of 40 at N = 2 and 8 of 11 at N = 1 [WP-106, WP-116, WP-127]" begin
    dims_of(C, W, N) = ntuple(d -> d == C ? W - 1 : W, N)
    next = sequence(8)
    draw(n) = ntuple(_ -> next(), n)
    for N in 1:3, W in (3, 4, 5), C in 1:3, full in Iterators.product(ntuple(_ -> (false, true), N)...)
        kind = PMC_.flux_kind(Val(C), Val(N))
        parts = kind isa PMC_.Along ? (draw(W - 1), ntuple(_ -> draw(W), N == 3 ? 4 : N - 1)...) : ntuple(_ -> draw(W), N == 1 ? 1 : 4)
        dims = dims_of(C, W, N)
        @test PMC_.flux_dims(kind, parts) == dims
        J = zeros(Float64, dims .+ 3)
        PMC_.add_values!(J, kind, parts, ntuple(d -> d + 1, N), full)
        block = ntuple(d -> (d + 1):(d + dims[d]), N)
        @test vec(J[block...]) == PMC_.flux_kept(dims, full) .* collect(PMC_.flux_values(kind, parts))
        J[block...] .= 0
        @test all(iszero, J)
    end
    adds(N, W, full) = sum(C -> count(PMC_.flux_kept(dims_of(C, W, N), full)), 1:3)
    @test adds(3, 4, (false, false, false)) == 54 && adds(3, 4, (true, true, true)) == 144
    @test adds(3, 3, (false, false, false)) == 3 * 1 * 2^2
    @test adds(3, 4, (true, false, false)) == 27 + 24 + 24          # Jx 3·3·3, Jy 4·2·3 and Jz 4·3·2 with the full axis 1
    @test adds(2, 4, (false, false)) == 6 + 6 + 9 && adds(2, 4, (true, true)) == 40
    @test adds(1, 4, (false,)) == 2 + 3 + 3 && adds(1, 4, (true,)) == 11
end
