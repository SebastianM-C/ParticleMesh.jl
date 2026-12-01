# WP-106, Fast()'s atomic flux leaves out the adds of values that are zero by construction:
# T-1390 to T-1392 (T-1392 reruns T-1390 on CUDA, gpu.jl). The species, grids and quantities are
# flux_n.jl's (`flux_grid_n`, `flux_species_n`, `flux_keywords`, `stencil_quantities`).

const PMC_ = ParticleMeshCore

"""
    fast_by_hand(s, shape, st, grid, sx, quantities) -> (Jx, Jy, Jz), (Mx, My, Mz), (Kx, Ky, Kz), (Kx, Ky, Kz kept), skipped, nonzero_skipped, full_agrees

Fast()'s flux of the alive particles summed on the host in slot order, every value of each
particle's own frame (`flux_stencil` with `ParticleFrame()`) added, kept or not; `M` per node the
sum over the particles whose frame holds it of the particle's largest |value| of the component,
the scale of the values' own roundoff on a device (a value near a cancellation of the prefix sum
carries the roundoff of the particle's scale, not its own) and of a sum in another order; the count
`K` of values per node; the count of the adds Fast() makes per node; the number of values `fast_flux_kept`
leaves out, and how many of those are not exact zeros; whether `particle_full` is, for every
particle, the axes along which the old and the new stencil start on different nodes, the nodes
taken here as whole indices modulo the cells.
"""
function full_by_hand(s::Species{N}, i, shape, st, n) where {N}
    c, δ = PMC_.particle_cell(s, i, Val(N)), PMC_.particle_offset(s, i, Val(N))
    c0, δ0 = PMC_.old_position(s, i)
    return ntuple(Val(N)) do d
        f1, _ = PMC_.shape_weights(shape, st[d], δ[d])
        fo, _ = PMC_.shape_weights(shape, st[d], δ0[d])
        mod((Int(c[d]) + Int(f1)) - (Int(c0[d]) + Int(fo)), Int(n[d])) != 0
    end
end

function fast_by_hand(s::Species{N}, shape, st, grid, sx, quantities) where {N}
    T = eltype(s)
    g = guards(grid)
    n = ntuple(d -> Int32(ncells(grid)[d]), Val(N))      # a tuple at N = 1 too
    J = ntuple(_ -> Array(field(backend, T, grid)), 3)
    M = ntuple(_ -> zeros(Float64, size(J[1])), 3)
    K = ntuple(_ -> zeros(Int, size(J[1])), 3)
    adds = ntuple(_ -> zeros(Int, size(J[1])), 3)
    skipped = 0
    bad = 0
    full_agrees = true
    for i in 1:capacity(s)
        s.status[i] == PMC_.ALIVE || continue
        lo, dims, vals = PMC_.flux_stencil(s, i, shape, st, n, sx, quantities, PMC_.ParticleFrame())
        full = full_by_hand(s, i, shape, st, n)
        full_agrees &= PMC_.particle_full(s, i, shape, st, n) == full
        c = PMC_.particle_cell(s, i, Val(N))
        for C in 1:3
            kept = PMC_.fast_flux_kept(C, dims[C], full)
            vmax = Float64(maximum(abs, vals[C]))
            for (k, m) in enumerate(CartesianIndices(dims[C]))
                I = CartesianIndex(ntuple(d -> Int(c[d] + lo[d] + g) + m[d] - 1, N))
                v = vals[C][k]
                J[C][I] += v
                M[C][I] += vmax
                K[C][I] += 1
                adds[C][I] += kept[k]
                if !kept[k]
                    skipped += 1
                    bad += !iszero(v)
                end
            end
        end
    end
    return J, M, K, adds, skipped, bad, full_agrees
end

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

"Fast()'s kernel (`flux_atomic_kernel!`) on the CPU into fields that count its adds per node."
function counted_fast_flux(s::Species{N}, shape, st, grid, sx, quantities) where {N}
    T = eltype(s)
    J = ntuple(_ -> AddCounter(Array(field(backend, T, grid))), 3)
    n = ntuple(d -> Int32(ncells(grid)[d]), Val(N))
    PMC_.flux_atomic_kernel!(CPU())(J..., s, shape, st, n, Int32(guards(grid)), sx, quantities, nothing; ndrange = capacity(s))
    return J
end

"T-1390's checks on `be`: the left-out values are exact zeros, and Fast() is the hand sum (bit for bit on one CPU thread)."
function body_T1390(be)
    for N in (1, 2, 3), T in (Float32, Float64), shape in SHAPES, st1 in STAGGERS
        vN = Val(N)
        st = staggers(vN, st1)
        grid = flux_grid_n(vN, T)
        s = flux_species_n(vN, T, grid)
        dt = T(1 // 4)
        sx = ntuple(d -> cellsize(grid)[d] / dt, vN)
        H, M, K, adds, skipped, bad, full_agrees = fast_by_hand(s, shape, st, grid, sx, stencil_quantities(vN))
        @test skipped > 0              # the species has particles that cross no node boundary of their stencil
        @test bad == 0                 # every value left out is an exact zero
        @test full_agrees              # particle_full: the stencils' first nodes, compared modulo the cells
        if be isa CPU
            # the kernel itself makes the adds fast_flux_kept names, node by node, and no others
            Jc = counted_fast_flux(s, shape, st, grid, sx, stencil_quantities(vN))
            @test map(j -> j.n, Jc) == adds
            @test sum(sum, adds) < sum(sum, K)
        end
        ws = Workspace(s, grid)
        J = ntuple(_ -> field(backend, T, grid), 3)
        on(be, deposit_flux!, Fast(), J..., s, shape, st, grid, ws; dt, flux_keywords(vN)...)
        if be isa CPU && Threads.nthreads() == 1
            @test same_bits.(H, J) == (true, true, true)
        else
            # the adds in another order, and on a device the values' own roundoff (its contractions
            # into fma), which near a cancellation of the prefix sums is the particle's scale's: per
            # node against eps·Σ (each particle's largest |value| of the component)
            worst = maximum(1:3) do C
                h, j = H[C], Array(J[C])
                maximum(I -> iszero(M[C][I]) ? (iszero(j[I]) ? 0.0 : Inf) : abs(Float64(j[I]) - Float64(h[I])) / (eps(T) * M[C][I]), eachindex(h))
            end
            @test record!("T-1390", T, worst, be) <= tolC("T-1390")
        end
        @test all(Jc -> any(!iszero, Array(Jc)), J)
    end
end

@testset "T-1390 Fast() leaves out only adds of exact zeros: the flux of every alive particle, N = 1, 2 and 3, orders 1 and 2, both staggers, is the sum of all its frame's values in slot order, bit for bit on one thread [A4, WP-106]" begin
    body_T1390(CPU())
end

@testset "T-1391 the atomic block adds the values fast_flux_kept names, and a particle that crosses no node boundary of its stencil makes 3(P + 1)^3 adds at N = 3 (81 of 144 at order 2), 27 of 40 at N = 2 and 9 of 11 at N = 1 [WP-106]" begin
    for N in 1:3, W in (3, 4, 5), C in 1:3, full in Iterators.product(ntuple(_ -> (false, true), N)...)
        dims = C <= N ? ntuple(d -> d == C ? W - 1 : W, N) : ntuple(_ -> W, N)
        kind = PMC_.flux_kind(Val(C), Val(N))
        J = zeros(Float64, dims)
        v = ntuple(k -> Float64(k), prod(dims))
        PMC_.atomic_add_block!(J, v, ntuple(_ -> 1, N), Val(dims), full, PMC_.guarded_axes(kind, Val(N)))
        kept = PMC_.fast_flux_kept(C, dims, full)
        @test vec(J) == [kept[k] ? v[k] : 0.0 for k in eachindex(kept)]
    end
    adds(N, W, full) = sum(C -> count(PMC_.fast_flux_kept(C, C <= N ? ntuple(d -> d == C ? W - 1 : W, N) : ntuple(_ -> W, N), full)), 1:3)
    @test adds(3, 4, (false, false, false)) == 81 && adds(3, 4, (true, true, true)) == 144
    @test adds(3, 3, (false, false, false)) == 3 * 2^3
    @test adds(3, 4, (true, false, false)) == 27 + 36 + 36          # Jx 3·3·3, Jy and Jz 3·4·3 with the full axis 1
    @test adds(2, 4, (false, false)) == 27 && adds(2, 4, (true, true)) == 40
    @test adds(1, 4, (false,)) == 9 && adds(1, 4, (true,)) == 11
end
