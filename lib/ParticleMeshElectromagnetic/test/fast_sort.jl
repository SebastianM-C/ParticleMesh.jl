# WP-106: Fast() mode's sort period, `EMNumerics(; fast_sort)`: T-1393 to T-1395. The plasmas
# are those of the 2D and 3D step tests (`plasma_step_2d`, em2d_cases.jl; `plasma_step_3d`,
# em3d_cases.jl), two species each, drifting across cells and seams.

"The state of `prob` with Esirkepov, quadratic, `mode` and `fast_sort`, initialized."
function fast_sort_state(prob; mode = Fast(), fast_sort = 0, be = CPU())
    st = EMState(prob, EMNumerics(; mode, fast_sort); backend = be)
    initialize!(st, prob)
    return st
end

fast_sort_problem(::Val{2}, ::Type{T}; nsteps = 20) where {T} = plasma_step_2d(T; nsteps)
fast_sort_problem(::Val{3}, ::Type{T}; nsteps = 12) where {T} = plasma_step_3d(T; nsteps)

"Every particle array, field and `K` of a state, on the host, for a comparison of bits."
fast_sort_arrays(st) = (map(s -> map(Array, (s.cell..., s.offset..., s.u..., s.w, s.status)), st.species)...,
                        map(c -> Array(getfield(st.fields, c)), (:Ex, :Ey, :Ez, :Bx, :By, :Bz, :Jx, :Jy, :Jz))..., Array(st.K))

# The sort period does the sort `step!` names and nothing else: a run with `fast_sort = K` is, bit
# for bit, the run with no period whose species are sorted by hand (`sort_by_cell!` with the
# state's workspaces) before steps 1, K + 1, 2K + 1, ... On one thread the atomic adds of Fast() run
# in slot order, so the two runs are the same bits; with more threads they agree to the roundoff of
# T-951's scale.
function body_T1393(be)
    for N in (2, 3), T in (Float32, Float64), K in (1, 3, 7)
        prob = fast_sort_problem(Val(N), T)
        p = params(prob)
        a = fast_sort_state(prob; fast_sort = K, be)
        b = fast_sort_state(prob; fast_sort = 0, be)
        sorted_steps = Int[]
        for k in 1:prob.nsteps
            if (k - 1) % K == 0
                push!(sorted_steps, k)
                foreach((s, ws) -> sort_by_cell!(s, b.grid, ws), b.species, b.ws)
            end
            step!(a, p, k)
            step!(b, p, k)
        end
        @test sorted_steps[1] == 1 && length(sorted_steps) == cld(prob.nsteps, K)
        x, y = fast_sort_arrays(a), fast_sort_arrays(b)
        if be isa CPU && Threads.nthreads() == 1
            @test all(map(==, x, y))
        else
            n_species = length(a.species)
            scale = sqrt(prod(prob.species[1].ppc))
            worst = maximum(n_species+1:n_species+9) do j
                Float64(maximum(abs, x[j] .- y[j]) / (eps(T) * max(maximum(abs, y[j]), eps(T)) * prob.nsteps * scale))
            end
            @test worst <= emC("T-951")
        end
    end
end

@testset "T-1393 Fast() with a sort period is the run without one whose species are sorted by hand before steps 1, K + 1, 2K + 1, ..., in 2D and 3D, Float32 and Float64, K = 1, 3, 7 [A4, WP-106]" begin
    body_T1393(CPU())
end

# The period sorts and changes nothing else: Gauss's law holds after every step to T-950's
# roundoff, the particles' weights are the same multiset as without the period, and the fields
# agree with the run without it to T-951's roundoff.
function body_T1394(be)
    C = emC("T-950")
    for T in (Float32, Float64), K in (1, 4)
        prob = plasma_step_3d(T; amplitude = seeded(T, 1 / 10))
        st = fast_sort_state(prob; fast_sort = K, be)
        ref = fast_sort_state(prob; fast_sort = 0, be)
        p = params(prob)
        worst = 0.0
        for k in 1:prob.nsteps
            step!(st, p, k)
            step!(ref, p, k)
            r = gauss_residual_3d_step(st)
            worst = max(worst, r.res / (base_eps(T) * r.scale * sqrt(k + 1)))
        end
        record!("T-1394", T, worst, be)
        @test worst <= C
        @test all(zip(st.species, ref.species)) do (s, t)
            alive(a) = Array(a.status) .== ParticleMeshCore.ALIVE
            sort(Array(s.w)[alive(s)]) == sort(Array(t.w)[alive(t)])
        end
        scale = sqrt(prod(prob.species[1].ppc))
        A = map(c -> Array(getfield(ref.fields, c)), (:Ex, :Ey, :Ez, :Bx, :By, :Bz))
        F = map(c -> Array(getfield(st.fields, c)), (:Ex, :Ey, :Ez, :Bx, :By, :Bz))
        m = maximum(a -> maximum(abs, a), A)
        @test maximum(((a, f),) -> maximum(abs, a .- f), zip(A, F)) / (eps(T) * m * prob.nsteps * scale) <= emC("T-951")
    end
end

@testset "T-1394 with a sort period Fast() keeps Gauss's law to roundoff after every 3D step, the same particles, and the fields of the run without it to roundoff [A2, A4, A7, WP-106]" begin
    body_T1394(CPU())
end

@testset "T-1395 the sort period is refused below zero, and Reference(), and Fast() on a type without atomics, ignore it: the same bits as without it [A4, A10, WP-106]" begin
    @test_throws ArgumentError EMNumerics(; fast_sort = -1)
    @test EMNumerics(; fast_sort = 5).fast_sort == 5
    @test EMNumerics().fast_sort == 0
    for (mode, T) in ((Reference(), Float32), (Fast(), Dual{Nothing,Float32,3}))
        prob = plasma_step_2d(T; nsteps = 6)
        p = params(prob)
        a = fast_sort_state(prob; mode, fast_sort = 2)
        b = fast_sort_state(prob; mode, fast_sort = 0)
        for k in 1:prob.nsteps
            step!(a, p, k)
            step!(b, p, k)
        end
        @test all(map(==, fast_sort_arrays(a), fast_sort_arrays(b)))
    end
end
