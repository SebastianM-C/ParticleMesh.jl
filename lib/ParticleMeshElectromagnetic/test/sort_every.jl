# The sort period of the step, `EMNumerics(; sort_every)` (WP-106, WP-116): T-1393 to T-1395. The
# plasmas are those of the 1D, 2D and 3D step tests (`beams_1d`, `plasma_step_2d`, em2d_cases.jl;
# `plasma_step_3d`, em3d_cases.jl), two species each, drifting across cells and seams. With a moving
# window and a dopant: T-1492 to T-1494, resort_step.jl. The place that the step sorts by: T-1637 (WP-129).

"The state of `prob` in `mode` with `sort_every`, initialized."
function sort_every_state(prob; mode = Reference(), sort_every, be = CPU(), kw...)
    st = EMState(prob, EMNumerics(; mode, sort_every, kw...); backend = be)
    initialize!(st, prob)
    return st
end

sort_every_problem(::Val{1}, ::Type{T}) where {T} = beams_1d(T)
sort_every_problem(::Val{2}, ::Type{T}) where {T} = plasma_step_2d(T; nsteps = 14)
sort_every_problem(::Val{3}, ::Type{T}) where {T} = plasma_step_3d(T; nsteps = 12)

# The Reference current is the same sum in any order of the slots, so the sort decides only when the
# particles are in order: the runs with every period hold the same particles and the same fields, bit
# for bit, and a period K sorts in steps 1, K + 1, 2K + 1, ... and no others: there every species' workspace
# has its permutation written anew.
function body_T1393(be)
    for N in (1, 2, 3), T in TYPES
        prob = sort_every_problem(Val(N), T)
        p = params(prob)
        periods = (1, 0, 3, 4)
        sts = map(K -> sort_every_state(prob; sort_every = K, be), periods)
        steps = min(prob.nsteps, 14)
        ordered = map(_ -> Int[], periods)
        for k in 1:steps, (st, o) in zip(sts, ordered)
            foreach(ws -> fill!(ws.perm, 0), st.ws)
            step!(st, p, k)
            sorted = map(ws -> sort(Array(ws.perm)) == 1:length(ws.perm), st.ws)
            @test allequal(sorted)
            all(sorted) && push!(o, k)
        end
        @test map(collect, ordered) == (collect(1:steps), Int[], collect(1:3:steps), collect(1:4:steps))
        @test all(st -> same_state(st, sts[1]), sts[2:end])
    end
end

@testset "T-1393 with Reference() every sort period gives the same particles and the same fields bit for bit, and sorts at steps 1, K + 1, 2K + 1, ..., in 1D, 2D and 3D, Float32, Float64 and Dual{Float32,3} [A4, WP-106, WP-116]" begin
    body_T1393(CPU())
end

# The place the step sorts by is the one its push brings a particle to when the fields leave its momentum as it
# is: exactly, seams included. In fields some particles end in another cell, which no result shows (T-1393).
@testset "T-1637 the step sorts by the place its push is about to reach: without fields every particle arrives there exactly, in 2D and 3D [A4, A8, WP-129]" begin
    for T in (Float32, Float64), N in (2, 3)
        st = sort_every_state(sort_every_problem(Val(N), T); sort_every = 1)
        (; grid, dt, numerics) = st
        dt_dx, n = map(h -> dt / h, grid.dx), Int32.(grid.n)
        crossed = map(st.species) do s
            place(i) = (ParticleMeshCore.particle_cell(s, i, Val(N)), ParticleMeshCore.particle_offset(s, i, Val(N)))
            slots = 1:capacity(s)
            before = map(place, slots)
            ahead = map(i -> ParticleMeshElectromagnetic.PushedPosition(dt_dx, n)(s, i), slots)
            ParticleMeshCore.launcher(ParticleMeshElectromagnetic.push_kernel!, CPU(), nothing)(s, map(zero, st.fields), numerics.pusher, numerics.shape,
                                                                                                 Int32(guards(grid)), s.q / s.m * dt / 2, dt_dx, n; ndrange = capacity(s))
            KernelAbstractions.synchronize(CPU())
            @test alive_count(s) == capacity(s) && map(place, slots) == ahead
            count(map((a, b) -> a[1] != b[1], ahead, before))
        end
        @test sum(crossed) > 0
    end
end

# In Fast() the order is that of the atomic adds: Gauss's law holds after every step to T-950's
# roundoff, the particles' weights are the same multiset as without a sort, and the fields
# agree with the run without one to T-951's roundoff.
function body_T1394(be)
    C = emC("T-950")
    for T in (Float32, Float64), K in (1, 4)
        prob = plasma_step_3d(T; amplitude = seeded(T, 1 / 10))
        st = sort_every_state(prob; mode = Fast(), sort_every = K, be)
        ref = sort_every_state(prob; mode = Fast(), sort_every = 0, be)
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

# What a period may be, its default, and what ignores it: a state without a current, whose steps read no
# order (no sort at all, but for the ones a window's shift and a birth need).
@testset "T-1395 the sort period is refused below zero, resort = true needs a period of 1, and a state without a current does not sort [A4, A10, WP-106, WP-116]" begin
    @test_throws ArgumentError EMNumerics(; sort_every = -1)
    @test EMNumerics(; sort_every = 5).sort_every == 5
    @test EMNumerics().sort_every == 4
    @test_throws "sort_every = 1" EMNumerics(; resort = true)
    @test EMNumerics(; resort = true, sort_every = 1).resort
    prob = plasma_step_2d(Float32; nsteps = 6)
    st = sort_every_state(prob; sort_every = 1, current = NoCurrent())
    @test all(sorted_state.(st.species, st.ws, Ref(st.grid.n)))       # initialize! sorts for the charge
    run!(st, params(prob), 6)
    @test !any(sorted_state.(st.species, st.ws, Ref(st.grid.n)))
end
