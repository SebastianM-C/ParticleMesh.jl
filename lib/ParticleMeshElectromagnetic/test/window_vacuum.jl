# WP-120: the window's loader leaves the slots of the profile's vacuum free, T-1540 to T-1549. A
# particle there has the weight zero with all its derivatives, so nothing it does reaches a field.
# The static loader (`load_quiet!`) still loads the vacuum's particles and is the reference here.
# The problems are in window_cases.jl and em3d_cases.jl.

using ParticleMeshElectromagnetic: load_window_columns!, injection_column, deposited_workspaces
using ParticleMeshCore: forget_order!

"A species with the engine's static quiet start of `load`'s cosine and ramp on the first `n1` columns of `st`'s box, the vacuum's particles included."
function static_load(st, load, n1, seed)
    T, N, be = eltype(st.ρ), length(load.ppc), get_backend(st.ρ)
    big = PeriodicGrid((n1, Base.tail(ncells(st.grid))...), cellsize(st.grid), guards(st.grid))
    s = Species(be, T, prod(ncells(big)) * prod(load.ppc); q = -one(T), m = one(T), N)
    load_quiet!(s, big, ParticleMeshElectromagnetic.RampedCosine(), load.p, Int.(load.ppc); vdrift = load.vdrift, vth = load.vth, seed, stream = 1)
    return s
end

"Per particle of `s` in the slots `sel`, sorted: its cells (the first moved by `shift`) and the bits of its offsets and weight."
function placed(s, sel, shift = 0)
    N = length(s.cell)
    c = map(a -> Array(a)[sel], s.cell)
    r = map(a -> Array(a)[sel], (s.offset..., s.w))
    return sort([(c[1][i] - shift, ntuple(d -> c[d + 1][i], N - 1)..., map(a -> components(a[i]), r)...) for i in eachindex(c[1])])
end

weightless(w) = all(iszero, components(w))

# --- T-1540 ---------------------------------------------------------------------------------

# The window's loader against the static quiet start of the same columns, for a warm plasma whose
# vacuum ends inside a cell or exactly on a particle: the window holds the static load's particles
# past the vacuum's end, bit for bit, and no others; those it leaves out have the weight zero and
# no derivative of it, by the vacuum's length and the ramp's (the dual's partials); and the count
# advances by every slot offered. A species of density zero whose derivative by the density is
# asked keeps its particles past the vacuum's end: the place decides, not the weight.
function body_T1540(be)
    for T in TYPES, N in (2, 3), vacuum in (43 // 10, 33 // 8), density in (1, 0)
        ε = one(T) / 20
        kw = (; vacuum = seeded(T, vacuum), ramp = seeded(T, 4), density = seeded(T, density), thermal = (ε, ε, ε))
        prob = N == 2 ? window_plasma(T; kw...) : window_plasma_3d(T; kw...)
        st = EMState(prob, EMNumerics(); backend = be)
        load = window_load(st, params(prob), 1)
        origin, ncol = 3, 12                                          # global columns 4 … 15, x from 1.5 to 7.5
        per_column = prod(Base.tail(ncells(st.grid))) * prod(load.ppc)
        sc = Species(be, T, ncol * per_column + 7; q = -one(T), m = one(T), N)
        lost = KernelAbstractions.zeros(be, Int32, 1)
        load_window_columns!(sc, st.grid, load, lost, 1, ncol, origin)
        @test Array(sc.count) == [ncol * per_column] && Array(lost) == [0]
        sb = static_load(st, load, origin + ncol, prob.seed)
        h1 = value_of(cellsize(st.grid)[1])
        there = Array(sb.cell[1]) .> origin
        x = (Array(sb.cell[1]) .- 1 .+ value_of.(Array(sb.offset[1]))) .* h1
        past = x .> value_of(T(vacuum))
        alive = Array(sc.status) .== ParticleMeshCore.ALIVE
        @test 0 < count(alive) < ncol * per_column
        @test all(==(ParticleMeshCore.FREE), Array(sc.status)[.!alive])
        @test placed(sc, alive) == placed(sb, there .& past, origin)
        @test all(weightless, Array(sb.w)[there .& .!past])
        @test density == 0 && T !== D3 || !any(weightless, Array(sc.w)[alive])
    end
end

@testset "T-1540 the window's loader leaves the vacuum's slots free and loads every other particle of the static quiet start bit for bit, N = 2 and 3, all three types [A3, A4, A8, WP-120]" begin
    body_T1540(CPU())
end

# --- T-1541 ---------------------------------------------------------------------------------

# A laser drives the plasma of a moving window, once as loaded and once with the vacuum's
# particles put back by hand: the static load of the plasma columns, weightless particles
# included, written over the initial load. The laser pushes them like the others, and no field
# feels them: in Reference mode, whose currents are sums of integers, the fields are equal bit for
# bit, with atomics of floats to the roundoff of the sums' order. The ramp's length is a dual,
# so the fields' partials are compared too. Both modes in Float32, Reference in the others.
function body_T1541(be)
    for T in TYPES, N in (2, 3), mode in (T === Float32 ? (Reference(), Fast()) : (Reference(),))
        prob = N == 2 ? window_lwfa(T; nsteps = 90, ramp = seeded(T, 8)) : window_lwfa_3d(T; nsteps = 110, ramp = seeded(T, 8))
        state() = N == 2 ? window_state(prob; mode, be) : window_state_3d(prob; mode, be)
        st, full = state(), state()
        p = params(prob)
        s = full.species[1]
        sb = static_load(full, window_load(full, p, 1), injection_column(full.aux.window), prob.seed)
        m = capacity(sb)
        fill!(s.status, ParticleMeshCore.FREE)
        for (a, b) in zip((s.cell..., s.offset..., s.u..., s.w, s.status), (sb.cell..., sb.offset..., sb.u..., sb.w, sb.status))
            copyto!(a, 1, b, 1, m)
        end
        copyto!(s.count, sb.count)
        foreach(forget_order!, deposited_workspaces(full))
        @test alive_count(s) > 3 * alive_count(st.species[1]) / 2 > 0
        run!(st, p, prob.nsteps)
        run!(full, p, prob.nsteps)
        @test maximum(abs ∘ value_of, Array(st.species[1].u[1])) > 1 / 50           # the laser has reached the plasma
        @test window_shifts(st, prob.nsteps) > 0
        # per group of components, to the group's largest value: E and B, and the currents
        worst = maximum(((:Ex, :Ey, :Ez, :Bx, :By, :Bz), (:Jx, :Jy, :Jz))) do group
            pairs = [(Array(st.fields[f]), Array(full.fields[f])) for f in group]
            maximum(maximum(absdiff.(a, b)) for (a, b) in pairs) / maximum(maximum(absmax, b) for (_, b) in pairs)
        end / base_eps(T)
        @info "T-1541 fields with and without the vacuum's particles" T N mode worst
        record!("T-1541 N = $N $(nameof(typeof(mode)))", T, worst, be)
        @test worst <= (mode isa Reference ? 0 : 100)
    end
end

@testset "T-1541 the vacuum's particles put back by hand change no field of a laser-driven window, N = 2 and 3, all three types [A2, A3, A4, A8, WP-120]" begin
    body_T1541(CPU())
end

# --- T-1542 ---------------------------------------------------------------------------------

# A warm plasma whose tail passes c is refused at the start and counted in the refills (T-479,
# #257), but a particle of the vacuum is not there, and its draw is neither. The vacuum first
# covers the initial load, then its end comes in through the refills.
function body_T1542(be)
    for T in TYPES, N in (2, 3)
        hot = (T(1) / 2, T(1) / 2, T(1) / 2)
        problem(vacuum) = N == 2 ? window_plasma(T; vacuum, thermal = hot) : window_plasma_3d(T; vacuum, thermal = hot)
        state(prob) = N == 2 ? window_state(prob; be) : window_state_3d(prob; be)
        @test_throws ArgumentError state(problem(4))
        prob = problem(14)                                             # the box is 12 long
        st, p = state(prob), params(prob)
        alive() = alive_count(st.species[1])
        @test alive() == 0 && window_superluminal(st) == (0,)
        hx = value_of(cellsize(st.grid)[1])
        inside(k) = (injection_column(st.aux.window) + window_shifts(st, k)) * hx > 14 # the column's far edge is past the vacuum
        k = 0
        while !inside(k + 1)
            step!(st, p, k += 1)
        end
        @test k > 1 && window_shifts(st, k) > 0
        @test alive() == 0 && window_superluminal(st) == (0,) && window_lost(st) == (0,)
        for _ in 1:12
            step!(st, p, k += 1)
        end
        @test alive() > 0 && window_superluminal(st)[1] > 0
    end
end

@testset "T-1542 a superluminal draw in the vacuum is neither refused nor counted, one past it is, N = 2 and 3, all three types [A2, A8, WP-120]" begin
    body_T1542(CPU())
end
