# WP-100, the state's switchable safety checks: T-1355 to T-1357 (T-1358 is the rerun of T-1355 and
# T-1356 on CUDA, gpu.jl). The problems are em2d_cases.jl's `plasma_step_2d`, ionization_cases.jl's
# `ion_in_E` and shaped_antenna.jl's `shaped_problem` (after it: its helpers).

using ParticleMeshCore: PreconditionError, flagged
using ParticleMeshElectromagnetic: edge_ratio, check_laser_fit, LASER_EDGE_WARN, NA_WARN

"Put the first alive particle of species 1 `k` cells further along x (a write of the arrays from outside the step, without `forget_order!`)."
function displace!(st, k)
    s = st.species[1]
    status, c = Array(s.status), Array(s.cell[1])
    i = findfirst(==(ParticleMeshCore.ALIVE), status)
    c[i] = mod1(c[i] + k, ncells(st.grid)[1])
    copyto!(s.cell[1], c)
    return st
end

"The error `f()` throws, or `nothing`."
thrown(f) = try
    f()
    nothing
catch e
    e
end

function body_T1355(be)
    T = Float64
    prob = plasma_step_2d(T; cells = (12, 10), nsteps = 12)
    p = params(prob)
    state(checks) = (st = EMState(prob, EMNumerics(; current = Esirkepov(), resort = true, checks); backend = be); initialize!(st, p); st)
    # a run within every precondition: nothing flagged, the same bits with every setting
    runs = map(c -> run!(state(c), p, 6), (:run, :step, :off))
    @test allequal(map(state_digest_2d, runs))
    @test all(st -> check_preconditions(st) === nothing, runs)
    @test runs[3].ws[1].flags === nothing && all(st -> flagged(st.ws[1]) == (), runs)
    # a particle written two cells on before the step's sort from the last order: `:run` throws at the end of
    # run!, naming the species and the sort; a loop over step! finds it with check_preconditions
    st = displace!(state(:run), 2)
    e = thrown(() -> run!(st, p, 2))
    @test e isa PreconditionError && occursin("species electron", e.msg) && occursin("resort_by_cell!", e.msg)
    st = displace!(state(:run), 2)
    foreach(k -> step!(st, p, k), 1:2)
    # (with :sorted: the broken sort left a slot out of its bin's segment, which the Reference current then read)
    @test flagged(st.ws[1]) == (:sorted, :resort) && thrown(() -> check_preconditions(st)) isa PreconditionError
    # initialize! starts a run with the flags clear
    initialize!(st, p)
    @test flagged(st.ws[1]) == () && run!(st, p, 2) === st
    # a flag of the second species (set from outside, as its kernels would) is named by that species
    st = state(:run)
    copyto!(st.ws[2].flags, Int32[0, 1, 0])
    e = thrown(() -> check_preconditions(st))
    @test e isa PreconditionError && occursin("species positive: ", e.msg) && !occursin("species electron", e.msg)
    # `:step` stops in the step: the sort's own full-sort comparison (resort_by_cell!'s check) refuses first
    @test thrown(() -> run!(displace!(state(:step), 2), p, 2)) isa ArgumentError
    # `:off`: nothing flagged, nothing thrown
    @test run!(displace!(state(:off), 2), p, 2) isa EMState
    @test_throws ArgumentError EMNumerics(; checks = :sometimes)
end

@testset "T-1355 EMNumerics' checks: one run's bits under :run, :step and :off; a broken sort precondition throws at the end of run! (:run), in the step (:step), never (:off) [A4, WP-100]" begin
    body_T1355(CPU())
end

"A level of constant rate, defined outside the module: no maximum, so not checked."
struct NoPeakLevel{T} <: IonizationLevel{T}
    rate::T
end
ParticleMeshElectromagnetic.ionization_rate_sq(l::NoPeakLevel{T}, E2::T) where {T} = l.rate
ParticleMeshElectromagnetic.level_as(::Type{T}, l::NoPeakLevel) where {T} = NoPeakLevel{T}(T(l.rate))
ParticleMeshElectromagnetic.level_numbers(l::NoPeakLevel) = (; rate = l.rate)
ParticleMeshElectromagnetic.with_level_numbers(::NoPeakLevel, ::Type{S}, x::NTuple{1,Any}) where {S} = NoPeakLevel{S}(S(x[1]))

function body_T1356(be)
    # a Tong–Lin level of field 3, power 1 and suppression 6: r = (3 + √(9 + 72))/2 = 6, so its rate peaks at |E| = 1/2
    for T in (Float32, Float64)
        level = TongLinLevel(one(T) / 2, T(3), one(T), T(6))
        @test rate_peak_ratio(level) == 6
        Ep = level.field / rate_peak_ratio(level)
        # power 2: r = (6 + √(36 + 72))/2 = 3 + 3√3
        @test rate_peak_ratio(TongLinLevel(one(T) / 2, T(3), T(2), T(6))) ≈ 3 + 3 * sqrt(T(3))
        for l in (level, TongLinLevel(one(T) / 2, T(3), T(2), T(6)), ADKLevel(one(T) / 2, T(3), T(2)))
            E = l.field / rate_peak_ratio(l)
            δ = T(1) / 1000
            @test ionization_rate(l, E * (1 - δ)) < ionization_rate(l, E) > ionization_rate(l, E * (1 + δ))
        end
        ionrun(E0, checks) = (prob = ion_in_E(T; E0 = (T(E0), zero(T), zero(T)), levels = (level,), nsteps = 4);
                           st = EMState(prob, EMNumerics(; current = NoCurrent(), checks); backend = be); initialize!(st, params(prob)); (st, params(prob)))
        # the kernel's test on one atom: past the peak by 1 %, with more than 1 % of the level bound, on any level of a chain
        function past(levels, E, b)
            pp = zeros(Int32, 1)
            ParticleMeshElectromagnetic.flag_past_peak!(pp, levels, E * E, b)
            return pp[1] == 1
        end
        @test !past((level,), 99 * Ep / 100, (one(T),)) && past((level,), 101 * Ep / 100, (one(T),))
        @test !past((level,), 2 * Ep, (T(1) / 200,)) && past((level,), 2 * Ep, (T(1) / 50,))
        @test past((NoPeakLevel(one(T)), level), 2 * Ep, (one(T), one(T))) && !past((NoPeakLevel(one(T)), level), 2 * Ep, (one(T), zero(T)))
        # below the peak: nothing; above it, with the level bound: `:run` warns once after the run, `:step` once after step 1
        st, p = ionrun(9 * Ep / 10, :run)
        @test (@test_logs run!(st, p, 4)) === st
        # a flag of the dopant's atoms or electrons is named by them, and clearing the state clears it
        fr = ParticleMeshElectromagnetic.ionization_frame(st)
        for (ws, name) in ((fr.atoms_ws, "the dopant's atoms: "), (fr.electrons_ws, "the dopant's electrons: "))
            copyto!(ws.flags, Int32[1, 0, 0])
            e = thrown(() -> check_preconditions(st))
            @test e isa PreconditionError && occursin(name, e.msg) && occursin("segment", e.msg)
            clear_preconditions!(st)
            @test check_preconditions(st) === nothing
        end
        st, p = ionrun(11 * Ep / 10, :run)
        @test_logs (:warn, r"^the dopant: .*rate maximum") run!(st, p, 4)
        @test ParticleMeshElectromagnetic.ionization_frame(st).peak_warned[] && (@test_logs check_preconditions(st)) === nothing
        initialize!(st, p)       # a new run warns again
        @test !ParticleMeshElectromagnetic.ionization_frame(st).peak_warned[] && Array(ParticleMeshElectromagnetic.ionization_frame(st).past_peak) == [0]
        st, p = ionrun(11 * Ep / 10, :step)
        @test_logs (:warn, r"^the dopant \(read after step 1\): ") run!(st, p, 4)
        # a level type without a maximum is not checked, in the same kernel as one with it (after it in the chain)
        prob = ion_in_E(T; E0 = (11 * Ep / 10, zero(T), zero(T)), levels = (level, NoPeakLevel(one(T))), nsteps = 2)
        st = EMState(prob, EMNumerics(; current = NoCurrent()); backend = be)
        initialize!(st, params(prob))
        @test rate_peak_ratio(NoPeakLevel(one(T))) === nothing
        @test_logs (:warn, r"rate maximum") run!(st, params(prob), 2)
        # an ADK level of negative power (Ar¹⁺ of adk_level with l = m = 1: power −0.14) has a rate that rises
        # with the field everywhere: its ratio is negative, and a field far above field/(3|power|) is not flagged
        neg = ADKLevel(T(1) / 10^4, T(3195) / 10^4, -T(1417) / 10^4)
        Es = T.((1 // 2, 1, 2, 4))
        @test rate_peak_ratio(neg) < 0 && issorted(map(E -> ionization_rate(neg, E), Es))
        prob = ion_in_E(T; E0 = (T(2), zero(T), zero(T)), levels = (neg,), nsteps = 4)
        st = EMState(prob, EMNumerics(; current = NoCurrent()); backend = be)
        initialize!(st, params(prob))
        @test (@test_logs run!(st, params(prob), 4)) === st
        st, p = ionrun(11 * Ep / 10, :off)
        @test run!(st, p, 4) === st && ParticleMeshElectromagnetic.ionization_frame(st).past_peak === nothing
    end
end

@testset "T-1356 a dopant level past its rate maximum while bound is flagged: rate_peak_ratio is the rate's maximum (Tong–Lin and ADK), and a field 10 % past it warns once per run [A4, WP-063, WP-100]" begin
    body_T1356(CPU())
end

@testset "T-1357 the host checks of a state's build: the recorder's box is the grid's, and a laser off its node, not negligible at the box's edge or of a large na warns [A2, A10, WP-100]" begin
    T = Float64
    grid2, grid3 = PeriodicGrid((8, 6), (0.5, 0.5), 3), PeriodicGrid((4, 4, 4), (1.0, 1.0, 1.0), 2)
    @test HistoryRecorder(CPU(), T, grid2, (4.0, 3.0), (1, 0), 4) isa HistoryRecorder
    @test HistoryRecorder(CPU(), T, grid3, (4.0, 4.0, 4.0), (1, 0, 0), 4) isa HistoryRecorder
    @test_throws "not the grid's cells" HistoryRecorder(CPU(), T, grid2, (4.0, 2.5), (1, 0), 4)
    @test_throws "not the grid's cells" HistoryRecorder(CPU(), T, grid3, (4.0, 4.0, 2.0), (1, 0, 0), 4)
    @test_throws "not the grid's cells" HistoryRecorder(CPU(), T, grid2, (4.0 * (1 + 1e-12), 3.0), (1, 0), 4)
    for L in (0.7, 1.3, 2π, 10 / 3)        # a cell size rounded from the length: n·dx is L to an ulp or two
        @test HistoryRecorder(CPU(), T, PeriodicGrid((6, 7), (L / 6, L / 7), 3), (L, L), (1, 0), 4) isa HistoryRecorder
    end
    @test_throws "positive and finite" HistoryRecorder(CPU(), T, grid3, (0.0, 4.0, 4.0), (1, 0, 0), 4)   # #474's example
    # T-906's shaped beam: 4.0e-4 of its peak at the edge of its box 200 high passes, 0.030 in a box 100 high warns
    # (its position, 10, is 0.46 cells from the plane's node, which warns in each)
    shaped(len; na = 3 // 10) = (prob = shaped_problem(T; length = len, na); n = prob.cells;
                                 g = PeriodicGrid(n, prob.length ./ n, 3); (AntennaPlane(prob.lasers[1].position, g, prob.dt), prob.lasers[1]))
    a, l = shaped((200, 200))
    @test edge_ratio(a, l) < LASER_EDGE_WARN
    @test_logs (:warn, r"not on a primal node") check_laser_fit(a, l)
    a, l = shaped((200, 100))
    @test 0.02 < edge_ratio(a, l) < 0.04
    @test_logs (:warn, r"not on a primal node") (:warn, r"transverse edge") check_laser_fit(a, l)
    a, l = shaped((200, 200); na = 6 // 10)
    @test_logs (:warn, r"numerical aperture") match_mode = :any check_laser_fit(a, l)
    @test NA_WARN == 1 / 2
    # a Gaussian laser: the closed form, which is the edge of the same beam as a GaussianBeam profile on the rows
    grid = PeriodicGrid((64, 32), (0.5, 0.5), 3)
    gl(; position = 8.0, waist = 4.0, focus = 8.0) =
        GaussianLaser(; a0 = 1.0, waist, duration = 3.0, delay = 18.0, focus, position, center = 8.0)
    a = AntennaPlane(8.0, grid, 0.2)
    sl = ShapedLaser(; a0 = 1.0, delay = 18.0, focus = 12.0, position = 8.0, center = 8.0, profile = GaussianBeam(; waist = 4.0),
                     envelope = GaussianEnvelope(; duration = 3.0))
    zR = 4.0^2 / 2
    @test edge_ratio(a, gl(; focus = 12.0)) ≈ exp(-8.0^2 / (4.0^2 * (1 + (4.0 / zR)^2))) rtol = 1e-12
    @test edge_ratio(a, sl) ≈ edge_ratio(a, gl(; focus = 12.0)) rtol = 1e-12
    @test_logs (:warn, r"transverse edge") check_laser_fit(a, gl(; waist = 6.0))
    @test_logs check_laser_fit(a, gl(; waist = 2.0))
    # the threshold, 1/100: an edge of 0.015 warns, one of 0.008 does not
    @test 0.014 < edge_ratio(a, gl(; waist = 3.9)) < 0.016 && 0.007 < edge_ratio(a, gl(; waist = 3.65)) < 0.009
    @test_logs (:warn, r"transverse edge") check_laser_fit(a, gl(; waist = 3.9))
    @test_logs check_laser_fit(a, gl(; waist = 3.65))
    @test_logs check_laser_fit(a, gl(; waist = 6.0); periodic = (false,))      # an open axis: its absorber takes the edge
    # 3D, one transverse axis periodic: the edge is that axis's (16 wide), not the shorter open one's (8)
    g3 = PeriodicGrid((16, 32, 16), (0.5, 0.5, 0.5), 3)
    a3 = AntennaPlane(4.0, g3, 0.2)
    l3 = GaussianLaser(; a0 = 1.0, waist = 3.0, duration = 3.0, delay = 18.0, focus = 4.0, position = 4.0, center = (8.0, 4.0))
    @test edge_ratio(a3, l3, (true, false)) ≈ exp(-8.0^2 / 3.0^2) && edge_ratio(a3, l3) ≈ exp(-4.0^2 / 3.0^2)
    @test_logs check_laser_fit(a3, l3; periodic = (true, false))
    @test_logs (:warn, r"transverse edge") check_laser_fit(a3, l3)
    # off the node: the plane is the nearest node, and the laser's position is dropped with a warning (#425)
    @test_logs (:warn, r"not on a primal node") check_laser_fit(AntennaPlane(8.2, grid, 0.2), gl(; position = 8.2, waist = 2.0))
    @test_logs check_laser_fit(AntennaPlane(8.5, grid, 0.2), gl(; position = 8.5, waist = 2.0))
    @test_logs (:warn, r"not on a primal node") check_laser_fit(AntennaPlane(8.005, grid, 0.2), gl(; position = 8.005, waist = 2.0))   # 0.01 cells
    # the NA threshold, 1/2
    @test_logs (:warn, r"numerical aperture") ParticleMeshElectromagnetic.check_aperture(shaped((200, 200); na = 13 // 25)[2])
    @test_logs ParticleMeshElectromagnetic.check_aperture(shaped((200, 200); na = 12 // 25)[2])
    # the state's build checks its lasers: a wide beam on a node warns in a periodic box, not with an open y
    h = 2π / 8
    wide(b) = EMProblem("wide-beam", (64h, 16h), (64, 16), 0.95 * h / sqrt(2), 4, (), 1, (1, 0); boundaries = (:periodic, b),
                        lasers = (GaussianLaser(; a0 = 1.0, waist = 6.0, duration = 3.0, delay = 18.0, focus = 8h, position = 8h, center = 8h),))
    @test_logs (:warn, r"transverse edge") EMState(wide(:periodic), EMNumerics())
    @test_logs EMState(wide(:open), EMNumerics(; absorber = PML(; cells = 4)))
end
