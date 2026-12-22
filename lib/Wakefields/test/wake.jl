# The 2D cases of WP-045 (src/wake.jl, with WP-051's slab read-out and 1D theory, src/slab.jl) and
# WP-052 (src/witness.jl); T-660 to T-665, T-680, T-681 and T-763 moved here with the cases from
# scripts/optim/test (WP-092). T-681 makes two full runs of the witness case (and five short ones) and T-1503 four of the wake case and
# one with duals, about a minute each.
using ForwardDiff: ForwardDiff
using ParticleMeshCore
using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: witness_frame
using Wakefields: WAKE_CASE, WAKE_BOX, SLAB_WINDOWS, WAKE_CONVERGED, SlabWindow, wake_observe, plain_float, WITNESS_CASE, WITNESS_BOX, case_with, golden_max, hann, last_sample, lattice_x,
                  box_weights, SlabSums, accumulate_slab!, slab_values

@testset "T-660 the 1D cold-fluid wake reproduces its linear limit and the optimum k_pτ = 2 [WP-051]" begin
    kp = sqrt(WAKE_CASE.plasma.density)
    for β in (1.0, sqrt(1 - WAKE_CASE.plasma.density))
        lin(τ) = sqrt(2π) / 8 * 0.02^2 * kp * τ * exp(-kp^2 * τ^2 / 8) / β^2
        for τ in (4.0, 6.0, 9.0)
            @test wake1d(0.02, τ; β).J ≈ lin(τ) rtol = 2e-3
        end
        r = wake1d(0.02, 6.0; β)
        @test r.Emax ≈ r.J rtol = 5e-3                                 # a linear wake is a sinusoid, of amplitude J
        τopt, _ = golden_max(τ -> wake1d(0.02, τ; β).J, 3.0, 12.0; tol = 1e-4)
        @test τopt ≈ 2 / kp rtol = 2e-3
    end
    # Nonlinear: at a0 = 1 the optimum is longer.
    @test golden_max(τ -> wake1d(1.0, τ).J, 3.0, 12.0; tol = 1e-3)[1] > 2 / kp + 0.05
    # golden_max on a known parabola.
    @test golden_max(x -> -(x - 1.234)^2, 0.0, 3.0; tol = 1e-8)[1] ≈ 1.234 atol = 1e-7
    x, fx = golden_max(x -> -(x - 1.234)^2, 0.0, 3.0; tol = 1e-2)
    @test fx == -(x - 1.234)^2
end

@testset "T-661 the slab window's Hann weight averages E² of an oscillation to half its square at any phase [WP-051]" begin
    # The weight over 1.5 or 1 periods has a spectral zero at 2ω, the ripple of E²; sampled at the
    # case's Δt the mean of sin² is 1/2 to the quadrature error, at every phase. A boxcar is not.
    ωp, dt = sqrt(WAKE_CASE.plasma.density), 0.95 / sqrt(1 / (2π / 16)^2 + 1 / (4 * 2π / 16)^2)
    Tp = 2π / ωp
    for L in (1.5Tp, Tp), φ in range(0, π; length = 7)
        s = 0:dt:L
        w = hann.(s ./ L)
        @test sum(w .* sin.(ωp .* s .+ φ) .^ 2) / sum(w) ≈ 0.5 atol = 2e-4
    end
    s = 0:dt:(1.3Tp)
    @test maximum(φ -> abs(sum(sin.(ωp .* s .+ φ) .^ 2) / length(s) - 0.5), range(0, π; length = 7)) > 0.02
    @test hann(0.0) == 0 && hann(1.0) == 0 && hann(0.5) ≈ 1 && hann(-0.1) == 0 && hann(1.1) == 0
end

@testset "T-662 the case's resolution keywords keep WP-045's defaults and the antenna's place [WP-051]" begin
    p = wake_problem(7.0, 110.0; nsteps = 1)
    h = 2π / 16
    @test p.cells == (224, 64)
    @test p.dt == 0.95 / sqrt(1 / h^2 + 1 / (4h)^2)
    @test p.lasers[1].position == 6 * (2π / 16)
    @test p.lasers[1].a0 == WAKE_CASE.laser.a0 && p.lasers[1].waist == WAKE_CASE.laser.waist
    q = wake_problem(7.0, 110.0; nsteps = 1, WAKE_CONVERGED...)
    @test q.cells == (14 * 32, 16 * 32 ÷ 2)
    @test q.lasers[1].position == p.lasers[1].position                      # 3λ₀/8 at every ppl
    @test q.length[1] ≈ p.length[1] && q.length[2] ≈ p.length[2]            # the same 14 λ₀ × 16 λ₀ box
    l = wake_problem(7.0, 110.0; nsteps = 1, a0 = 0.3, waist = 1e5).lasers[1]
    @test l.a0 == 0.3 && l.waist == 1e5
    @test wake_problem(7.0, 110.0; nsteps = 1, ppc = (4, 4)).species[1].ppc == (4, 4)
    @test wake_problem(7.0, 110.0; nsteps = 1, ppl = 8, dy_cells = 2).lasers[1].position == 3 * (2π / 8)
    @test wake_problem(7.0f0, 100.0; nsteps = 1).dt isa Float64
    # The antenna is a cell edge only for ppl divisible by 8; a Δy that does not divide the box
    # would shrink it silently. Both refuse.
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, ppl = 20)
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, dy_cells = 3)
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, dy_cells = 6)
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, cells = (225, 64))
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, cells = (224, 64, 1))
    @test wake_problem(7.0, 110.0; nsteps = 1, cells = (448, 32)).cells == (448, 32)
end

@testset "T-663 the slab sums of a synthetic ringing plasma in a moving window give its amplitude [WP-051]" begin
    # E_x = A·cos(ω_p(t − x) + φ) at every lab column, read through a window of 224 columns that
    # starts moving at t = 108 (one column per Δx of time), past a back band of 9 columns.
    A, φ, ωp = 0.37, 0.4, sqrt(WAKE_CASE.plasma.density)
    dx = 2π / 16
    dt = 0.95 / sqrt(1 / dx^2 + 1 / (4dx)^2)
    n1, band = 224, 9
    win = (main = SLAB_WINDOWS.main, early = SLAB_WINDOWS.early, short = SLAB_WINDOWS.short)
    sums = SlabSums{Float64}(length(win))
    E(x, t) = A * cos(ωp * (t - x) + φ)
    prev, shprev = nothing, 0
    for k in 1:ceil(Int, last_sample(win) / dt) + 1
        t = k * dt
        sh = max(0, floor(Int, (t - 108) / dx))
        ex = [E((band + jj + sh - 0.5) * dx, t) for jj in 1:(n1 - band)]
        prev === nothing || accumulate_slab!(sums, win, ex, prev, sh, shprev, band, t, dt, dx, ωp)
        prev, shprev = ex, sh
    end
    v = slab_values(sums, win, dt, dx, 1.0)
    for i in 1:3
        @test all(c -> abs(c - 1) < 0.01, v.coverage[i])
        @test v.slab[i] ≈ A rtol = 2e-3
        @test v.osc[i] ≈ A rtol = 2e-3
    end
    # A field that grows with the delay behind the light front: the early window reads less.
    sums2 = SlabSums{Float64}(2)
    G(x, t) = (1 + (t - x - 72) / 100) * E(x, t)
    prev = nothing
    for k in 1:ceil(Int, last_sample(win) / dt) + 1
        t = k * dt
        sh = max(0, floor(Int, (t - 108) / dx))
        ex = [G((band + jj + sh - 0.5) * dx, t) for jj in 1:(n1 - band)]
        prev === nothing || accumulate_slab!(sums2, (win.main, win.early), ex, prev, sh, shprev, band, t, dt, dx, ωp)
        prev, shprev = ex, sh
    end
    w2 = slab_values(sums2, (win.main, win.early), dt, dx, 1.0)
    @test w2.slab[2] < w2.slab[1]
    @test w2.slab[1] ≈ A * 1.15 rtol = 0.01                                 # the growth at the window's middle, s = 87
    # Exact read-outs: a field that is the lab position (each column must be labelled by its own x)
    # and one that is the delay s = t − x (each sample must sit at t − Δt/2): J² = 2·mean(x²) over
    # the slab's columns, and 2·(87² + L²(1/12 − 1/(2π²))), the mean square of s under a Hann weight
    # of length L = 30 centred on 87.
    for (f, expect) in (((x, t) -> x, sqrt(2 * sum(c -> ((c - 0.5) * dx)^2, ceil(Int, 72 / dx + 0.5):floor(Int, 152 / dx + 0.5)) /
                                             length(ceil(Int, 72 / dx + 0.5):floor(Int, 152 / dx + 0.5)))),
                        ((x, t) -> t - x, sqrt(2 * (87^2 + 30^2 * (1 / 12 - 1 / (2π^2))))))
        s3 = SlabSums{Float64}(1)
        prev = nothing
        for k in 1:ceil(Int, last_sample(win) / dt) + 1
            t = k * dt
            sh = max(0, floor(Int, (t - 108) / dx))
            ex = [f((band + jj + sh - 0.5) * dx, t) for jj in 1:(n1 - band)]
            prev === nothing || accumulate_slab!(s3, (win.main,), ex, prev, sh, shprev, band, t, dt, dx, ωp)
            prev, shprev = ex, sh
        end
        v3 = slab_values(s3, (win.main,), dt, dx, 1.0)
        @test v3.slab[1] ≈ expect rtol = 2e-5
        @test all(c -> abs(c - 1) < 1e-4, v3.coverage[1])
    end
end

@testset "T-664 the box read-out interpolates between the steps around its time [WP-051]" begin
    dt = 0.3
    w = box_weights((5dt, 7.25dt), dt)
    @test w[5] == [(1, 1.0)]
    @test only(w[7])[1] == 2 && only(w[7])[2] ≈ 0.75
    @test only(w[8])[1] == 2 && only(w[8])[2] ≈ 0.25
    @test !haskey(w, 6)
end

@testset "T-665 the dispersive 1D wake reduces to the linear limit where the pulse enters [WP-051]" begin
    # At z = 0 the pulse has not spread yet: the linear limit with the 1/β² factor, to the
    # spectral width's correction (+1.3 % at τ = 9, more at shorter pulses).
    kp, β = sqrt(WAKE_CASE.plasma.density), sqrt(1 - WAKE_CASE.plasma.density)
    lin(a0, τ) = sqrt(2π) / 8 * a0^2 * kp * τ * exp(-kp^2 * τ^2 / 8) / β^2
    @test wake1d_dispersive(0.02, 9.0; x1 = 68.0, x2 = 68.0, nz = 1) ≈ lin(0.02, 9.0) rtol = 0.03
    @test wake1d_dispersive(0.02, 9.0; x1 = 68.0, x2 = 68.0, nz = 1) > lin(0.02, 9.0)
    # Deeper in, the spread pulse drives less, and the optimum over the slab is longer than 2/ω_p.
    @test wake1d_dispersive(0.02, 6.0; x1 = 150.0, x2 = 150.0, nz = 1) < wake1d_dispersive(0.02, 6.0; x1 = 68.0, x2 = 68.0, nz = 1)
    @test 6.6 < golden_max(τ -> wake1d_dispersive(0.02, τ), 5.0, 9.0; tol = 1e-3)[1] < 7.0
    # The nonlinear wake1d at a0 = 1 on its default window (a stored value of this code, WP-051).
    @test wake1d(1.0, 7.0).J ≈ 0.35761 rtol = 1e-4
end

@testset "T-763 the cases' boxes are the reports' boxes [WP-045, WP-052, WP-058]" begin
    # reports/wp-045-wake-optimization.md: τ ∈ [4, 9], x_f ∈ [60, 130], z = (τ/6, x_f/90).
    @test (WAKE_BOX.lo, WAKE_BOX.hi, WAKE_BOX.scale) == ([4.0, 60.0], [9.0, 130.0], [6.0, 90.0])
    # reports/wp-052-fixed-energy-optimization.md: τ ∈ [4, 9], n₀ ∈ [0.04, 0.10], x_c ∈ [30, 50], z = (τ/6, n₀/0.07, x_c/40).
    @test (WITNESS_BOX.lo, WITNESS_BOX.hi, WITNESS_BOX.scale) == ([4.0, 0.04, 30.0], [9.0, 0.10, 50.0], [6.0, 0.07, 40.0])
end

"The problem as its fields in order, down to numbers and names, to compare two problems bit for bit."
leaves(x::Union{Number,Symbol,AbstractString,Nothing}) = Any[x]
leaves(x::Union{Tuple,NamedTuple,AbstractArray}) = reduce(vcat, map(leaves, collect(Any, x)); init = Any[])
leaves(x) = isempty(fieldnames(typeof(x))) ? Any[typeof(x)] : reduce(vcat, (leaves(getfield(x, f)) for f in fieldnames(typeof(x))); init = Any[typeof(x)])

"WP-045's and WP-052's problem written out in numbers, as their scripts built it: 224 × 64 cells of λ₀/16 × λ₀/4, or as given."
function written_out(name, T, nsteps; a0, duration, focus, density, ppl = 16, dy_cells = 4, cells = (224, 64), position = 6 * (2 * T(π) / 16), witness = nothing)
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    hy = dy_cells * h
    dt = T(95) / 100 / sqrt(1 / h^2 + 1 / hy^2)
    pulse = GaussianLaser(; a0 = T(a0), waist = T(10), duration = T(duration), delay = T(54), focus = T(focus), position, center = cells[2] * hy / 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(density), zero(T), (1, 0), (2, 2), z3, z3, 1)
    return EMProblem(name, (cells[1] * h, cells[2] * hy), cells, dt, nsteps, (e,), 1, (1, 0); lasers = (pulse,), boundaries = (:window, :periodic),
                     window = MovingWindow(; start = T(108)), profile = DensityRamp(; vacuum = T(64), ramp = T(8)), witness)
end

@testset "T-1502 the wake and the witness case's files build the problems of WP-045 and WP-052, bit for bit, plain and with duals [A3, WP-045, WP-052, WP-092]" begin
    same(a, b) = isequal(leaves(a), leaves(b))
    d(x, i, n) = ForwardDiff.Dual{Nothing}(x, ntuple(j -> i == j ? one(x) : zero(x), n)...)
    for F in (Float64, Float32), dual in (false, true)
        τ, f = F(7.1), F(103.3)
        dual && ((τ, f) = (d(τ, 1, 2), d(f, 2, 2)))
        T = typeof(τ)
        @test same(wake_problem(τ, f), written_out("wake2d", T, 512; a0 = 1, duration = τ, focus = f, density = 0.1))
        @test same(wake_problem(τ, f; WAKE_CONVERGED..., nsteps = 9),
                   written_out("wake2d", T, 9; a0 = 1, duration = τ, focus = f, density = 0.1, ppl = 32, dy_cells = 2, cells = (448, 256)))
    end
    energy = π * 1.5^2 * 10.0 * 6.0 / 4 * (1 + 1 / (2 * 10.0^2))
    @test WITNESS_CASE.laser.energy == energy == pulse_energy(1.5, 6.0, 10.0)
    for dual in (false, true), (ppl, dy_cells, cells, t_end) in ((16, 4, (224, 64), nothing), (32, 2, (448, 256), 301.3), (40, 5, (560, 128), 301.3))
        τ, n, c = dual ? (d(4.93, 1, 3), d(0.0721, 2, 3), d(36.5, 3, 3)) : (4.93, 0.0721, 36.5)
        T = typeof(τ)
        h = 2 * T(π) / ppl
        yc, hy64 = cells[2] * Float64(ForwardDiff.value(dy_cells * h)) / 2, Float64(ForwardDiff.value(dy_cells * h))
        witness = WitnessBunch(; inject = 150.0, region = ((24.0, 56.0), (yc - hy64, yc + hy64)), ppc = (2, 1), momentum = T(30), center = (T(c), T(yc)), length = T(2))
        a0 = sqrt(T(energy) / (π * 10.0 * τ / 4 * (1 + 1 / (2 * 10.0^2))))
        p = witness_problem(τ, n, c; ppl, dy_cells, t_end)
        t_end === nothing || @test (p.nsteps - 1) * p.dt < t_end <= p.nsteps * p.dt
        @test same(p, written_out("witness2d", T, t_end === nothing ? 830 : p.nsteps; a0, duration = τ, focus = 80, density = n, ppl, dy_cells, cells, position = 6h, witness))
    end
    # the files' own durations, focuses and centre, which the builders' arguments replace
    @test same(EMProblem(WAKE_CASE), written_out("wake2d", Float64, 512; a0 = 1, duration = 6, focus = 90, density = 0.1))
    @test EMProblem(WITNESS_CASE).witness.center[1] == 40 && EMProblem(WITNESS_CASE).lasers[1].duration == 6
    @test witness_problem(5.0, 0.07, 40.0; ppc = (4, 4)).species[1].ppc == (4, 4)
    # the element type follows the arguments, a dual of Float32 included, and a Hessian's nested duals build
    for D in (Float32, ForwardDiff.Dual{Nothing,Float32,3})
        @test witness_problem(D(5), D(0.07), D(40); energy = Float32(energy), focus = 80.0f0).dt isa D
        @test witness_problem(D(5), D(0.07), D(40)).dt isa promote_type(D, Float64)
    end
    n = ForwardDiff.Dual{:outer}(ForwardDiff.Dual{:inner}(7.1, 1.0), ForwardDiff.Dual{:inner}(1.0, 0.0))
    @test plain_float(typeof(n)) == Float64 && wake_problem(n, 103.3).lasers[1].duration === n
    # the witness's keywords reach the bunch: a dual centre alone, and the base Δy's rows whatever `ny`
    @test EMProblem(case_with(WITNESS_CASE; center = d(40.0, 1, 1))).witness.center[1] === d(40.0, 1, 1)
    r1, r2 = (EMProblem(case_with(WITNESS_CASE; ny)).witness.region[2] for ny in (1, 2))
    @test r1[2] - r1[1] ≈ 2 * 2π / 4 && r2[2] - r2[1] ≈ 2 * 2π / 8
    @test EMProblem(case_with(Wakefields.TRAPPED_3D_CASE; steps = 3)).nsteps == 3
    @test case_with(Wakefields.BORN_CASE; steps = 3).time == (; courant = 0.95, steps = 3)
    file = read(case_file("witness-2d"), String)
    @test_throws "length" mktemp((path, io) -> (write(io, replace(file, r"^length = .*$"m => "")); close(io); read_case(path)))
    # the runs' numerics: Reference mode, the grid's fields at the particles, no absorber
    for case in (WAKE_CASE, WITNESS_CASE)
        @test leaves(EMNumerics(case)) == leaves(EMNumerics(; mode = Reference()))
    end
    # t_end and the steps are alternatives, and a witness bunch is for a 2D case of ParticleMesh alone
    @test_throws ArgumentError case_with(WAKE_CASE; steps = 3, t_end = 1.0)
    @test case_with(WAKE_CASE; t_end = 1.0).time == (; courant = 0.95, t_end = 1.0)
    @test_throws ArgumentError case_with(WAKE_CASE; center = 40.0)
    both = Wakefields.with_part(WAKE_CASE, :time, merge(WAKE_CASE.time, (; t_end = 1.0)))
    @test_throws ArgumentError EMProblem(both)
    @test_throws ArgumentError EMProblem(Wakefields.with_part(WITNESS_CASE, :codes, (;)))
    @test_throws ArgumentError EMProblem(Wakefields.with_part(Wakefields.TRAPPED_3D_CASE, :witness, WITNESS_CASE.witness))
    # wavelengths added behind the window would leave the bunch that much further behind the pulse
    @test_throws "extend_wavelengths = 0" EMProblem(case_with(WITNESS_CASE; extend = 1))
    @test EMProblem(case_with(WAKE_CASE; extend = 1)).cells == (240, 64)
end

@testset "T-1503 the wake's read-outs from a run: the numbers WP-051 recorded, the box read-out between two steps, and the slab's refusal and gradient [A3, WP-045, WP-051, WP-092]" begin
    # The recorded run is runs[0] of reports/wp-051-converged-optimization/convergence-tau7.74-focus113.0.json:
    # τ = 7.742, x_f = 112.97 at the case's resolution, with the gradient in both.
    τ, f = 7.742, 112.97
    dt = wake_problem(τ, f; nsteps = 1).dt
    o = wake_observe(τ, f; box_times = (512dt, 512.25dt))
    @test o.nsteps == 703
    @test o.box[1] ≈ 0.25864615074097475 rtol = 1e-9
    @test o.box[1] == wake_amplitude(τ, f)
    @test o.box[2] ≈ 0.75 * o.box[1] + 0.25 * wake_amplitude(τ, f; nsteps = 513) rtol = 1e-12
    slab = (main = 0.3400123374607196, early = 0.3362038446685218, short = 0.3133445537122914, half = 0.33793273564664733)
    osc = (main = 0.34535213453482405, early = 0.33726782815083856, short = 0.30209759915861195, half = 0.3462393711822885)
    for k in keys(slab)
        @test o.slab[k] ≈ slab[k] rtol = 1e-9
        @test o.osc[k] ≈ osc[k] rtol = 1e-9
    end
    @test_throws "not fully sampled" wake_observe(τ, f; windows = (SlabWindow(72, 74, 102, 118),))
    J = slab_amplitude(ForwardDiff.Dual{Nothing}(τ, 6.0, 0.0), ForwardDiff.Dual{Nothing}(f, 0.0, 90.0))   # in z = (τ/6, x_f/90)
    @test ForwardDiff.value(J) ≈ slab.main rtol = 1e-9
    @test collect(ForwardDiff.partials(J)) ≈ [0.01168924489221107, 0.010921104241341234] rtol = 1e-6
end

@testset "T-680 a₀ from the fixed energy inverts laser_energy, with no energy derivative along τ [A3, WP-052]" begin
    for τ in (4.0, 5.5, 9.0), E in (WITNESS_CASE.laser.energy, WITNESS_CASE.laser.energy / 2.25)
        prob = witness_problem(τ, 0.07, 40.0; energy = E)
        @test prob.lasers[1].a0 == a0_for_energy(τ, 10.0; energy = E)
        @test laser_energy(prob.lasers[1]) ≈ E rtol = 4eps()
    end
    # through a dual in τ the energy's derivative is zero and a₀'s is −a₀/(2τ)
    d = ForwardDiff.Dual{Nothing}(6.0, 1.0)
    l = witness_problem(d, 0.07, 40.0).lasers[1]
    @test abs(ForwardDiff.partials(laser_energy(l))[1]) <= 8eps() * WITNESS_CASE.laser.energy
    @test ForwardDiff.partials(l.a0)[1] ≈ -ForwardDiff.value(l.a0) / 12 rtol = 4eps()
    @test a0_for_energy(6.0, 10.0; energy = WITNESS_CASE.laser.energy) ≈ 1.5 rtol = 4eps()
    # the keywords reach the problem
    p = witness_problem(5.0, 0.07, 40.0; inject = 50.0, nsteps = 300, focus = 70.0)
    @test p.witness.inject == 50.0 && p.nsteps == 300 && p.lasers[1].focus == 70.0
    # the fixed-a₀ comparison of witness2d.jl: the energy that holds a₀ gives that a₀
    for τ in (4.0, 7.5)
        @test a0_for_energy(τ, 10.0; energy = WITNESS_CASE.laser.energy * (1.65 / a0_for_energy(τ, 10.0; energy = WITNESS_CASE.laser.energy))^2) ≈ 1.65 rtol = 4eps()
    end
end

@testset "T-681 the witness centre enters through the weights only: one run gives the objective at every centre [A3, WP-047, WP-052]" begin
    st1, p1 = witness_state(5.0, 0.07, 38.0)
    st2, p2 = witness_state(5.0, 0.07, 44.0)
    # lattice_x is the kernel's lattice: the weights it set are the Gaussian of these positions
    for (st, p, c) in ((st1, p1, 38.0), (st2, p2, 44.0))
        x0 = lattice_x(st)
        g = witness_gains(st, p)
        @test length(x0) == length(g.w)
        @test g.w ≈ exp.(-((x0 .- c) ./ WITNESS_CASE.witness.length) .^ 2 ./ 2) rtol = 1e-14
    end
    @test witness_gains(st1, p1).gain == witness_gains(st2, p2).gain            # test particles: the centre does not move them
    @test gain_at_centers(st1, p1, [38.0, 44.0]) ≈ [witness_energy_gain(st1, p1), witness_energy_gain(st2, p2)] rtol = 1e-13
    @test !(witness_energy_gain(st1, p1) ≈ witness_energy_gain(st2, p2))
    @test gain_at_centers(st1, p1, [38.0]; length = 3.0) != gain_at_centers(st1, p1, [38.0])
    @test witness_gain(5.0, 0.07, 38.0; nsteps = 470) == witness_energy_gain(witness_state(5.0, 0.07, 38.0; nsteps = 470)...) > 0
    # a run with duals gives the derivatives at every centre: in the duration those of a run at that centre, in the centre the weights'
    g = ForwardDiff.derivative(τ -> gain_at_centers(witness_state(τ, 0.07, 38.0; nsteps = 470)..., [38.0, 44.0]), 5.0)
    @test abs(g[1]) > 0.01 && !(g[1] ≈ g[2])
    @test g ≈ [ForwardDiff.derivative(τ -> witness_gain(τ, 0.07, c; nsteps = 470), 5.0) for c in (38.0, 44.0)] rtol = 1e-12
    @test ForwardDiff.derivative(c -> gain_at_centers(st1, p1, [c])[1], 38.0) ≈
          (gain_at_centers(st1, p1, [38.001])[1] - gain_at_centers(st1, p1, [37.999])[1]) / 0.002 rtol = 1e-5
    # a centre at which every weight underflows is refused, as witness_energy_gain refuses it, not a NaN
    @test all(iszero, exp.(-((lattice_x(st1) .- 500.0) ./ WITNESS_CASE.witness.length) .^ 2 ./ 2))
    @test_throws "weights vanish" gain_at_centers(st1, p1, [38.0, 500.0])
    # a witness in the window's back band or a lost one is refused, as witness_energy_gain refuses it (last: this changes st1)
    s = witness_frame(st1).species
    cell = Array(s.cell[1])
    first_cell = cell[1]
    cell[1] = 1
    copyto!(s.cell[1], cell)
    @test_throws "back absorber band" gain_at_centers(st1, p1, [40.0])
    cell[1] = first_cell
    copyto!(s.cell[1], cell)
    status = Array(s.status)
    status[1] = ParticleMeshCore.FREE
    copyto!(s.status, status)
    @test_throws "left the box" gain_at_centers(st1, p1, [40.0])
end
