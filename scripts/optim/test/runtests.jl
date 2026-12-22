# Tests of the optimization layer (WP-058) and the cases (WP-051, WP-052):
#   julia +1.13 --project=scripts scripts/optim/test/runtests.jl
using Test
using ForwardDiff: ForwardDiff
using OptimizationMadNLP: MadNLPOptimizer
using MadNLP: MadNLP
include(joinpath(@__DIR__, "..", "problem.jl"))

@testset "T-760 a case problem is maximized by L-BFGS-B in scaled coordinates, inside the box and on its bounds [WP-058]" begin
    # A concave quadratic in physical units with its maximum at (7.7, 113), inside WP-045's box.
    box = (lo = [4.0, 60.0], hi = [9.0, 130.0], scale = [6.0, 90.0])
    Jq(τ, f) = -(τ - 7.7)^2 - ((f - 113) / 10)^2 - (τ - 7.7) * (f - 113) / 20
    prob = case_problem(Jq, box, (4.5, 70.0))
    @test prob.u0 == [4.5 / 6.0, 70.0 / 90.0] && prob.lb == box.lo ./ box.scale && prob.ub == box.hi ./ box.scale
    @test prob.sense === MaxSense
    @test prob.f(prob.u0, prob.p) == Jq(4.5, 70.0)                       # the problem's objective is J, not −J
    rec = Record(prob, LBFGSB())
    sol = solve(prob, LBFGSB(); callback = rec, maxiters = 50, reltol = 1e-9)
    @test sol.retcode == ReturnCode.Success
    @test sol.u .* box.scale ≈ [7.7, 113.0] atol = 1e-6
    @test sol.objective ≈ 0 atol = 1e-12
    @test sol.objective == maximum(rec.objective) == Jq((sol.u .* box.scale)...)
    # The record holds every point L-BFGS-B evaluated, the start first, with J there (not the −J the
    # solver minimizes), and times that do not decrease.
    @test rec.u[1] == prob.u0 && rec.u[end] == sol.u
    @test rec.objective == [Jq((u .* box.scale)...) for u in rec.u]
    @test issorted(rec.seconds) && length(rec.seconds) == length(rec.u) == sol.stats.fevals
    @test path(rec, box.scale)[end] == Dict("z" => sol.u, "phys" => sol.u .* box.scale, "J" => sol.objective)
    # A point costs L-BFGS-B a plain run for the value and a run with duals for the gradient. The 1
    # is prob.f above.
    @test runs(prob.p.timer, "plain run").n == length(rec.u) + 1
    @test runs(prob.p.timer, "run with duals").n == length(rec.u)
    @test runs(TimerOutput(), "plain run") == (; n = 0, seconds = nothing)
    # `runs` gives the mean seconds of a section, and the record's seconds count from its making.
    slept = TimerOutput()
    total = @elapsed for _ in 1:4
        @timeit slept "plain run" sleep(0.05)
    end
    @test runs(slept, "plain run").n == 4 && 0.045 <= runs(slept, "plain run").seconds <= total / 4
    t0 = time()
    timed = Record(prob, LBFGSB())
    solve(prob, LBFGSB(); callback = timed, maxiters = 50, reltol = 1e-9)
    @test 0 <= timed.seconds[1] <= timed.seconds[end] <= time() - t0
    # A verbose record prints each call, a quiet one nothing.
    printed = mktemp() do file, io
        redirect_stdout(io) do
            Record(prob, LBFGSB(); verbose = true)((; u = [1.0, 2.0], objective = -3.0))
            Record(prob, LBFGSB())((; u = [7.0, 8.0], objective = -9.0))
        end
        close(io)
        read(file, String)
    end
    @test occursin("point 1: u = [1.0, 2.0]  objective = 3.0", printed) && !occursin("7.0", printed)
    # The tolerance reaches the solver: a loose one stops earlier.
    loose = Record(prob, LBFGSB())
    solve(prob, LBFGSB(); callback = loose, maxiters = 50, reltol = 1e-1)
    @test length(loose.u) < length(rec.u)
    @test solve(prob, LBFGSB(); maxiters = 1, reltol = 1e-12).retcode == ReturnCode.MaxIters
    # The maximum outside the box: the solution sits on the bound τ = 6 (then 9 from the other side
    # for a maximum beyond it), with the other parameter at its constrained optimum
    # f = 113 − 2.5(τ − 7.7) and the gradient pointing out of the box.
    for (b, τb, sgn) in (((lo = [4.0, 60.0], hi = [6.0, 130.0], scale = box.scale), 6.0, 1), ((lo = [8.5, 60.0], hi = [9.0, 130.0], scale = box.scale), 8.5, -1))
        pb = case_problem(Jq, b, (b.lo[1] + 0.1, 70.0))
        sb = solve(pb, LBFGSB(); maxiters = 100, reltol = 1e-9)
        @test sb.u[1] * 6.0 == τb
        @test sb.u[2] * 90.0 ≈ 113 - 2.5 * (τb - 7.7) atol = 1e-6
        @test sign(value_gradient(pb, sb.u)[2][1]) == sgn
    end
    # A start outside the box is projected into it first, and no point leaves the box.
    out = case_problem(Jq, box, (12.0, 20.0))
    rec = Record(out, LBFGSB())
    sol = solve(out, LBFGSB(); callback = rec, maxiters = 100, reltol = 1e-9)
    @test rec.u[1] == [9.0 / 6.0, 60.0 / 90.0]
    @test all(u -> all(out.lb .<= u .<= out.ub), rec.u)
    @test sol.u .* box.scale ≈ [7.7, 113.0] atol = 1e-6
end

@testset "T-761 the gradient of a case problem is the chain rule in z, from one run with duals [WP-058]" begin
    box = (lo = [4.0, 60.0], hi = [9.0, 130.0], scale = [6.0, 90.0])
    Jx(τ, f) = τ^2 * sin(f / 30) + τ * f / 100
    prob = case_problem(Jx, box, (6.5, 95.0))
    z = prob.u0
    v, g = value_gradient(prob, z)
    τ, f = z .* box.scale
    @test v == Jx(τ, f)
    @test g ≈ [(2τ * sin(f / 30) + f / 100) * 6.0, (τ^2 * cos(f / 30) / 30 + τ / 100) * 90.0] rtol = 1e-13
    @test g ≈ ForwardDiff.gradient(w -> Jx((w .* box.scale)...), z) rtol = 1e-14
    @test runs(prob.p.timer, "run with duals").n == 1 && runs(prob.p.timer, "plain run").n == 0
    @test run_kind(z) == "plain run" && run_kind(ForwardDiff.Dual.(z, 1.0)) == "run with duals"
    # The scale is the problem's parameter: the objective reads it from `p`.
    @test prob.f(z, (; scale = 2 .* box.scale, timer = TimerOutput())) == Jx(13.0, 190.0)
    # A timer passed in is the one the runs go to.
    timer = TimerOutput()
    shared = case_problem(Jx, box, (6.5, 95.0); timer)
    shared.f(z, shared.p)
    @test runs(timer, "plain run").n == 1
end

@testset "T-762 the record turns the −J that L-BFGS-B reports back into J, and MadNLP solves the same problem [WP-058]" begin
    box = (lo = [4.0, 60.0], hi = [9.0, 130.0], scale = [6.0, 90.0])
    Jq(τ, f) = 3 - (τ - 7.7)^2 - ((f - 113) / 10)^2
    prob = case_problem(Jq, box, (4.5, 70.0))
    # L-BFGS-B has no sense of its own: Optimization.jl gives it −J, and its callback too (#441).
    raw = Float64[]
    solve(prob, LBFGSB(); callback = (state, args...) -> (push!(raw, state.objective); false), maxiters = 50)
    @test !OptimizationBase.supports_sense(LBFGSB()) && Record(prob, LBFGSB()).negated
    @test raw[1] == -Jq(4.5, 70.0)
    # A record of a minimization is left as it is.
    pmin = OptimizationProblem(OptimizationFunction((z, p) -> sum(abs2, z .- 0.3), AutoForwardDiff()), [0.9, 0.1]; lb = [0.0, 0.0], ub = [1.0, 1.0])
    rmin = Record(pmin, LBFGSB())
    smin = solve(pmin, LBFGSB(); callback = rmin, maxiters = 50)
    @test !rmin.negated && rmin.objective[1] == sum(abs2, [0.9, 0.1] .- 0.3) && rmin.objective[end] == smin.objective
    # MadNLP with a limited-memory Hessian (an interior-point method) reaches the same maximum.
    sol = solve(prob, MadNLPOptimizer(; hessian_approximation = MadNLP.CompactLBFGS); maxiters = 100, verbose = false)
    @test sol.retcode == ReturnCode.Success
    @test sol.u .* box.scale ≈ [7.7, 113.0] atol = 1e-5
    @test sol.objective ≈ 3 atol = 1e-9
end

include(joinpath(@__DIR__, "..", "wake2d_case.jl"))
include(joinpath(@__DIR__, "..", "slab.jl"))

@testset "T-660 the 1D cold-fluid wake reproduces its linear limit and the optimum k_pτ = 2 [WP-051]" begin
    kp = sqrt(CASE.density)
    for β in (1.0, sqrt(1 - CASE.density))
        lin(τ) = sqrt(2π) / 8 * 0.02^2 * kp * τ * exp(-kp^2 * τ^2 / 8) / β^2
        for τ in (4.0, 6.0, 9.0)
            @test wake1d(0.02, τ; β).J ≈ lin(τ) rtol = 2e-3
        end
        τopt, _ = golden_max(τ -> wake1d(0.02, τ; β).J, 3.0, 12.0; tol = 1e-4)
        @test τopt ≈ 2 / kp rtol = 2e-3
    end
    # Nonlinear: at a0 = 1 the optimum is longer.
    @test golden_max(τ -> wake1d(1.0, τ).J, 3.0, 12.0; tol = 1e-3)[1] > 2 / kp + 0.05
    # golden_max on a known parabola.
    @test golden_max(x -> -(x - 1.234)^2, 0.0, 3.0; tol = 1e-8)[1] ≈ 1.234 atol = 1e-7
end

@testset "T-661 the slab window's Hann weight averages E² of an oscillation to half its square at any phase [WP-051]" begin
    # The weight over 1.5 or 1 periods has a spectral zero at 2ω, the ripple of E²; sampled at the
    # case's Δt the mean of sin² is 1/2 to the quadrature error, at every phase. A boxcar is not.
    ωp, dt = sqrt(CASE.density), 0.95 / sqrt(1 / (2π / 16)^2 + 1 / (4 * 2π / 16)^2)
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
    @test p.cells == CASE.cells
    @test p.dt == 0.95 / sqrt(1 / h^2 + 1 / (4h)^2)
    @test p.lasers[1].position == 6 * (2π / 16)
    @test p.lasers[1].a0 == CASE.a0 && p.lasers[1].waist == CASE.waist
    q = wake_problem(7.0, 110.0; nsteps = 1, CONVERGED...)
    @test q.cells == (14 * 32, 16 * 32 ÷ 2)
    @test q.lasers[1].position == p.lasers[1].position                      # 3λ₀/8 at every ppl
    @test q.length[1] ≈ p.length[1] && q.length[2] ≈ p.length[2]            # the same 14 λ₀ × 16 λ₀ box
    @test wake_problem(7.0, 110.0; nsteps = 1, a0 = 0.3, waist = 1e5).lasers[1].a0 == 0.3
    # The antenna is a cell edge only for ppl divisible by 8; a Δy that does not divide the box
    # would shrink it silently. Both refuse.
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, ppl = 20)
    @test_throws ArgumentError wake_problem(7.0, 110.0; nsteps = 1, dy_cells = 3)
    @test wake_problem(7.0, 110.0; nsteps = 1, dy_cells = 3, cells = (224, 85)).cells == (224, 85)
end

@testset "T-663 the slab sums of a synthetic ringing plasma in a moving window give its amplitude [WP-051]" begin
    # E_x = A·cos(ω_p(t − x) + φ) at every lab column, read through a window of 224 columns that
    # starts moving at t = 108 (one column per Δx of time), past a back band of 9 columns.
    A, φ, ωp = 0.37, 0.4, sqrt(CASE.density)
    dx = 2π / 16
    dt = 0.95 / sqrt(1 / dx^2 + 1 / (4dx)^2)
    n1, band = 224, 9
    win = (main = WINDOWS.main, early = WINDOWS.early, short = WINDOWS.short)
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
    kp, β = sqrt(CASE.density), sqrt(1 - CASE.density)
    lin(a0, τ) = sqrt(2π) / 8 * a0^2 * kp * τ * exp(-kp^2 * τ^2 / 8) / β^2
    @test wake1d_dispersive(0.02, 9.0; x1 = 68.0, x2 = 68.0, nz = 1) ≈ lin(0.02, 9.0) rtol = 0.03
    @test wake1d_dispersive(0.02, 9.0; x1 = 68.0, x2 = 68.0, nz = 1) > lin(0.02, 9.0)
    # Deeper in, the spread pulse drives less, and the optimum over the slab is longer than 2/ω_p.
    @test wake1d_dispersive(0.02, 6.0; x1 = 150.0, x2 = 150.0, nz = 1) < wake1d_dispersive(0.02, 6.0; x1 = 68.0, x2 = 68.0, nz = 1)
    @test 6.6 < golden_max(τ -> wake1d_dispersive(0.02, τ), 5.0, 9.0; tol = 1e-3)[1] < 7.0
    # The nonlinear wake1d at a0 = 1 on its default window (a stored value of this code, WP-051).
    @test wake1d(1.0, 7.0).J ≈ 0.35761 rtol = 1e-4
end
# Tests of the WP-052 fixed-energy case (witness2d_case.jl): two full runs of the case, about a minute.
include(joinpath(@__DIR__, "..", "witness2d_case.jl"))

@testset "T-763 the cases' boxes are the reports' boxes [WP-045, WP-052, WP-058]" begin
    # reports/wp-045-wake-optimization.md: τ ∈ [4, 9], x_f ∈ [60, 130], z = (τ/6, x_f/90).
    @test (WAKE_BOX.lo, WAKE_BOX.hi, WAKE_BOX.scale) == ([4.0, 60.0], [9.0, 130.0], [6.0, 90.0])
    # reports/wp-052-fixed-energy-optimization.md: τ ∈ [4, 9], n₀ ∈ [0.04, 0.10], x_c ∈ [30, 50], z = (τ/6, n₀/0.07, x_c/40).
    @test (WITNESS_BOX.lo, WITNESS_BOX.hi, WITNESS_BOX.scale) == ([4.0, 0.04, 30.0], [9.0, 0.10, 50.0], [6.0, 0.07, 40.0])
end

@testset "T-680 a₀ from the fixed energy inverts laser_energy, with no energy derivative along τ [A3, WP-052]" begin
    for τ in (4.0, 5.5, 9.0), E in (WCASE.energy, WCASE.energy / 2.25)
        prob = witness_problem(τ, 0.07, 40.0; energy = E)
        @test prob.lasers[1].a0 == a0_at_energy(τ; energy = E)
        @test laser_energy(prob.lasers[1]) ≈ E rtol = 4eps()
    end
    # through a dual in τ the energy's derivative is zero and a₀'s is −a₀/(2τ)
    d = ForwardDiff.Dual{Nothing}(6.0, 1.0)
    l = witness_problem(d, 0.07, 40.0).lasers[1]
    @test abs(ForwardDiff.partials(laser_energy(l))[1]) <= 8eps() * WCASE.energy
    @test ForwardDiff.partials(l.a0)[1] ≈ -ForwardDiff.value(l.a0) / 12 rtol = 4eps()
    @test a0_at_energy(6.0) ≈ 1.5 rtol = 4eps()
    # the keywords reach the problem
    p = witness_problem(5.0, 0.07, 40.0; inject = 50.0, nsteps = 300, focus = 70.0)
    @test p.witness.inject == 50.0 && p.nsteps == 300 && p.lasers[1].focus == 70.0
    # the fixed-a₀ comparison of witness2d.jl: the energy that holds a₀ gives that a₀
    for τ in (4.0, 7.5)
        @test a0_at_energy(τ; energy = WCASE.energy * (1.65 / a0_at_energy(τ))^2) ≈ 1.65 rtol = 4eps()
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
        @test g.w ≈ exp.(-((x0 .- c) ./ WCASE.length) .^ 2 ./ 2) rtol = 1e-14
    end
    @test witness_gains(st1, p1).gain == witness_gains(st2, p2).gain            # test particles: the centre does not move them
    @test gain_at_centers(st1, p1, [38.0, 44.0]) ≈ [witness_energy_gain(st1, p1), witness_energy_gain(st2, p2)] rtol = 1e-13
    @test !(witness_energy_gain(st1, p1) ≈ witness_energy_gain(st2, p2))
    # a centre at which every weight underflows is refused, as witness_energy_gain refuses it, not a NaN
    @test all(iszero, exp.(-((lattice_x(st1) .- 500.0) ./ WCASE.length) .^ 2 ./ 2))
    @test_throws "weights vanish" gain_at_centers(st1, p1, [38.0, 500.0])
    # a lost witness is refused, as witness_energy_gain refuses it (last: this changes st1)
    s = ParticleMeshElectromagnetic.witness_frame(st1).species
    status = Array(s.status)
    status[1] = ParticleMeshElectromagnetic.ParticleMeshCore.FREE
    copyto!(s.status, status)
    @test_throws ArgumentError gain_at_centers(st1, p1, [40.0])
end

@testset "T-682 the interior-maximum test of the run's slices refuses one-sided and flat slices [WP-052]" begin
    xs = [0.9, 0.95, 1.0, 1.05, 1.1]
    @test is_interior_max(xs, [1.0, 2.0, 3.0, 2.5, 1.0], 1.0, 3.0)
    @test !is_interior_max(xs, [1.0, 2.0, 3.0, 3.5, 1.0], 1.0, 3.0)                 # higher on one side
    @test !is_interior_max(xs, [1.0, 2.0, 3.0, 3.0, 1.0], 1.0, 3.0)                 # a tie
    @test !is_interior_max([1.0, 1.05, 1.1], [3.0, 2.0, 1.0], 1.0, 3.0)             # one side only (cut by a bound)
    @test !is_interior_max([0.9, 1.1], [1.0, 1.0], 1.0, 3.0)                        # the optimum not in the slice
    @test !is_interior_max(xs, [1.0, 2.0, 2.9, 2.5, 1.0], 1.0, 3.0)                 # the slice's centre is not the optimum's value
end
include(joinpath(@__DIR__, "bayes.jl"))

# The WP-064 and WP-065 cases and their tests (T-830 to T-835, T-910 to T-914) are in Wakefields;
# the tests below use them through these two files.
include(joinpath(@__DIR__, "..", "born2d_case.jl"))
include(joinpath(@__DIR__, "..", "trapped2d_case.jl"))

"The WP-065 objective at λ₀/8 read at t = 190, with a trapping weight from u_x = 0.5 to 3 that cuts through the electrons of that early time (the born ones reach u_x = 2.7, the plasma's 1.0)."
trapped_small(x...; kw...) = trapped_objective(x...; ppl = 8, t_end = 190.0, capacity = 60_000, rise = (0.5, 3.0), fade = BCASE.fade, energy = budget(2.2), kw...)

# Tests of the WP-068 optimizer (trapped2d_opt.jl): the box, the gather keyword, the store of
# points and one L-BFGS-B step on the case at λ₀/8.
include(joinpath(@__DIR__, "..", "trapped2d_opt.jl"))

@testset "T-1444 a driver's run directory: the commit, the backend's hardware, the script and the inputs git does not fix [A6, WP-111]" begin
    mktempdir() do d
        data = joinpath(d, "data.txt")
        write(data, "abc")
        dir = run_dir("t1444", joinpath(REPO, "scripts", "optim", "trapped2d_opt.jl"); prefix = "optim", work_package = "WP-111",
                      dir = joinpath(d, "run"), params = Dict{String,Any}("n" => 3), backend = opt_backend("cpu"),
                      inputs = [data, joinpath(REPO, "scripts", "optim", "problem.jl")])
        m = RunManifests.read_manifest(dir)
        @test m["commit"] == RunManifests.git_commit(REPO).commit && haskey(m, "changed")
        @test m["backend"] == "KernelAbstractions CPU" && m["cpu"] == Sys.cpu_info()[1].model && m["julia"] == string(VERSION)
        @test m["script"] == joinpath("scripts", "optim", "trapped2d_opt.jl") && m["run_id"] == "run"
        @test m["work_package"] == "WP-111" && m["parameters"] == Dict{String,Any}("n" => 3)
        clean = !haskey(m["changed"], joinpath("scripts", "optim", "problem.jl"))
        @test m["inputs"][data] == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        @test length(m["inputs"]) == (clean ? 1 : 2)                # a tracked input only when it differs from the commit
    end
    @test_throws ArgumentError opt_backend("metal")
end

@testset "T-970 the optimizer's box is WP-068's and holds the base point and the starts with z in [0.6, 1.5], and the delay stays at the base point's [WP-068]" begin
    base = [TCASE.x0[i] for i in TCASE.free]
    @test TRAPPED_BOX.scale == [TCASE.scale[i] for i in TCASE.free] == [6.0, 10.0, 80.0, 0.072]
    @test STARTS.base == base
    for s in values(STARTS)
        @test length(s) == 4 && all(TRAPPED_BOX.lo .< s .< TRAPPED_BOX.hi)
    end
    @test TRAPPED_BOX.lo == [4.0, 6.0, 64.0, 0.05] && TRAPPED_BOX.hi == [9.0, 14.0, 110.0, 0.10]   # WP-068's box
    zlo, zhi = TRAPPED_BOX.lo ./ TRAPPED_BOX.scale, TRAPPED_BOX.hi ./ TRAPPED_BOX.scale
    @test all(0.6 .<= zlo .< 1) && all(1 .< zhi .<= 1.5)
    # the four free parameters and the fixed delay make the case's five, in any element type
    @test trapped_point(base) === TCASE.x0
    @test trapped_point([4.0, 6.0, 64.0, 0.05]) === (4.0, 6.0, 64.0, 54.0, 0.05)
    d = ForwardDiff.Dual{Nothing}(7.0f0, 1.0f0)
    p = trapped_point([d, ForwardDiff.Dual{Nothing}(8.0f0, 0.0f0), ForwardDiff.Dual{Nothing}(90.0f0, 0.0f0), ForwardDiff.Dual{Nothing}(0.08f0, 0.0f0)])
    @test p[4] isa ForwardDiff.Dual{Nothing,Float32,1} && ForwardDiff.value(p[4]) == 54.0f0 && ForwardDiff.partials(p[4])[1] == 0
    @test p[1] === d
    @test_throws ArgumentError trapped_point([6.0, 10.0])
    @test_throws ArgumentError trapped_point(collect(TCASE.x0))
    # a₀ at the 1.9 budget: about 1.3 and 3.0 at the box's corners, and the starts' as STARTS says
    @test a0_for_energy(9.0, 14.0) ≈ 1.31 atol = 0.01
    @test a0_for_energy(4.0, 6.0) ≈ 2.99 atol = 0.01
    @test [round(a0_for_energy(s[1], s[2]); digits = 2) for s in (STARTS.base, STARTS.long, STARTS.short, STARTS.narrow)] == [1.9, 1.5, 2.32, 2.1]
end

@testset "T-971 the gather keyword reaches the case's numerics and changes the run; the case's compensated gather is the default run [WP-067, WP-068, WP-101]" begin
    @test born_numerics(32, 2).gather isa CompensatedGather && born_numerics(32, 2; gather = nothing).gather === nothing
    @test born_numerics(32, 2; gather = CompensatedGather()).gather isa CompensatedGather
    @test born_numerics(32, 2; gather = CompensatedGather()).absorber.cells == born_numerics(32, 2).absorber.cells
    st, _, _ = born_start(; ppl = 8, t_end = 1.0, capacity = 10, gather = CompensatedGather())
    @test st.numerics.gather isa CompensatedGather
    @test born_start(; ppl = 8, t_end = 1.0, capacity = 10)[1].numerics.gather isa CompensatedGather
    @test born_start(; ppl = 8, t_end = 1.0, capacity = 10, gather = nothing)[1].numerics.gather === nothing
    @test opt_gather("compensated") isa CompensatedGather && opt_gather("plain") === nothing
    @test_throws ErrorException opt_gather("sharp")
    sc = trapped_state(TCASE.x0...; ppl = 8, t_end = 190.0, capacity = 60_000, energy = budget(2.2), gather = CompensatedGather())
    @test sc.numerics.gather isa CompensatedGather
    J0 = trapped_small(TCASE.x0...; gather = nothing)
    Jc = trapped_energy(sc; fade = BCASE.fade, rise = (0.5, 3.0))
    @test trapped_small(TCASE.x0...) === Jc
    # the particles feel the laser field the quadratic shape removes at λ₀/8 (sinc(π/8)³ ≈ 0.92)
    @test Jc > 1.05 * J0
    @test run_point(STARTS.base; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, energy = budget(2.2), gather = CompensatedGather(),
                    grad = false, read = (; fade = BCASE.fade, rise = (0.5, 3.0)))["J"] === Float64(Jc)
end

@testset "T-972 the store gives the value and the gradient of a point from one run, and a stopped optimization continues from its records on the same path [WP-068]" begin
    # a smooth objective in place of the case, with its exact gradient, counting its runs
    scale = TRAPPED_BOX.scale
    c = [7.3, 11.0, 120.0, 0.065]                                  # the focus's maximum outside the box
    Jq(x) = 2.0 - sum(((x .- c) ./ scale) .^ 2)
    gq(x) = -2 .* (x .- c) ./ scale .^ 2
    ran = Ref(0)
    fake(free) = (ran[] += 1; Dict{String,Any}("J" => Jq(free), "gradient" => gq(free), "a0" => a0_for_energy(free[1], free[2])))
    dir = mktempdir()
    store = PointStore(joinpath(dir, "points"); run = fake)
    calls = Dict{String,Any}[]
    prob = case_problem(stored_objective(store, calls), TRAPPED_BOX, Tuple(STARTS.base))
    J, g = value_gradient(prob, prob.u0)
    @test J == Jq(STARTS.base) && g == gq(STARTS.base) .* scale    # the chain rule in z through the record's gradient
    @test prob.f(prob.u0, prob.p) == J
    @test ran[] == 1 && store.made == 1                              # one run for the value and the gradient
    @test [c["asked"] for c in calls] == ["gradient", "value"] && [c["stored"] for c in calls] == [false, true]
    @test isfile(joinpath(dir, "points", point_key(STARTS.base) * ".json"))
    @test point_key([1.0, 2.0]) == "3ff0000000000000-4000000000000000"
    @test point_key([0.072, 80.0]) != point_key([nextfloat(0.072), 80.0]) != point_key([0.072, prevfloat(80.0)])
    # an optimization from a start, then again from the records only: the same path, no run
    r1 = optimize_start(store, STARTS.long, joinpath(dir, "long"); maxiters = 30, pgtol = 1e-8)
    @test r1["free"][3] == TRAPPED_BOX.hi[3]                          # the focus on its bound
    @test r1["free"][[1, 2, 4]] ≈ c[[1, 2, 4]] rtol = 1e-6
    @test r1["projected_gradient"] <= 1e-8
    n = ran[]
    again = PointStore(joinpath(dir, "points"); run = fake)
    @test length(again.records) == length(store.records)
    r2 = optimize_start(again, STARTS.long, joinpath(dir, "long2"); maxiters = 30, pgtol = 1e-8)
    @test ran[] == n && again.made == 0
    @test r2["path"] == [merge(p, Dict("seconds" => q["seconds"])) for (p, q) in zip(r1["path"], r2["path"])]
    @test r2["free"] == r1["free"] && r2["J"] == r1["J"]
    @test JSON.parsefile(joinpath(dir, "long", "result.json"))["free"] == r1["free"]
    @test all(p -> haskey(store.records, p["key"]), r1["path"])            # every point of the path has its record
    # stopped after one iteration, then continued from the records: the uninterrupted path, and
    # only the points past the stop are run
    sdir = mktempdir()
    stopped = PointStore(sdir; run = fake)
    rs = optimize_start(stopped, STARTS.long, joinpath(sdir, "a"); maxiters = 1, pgtol = 1e-8)
    @test rs["retcode"] == "MaxIters" && rs["iterations"] == 1 < r1["iterations"]
    n = ran[]
    resumed = PointStore(sdir; run = fake)
    rr = optimize_start(resumed, STARTS.long, joinpath(sdir, "b"); maxiters = 30, pgtol = 1e-8)
    @test [p["z"] for p in rr["path"]] == [p["z"] for p in r1["path"]] && rr["free"] == r1["free"]
    @test ran[] - n == resumed.made == r1["points_run"] - rs["points_run"] > 0
    # the stopped result's projected gradient is in z, the record's physical gradient times the scale
    gs = stopped.records[rs["key"]]["gradient"] .* scale
    @test rs["projected_gradient"] == projected_gradient(gs, Float64.(rs["u"]), prob.lb, prob.ub) > 1e-6
    # pgtol reaches the solver: a loose one stops before a tight one
    loose = optimize_start(PointStore(mktempdir(); run = fake), STARTS.long, joinpath(dir, "loose"); maxiters = 30, pgtol = 0.6)
    @test loose["iterations"] < r1["iterations"] && loose["retcode"] == "Success" && loose["projected_gradient"] <= 0.6
    # each distinct point ran once, and every point stayed in the box
    @test length(unique(c["key"] for c in r1["calls"])) == r1["points_run"]
    @test all(c -> all(TRAPPED_BOX.lo .<= c["free"] .<= TRAPPED_BOX.hi), r1["calls"])
    # the projected gradient drops the components that push out of the box at their bounds
    lb, ub = prob.lb, prob.ub
    @test projected_gradient([1.0, -2.0, 0.5, 0.1], ub, lb, ub) == 2.0
    @test projected_gradient([1.0, -2.0, 0.5, 0.1], [ub[1], lb[2], ub[3], 1.0], lb, ub) == 0.1
    @test projected_gradient([-1.0, 2.0, 0.0, 0.0], [ub[1], lb[2], 1.0, 1.0], lb, ub) == 2.0
    # the check's central differences step one free parameter each, by its relative 2^-power
    jobs = check_jobs(STARTS.base, Dict{String,Any}("float" => 32, "ppl" => 48, "ny" => 3, "fdppl" => 32, "fdny" => 2, "power" => 13))
    @test [j[1] for j in jobs[1:3]] == ["fine-plain", "fine-grad", "f64-grad"] && length(jobs) == 3 + 8
    @test jobs[1][2][:float] == Float32 && jobs[3][2][:float] == Float64 && jobs[1][2][:ppl] == 48 && jobs[3][2][:ppl] == 32
    @test [j[2][:grad] for j in jobs[1:3]] == [false, true, true] && jobs[1][2][:ny] == jobs[2][2][:ny] == 3 && jobs[2][2][:ppl] == 48
    @test jobs[3][2][:ny] == 2 && jobs[2][2][:float] == Float32
    @test all(j -> j[2][:ppl] == 32 && j[2][:ny] == 2 && j[2][:float] == Float64 && !j[2][:grad], jobs[4:end])
    @test all(j -> j[2][:h] == STARTS.base[j[2][:direction]] * 2.0^-13, jobs[4:end])
    for (id, j) in jobs[4:end]
        i = j[:direction]
        @test j[:free] == STARTS.base .+ [k == i ? j[:sign] * STARTS.base[i] * 2.0^-13 : 0.0 for k in 1:4]
        @test id == "fd-$(TCASE.names[TCASE.free[i]])-$(j[:sign] > 0 ? "p" : "m")"
    end
    @test parse_options(["ppl=48", "gather=plain", "pgtol=0.5", "out"], OPT_DEFAULTS) ==
          (merge(Dict{String,Any}(string(k) => v for (k, v) in pairs(OPT_DEFAULTS)), Dict{String,Any}("ppl" => 48, "gather" => "plain", "pgtol" => 0.5)), ["out"])
    @test_throws ErrorException parse_options(["speed=2"], OPT_DEFAULTS)
end

@testset "T-973 one L-BFGS-B step on the case at λ₀/8 moves J up, every point a run with duals in the free directions with the delay fixed [A3, WP-068]" begin
    read = (; fade = BCASE.fade, rise = (0.5, 3.0))
    dir = mktempdir()
    store = PointStore(dir; run = free -> run_point(free; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, energy = budget(2.2), read))
    r = optimize_start(store, STARTS.base, joinpath(dir, "base"); maxiters = 1, pgtol = 0.0)
    start = store.records[point_key(STARTS.base)]
    @test start["J"] ≈ trapped_small(TCASE.x0...) rtol = 64eps()       # the run with duals gives the plain run's J, to roundoff (T-833)
    @test r["J"] > start["J"]
    @test r["iterations"] == 1 && r["points_run"] == length(store.records) >= 2
    # the record's gradient is ForwardDiff's in the free parameters, the delay's derivative left out
    x0 = collect(TCASE.x0)
    xd = [ForwardDiff.Dual{Nothing}(x0[i], ntuple(j -> Float64(i == TCASE.free[j]), 4)) for i in 1:5]
    @test start["gradient"] == collect(ForwardDiff.partials(trapped_small(xd...)))
    @test all(rec -> rec["x"][4] == TCASE.x0[4] && length(rec["gradient"]) == 4, values(store.records))
    @test all(rec -> haskey(rec, "dark_weight") && rec["a0"] == a0_for_energy(rec["free"][1], rec["free"][2]; energy = budget(2.2)), values(store.records))
    # the summary reads with the same weights as J, and the record's z is the point over the box's scale
    @test all(rec -> rec["J_born"] + rec["J_plasma"] == rec["J"] && rec["z"] == rec["free"] ./ TRAPPED_BOX.scale, values(store.records))
    @test r["path"][1]["J"] == start["J"] && r["path"][end]["J"] == r["J"]
end

@testset "T-974 the scan's grids: the plane that holds a path, and the pairs of free parameters over the box through the optimum [WP-068]" begin
    # a path in the plane of two known directions through the optimum
    zopt = [1.0, 1.1, 1.2, 0.9]
    a, b = [1.0, 1.0, 0.0, 0.0] ./ sqrt(2), [0.0, 0.0, 0.6, 0.8]
    zs = [zopt .+ s .* a .+ t .* b for (s, t) in ((0.3, -0.1), (0.2, 0.05), (0.1, 0.02), (0.0, 0.0), (-0.05, 0.1))]
    pl = path_plane(zs, zopt)
    @test pl.residual < 1e-12
    @test abs(vdot(pl.e1, pl.e2)) < 1e-12 && vnorm(pl.e1) ≈ 1 && vnorm(pl.e2) ≈ 1
    for (k, z) in enumerate(zs)
        @test zopt .+ pl.s[k] .* pl.e1 .+ pl.t[k] .* pl.e2 ≈ z atol = 1e-12
    end
    # a straight path still gets a second direction, orthogonal to the first
    line = path_plane([zopt .+ s .* a for s in (0.0, 0.1, 0.2)], zopt)
    @test abs(abs(vdot(line.e1, a)) - 1) < 1e-12 && abs(vdot(line.e1, line.e2)) < 1e-12 && line.residual < 1e-12
    # a path that never moves in the first coordinates still gets its own plane
    b2 = [0.0, 1.0, 1.0, 0.0] ./ sqrt(2)
    off = path_plane([zopt .+ s .* b2 .+ t .* b for (s, t) in ((0.3, -0.1), (0.2, 0.05), (0.0, 0.0), (-0.05, 0.1))], zopt)
    @test off.residual < 1e-12 && off.e1[1] == 0 && off.e2[1] == 0
    stay = path_plane([zopt .+ s .* [0.0, 0.0, 0.6, 0.8] for s in (0.0, 0.1, 0.3)], zopt)
    @test stay.e1 ≈ [0.0, 0.0, 0.6, 0.8] && stay.s ≈ [0.0, 0.1, 0.3] && all(iszero, stay.t)
    @test path_plane([zopt], zopt).residual == 0                         # a path of one point
    # the jobs of a run with two starts of an objective with two maxima, the higher one near `short`
    scale = TRAPPED_BOX.scale
    c1, c2 = [7.3, 11.0, 120.0, 0.065], [4.6, 7.0, 68.0, 0.098]
    bump(x, c) = exp(-sum(((x .- c) ./ scale) .^ 2) / 0.02)
    fake(free) = (J = bump(free, c1) + 2 * bump(free, c2);
                  g = -2 .* ((free .- c1) .* bump(free, c1) .+ 2 .* (free .- c2) .* bump(free, c2)) ./ scale .^ 2 ./ 0.02;
                  Dict{String,Any}("J" => J, "gradient" => g, "a0" => 1.9))
    dir = mktempdir()
    store = PointStore(joinpath(dir, "points"); run = fake)
    rs = Dict(nm => optimize_start(store, STARTS[nm], joinpath(dir, string(nm)); maxiters = 50, pgtol = 1e-10) for nm in (:long, :short))
    @test rs[:short]["J"] > rs[:long]["J"]
    @test rs[:short]["free"] ≈ c2 rtol = 1e-4
    jobs = scan_jobs(dir, Dict{String,Any}("n" => 5); coords = Coords())
    pairs = filter(j -> j[3]["kind"] == "pair", jobs)
    planes = filter(j -> j[3]["kind"] == "plane", jobs)
    @test length(pairs) == 6 * 25 && length(unique(j[1] for j in jobs)) == length(jobs)
    @test 0 < length(planes) <= 2 * 25
    @test all(j -> all(TRAPPED_BOX.lo .- 1e-12 .<= j[2] .<= TRAPPED_BOX.hi .+ 1e-12), jobs)
    @test all(j -> j[3]["start"] == "short", pairs)                       # the pairs go through the best optimum
    best = rs[:short]["free"]
    for (id, x, spec) in pairs
        others = setdiff(1:4, (spec["a"], spec["b"]))
        @test x[others] == best[others]
        @test x[spec["a"]] == range(TRAPPED_BOX.lo[spec["a"]] / scale[spec["a"]], TRAPPED_BOX.hi[spec["a"]] / scale[spec["a"]]; length = 5)[spec["i"]] * scale[spec["a"]]
        @test x[spec["b"]] == range(TRAPPED_BOX.lo[spec["b"]] / scale[spec["b"]], TRAPPED_BOX.hi[spec["b"]] / scale[spec["b"]]; length = 5)[spec["j"]] * scale[spec["b"]]
    end
    @test sort(unique((j[3]["a"], j[3]["b"]) for j in pairs)) == [(a, b) for a in 1:4 for b in (a + 1):4]
    # every plane point is on its start's plane, and the grid reaches past the path on both sides
    for (id, x, spec) in planes
        r = load_results(dir)[spec["start"]]
        p = path_plane([Float64.(q["z"]) for q in r["path"]], Float64.(r["u"]))
        @test x ./ scale ≈ p.origin .+ spec["s"] .* p.e1 .+ spec["t"] .* p.e2 atol = 1e-12
        @test spec["s_grid"][1] < minimum(p.s) && spec["s_grid"][end] > maximum(p.s)
        @test spec["t_grid"][1] < minimum(p.t) && spec["t_grid"][end] > maximum(p.t)
        @test spec["s"] == spec["s_grid"][spec["i"]] && spec["t"] == spec["t_grid"][spec["j"]]
        @test spec["e1"] == p.e1 && spec["e2"] == p.e2 && spec["origin"] == p.origin
    end
end

include(joinpath(@__DIR__, "..", "trapped2d_opt_report.jl"))

@testset "T-975 the report's central differences and the scan's planes from the records [WP-068]" begin
    # the check's central differences against the Float64 gradient, in d ln J/dz, from synthetic records
    dir = mktempdir()
    g = [0.5, -0.2, 0.01, 30.0]
    J0 = 2.0
    write_job(id, d) = open(io -> JSON.print(io, d), joinpath(dir, id * ".json"), "w")
    write_job("f64-grad", Dict("J" => J0, "gradient" => g))
    for i in 1:4, (sfx, sgn) in (("p", 1), ("m", -1))
        h = STARTS.base[i] * 2.0^-13
        write_job("fd-$(TCASE.names[TCASE.free[i]])-$sfx", Dict("J" => J0 + sgn * h * 1.1 * g[i], "h" => h))
    end
    rows = check_rows(dir)
    @test [r["direction"] for r in rows] == ["duration", "waist", "focus", "density"]
    for (i, r) in enumerate(rows)
        @test r["fd"] ≈ 1.1 * g[i] rtol = 1e-9
        @test r["ad_log"] == g[i] * TRAPPED_BOX.scale[i] / J0
        @test r["fd_log"] ≈ 1.1 * r["ad_log"] rtol = 1e-9
    end
    @test isempty(check_rows(joinpath(dir, "none")))
    # a scan's plane from its jobs' points, with and without the plane recorded in them
    o, e1, e2 = [1.0, 1.1, 1.2, 0.9], [0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 0.8, -0.6]
    jobs = [Dict{String,Any}("kind" => "plane", "start" => "x", "i" => i, "j" => j, "s" => s, "t" => t, "z" => o .+ s .* e1 .+ t .* e2)
            for (i, s) in enumerate((-0.1, 0.0, 0.2)) for (j, t) in enumerate((-0.05, 0.1))]
    pl = scan_plane(jobs)
    @test isapprox(pl.origin, o; atol = 1e-14) && isapprox(pl.e1, e1; atol = 1e-12) && isapprox(pl.e2, e2; atol = 1e-12)
    rec = [merge(j, Dict{String,Any}("origin" => o, "e1" => e1, "e2" => e2)) for j in jobs]
    @test scan_plane(rec) == (; origin = o, e1, e2)
end

@testset "T-976 a peak power cap as a floor on the duration, in the solver's coordinates [WP-068]" begin
    # CETAL's 25 fs at 4.2e18 cm^-3: T_p = 2π/ω_p = 54.4 fs, so τ_FWHM ≥ 0.460 λ_p, τ ≥ 2.454/√n
    cap = cetal_cap()
    Tp = 2π / (5.641e4 * sqrt(4.2e18)) * 1e15
    @test 54.0 < Tp < 54.8 && cap.p == 0.5
    @test cap.c ≈ 25 / Tp * 2π / sqrt(2 * log(2)) rtol = 1e-14
    @test round(cap.c; digits = 2) == 2.45 && round(duration_floor(cap, 0.10); digits = 1) == 7.8 && round(duration_floor(cap, 0.05); digits = 1) == 11.0
    @test cetal_cap(; fwhm_fs = 35.0).c ≈ 1.4 * cap.c rtol = 1e-14
    # the floor in the shortest duration is the power cap: P ∝ W/τ at the fixed energy, so at the
    # floor every waist has the same peak power a₀²·w·(1 + 1/(2w²)) ∝ W/τ_floor
    W = budget()
    power(τ, w) = a0_for_energy(τ, w; energy = W)^2 * w * (1 + 1 / (2 * w^2))
    @test power(duration_floor(cap, 0.08), 6.0) ≈ power(duration_floor(cap, 0.08), 14.0) rtol = 1e-12
    @test power(duration_floor(cap, 0.08), 6.0) ≈ 4W / (π * duration_floor(cap, 0.08)) rtol = 1e-12
    # the coordinates: the duration's place between the floor and 12, from 0 to 1, the others as in the box
    c = Coords(cap)
    b = Coords()
    @test c.duration_hi == 12.0 && c.lo == [0.0; b.lo[2:end]] && c.hi == [1.0; b.hi[2:end]]
    @test b.lo == TRAPPED_BOX.lo ./ TRAPPED_BOX.scale && free_of(b, [1.0, 1.0, 1.0, 1.0]) == TRAPPED_BOX.scale
    @test_throws ArgumentError Coords(cap; duration_hi = 10.5)          # below the floor at 0.05 n_c, 11.0
    x = [9.0, 8.0, 100.0, 0.09]
    f9 = cap.c / sqrt(0.09)
    @test isapprox(free_of(c, z_of(c, x)), x; rtol = 1e-14) && isapprox(z_of(c, x)[1], (9.0 - f9) / (12.0 - f9); rtol = 1e-14)
    @test free_of(c, [0.0, 1.0, 1.0, 1.25])[1] == duration_floor(cap, 0.09) && free_of(c, [1.0, 1.0, 1.0, 1.25])[1] ≈ 12.0
    @test isapprox(shown(c, x)[1], z_of(c, x)[1]; rtol = 1e-14) && shown(c, x)[2:end] == x[2:end] && shown(b, x) == x
    @test shown_name(c, 1) == "τ: floor→12" && shown_name(b, 1) == "duration" && shown_bounds(c).lo == [0.0; TRAPPED_BOX.lo[2:end]]
    @test coords_of(Dict{String,Any}()) isa Coords{Nothing} && coords_of(Dict{String,Any}("cap" => "none")) isa Coords{Nothing}
    @test coords_of(Dict{String,Any}("cap" => "cetal25", "duration_hi" => 13.0)).duration_hi == 13.0
    @test_throws ArgumentError coords_of(Dict{String,Any}("cap" => "cetal35"))   # its floor at 0.05 n_c is 15.4
    @test_throws ErrorException coords_of(Dict{String,Any}("cap" => "1PW"))
    @test OPT_DEFAULTS.cap == "none" && OPT_DEFAULTS.duration_hi == 12.0
    # the gradient in z is the chain rule through the floor, as ForwardDiff through the map gives it
    f(free) = free[4]^2 / free[1] + sin(free[2]) * free[3]
    gf(free) = [-free[4]^2 / free[1]^2, cos(free[2]) * free[3], sin(free[2]), 2 * free[4] / free[1]]
    z = z_of(c, x)
    @test grad_z(c, z, gf(free_of(c, z))) ≈ ForwardDiff.gradient(u -> f(free_of(c, u)), z) rtol = 1e-12
    @test grad_z(b, z_of(b, x), gf(x)) ≈ gf(x) .* TRAPPED_BOX.scale rtol = 1e-14
    # the starts under the cap keep their waist, focus and density, with the duration at the same
    # place between the floor and 12 as between 4 and 9 in the box
    st = starts_of(c)
    @test keys(st) == keys(STARTS) && starts_of(b) === STARTS
    for k in keys(STARTS)
        @test st[k][2:end] ≈ STARTS[k][2:end] rtol = 1e-15
        @test z_of(c, st[k])[1] ≈ (STARTS[k][1] - 4) / 5 rtol = 1e-12
    end
    # L-BFGS-B under the cap on J = n/τ, which wants the shortest pulse into the densest plasma: it
    # ends on the floor at the density's bound, and no point it asks for breaks the floor
    fake(free) = Dict{String,Any}("J" => free[4] / free[1], "gradient" => [-free[4] / free[1]^2, 0.0, 0.0, 1 / free[1]], "a0" => 1.9)
    dir = mktempdir()
    store = PointStore(joinpath(dir, "points"); run = fake)
    r = optimize_start(store, st.base, joinpath(dir, "base"); maxiters = 30, pgtol = 1e-10, coords = c)
    @test r["u"][1] == 0.0 && r["free"][4] == 0.10
    @test isapprox(r["free"][1], duration_floor(cap, 0.10); rtol = 1e-14) && isapprox(r["J"], 0.10 / duration_floor(cap, 0.10); rtol = 1e-14)
    @test r["free"][2:3] ≈ st.base[2:3] rtol = 1e-15                     # no gradient in waist and focus
    @test all(q -> q["free"][1] >= duration_floor(cap, q["free"][4]) * (1 - 1e-14), r["calls"])
    @test r["projected_gradient"] == 0.0 && on_bounds(c, r["u"]) == "τ: floor→12=lo, density=hi"
    @test all(p -> haskey(store.records, p["key"]), r["path"])          # the path's keys are the records' points
    # the scan over the cap's coordinates: the pair grids span the duration's place, every job keeps the floor and 12
    jobs = scan_jobs(dir, Dict{String,Any}("n" => 5); coords = c)
    @test !isempty(jobs) && all(j -> duration_floor(cap, j[2][4]) * (1 - 1e-12) <= j[2][1] <= 12 * (1 + 1e-12), jobs)
    p12 = filter(j -> j[3]["kind"] == "pair" && j[3]["a"] == 1, jobs)
    @test sort(unique(round(shown(c, j[2])[1]; digits = 10) for j in p12)) ≈ collect(range(0.0, 1.0; length = 5)) atol = 1e-12
    # the window for the longest pulse: delay + 6τ = 54 + 72 must stay within its start 108 + 2πk
    @test window_extend(b) == 0 && window_extend(c) == 3 && window_extend(Coords(cap; duration_hi = 11.5)) == 3
    @test 54 + 6 * 12 <= BCASE.start + 2π * 3 && 54 + 6 * 12 > BCASE.start + 2π * 2
    @test run_read(0) == (;) && run_read(3).fade == TCASE.fade .+ 6π
    @test run_geometry(Dict{String,Any}("cap" => "cetal25")) == (; extend = 3, read = run_read(3))
    long = trapped_problem(12.0, 10.0, 80.0, TCASE.x0[4], 0.05; ppl = 8, t_end = 20.0)
    @test_throws ArgumentError start_of(long; ppl = 8, ny = 1)            # the case's window refuses the longest pulse
    @test start_of(trapped_problem(12.0, 10.0, 80.0, TCASE.x0[4], 0.05; ppl = 8, t_end = 20.0, extend = 3); ppl = 8, ny = 1)[1] isa EMState
    # the longer window leaves the run as it is: the same J at the base point with the weight moved back
    kw = (; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, energy = budget(2.2), gather = CompensatedGather(), grad = false)
    J0 = run_point(STARTS.base; kw..., read = (; fade = BCASE.fade, rise = (0.5, 3.0)))["J"]
    J3 = run_point(STARTS.base; kw..., extend = 3, read = (; fade = BCASE.fade .+ 6π, rise = (0.5, 3.0)))["J"]
    @test J0 > 0.2 && isapprox(J3, J0; rtol = 1e-7)                     # 2·10⁻⁹ apart here (the plasma's own injection carries roundoff), 10⁻¹² at λ₀/16 to t = 300
end

@testset "T-977 the objective's variants: born alone, and any origin with the plasma's share capped; one start from another run's optimum [WP-068]" begin
    p = (; born = 0.2, plasma = 0.3)
    @test objective_value(p, "any", 0.05) == 0.5 && objective_value(p, "born", 0.05) == 0.2
    @test objective_value(p, "plasmacap", 0.05) ≈ 0.2 + 0.05 * tanh(6.0) rtol = 1e-15
    @test objective_value((; born = 0.2, plasma = 10.0), "plasmacap", 0.05) < 0.2 + 0.05 + 1e-12   # the plasma adds at most κ
    @test objective_value((; born = 0.2, plasma = 0.0), "plasmacap", 0.05) == 0.2
    @test_throws ArgumentError objective_value(p, "plasma", 0.05)
    # small plasma counts in full, and the derivative in the plasma part is sech² ∈ (0, 1]
    d(x) = ForwardDiff.derivative(q -> objective_value((; born = 0.1, plasma = q), "plasmacap", 0.05), x)
    @test d(0.0) == 1.0 && 0 < d(0.1) < 1 && d(1.0) < 1e-6
    @test objective_value((; born = 0.2f0, plasma = 0.3f0), "plasmacap", 0.05) isa Float32
    @test OPT_DEFAULTS.objective == "any" && OPT_DEFAULTS.kappa == 0.05 && OPT_DEFAULTS.from == ""
    # a record without a law is one of WP-068's runs, which had ADK; a new run takes the case's law (WP-101)
    @test run_setup(Dict{String,Any}()) == (; extend = 0, read = (;), objective = "any", kappa = 0.05, law = "adk")
    @test run_setup(Dict{String,Any}("cap" => "cetal25", "objective" => "born", "kappa" => 0.1)) == (; extend = 3, read = run_read(3), objective = "born", kappa = 0.1, law = "adk")
    @test OPT_DEFAULTS.law == TRAPPED_CASE.dopant.law == "tong-lin" && run_setup(parse_options(String[], OPT_DEFAULTS)[1]).law == "tong-lin"
    @test point_config(merge(parse_options(String[], OPT_DEFAULTS)[1], Dict("backend" => "cpu", "objective" => "plasmacap"))).objective == "plasmacap"
    # one run at λ₀/8: the born objective is the born part of the same run, the default is their sum
    kw = (; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, energy = budget(2.2), gather = CompensatedGather(), grad = false,
          read = (; fade = BCASE.fade, rise = (0.5, 3.0)))
    ra = run_point(STARTS.base; kw...)
    rb = run_point(STARTS.base; kw..., objective = "born")
    rc = run_point(STARTS.base; kw..., objective = "plasmacap", kappa = 0.05)
    @test ra["J_plasma"] > 0.1 && rb["J"] == ra["J_born"] && rb["J_plasma"] == ra["J_plasma"] && rb["objective"] == "born"
    @test rc["J"] ≈ ra["J_born"] + 0.05 * tanh(ra["J_plasma"] / 0.05) rtol = 1e-12
    # `from`: one start at the best optimum of another run directory, which the manifest records
    dir = mktempdir()
    for (nm, J, free) in (("a", 0.3, [8.0, 7.0, 110.0, 0.1]), ("b", 0.5, [8.5, 6.5, 109.0, 0.1]))
        mkpath(joinpath(dir, nm))
        open(io -> JSON.print(io, Dict("J" => J, "free" => free)), joinpath(dir, nm, "result.json"), "w")
    end
    @test start_points(Dict{String,Any}("from" => dir)) == (; from = [8.5, 6.5, 109.0, 0.1])
    @test start_points(Dict{String,Any}("from" => "", "cap" => "cetal25")) == starts_of(coords_of(Dict{String,Any}("cap" => "cetal25")))
    @test_throws ErrorException start_points(Dict{String,Any}("from" => mktempdir()))
end

include(joinpath(@__DIR__, "..", "pulse2d_opt.jl"))
include(joinpath(@__DIR__, "..", "pulse2d_opt_report.jl"))

"WP-087's objective at λ₀/8 read at t = 190, with the trapping weight of `trapped_small`; `phase` the carrier phase of the laser (0 in the case)."
function pulse_small(x; phase = 0.0, kw...)
    phase == 0 && return pulse_objective(x; ppl = 8, t_end = 190.0, capacity = 60_000, rise = (0.5, 3.0), fade = BCASE.fade, kw...)
    sh = pulse_shape(x)
    prob = born_problem(pulse_a0(sh), PCASE.density * TCASE.dopant_fraction; ppl = 8, t_end = 190.0, capacity = 60_000, density = PCASE.density,
                        delay = PCASE.delay, focus = x[1], shape = (; sh..., phase))
    return trapped_energy(run_to_end(start_of(prob; ppl = 8, ny = 1, gather = nothing)); rise = (0.5, 3.0), fade = BCASE.fade)
end

"The 2⁵ corners of `PULSE_BOX`."
pulse_corners() = [[isodd(k >> (i - 1)) ? PULSE_BOX.hi[i] : PULSE_BOX.lo[i] for i in 1:5] for k in 0:31]

@testset "T-1180 the pulse's shape: a flat-top focus as wide as the base Gaussian's, the free modes P₃ and P₄ and a spectral phase that fits the window [A3, WP-087]" begin
    @test PCASE.names == ("focus", "aberration3", "aberration4", "gdd", "tod") && PCASE.modes == (3, 4)
    @test all(PULSE_BOX.lo .< collect(PCASE.x0) .< PULSE_BOX.hi) && PCASE.x0 == (80.0, 0.0, 0.0, 0.0, 0.0)
    @test PULSE_BOX.scale == collect(PCASE.scale)
    # the unaberrated focus has the base Gaussian's intensity FWHM, and the near field is flat with a negligible edge
    @test focal_fwhm(PCASE.na) ≈ TCASE.x0[2] * sqrt(2 * log(2)) rtol = 1e-5
    @test focal_fwhm(2 * PCASE.na) ≈ focal_fwhm(PCASE.na) / 2 rtol = 1e-9                    # the focus scales as 1/na
    b0 = pulse_shape(collect(PCASE.x0)).profile
    @test PulseShapes.pupil_amplitude(b0.amplitude, 1.0) < 1e-4 && PulseShapes.pupil_amplitude(b0.amplitude, 0.5) > 0.95
    # the modes: P₁ and P₂ stay zero, P₃ and P₄ are the free numbers; the spectral phase is the envelope's
    sh = pulse_shape([90.0, 0.1, -0.2, 3.0, -7.0])
    @test sh.profile.aberrations === (0.0, 0.0, 0.1, -0.2)
    @test (sh.envelope.duration, sh.envelope.gdd, sh.envelope.tod, sh.envelope.fod) === (6.0, 3.0, -7.0, 0.0)
    @test PulseShapes.wavefront(sh.profile, 0.3) ≈ 0.1 * PulseShapes.legendre(3, 0.3) - 0.2 * PulseShapes.legendre(4, 0.3) rtol = 1e-14
    @test strehl(pulse_shape(collect(PCASE.x0))) ≈ 1 rtol = 1e-10
    @test strehl(pulse_shape([80.0, 0.0, 0.05, 0.0, 0.0])) ≈ exp(-(2π * 0.05)^2 / 9) rtol = 0.01  # Maréchal: rms of P₄ over the pupil is 1/3, the flat-top near the uniform pupil
    @test strehl(sh) < 1
    xd = [ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32(j == i), 5)) for (i, v) in enumerate((90.0, 0.1, -0.2, 3.0, -7.0))]
    shd = pulse_shape(xd)
    @test shd.profile.na isa ForwardDiff.Dual{Nothing,Float32,5} && shd.envelope.tod === xd[5]
    # a Float32 dual stays one through a₀ and the problem
    @test pulse_a0(shd; energy = Float32(budget(1.9))) isa ForwardDiff.Dual{Nothing,Float32,5}
    @test eltype(params(pulse_problem(xd; energy = Float32(budget(1.9)), ppl = 8, float = Float32))) === ForwardDiff.Dual{Nothing,Float32,5}
    @test eltype(params(pulse_problem(Float32.([90.0, 0.1, -0.2, 3.0, -7.0]); energy = Float32(budget(1.9)), ppl = 8, float = Float32))) === Float32
    @test_throws ArgumentError pulse_shape([80.0, 0.0, 0.0])
    # every corner of the box starts after t = 0 and ends before the window passes the antenna; twice the GDD does not
    for x in pulse_corners()
        @test check_pulse_time(pulse_shape(x)) === nothing
    end
    @test_throws ArgumentError check_pulse_time(pulse_shape([80.0, 0.0, 0.0, 30.0, 0.0]))
    # each half of the condition alone, and the six durations: the transform-limited pulse spans ±36
    s0 = pulse_shape(collect(PCASE.x0))
    @test check_pulse_time(s0; delay = 36.0, start = 72.0) === nothing
    @test_throws ArgumentError check_pulse_time(s0; delay = 35.5, start = 108.0)   # not started at t = 0
    @test_throws ArgumentError check_pulse_time(s0; delay = 54.0, start = 89.5)    # not ended when the window passes
    @test_throws ArgumentError pulse_problem([80.0, 0.0, 0.0, 30.0, 0.0]; ppl = 8)
end

@testset "T-1181 the energy is the budget at every point with no derivative in any parameter, and the antenna launches it [A3, WP-087]" begin
    E = budget(PCASE.a0_energy)
    a0 = pulse_a0(pulse_shape(collect(PCASE.x0)))
    @test a0 ≈ 1.9 rtol = 2e-3                                        # the flat-top of the Gaussian's FWHM has the Gaussian's a₀ to 0.1 %
    for x in [pulse_corners(); [collect(PCASE.x0), random_start(1), random_start(2)]]
        l = pulse_problem(x; ppl = 8).lasers[1]
        @test l isa ShapedLaser
        @test laser_energy(l) ≈ E rtol = 8eps()
        @test l.a0 == a0                                              # a phase moves nothing of the energy
    end
    xd = [ForwardDiff.Dual{Nothing}(v, ntuple(j -> Float64(j == i), 5)) for (i, v) in enumerate(random_start(3))]
    ld = pulse_problem(xd; ppl = 8).lasers[1]
    @test all(iszero, ForwardDiff.partials(laser_energy(ld))) && all(iszero, ForwardDiff.partials(ld.a0))
    @test ForwardDiff.partials(ld.focus) == ForwardDiff.partials(xd[1])
    # the share launched on the box's rows, against a fine quadrature of |U|² over the interior, and for the Gaussian
    p0 = pulse_problem(collect(PCASE.x0); ppl = 16)
    lf = launched_fraction(p0)
    b = p0.lasers[1].profile
    ξ = p0.lasers[1].position - p0.lasers[1].focus
    half = (BCASE.rows - 2 * BCASE.pml_y) * BCASE.dy / 2
    ys = range(-half, half; length = 20_001)
    fine = sum(abs2(first(PulseShapes.profile(b, ξ, y))) for y in ys) * step(ys) / first(PulseShapes.profile_moments(b))
    @test lf.interior ≈ fine rtol = 1e-4
    # and at an aberrated point, odd and even modes, focused away from the base, where |U| has no mirror in y or ξ
    pa = pulse_problem([100.0, 0.25, -0.2, 0.0, 0.0]; ppl = 16)
    ba, ξa = pa.lasers[1].profile, pa.lasers[1].position - pa.lasers[1].focus
    finea = sum(abs2(first(PulseShapes.profile(ba, ξa, y))) for y in ys) * step(ys) / first(PulseShapes.profile_moments(ba))
    @test launched_fraction(pa).interior ≈ finea rtol = 1e-5
    yb = range(-BCASE.rows * BCASE.dy / 2, BCASE.rows * BCASE.dy / 2; length = 20_001)
    @test launched_fraction(pa).box ≈ sum(abs2(first(PulseShapes.profile(ba, ξa, y))) for y in yb) * step(yb) / first(PulseShapes.profile_moments(ba)) rtol = 1e-5
    @test 0.99 < lf.interior < lf.box < 1
    @test launched_fraction(pulse_problem(collect(PCASE.x0); ppl = 32, ny = 2)).interior ≈ lf.interior rtol = 1e-4
    g = born_problem(1.0, 0.0; ppl = 16, shape = (; profile = GaussianBeam(; waist = 10.0), envelope = GaussianEnvelope(; duration = 6.0)))
    @test launched_fraction(g).interior > 1 - 1e-5
    @test minimum(launched_fraction(pulse_problem(x; ppl = 16)).interior for x in pulse_corners()) > 0.96   # the most aberrated corners lose up to 3.5 %
end

@testset "T-1182 a ShapedLaser of the Gaussian's profile and envelope is the case's GaussianLaser, and the shape's duals reach the problem [WP-066, WP-087]" begin
    a0 = a0_for_energy(6.0, 10.0)
    kw = (; ppl = 8, t_end = 190.0, capacity = 60_000, density = 0.072)
    g = born_problem(a0, 0.072 * 0.01; kw...)
    s = born_problem(a0, 0.072 * 0.01; kw..., shape = (; profile = GaussianBeam(; waist = 10.0), envelope = GaussianEnvelope(; duration = 6.0)))
    @test g.lasers[1] isa GaussianLaser && s.lasers[1] isa ShapedLaser
    @test s.lasers[1].position == g.lasers[1].position && s.lasers[1].center == g.lasers[1].center
    J(p) = trapped_energy(run_to_end(start_of(p; ppl = 8, ny = 1, gather = nothing)); rise = (0.5, 3.0), fade = BCASE.fade)
    Jg, Js = J(g), J(s)
    @test Jg > 1e-3
    @test Js ≈ Jg rtol = 1e-12                                         # equal to roundoff here
    d = ForwardDiff.Dual{Nothing}(0.1f0, 1.0f0)
    p = born_problem(1.0f0, 0.0f0; ppl = 8, float = Float32, shape = (; profile = PupilBeam(; na = 0.3f0, aberrations = (0.0f0, 0.0f0, d)), envelope = GaussianEnvelope(; duration = 6.0f0)))
    @test p.lasers[1].a0 isa ForwardDiff.Dual{Nothing,Float32,1} && p.lasers[1].profile.aberrations[3] === d
end

@testset "T-1183 ForwardDiff through the run gives the objective's gradient in all five parameters of the shape [A3, A7, WP-087]" begin
    x0 = random_start(1)
    xd = [ForwardDiff.Dual{Nothing}(x0[i], ntuple(j -> Float64(i == j), 5)) for i in 1:5]
    Jd = pulse_small(xd)
    J = pulse_small(x0)
    @test ForwardDiff.value(Jd) ≈ J rtol = 64eps()
    @test J > 1.0e-3
    ad = ForwardDiff.partials(Jd)
    for i in 1:5
        h = PULSE_BOX.scale[i] * 2.0^-18
        xp, xm = copy(x0), copy(x0)
        xp[i] += h; xm[i] -= h
        fd = (pulse_small(xp) - pulse_small(xm)) / 2h
        @test ad[i] ≈ fd rtol = 1.0e-5
        @test abs(ad[i]) > 1.0e-2 * J / PULSE_BOX.scale[i]           # every parameter moves J
    end
end

@testset "T-1184 the box's mirror y → −y maps P₃ to −P₃ and the in-plane carrier to its opposite: J(P₃, φ) = J(−P₃, φ + π), and P₃ has a gradient at the unaberrated pulse [A7, WP-087]" begin
    # In-plane polarization: the mirror flips E_y, which is the carrier phase moved by π. So the
    # mirror pairs (P₃, φ) with (−P₃, φ + π), and the case (φ = 0) is not symmetric in P₃ alone: at
    # this pulse of one cycle the carrier phase matters, and P₃ moves J at P₃ = 0.
    x = [80.0, 0.12, 0.1, 3.0, 8.0]
    xm = [80.0, -0.12, 0.1, 3.0, 8.0]
    Jp, Jmπ, Jm = pulse_small(x), pulse_small(xm; phase = Float64(π)), pulse_small(xm)
    @test Jmπ ≈ Jp rtol = 1e-12
    @test abs(Jm - Jp) > 0.05 * Jp
    # at the unaberrated pulse every mode has a gradient; P₃'s is the carrier phase's
    x0 = collect(PCASE.x0)
    g = ForwardDiff.partials(pulse_small([ForwardDiff.Dual{Nothing}(x0[i], ntuple(j -> Float64(i == j), 5)) for i in 1:5])) .* PULSE_BOX.scale
    @test abs(g[2]) > 0.02 * maximum(abs, g) && abs(g[3]) > 0.1 * maximum(abs, g)
end

@testset "T-1185 the random starts, the coordinates and the store's L-BFGS-B on the pulse's box [WP-068, WP-087]" begin
    @test splitmix64(UInt64(0)) == 0xe220a8397b1dcdaf                 # SplitMix64's first output from the seed 0
    @test random_start(3) == random_start(3) && random_start(3; seed = 88) != random_start(3)
    starts = pulse_starts(PULSE_OPT_DEFAULTS.starts)
    @test keys(starts) == (:r1, :r2, :r3, :r4, :r5)
    w = PULSE_BOX.hi .- PULSE_BOX.lo
    for s in values(starts)
        @test all(PULSE_BOX.lo .+ 0.1 .* w .<= s .<= PULSE_BOX.hi .- 0.1 .* w)
        @test all(!iszero, s[2:3])                                        # every mode starts away from zero
    end
    @test length(unique(values(starts))) == 5
    @test round.(starts.r1; digits = 4) == [77.701, -0.0366, -0.0597, 2.8066, 8.8473]   # the same starts on every machine
    @test_throws ErrorException pulse_starts("r1,base")
    c = PulseCoords()
    @test c.lo == PULSE_BOX.lo ./ PULSE_BOX.scale
    @test free_of(c, z_of(c, starts.r2)) ≈ starts.r2 rtol = 1e-15
    @test grad_z(c, z_of(c, starts.r2), [1.0, 2.0, 3.0, 4.0, 5.0]) ≈ [1.0, 2.0, 3.0, 4.0, 5.0] .* PULSE_BOX.scale rtol = 1e-15
    # WP-068's store and optimize_start on these coordinates: a concave quadratic with its maximum inside the box
    m = [92.0, -0.15, 0.2, -4.0, 10.0]
    Jq(x) = 1.0 - sum(((x .- m) ./ PULSE_BOX.scale) .^ 2)
    ran = Ref(0)
    store = PointStore(joinpath(mktempdir(), "points"); run = x -> (ran[] += 1; Dict{String,Any}("J" => Jq(x), "gradient" => -2 .* (x .- m) ./ PULSE_BOX.scale .^ 2, "a0" => 1.68)))
    dir = mktempdir()
    r = optimize_start(store, starts.r4, dir; maxiters = 50, pgtol = 1e-10, coords = c)
    @test r["free"] ≈ m rtol = 1e-6
    @test isfile(joinpath(dir, "result.json")) && ran[] == store.made
    @test pulse_starts("r1,r3"; seed = 88) == (; r1 = random_start(1; seed = 88), r3 = random_start(3; seed = 88))
    # one point of the case at λ₀/8 at another budget: the record's J is the plain run's, its gradient the
    # duals' in the five directions in order, and the shape's numbers at that budget
    E = budget(2.2)
    read = (; rise = (0.5, 3.0), fade = BCASE.fade)
    rec = pulse_run_point(starts.r1; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, grad = true, energy = E, read)
    xd = [ForwardDiff.Dual{Nothing}(starts.r1[i], ntuple(j -> Float64(i == j), 5)) for i in 1:5]
    Jd = pulse_small(xd; energy = E)
    @test rec["J"] > 1e-3 && rec["J"] == ForwardDiff.value(Jd)
    @test rec["J"] ≈ pulse_small(starts.r1; energy = E) rtol = 64eps()
    @test rec["gradient"] == collect(ForwardDiff.partials(Jd)) && all(!iszero, rec["gradient"])
    @test rec["a0"] == pulse_a0(pulse_shape(starts.r1); energy = E) && rec["a0"] > pulse_a0(pulse_shape(starts.r1))
    @test 0 < rec["strehl"] < 1 && rec["z"] == starts.r1 ./ PULSE_BOX.scale
    @test 0.9 < rec["launched_interior"] <= rec["launched_box"] < 1 && rec["envelope_duration"] > PCASE.duration
    @test pulse_run_point(starts.r1; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, grad = false, energy = E, read)["J"] ≈ rec["J"] rtol = 64eps()
    # the check's jobs: a run with duals and the two sides of each direction at ± 2^-power of its scale, under the ids the report reads
    jobs = pulse_check_jobs(["best" => starts.r2], Dict("power" => 13))
    @test length(jobs) == 11 && jobs[1] == ("best-f64-grad", Dict{Symbol,Any}(:x => starts.r2, :grad => true))
    for (i, n) in enumerate(PCASE.names), (sfx, sgn) in (("p", 1), ("m", -1))
        id, j = only(filter(q -> q[1] == "best-fd-$n-$sfx", jobs))
        h = PULSE_BOX.scale[i] * 2.0^-13
        @test j[:h] == h && j[:sign] == sgn && j[:direction] == i && !j[:grad]
        @test j[:x] == [k == i ? starts.r2[k] + sgn * h : starts.r2[k] for k in 1:5]
    end
end

@testset "T-1523 a point's record under objective = quality: J and the gradient are the metric's, and WP-087's J is kept beside it [WP-087, WP-118]" begin
    x = pulse_starts("r1").r1
    small = (; ppl = 8, ny = 1, t_end = 190.0, capacity = 60_000, read = (; rise = (0.5, 3.0), fade = (30.0, 52.0)))
    rec = pulse_run_point(x; small..., objective = "quality")
    ref = pulse_run_point(x; small...)
    @test ref["objective"] == "trapped" && ref["J"] == ref["J_trapped"] == rec["J_trapped"]
    @test rec["objective"] == "quality" && rec["J"] == rec["quality"] == ref["quality"] && rec["J"] != ref["J"]
    @test rec["quality"] ≈ sqrt(rec["quality_charge"]) * rec["quality_energy"] / rec["quality_width"] rtol = 1e-14
    xd = [ForwardDiff.Dual{Nothing}(x[i], ntuple(j -> Float64(i == j), 5)) for i in 1:5]
    st = pulse_state(xd; ppl = 8, t_end = 190.0, capacity = 60_000)
    q = beam_quality(st; small.read...)
    S = q.S
    @test [rec["quality_$k"] for k in (:charge, :energy, :width, :electrons)] == Float64[value_of(q[k]) for k in (:charge, :energy, :width, :electrons)]
    @test rec["quality_born"] == value_of(beam_quality(st; small.read..., plasma = false).S) != rec["quality"]
    @test rec["J"] == ForwardDiff.value(S) && rec["gradient"] == collect(ForwardDiff.partials(S))
    @test_throws ArgumentError pulse_run_point(x; small..., objective = "emittance")
end

@testset "T-1525 the driver under objective = quality: every point is run for it, from the random starts and the given ones, and a directory is not continued with other options [WP-087, WP-118]" begin
    options(a...) = first(parse_options(["backend=cpu", "maxiters=3", a...], PULSE_OPT_DEFAULTS))
    @test options()["objective"] == "trapped"
    o = options("objective=quality", "starts=r2", "seed=88", "from=100,0,-0.1,8,-20;108,0,0,9,-30")
    x1, x2 = [100.0, 0.0, -0.1, 8.0, -20.0], [108.0, 0.0, 0.0, 9.0, -30.0]
    @test opt_starts(o) == (; r2 = random_start(2; seed = 88), x1, x2)
    @test opt_starts(merge(o, Dict("starts" => ""))) == (; x1, x2)
    @test_throws ErrorException given_starts("110,0,0")
    # options from before the choice of objective and of points are WP-087's
    old = delete!(delete!(copy(o), "objective"), "from")
    @test pulse_config(old).objective == "trapped" && keys(opt_starts(old)) == (:r2,)
    # the driver on a quadratic in place of the case, which notes the objective it was asked for
    m = [90.0, 0.05, -0.1, 3.0, -5.0]
    asked, at = String[], Vector{Float64}[]
    function point(x; objective, grad, kw...)
        push!(asked, objective); push!(at, x)
        J = 3.0 - sum(abs2, (x .- m) ./ PULSE_BOX.scale)
        return Dict{String,Any}("J" => J, "gradient" => grad ? -2 .* (x .- m) ./ PULSE_BOX.scale .^ 2 : nothing, "a0" => 1.9, "objective" => objective, "seconds" => 0.0)
    end
    dir = joinpath(mktempdir(), "run")
    main_pulse_opt(dir, o; point)
    @test all(==("quality"), asked) && at[1] == collect(PCASE.x0) && all(x -> x in at, (random_start(2; seed = 88), x1, x2))
    rs = load_results(dir)
    @test sort(collect(keys(rs))) == ["r2", "x1", "x2"] && rs["x2"]["start"] == x2 && all(r -> r["J"] > 2.9, values(rs))
    man = TOML.parsefile(joinpath(dir, "manifest.toml"))
    @test man["work_package"] == "WP-118" && man["parameters"]["objective"] == "quality" && man["parameters"]["start_points"]["x1"] == x1
    # continuing: the same options run nothing new, more starts only theirs, other options are refused before anything is written
    n = length(at)
    main_pulse_opt(dir, o; point)
    @test length(at) == n
    main_pulse_opt(dir, merge(o, Dict("starts" => "r2,r3")); point)
    @test length(at) > n && haskey(load_results(dir), "r3")
    before = read(joinpath(dir, "manifest.toml"))
    for (k, v) in ("objective" => "trapped", "ppl" => 16, "focus_hi" => 140.0, "from" => "101,0,-0.1,8,-20")
        @test_throws ErrorException main_pulse_opt(dir, merge(o, Dict(k => v)); point)
    end
    # `from` is compared as points: a changed last digit is another point and a longer list is not, however it is written
    @test_throws ErrorException main_pulse_opt(dir, merge(o, Dict("from" => o["from"] * ".5")); point)
    @test_throws ErrorException main_pulse_opt(dir, merge(o, Dict("from" => "100,0,-0.1,8,-20")); point)
    @test read(joinpath(dir, "manifest.toml")) == before
    @test check_resume(dir, merge(o, Dict("from" => "100.0,0,-0.10,8,-20;108,0,0,9,-30;90,0,0,0,0"))) === nothing
    @test_throws ErrorException main_pulse_opt(joinpath(mktempdir(), "out"), merge(o, Dict("from" => "128,0,0,9,-30")); point)   # outside the box
    # the check runs the directory's objective
    empty!(asked)
    main_pulse_check(dir, first(parse_options(["points=reference"], PULSE_CHECK_DEFAULTS)); point)
    @test length(asked) == 11 && all(==("quality"), asked)
end

module QualityReport  # its own module: pulse2d_quality.jl brings the frames' script with it
include(joinpath(@__DIR__, "..", "pulse2d_quality.jl"))
end

@testset "T-1189 the 2D table over the carrier phase takes one finished series of runs [WP-087]" begin
    mktempdir() do dir
        function record(label, k, n, J, plasma)
            r = Dict("label" => "$label-p$k", "phase" => π * k / n, "J" => J, "free" => [110.0, 0.0, -0.1, 10.0, -30.0], "summary" => Dict("J_born" => J - plasma, "J_plasma" => plasma))
            open(io -> JSON.print(io, r), joinpath(dir, "$label-p$k.json"), "w")
        end
        for k in 0:3
            record("a", k, 4, 1.0 + k, 0.5)
        end
        out = joinpath(dir, "out", "tables.md")
        table() = redirect_stdout(() -> QualityReport.pulse_phase_table(out, dir), devnull)
        table()
        @test occursin("mean over 4 phases", read(out, String)) && occursin("| a | 110.0 | 10.0 | -30.0 | 1.0 | 2.5 (1.0–4.0) | 2.0 (0.5–3.5) | 0.5 (0.5–0.5) |", read(out, String))
        # two phases written over the first two of the four
        record("a", 0, 2, 1.0, 0.5); record("a", 1, 2, 3.0, 0.5)
        @test_throws "one series only" table()
        rm(joinpath(dir, "a-p2.json")); rm(joinpath(dir, "a-p3.json"))
        table()
        @test occursin("mean over 2 phases", read(out, String))
        record("b", 0, 2, 1.0, 0.5)                                       # b lacks its second phase
        @test_throws "finish the series" table()
    end
end

@testset "T-1526 the beam metric's runs over the carrier phase and its report, on a stand-in for the case [WP-118]" begin
    Q = QualityReport
    @test Q.quality_point("reference") == collect(PCASE.x0) && Q.quality_point("110,0,-0.1,8,-20") == [110.0, 0.0, -0.1, 8.0, -20.0]
    @test_throws ErrorException Q.quality_point("110,0")
    seen = Any[]
    function point(x; objective, grad, phase = nothing, kw...)
        push!(seen, (; x, objective, grad, phase))
        S = 3.0 - sum(abs2, (x .- [90.0, 0.05, -0.1, 3.0, -5.0]) ./ PULSE_BOX.scale) + (phase === nothing ? 0.0 : cos(2phase))
        return Dict{String,Any}("J" => S, "quality" => S, "J_trapped" => 0.1S, "gradient" => grad ? -2 .* (x .- [90.0, 0.05, -0.1, 3.0, -5.0]) ./ PULSE_BOX.scale .^ 2 : nothing,
                                "quality_charge" => 0.01, "quality_energy" => 20.0, "quality_width" => 5.0, "quality_electrons" => 80.0, "quality_born" => S,
                                "free" => collect(Float64, x), "phase" => phase, "objective" => objective, "a0" => 1.9, "seconds" => 0.0)
    end
    dir = joinpath(mktempdir(), "run")
    main_pulse_opt(dir, first(parse_options(["backend=cpu", "float=64", "maxiters=3", "objective=quality", "starts=r2", "from=100,0,-0.1,8,-20"], PULSE_OPT_DEFAULTS)); point)
    best = Q.quality_point("$dir:x1")
    @test best == load_results(dir)["x1"]["free"]
    empty!(seen)
    pdir, o = joinpath(mktempdir(), "phases"), first(parse_options(String[], Q.QUALITY_PHASE_DEFAULTS))
    points = ["reference" => collect(PCASE.x0), "x1" => best]
    Q.quality_phases(pdir, points, o; point)
    @test [s.phase for s in seen] == repeat([0, π / 4, π / 2, 3π / 4], 2) && all(s -> s.objective == "quality" && !s.grad, seen)
    Q.quality_phases(pdir, points, o; point)                               # nothing runs twice, and a label keeps its point
    @test length(seen) == 8
    @test_throws "take another label" Q.quality_phases(pdir, ["x1" => collect(PCASE.x0)], o; point)
    for (k, v) in ("phases" => 8, "ppl" => 48, "ny" => 4, "float" => 32, "gather" => "plain", "backend" => "cuda")
        @test_throws "was run with $k" Q.quality_phases(pdir, points, merge(o, Dict(k => v)); point)
    end
    @test length(seen) == 8
    Q.quality_phases(pdir, ["other" => [90.0, 0.0, 0.0, 1.0, 1.0]], o; point)      # another call adds its points to the manifest's
    @test TOML.parsefile(joinpath(pdir, "manifest.toml"))["parameters"]["points"] == Dict("reference" => collect(PCASE.x0), "x1" => best, "other" => [90.0, 0.0, 0.0, 1.0, 1.0])
    @test all(rs -> length(rs) == 4 && all(r -> r["commit"] == RunManifests.git_commit(@__DIR__).commit, rs), values(Q.phase_records(pdir)))
    main_pulse_check(dir, first(parse_options(["points=best"], PULSE_CHECK_DEFAULTS)); point)
    main_pulse_check(dir, first(parse_options(["points=best", "law=tong-lin"], PULSE_CHECK_DEFAULTS)); point)
    out = mktempdir()
    Q.quality_report(out, pdir, [dir])
    t = read(joinpath(out, "tables.md"), String)
    S0 = point(best; objective = "quality", grad = false)["quality"]
    g = point(best; objective = "quality", grad = true)["gradient"][1] * PULSE_BOX.scale[1]      # the stand-in is a parabola: central differences are its slope
    @test count("| direction | ForwardDiff | central, 2^-13 |\n", t) == 2 && occursin("adk, 2×2 plasma", t) && occursin("tong-lin, 2×2 plasma", t)      # another law has its own table
    fd = parse.(Float64, strip.(split(first(filter(startswith("| focus |"), split(t, '\n'))), '|')[3:4]))
    @test all(v -> isapprox(v, g; atol = 1e-2 * abs(g) + 1e-9), fd)
    @test occursin("| x1 | 100.0, 0.0, -0.1, 8.0, -20.0 |", t) && occursin("| r2 |", t)
    @test occursin("$(round(S0; sigdigits = 3)) ($(round(S0 - 1; sigdigits = 3)) to $(round(S0 + 1; sigdigits = 3)))", t)   # cos 2φ averages out over the four phases
    side = JSON.parsefile(joinpath(out, "pulse2d_quality.json"))
    @test isfile(joinpath(out, "pulse2d_quality.png")) && maximum(side["starts"]["x1"]["S"]) ≈ S0
    # a wider box is the run's own: an optimum at focus 125 is inside it
    far(x; kw...) = merge(point(x .- [35.0, 0, 0, 0, 0]; kw...), Dict{String,Any}("free" => collect(Float64, x)))
    wide = joinpath(mktempdir(), "wide")
    main_pulse_opt(wide, first(parse_options(["backend=cpu", "float=64", "maxiters=20", "objective=quality", "starts=", "from=120,0,-0.1,3,-5", "focus_hi=140"], PULSE_OPT_DEFAULTS)); point = far)
    @test 110 < load_results(wide)["x1"]["free"][1] < 140
    Q.quality_report(out, pdir, [wide])
    @test !occursin("focus=hi", read(joinpath(out, "tables.md"), String))
    # runs at another resolution, or a label without all its phases, are not averaged or set side by side
    coarse = joinpath(mktempdir(), "coarse")
    Q.quality_phases(coarse, points, merge(o, Dict("ppl" => 16)); point)
    @test_throws "different ppl" Q.quality_report(out, coarse, [dir])
    rm(joinpath(pdir, "x1-p2.json"))
    @test_throws "3 of the 4 carrier phases of x1" Q.quality_report(out, pdir, [dir])
end

@testset "T-1186 the report's tables, figures and central differences from records [WP-087]" begin
    dir = mktempdir()
    fake(x) = Dict{String,Any}("J" => 1.0 + x[3], "gradient" => [0.1, 0.2, 0.3, 0.4, 0.5], "free" => x, "a0" => 1.68, "strehl" => 0.9, "launched_interior" => 0.99,
                               "launched_box" => 0.995, "envelope_duration" => 6.5, "dark_weight" => 0.0, "seconds" => 1.0)
    store = PointStore(joinpath(dir, "points"); run = fake)
    record!(store, collect(PCASE.x0))
    for (k, n) in enumerate(("r1", "r2"))
        r = optimize_start(store, random_start(k), joinpath(dir, n); maxiters = 3, pgtol = 1e-12, coords = PulseCoords())
        @test r["free"][3] == PULSE_BOX.hi[3]                              # J rises along P₄ alone, to its bound
    end
    open(io -> TOML.print(io, Dict("commit" => "abc", "parameters" => Dict("ppl" => 8, "ny" => 1, "float" => 64, "backend" => "cpu", "gather" => "plain",
                                                                            "maxiters" => 3, "pgtol" => 1e-12, "seed" => 87, "na" => PCASE.na))), joinpath(dir, "manifest.toml"), "w")
    cdir = joinpath(dir, "check")
    mkpath(cdir)
    g = [0.5, -0.2, 0.01, 30.0, 4.0]
    write_job(id, d) = open(io -> JSON.print(io, d), joinpath(cdir, id * ".json"), "w")
    write_job("best-f64-grad", Dict("J" => 2.0, "gradient" => g))
    for i in 1:5, (sfx, sgn) in (("p", 1), ("m", -1))
        h = PULSE_BOX.scale[i] * 2.0^-13
        write_job("best-fd-$(PCASE.names[i])-$sfx", Dict("J" => 2.0 + sgn * h * 1.1 * g[i], "h" => h))
    end
    open(io -> TOML.print(io, Dict("fdppl" => 32, "fdny" => 2, "power" => 13)), joinpath(cdir, "check.toml"), "w")
    rows = pulse_check_rows(cdir, "best")
    @test [r["direction"] for r in rows] == collect(PCASE.names)
    @test all(r -> isapprox(r["fd_z"], 1.1 * r["ad_z"]; rtol = 1e-9), rows) && rows[4]["ad_z"] == 30.0 * PULSE_BOX.scale[4]
    @test isempty(pulse_check_rows(cdir, "reference"))
    out = mktempdir()
    pulse_report(out, dir)
    for f in ("pulse2d_paths.png", "pulse2d_paths.json", "pulse2d_shapes.png", "pulse2d_shapes.json", "tables.md")
        @test isfile(joinpath(out, f))
    end
    t = read(joinpath(out, "tables.md"), String)
    @test occursin("| r1 |", t) && occursin("| r2 |", t) && occursin("aberration4=hi", t) && occursin("Check at the best point", t)
    @test occursin("dJ/dz = 8.0, 0.05, 0.075, 4.0, 12.5 (", t)                 # the reference's gradient in z
    @test occursin("| gdd | 330.0 | 300.0 | 0.1 |", t)                           # central differences 1.1 times the duals: 10 % apart
    @test check_dir(dir, 13) == cdir && check_dir(dir, 16) == joinpath(dir, "check-p16")
    c16 = check_dir(dir, 16)                                                     # a second step, read after the first
    cp(cdir, c16)
    open(io -> TOML.print(io, Dict("fdppl" => 32, "fdny" => 2, "power" => 16)), joinpath(c16, "check.toml"), "w")
    pulse_report(out, dir)
    t = read(joinpath(out, "tables.md"), String)
    @test findfirst("central differences at 2^-13", t)[1] < findfirst("central differences at 2^-16", t)[1]
    side = JSON.parsefile(joinpath(out, "pulse2d_paths.json"))
    res = JSON.parsefile(joinpath(dir, "r1", "result.json"))
    @test side["starts"]["r1"]["J"] == [p["J"] for p in res["path"]]           # the path in the solver's order
    @test pulse_on_bounds(collect(PCASE.x0)) == "none" && pulse_on_bounds(PULSE_BOX.lo) == join(["$n=lo" for n in PCASE.names], ", ")
end

@testset "T-1188 a wider focus bound moves only the focus's upper bound, keeps the starts and the scale, and the antenna still launches the budget at its corners [A3, WP-087]" begin
    @test pulse_box() == (; lo = PULSE_BOX.lo, hi = PULSE_BOX.hi, scale = PULSE_BOX.scale)
    box = pulse_box(140)
    @test box.hi == [140.0; PULSE_BOX.hi[2:end]] && box.lo == PULSE_BOX.lo && box.scale == PULSE_BOX.scale
    @test_throws ArgumentError pulse_box(100)
    @test_throws ArgumentError pulse_box(150)
    c = PulseCoords(box)
    @test c.hi[1] == 140 / PULSE_BOX.scale[1] && c.lo == PulseCoords().lo && c.hi[2:end] == PulseCoords().hi[2:end]
    @test z_of(c, random_start(2)) == z_of(PulseCoords(), random_start(2))   # the starts and the coordinates do not move with the bound
    @test PULSE_OPT_DEFAULTS.focus_hi == PULSE_BOX.hi[1]
    @test pulse_on_bounds([110.0, 0, 0, 0, 0], box) == "none" && pulse_on_bounds([140.0, 0, 0, 0, 0], box) == "focus=hi"
    # at the new bound the interior rows launch at least 93 % of the budget at every corner (96 % at 110, T-1181)
    worst = minimum(0:15) do k
        x = [140.0; [isodd(k >> (i - 1)) ? box.hi[i + 1] : box.lo[i + 1] for i in 1:4]]
        launched_fraction(pulse_problem(x; ppl = 32, ny = 2)).interior
    end
    @test 0.93 < worst < 0.94
    @test launched_fraction(pulse_problem([140.0, 0, 0, 0, 0]; ppl = 32, ny = 2)).interior > 0.97
end

"The field energy Σ(E² + B²)/2·Δx·Δy of a 2D state over the box's columns and the rows `rows` (guards left out)."
function box_energy(st, rows)
    f, n, h = st.fields, ncells(st.grid), cellsize(st.grid)
    return h[1] * h[2] * sum(map((:Ex, :Ey, :Ez, :Bx, :By, :Bz)) do c
        a = Array(getfield(f, c))
        g = (size(a) .- n) .÷ 2
        sum(abs2, a[(g[1] + 1):(g[1] + n[1]), g[2] .+ rows]) / 2
    end)
end

@testset "T-1187 in a vacuum run the box holds the energy launched_fraction gives it, and a wider box keeps the case [A3, WP-087]" begin
    # In vacuum at λ₀/16, at t = 85 (the pulse launched, the window not yet moving): the shaped pulse's
    # field energy over the box, relative to the base Gaussian's (which launches all of its energy,
    # so this ratio removes the antenna's own discretization, 2 % low at λ₀/16), is launched_fraction's
    # share over the box's rows; inside the absorbers it is at least the interior share (the converging
    # beam carries some of what the absorber rows launch inward).
    kw = (; ppl = 16, t_end = 85.0, capacity = 1000, density = 0.0, delay = PCASE.delay)
    energy(p) = (st = run_to_end(start_of(p; ppl = 16, ny = 1)); n = p.cells[2]; k = BCASE.pml_y; (all = box_energy(st, 1:n), interior = box_energy(st, (k + 1):(n - k))))
    g = energy(born_problem(a0_for_energy(6.0, 10.0), 0.0; kw...))
    @test 0.97 < g.all / budget(1.9) < 1
    @test g.interior ≈ g.all rtol = 1e-5
    for x in (collect(PCASE.x0), [110.0, 0.3, -0.3, -12.0, -30.0])
        sh = pulse_shape(x)
        p = born_problem(pulse_a0(sh), 0.0; kw..., focus = x[1], shape = sh)
        s, lf = energy(p), launched_fraction(p)
        @test s.all / g.all ≈ lf.box rtol = 3e-3
        @test lf.interior <= s.interior / g.all < lf.box
    end
    # rows widens the box, keeping the cells, the absorbers, the dopant's rows and the laser on the axis
    w = pulse_problem(collect(PCASE.x0); ppl = 16, rows = 192)
    b = pulse_problem(collect(PCASE.x0); ppl = 16)
    @test w.cells == (b.cells[1], 192)
    @test w.length[2] ≈ 192 * BCASE.dy rtol = 1e-14
    @test w.lasers[1].center ≈ 96 * BCASE.dy rtol = 1e-14
    @test w.ionization.rows[2] - w.ionization.rows[1] ≈ b.ionization.rows[2] - b.ionization.rows[1] rtol = 1e-14
    @test launched_fraction(w).interior > 0.9995 && launched_fraction(w).interior > launched_fraction(b).interior
end

@testset "T-1372 the pulse's check takes the dopant's rate law and the particle counts, the case's by default, each case in a directory of its own [WP-087, WP-104]" begin
    # One point at λ₀/8 as in T-1185: the case's law and counts given explicitly change no bit, and
    # the record says what ran.
    x, E, read = random_start(1), budget(2.2), (; rise = (0.5, 3.0), fade = BCASE.fade)
    run(; kw...) = pulse_run_point(x; ppl = 8, ny = 1, t_end = 190.0, grad = false, energy = E, read, kw...)
    base = run()
    @test base["J"] > 1e-3 && (base["law"], base["ppc"], base["ion_ppc"]) == ("adk", [2, 2], [1, 1])
    @test base["names"] == string.(collect(PCASE.names)) && base["scale"] == collect(PULSE_BOX.scale)
    same = run(; law = "adk", ppc = (2, 2), ion_ppc = (1, 1))
    @test all(same[k] == base[k] for k in keys(base) if k != "seconds")
    # Tong and Lin's barrier-suppressed rate releases the electrons differently, and more particles
    # sample them differently; each record carries its case.
    tl = run(; law = "tong-lin")
    @test tl["law"] == "tong-lin" && tl["J"] != base["J"] && tl["weight_born"] != base["weight_born"]
    p4 = run(; ppc = (4, 4), ion_ppc = (2, 2))
    @test (p4["ppc"], p4["ion_ppc"]) == ([4, 4], [2, 2]) && p4["J"] != base["J"]
    @test_throws ArgumentError run(; law = "bsi")
    # the directories: the case's keep their names, any other case gets its own
    o = Dict{String,Any}(string(k) => v for (k, v) in pairs(PULSE_CHECK_DEFAULTS))
    @test check_dir("d", 13, o) == joinpath("d", "check") && check_dir("d", 10, o) == joinpath("d", "check-p10") && check_dir("d", 10) == joinpath("d", "check-p10")
    @test check_dir("d", 10, merge(o, Dict("law" => "tong-lin", "ppc" => 4, "ion_ppc" => 2))) == joinpath("d", "check-p10-tong-lin-ppc4-ion2")
    @test check_dir("d", 13, merge(o, Dict("ppc" => 8))) == joinpath("d", "check-adk-ppc8-ion1")
    @test check_case(merge(o, Dict("law" => "tong-lin", "ppc" => 4))) == (law = "tong-lin", ppc = (4, 4), ion_ppc = (1, 1))
    # grad = 0 keeps the runs with duals, 2 the differences
    pts = ["best" => x, "reference" => collect(PCASE.x0)]
    @test [j[1] for j in pulse_check_jobs(pts, merge(o, Dict("grad" => 0)))] == ["best-f64-grad", "reference-f64-grad"]
    d2 = pulse_check_jobs(pts, merge(o, Dict("grad" => 2)))
    @test length(d2) == 20 && all(j -> !j[2][:grad], d2) && length(pulse_check_jobs(pts, o)) == 22
end

# the grid, particle and pusher studies (WP-094), in modules of their own
include(joinpath(@__DIR__, "..", "..", "resolution", "test", "resolution.jl"))

# the screening of WP-087's 2D box and the carrier phase (WP-099)
include(joinpath(@__DIR__, "pulse2d_screen.jl"))

# the 3D pulse-shape case and its optimizer (WP-087)
include(joinpath(@__DIR__, "pulse3d.jl"))

# the analysis of long-horizon gradients (WP-104), in a module of its own
include(joinpath(@__DIR__, "horizon2d.jl"))
