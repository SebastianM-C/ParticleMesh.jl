# The pulse-shape cases of WP-087 (src/pulses.jl, cases/pulse-2d.toml and pulse-3d.toml), WP-092:
# the case files hold the numbers the scripts' constants had, and every other value is the base
# case's. The builders moved verbatim and read the case only through these constants.
# Included by runtests.jl after cases3d.jl.
using Wakefields: PULSE_CASE, PULSE_3D_CASE, PCASE, PULSE_BOX, PCASE3, PULSE3_BOX, PULSE3_MODE_BOUND, budget, budget3, case_gather, parse_case,
                  TRAPPED_CASE, TRAPPED_3D_CASE, BORN_CASE, BCASE, TCASE, case_with, pulse_shape, pulse_a0, pulse3_shape, pulse3_problem, pulse3_ahead,
                  check_pulse3_time, BoundedEnvelope, trapped3d_problem, trapped_energy, trapped_capacity, born_problem, run_to_end, start_of
using ParticleMeshElectromagnetic: EMProblem, PulseShapes

# The constants as they were before the case files (scripts/optim/pulse2d_case.jl and
# pulse3d_case.jl on main at 666f496, verbatim but for their names).
const OLD_PCASE = (a0_energy = 1.9, density = 0.072, delay = 54.0, duration = 6.0, na = 0.325556, radius = 0.75, order = 4, samples = 128,
                   spectral_samples = 512, modes = (3, 4),
                   x0 = (80.0, 0.0, 0.0, 0.0, 0.0), names = ("focus", "aberration3", "aberration4", "gdd", "tod"),
                   scale = (80.0, 0.25, 0.25, 10.0, 25.0))
const OLD_PULSE_BOX = (lo = [64.0, -0.3, -0.3, -12.0, -30.0], hi = [110.0, 0.3, 0.3, 12.0, 30.0], scale = collect(OLD_PCASE.scale))
# with the trims of WP-121: that file had the delay 54 and took the rest from the trapped case, 108, 300 and 14
const OLD_PCASE3 = (a0_energy = 1.9, density = 0.072, delay = 24.0, window_start = 78.0, t_end = 270.0, length_wavelengths = 12, duration = 6.0, na = 0.371536, radius = 0.75, order = 4, radial = 64, angular = 256,
                    spectral_samples = 512, modes = (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                    x0 = (80.0, ntuple(_ -> 0.0, 11)..., 0.0, 0.0),
                    names = ("focus", ntuple(k -> "z" * string((3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)[k]), 11)..., "gdd", "tod"),
                    scale = (80.0, ntuple(_ -> 0.1, 11)..., 10.0, 25.0))
const OLD_PULSE3_MODE_BOUND = 0.1
const OLD_PULSE3_BOX = (lo = [64.0; fill(-OLD_PULSE3_MODE_BOUND, 11); -12.0; -30.0], hi = [110.0; fill(OLD_PULSE3_MODE_BOUND, 11); 12.0; 30.0],
                        scale = collect(OLD_PCASE3.scale))

# The keys at which two case files differ: `table.key`, or the table's name when one side lacks it.
function case_differences(a, b)
    out = String[]
    for k in union(keys(a), keys(b))
        haskey(a, k) && haskey(b, k) || (push!(out, k); continue)
        if a[k] isa AbstractDict && b[k] isa AbstractDict
            append!(out, ("$k.$j" for j in union(keys(a[k]), keys(b[k])) if !isequal(get(a[k], j, missing), get(b[k], j, missing))))
        else
            isequal(a[k], b[k]) || push!(out, k)
        end
    end
    return sort!(out)
end

# The same named tuple of vectors, to the bit and the element type.
same_box(a, b) = keys(a) == keys(b) && all(typeof(a[k]) === typeof(b[k]) && a[k] == b[k] && map(bitstring, a[k]) == map(bitstring, b[k]) for k in keys(a))

@testset "T-1248 the pulse-shape cases' files hold WP-087's constants, and every other value is their base case's [A3, WP-087, WP-092]" begin
    @test PULSE_CASE isa LWFACase{2} && PULSE_3D_CASE isa LWFACase{3}
    @test (PULSE_CASE.name, PULSE_3D_CASE.name) == ("pulse2d", "pulse3d")
    # the constants the builders read, identical to the scripts' literals
    @test PCASE === OLD_PCASE && PCASE3 === OLD_PCASE3 && PULSE3_MODE_BOUND === OLD_PULSE3_MODE_BOUND
    @test same_box(PULSE_BOX, OLD_PULSE_BOX) && same_box(PULSE3_BOX, OLD_PULSE3_BOX)
    # the fixed energy is the base Gaussian's budget, and the dopant the trapped case's fraction
    @test PULSE_CASE.laser.energy === budget(PCASE.a0_energy) && PULSE_3D_CASE.laser.energy === budget3(PCASE3.a0_energy)
    @test PULSE_CASE.dopant.fraction === TRAPPED_CASE.dopant.fraction && PULSE_CASE.objective.rise === TRAPPED_CASE.objective.rise
    @test case_gather(PULSE_CASE) === nothing && case_gather(PULSE_3D_CASE) === case_gather(TRAPPED_3D_CASE)
    @test PULSE_3D_CASE.pulse.balance == 12
    # every value but those the files' comments name is born-2d.toml's and trapped-3d.toml's
    @test case_differences(TOML.parsefile(case_file("pulse-2d")), TOML.parsefile(case_file("born-2d"))) ==
          ["description", "dopant.density", "dopant.fraction", "laser.a0", "laser.energy", "name", "numerics.gather", "objective.rise", "optimization", "pulse"]
    @test case_differences(TOML.parsefile(case_file("pulse-3d")), TOML.parsefile(case_file("trapped-3d"))) ==
          ["description", "dopant.capacity", "grid.length_wavelengths", "laser.delay", "name", "optimization.budgets", "optimization.free", "optimization.hi", "optimization.lo", "optimization.parameters",
           "optimization.scale", "pulse", "time.t_end", "window.start"]
    @test PULSE_3D_CASE.dopant.capacity == Wakefields.trapped3d_capacity(16; PCASE3.length_wavelengths)
    # a pulse case is built by its own builders, and its [pulse] table is checked against its dimensions
    @test_throws ArgumentError EMProblem(PULSE_CASE)
    @test_throws ArgumentError EMProblem(PULSE_3D_CASE)
    d2, d3 = TOML.parsefile(case_file("pulse-2d")), TOML.parsefile(case_file("pulse-3d"))
    with_pulse(d, kv...) = (e = deepcopy(d); merge!(e["pulse"], Dict(kv...)); e)
    without_pulse(d, k) = (e = deepcopy(d); delete!(e["pulse"], k); e)
    @test parse_case(d2) isa LWFACase{2} && parse_case(d3) isa LWFACase{3}
    @test_throws ArgumentError parse_case(with_pulse(d2, "profile" => "zernike"))
    @test_throws ArgumentError parse_case(with_pulse(d3, "profile" => "pupil"))
    @test_throws ArgumentError parse_case(with_pulse(d2, "radial" => 8))
    @test_throws ArgumentError parse_case(with_pulse(d3, "samples" => 8))
    @test_throws ArgumentError parse_case(without_pulse(d2, "samples"))
    @test_throws ArgumentError parse_case(without_pulse(d3, "angular"))
    @test_throws ArgumentError parse_case(without_pulse(d3, "gdd"))
    @test_throws ArgumentError parse_case(with_pulse(d2, "aberrations" => [0.0]))
    @test_throws ArgumentError parse_case(with_pulse(d3, "balance" => 4))
    @test_throws ArgumentError parse_case(with_pulse(d2, "colour" => "red"))
end

@testset "T-1620 the 3D cases take the dopant's rate law by name: only the two ionization levels change, in the caller's element type, and the case's law is ADK [A8, WP-101, WP-128]" begin
    x = [100.0; zeros(8); -0.05; 0.0; 0.0; 5.0; 10.0]
    @test PULSE_3D_CASE.dopant.law == TRAPPED_3D_CASE.dopant.law == "adk"
    except(v, k) = NamedTuple(f => getfield(v, f) for f in fieldnames(typeof(v)) if f != k)
    dual(v, i) = ForwardDiff.Dual{Nothing}(Float32(v), Float32(i == 1), Float32(i == 13))
    for (build, kw) in ((k -> pulse3_problem(x; k...), (;)), (k -> pulse3_problem(x; k...), (; float = Float64)), (k -> pulse3_problem(dual.(x, 1:14); k...), (;)),
                        (k -> trapped3d_problem(TCASE.x0...; k...), (; ppl = 8)))
        base, adk, tl = build(kw), build((; kw..., law = "adk")), build((; kw..., law = "tong-lin"))
        T = eltype(base.dt)
        @test same(adk, base) && base.ionization.levels isa NTuple{2,ADKLevel} && tl.ionization.levels isa NTuple{2,TongLinLevel}
        numbers(l) = map(v -> Float64(ForwardDiff.value(v)), (l.prefactor, l.field, l.power, l.suppression, l.cutoff))
        want = [Wakefields.tong_lin_level(Float32, :N, charge; wavelength = 0.8e-6, cutoff = 24) for charge in (6, 7)]
        @test all(isapprox.(numbers(l), numbers(w); rtol = 1e-6) |> all for (l, w) in zip(tl.ionization.levels, want))
        @test typeof(tl.ionization.levels[1].field) === typeof(base.ionization.levels[1].field)
        @test same(except(tl.ionization, :levels), except(base.ionization, :levels)) && same(except(tl, :ionization), except(base, :ionization))
    end
    @test_throws "rate law" pulse3_problem(x; law = "bsi")
end

@testset "T-1550 the 3D pulse case is the trapped case 30 earlier with 2 λ₀ less at the window's front, and it refuses a pulse that it would cut above a hundredth of the peak [A1, WP-121]" begin
    c, b = PULSE_3D_CASE, TRAPPED_3D_CASE
    @test b.laser.delay - c.laser.delay == b.window.start - c.window.start == b.time.t_end - c.time.t_end == 30
    @test b.grid.length_wavelengths - c.grid.length_wavelengths == 2
    prob = pulse3_problem(collect(PCASE3.x0))
    @test prob.cells[1] == 12 * 16 && prob.length[1] ≈ 24π && prob.lasers[1].delay == 24 && prob.window.start == 78
    @test prob.ionization.capacity == Wakefields.trapped3d_capacity(16; length_wavelengths = 12)
    for ppl in (8, 16, 32)
        q = pulse3_problem(collect(PCASE3.x0); ppl)
        @test pulse3_ahead(; ppl) ≈ q.length[1] - q.lasers[1].position rtol = 1e-6
    end
    # every corner of the optimizer's spectral box passes as it is
    spectral(gdd, tod) = pulse3_shape([80.0; zeros(11); gdd; tod])
    for gdd in (-12.0, 0.0, 12.0), tod in (-30.0, 0.0, 30.0)
        shape = spectral(gdd, tod)
        @test check_pulse3_time(shape) === shape.envelope
    end
    # the cut is the envelope where the window's front is when it starts: a Gaussian pulse with GDD φ has there
    # (1 + 4φ²/τ⁴)^(−1/4)·exp(−s²τ²/(τ⁴ + 4φ²)) of the transform-limited peak
    s, τ = c.window.start - pulse3_ahead() - c.laser.delay, c.laser.duration
    @test -20 < s < -19
    for φ in (0.0, 6.0, 12.0)
        cut = (1 + 4φ^2 / τ^4)^(-1 / 4) * exp(-s^2 * τ^2 / (τ^4 + 4φ^2))
        shape = spectral(φ, 0.0)
        @test check_pulse3_time(shape; tail = 1.001 * cut) === shape.envelope
        @test_throws ArgumentError check_pulse3_time(shape; tail = 0.999 * cut)
    end
    @test_throws ArgumentError check_pulse3_time(spectral(24.0, 0.0))       # 0.02 at the front
    @test check_pulse3_time(spectral(24.0, 0.0); ahead = pulse3_ahead(; length_wavelengths = 14)) isa BoundedEnvelope
    # the problem checks at its own resolution (the corner's cut is 1.8 % at λ₀/8), window start and default tail
    x(gdd, tod) = [80.0; zeros(11); gdd; tod]
    @test pulse3_problem(x(12.0, -30.0)) isa EMProblem
    @test_throws r"reaches 0\.017\d* of .* ahead of what the window holds.*lengthen the window" pulse3_problem(x(12.0, -30.0); ppl = 8)
    @test_throws r"reaches 0\.01[34]\d* of" pulse3_problem(x(22.0, 0.0))
    @test_throws r"ahead of what the window holds" pulse3_problem(x(0.0, 0.0); window_start = 100.0)
    @test_throws r"before the pulse's peak has left" pulse3_problem(x(0.0, 0.0); window_start = 10.0)
end

# The trims on the 2D pulse case, whose longitudinal geometry is the 3D case's before them: the run
# 30 earlier in a window of 12 λ₀ gives the untrimmed run's J, at the transform-limited pulse and
# at the corner of the spectral box with the longest front. "30" is the nearest whole number of steps
# here: a shift by a part of a step moves the run's last step against the pulse, and J grows with time.
# The case itself moves by exactly 30, which leaves its last step 0.15 later against the pulse than
# the untrimmed run's (WP-121 has what that does to J). At the case's λ₀/16: at λ₀/8 the antenna
# stands further in, the front cuts 1.8 % of that corner's peak instead of 0.7 %, which the guard
# refuses, and J falls by 8 %.
@testset "T-1551 the 3D pulse case's trims do not move J in 2D, at the base pulse and at the corner of the chirp box with the longest front [A2, WP-121]" begin
    function J2(x; steps = 0, length_wavelengths = 14, ppl = 16)
        early = steps * Float64(born_problem(; ppl).dt)
        shape = pulse_shape(x)
        n = PCASE.density
        c = case_with(BORN_CASE; a0 = pulse_a0(shape), dopant = TCASE.dopant_fraction * n, focus = x[1], delay = PCASE.delay - early, density = n, ppl,
                      ny = 1, capacity = trapped_capacity(ppl, 1), window_start = BCASE.start - early, t_end = BCASE.t_end - early, wavelengths = length_wavelengths)
        return trapped_energy(run_to_end(start_of(EMProblem(c; float = Float32, shape); ppl, ny = 1)))
    end
    steps = round(Int, 30 / Float64(born_problem(; ppl = 16).dt))
    for (x, tol) in (([80.0, 0.0, 0.0, 0.0, 0.0], 1e-3), ([80.0, 0.0, 0.0, 12.0, -30.0], 5e-3))
        J, Jt, Js = J2(x), J2(x; steps, length_wavelengths = 12), J2(x; steps, length_wavelengths = 9)
        @info "T-1551 J untrimmed, trimmed and with a window that cuts the pulse" x J trimmed = Jt / J - 1 short = Js / J - 1
        @test J > 1e-3
        @test Jt ≈ J rtol = tol
        @test !isapprox(Js, J; rtol = 5 * tol)                              # the comparison sees a cut pulse
    end
end
