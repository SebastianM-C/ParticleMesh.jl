# Tests of the 3D half of WP-087 (T-1230 to T-1239) of WP-118's metric on it (T-1527 to T-1529) and of WP-128's rate law (T-1621 to T-1623), included by runtests.jl and runnable alone:
#   julia +1.13 --project=scripts -t 4 scripts/optim/test/pulse3d.jl
# The runs take a small 3D box on the CPU (`SMALL3`), about 4 minutes each at four threads and three
# times that on one; `PM_TEST_LONG=0` skips the testsets that make them (`long_tests`).
using Test
using ForwardDiff: ForwardDiff
include(joinpath(@__DIR__, "..", "pulse3d_scores.jl"))     # with pulse3d_quality.jl, pulse3d_opt.jl and pulse3d_opt_report.jl
using ParticleMeshElectromagnetic: ParticleMeshElectromagnetic, PulseShapes, EMState, PlaneTable, antenna_planes
using Wakefields: BoundedEnvelope
using ParticleMeshElectromagnetic.PulseShapes: zernike_index, radial_node, pupil_sample

"""
    long_tests(env = get(ENV, "PM_TEST_LONG", "")) -> Bool

Whether the testsets that run the 3D box (T-1231, T-1233, T-1234, T-1236, T-1528, T-1623 and the summary in T-1235,
about 3 hours on one thread) run. Unset, empty or `1`: they do, so a plain run of this file is the
whole suite. `0`: they are skipped with one line each, as CI does on a pull request that does not
touch this file or the 3D driver; CI's weekly run sets 1. Any other value throws.
"""
function long_tests(env::AbstractString = get(ENV, "PM_TEST_LONG", ""))
    env in ("", "1") && return true
    env == "0" && return false
    error("PM_TEST_LONG must be unset, 0 or 1; it is $(repr(env))")
end

const LONG3 = long_tests()

"The line printed in place of a long testset that `PM_TEST_LONG=0` skips."
skip_long(id) = println("$id not run: PM_TEST_LONG=0 (it runs the 3D box)")

"""
The 3D half's sizes for the CPU tests: λ₀/8, a cross-section of 48 cells, one plasma electron per
cell, read at t = 160, in Float64, with a pupil sum of 24 × 96 samples (enough for this box's half
diagonal at the tests' aberrations, up to 0.05 waves per mode). A run takes about 4 minutes on four threads. Most of the
beam's cross-section lies in the absorbers of this box, so it is a test of the derivatives, not of
the physics: the plasma's electrons in the first bucket with u_x from 0.2 to 1 carry J.
"""
const SMALL3 = (; ppl = 8, rows = 48, ppc = (1, 1, 1), t_end = 160.0, float = Float64, quadrature = (24, 96))
const TAIL8 = 0.02             # what the corners of the chirp's box need at λ₀/8, where the front cuts 1.8 % of the longest pulses' peak (T-1550)
const SMALL3_READ = (; rise = (0.2, 1.0), fade = BCASE.fade)

"WP-087's 3D objective on the small box of `SMALL3`, with the weight `SMALL3_READ`; `phase` the laser's carrier phase."
pulse3_small(x; phase = 0.0, kw...) = pulse3_objective(x; SMALL3..., phase, SMALL3_READ..., kw...)

"Duals of the fourteen parameters at `x`, the partials of the directions `dirs` (unit vectors in the order given)."
duals3(x, dirs = 1:length(x)) = [ForwardDiff.Dual{Nothing}(Float64(x[i]), ntuple(j -> Float64(dirs[j] == i), length(dirs))) for i in eachindex(x)]

"The corner of the box with the least share launched inside the absorbers, of all 4096 sign patterns of the modes at focus 64 and 110 at λ₀/8 and λ₀/16 (`questions/wp-087-pulse-shape-study.md` §8)."
pulse3_corner() = [110.0; PULSE3_MODE_BOUND .* [1, -1, 1, -1, 1, -1, -1, -1, 1, 1, -1]; 12.0; -30.0]

"The ±1 signs of the eleven modes under the mirror y → −y (θ → π − θ): (−1)^m for cos mθ (m ≥ 0), −(−1)^|m| for sin |m|θ (m < 0)."
mirror_y_signs() = [(m = zernike_index(j)[2]; m >= 0 ? (-1)^m : -(-1)^abs(m)) for j in PCASE3.modes]

"The modes odd under the mirror z → −z (θ → −θ): sin |m|θ, m < 0."
odd_z_modes() = [zernike_index(j)[2] < 0 for j in PCASE3.modes]

"The share of the power of the profile of `l` (a 3D ShapedLaser) on the plane's Ey places of the rows `J` and layers `K`, by the direct pupil sum."
function direct_share(l, plane, J, K)
    b = PulseShapes.convert_eltype(Float64, l.profile.beam)
    ξ = Float64(l.position) - Float64(l.focus)
    hy, hz = Float64(plane.dx[2]), Float64(plane.dx[3])
    yc, zc = Float64.(l.center)
    s = sum(abs2(first(PulseShapes.profile(b, ξ, (j - 0.5) * hy - yc, (k - 1) * hz - zc))) for j in J, k in K)
    return s * hy * hz / first(PulseShapes.profile_moments(b))
end

@testset "T-1230 the 3D pulse's shape: a round flat-top focus as wide as the base Gaussian's, eleven Zernike modes, a pupil sum that resolves the box and a spectral phase that fits the window [A3, WP-087]" begin
    @test PCASE3.modes == (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) && length(PCASE3.names) == pulse3_nparams() == 14
    @test PCASE3.names[[1, 2, 13, 14]] == ("focus", "z3", "gdd", "tod")
    @test all(PULSE3_BOX.lo .< collect(PCASE3.x0) .< PULSE3_BOX.hi) && PULSE3_BOX.scale == collect(PCASE3.scale)
    @test all(maximum(zernike_index(j)[1] for j in PCASE3.modes) .== 4) && !any(in(PCASE3.modes), (1, 2, 4))
    # the unaberrated focus has the round base Gaussian's intensity FWHM, and the focus scales as 1/na
    @test focal_fwhm3(PCASE3.na) ≈ TCASE.x0[2] * sqrt(2 * log(2)) rtol = 1e-5
    @test focal_fwhm3(PCASE3.na; radial = PCASE3.radial, angular = PCASE3.angular) ≈ focal_fwhm3(PCASE3.na) rtol = 1e-9
    @test focal_fwhm3(2 * PCASE3.na) ≈ focal_fwhm3(PCASE3.na) / 2 rtol = 1e-9
    # the modes: j = 1, 2 stay zero, j = 4 balances the spherical mode, the others are the free numbers in order; the spectral phase is the envelope's
    x = [90.0; collect(range(-0.09, 0.08; length = 11)); 3.0; -7.0]
    sh = pulse3_shape(x)
    ab = sh.profile.aberrations
    x12 = x[1 + findfirst(==(12), PCASE3.modes)]
    @test length(ab) == 14 && ab[1] == ab[2] == 0 && ab[4] == -PULSE3_BALANCE * x12 && [ab[j] for j in PCASE3.modes] == x[2:12]
    # the balance: none on a pupil that is flat over the whole disk, where the Zernike modes are orthogonal; on the case's
    # flat-top, 0.1 waves of the balanced mode keep the on-axis peak within 2 c/ω₀ of the focus, where Z₁₂ alone moved it by 45
    @test abs(spherical_balance(; radius = 10.0)) < 1e-6 && -2 < PULSE3_BALANCE < -1
    onaxis(b, ξs) = ξs[argmax([abs2(first(PulseShapes.profile(b, ξ, 0.0, 0.0))) for ξ in ξs])]
    for v in (-0.1, 0.1)
        xb = [80.0; [j == 12 ? v : 0.0 for j in PCASE3.modes]; 0.0; 0.0]
        @test abs(onaxis(pulse3_shape(xb; quadrature = (32, 64)).profile, -60:1.0:60)) <= 2
        bz = ZernikeBeam(; na = PCASE3.na, amplitude = SuperGaussianPupil(; radius = PCASE3.radius, order = PCASE3.order),
                         aberrations = ntuple(j -> j == 12 ? v : 0.0, 12), radial = 32, angular = 64)
        @test abs(onaxis(bz, -60:1.0:60)) > 30
    end
    @test (sh.envelope.duration, sh.envelope.gdd, sh.envelope.tod, sh.envelope.fod) === (6.0, 3.0, -7.0, 0.0)
    @test (sh.profile.radial, sh.profile.angular) == (PCASE3.radial, PCASE3.angular) && pulse3_shape(x; quadrature = (16, 64)).profile.radial == 16
    @test_throws ArgumentError pulse3_shape(x[1:13])
    # the pupil sum resolves the whole cross-section of the case's box at every point of the box (the bound is on |c|)
    r = BCASE.rows * π / 4 * sqrt(2) / 2
    @test PulseShapes.quadrature_radius(pulse3_shape(PULSE3_BOX.hi).profile) > 1.1 * r
    # the Strehl ratio: 1 unaberrated; for spherical aberration alone the on-axis value of the pupil sum, |Σ w a e^{2πiW}|²/(Σ w a)²
    @test strehl3(pulse3_shape(collect(PCASE3.x0))) ≈ 1 rtol = 1e-10
    xs = [80.0; [j == 12 ? 0.1 : 0.0 for j in PCASE3.modes]; 0.0; 0.0]
    b = pulse3_shape(xs).profile
    num, den = 0.0im, 0.0
    for i in 1:b.radial, k in 1:b.angular
        ρ, wρ = radial_node(b.radial, i, Float64)
        pr, pim, _, _, wa = pupil_sample(b, ρ, wρ, k)
        num += complex(pr, pim)
        den += wa
    end
    @test strehl3(pulse3_shape(xs)) ≈ abs2(num / den) rtol = 1e-6
    @test strehl3(pulse3_shape(xs)) < 0.95 && strehl3(pulse3_shape(x)) < strehl3(pulse3_shape(xs))
    # coma moves the peak off the axis: the search finds it, the largest of a fine grid around it
    xc = [80.0; [j == 8 ? 0.08 : 0.0 for j in PCASE3.modes]; 0.0; 0.0]
    bc = pulse3_shape(xc).profile
    Ic(y, z) = abs2(first(PulseShapes.profile(bc, 0.0, y, z)))
    Sc = strehl3(pulse3_shape(xc))
    yb = argmax(y -> Ic(y, 0.0), range(-6, 6; length = 241))
    @test Sc > 1.001 * Ic(0.0, 0.0) && abs(yb) > 0.1
    @test Sc ≈ maximum(Ic(y, z) for y in range(yb - 0.05, yb + 0.05; length = 21), z in range(-0.05, 0.05; length = 21)) rtol = 1e-5
    xd = [ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32(j == i), 14)) for (i, v) in enumerate(x)]
    shd = pulse3_shape(xd)
    @test shd.profile.na isa ForwardDiff.Dual{Nothing,Float32,14} && shd.envelope.tod === xd[14] && shd.profile.aberrations[14] === xd[12]
    # the run holds every corner of the spectral box; at 2.5 times the GDD it would cut the pulse's front
    for gdd in (-12.0, 12.0), tod in (-30.0, 30.0)
        shape = pulse3_shape([80.0; zeros(11); gdd; tod])
        @test check_pulse3_time(shape) === shape.envelope
    end
    @test_throws ArgumentError pulse3_problem([80.0; zeros(11); 30.0; 0.0]; ppl = 8)
    # with a wait the pulse, the window and the end move by the same time, and with a window as long a pulse with a long front fits
    front = [80.0; zeros(11); 12.0; -75.0]                                    # a slow front of ≈ 90 and a tail that ends before 54
    LONG_FRONT = (; wait = 72.0, tail = 1.0e-5, length_wavelengths = 24)
    p0, pw = pulse3_problem(collect(PCASE3.x0); ppl = 8), pulse3_problem(front; ppl = 8, LONG_FRONT...)
    @test pw.lasers[1].delay == p0.lasers[1].delay + 72 && pw.window.start == p0.window.start + 72 && pw.cells[1] == 2 * p0.cells[1]
    @test abs((pw.nsteps - p0.nsteps) * p0.dt - 72) <= p0.dt
    # the engine takes that pulse too: the same field and energy, the extent the interval it was checked on
    ew, ef = pw.lasers[1].envelope, pulse3_shape(front).envelope
    @test ew isa BoundedEnvelope && ew.first ≈ -96 && ew.last ≈ 54 && PulseShapes.envelope_energy(ew) ≈ PulseShapes.envelope_energy(ef)
    @test all(s -> PulseShapes.envelope(ew, s) == PulseShapes.envelope(PulseShapes.convert_eltype(Float32, ef), s), -96.0f0:8.0f0:54.0f0)
    @test ParticleMeshElectromagnetic.pulse_end(pw.lasers[1]) ≈ pw.window.start
    @test first(pulse3_start(front; SMALL3..., LONG_FRONT...)) isa EMState
    for kw in ((; wait = 0.0), (; length_wavelengths = 12), (; tail = 1.0e-9))        # not launched yet, cut by the window's front, cut above the tail
        @test_throws ArgumentError pulse3_problem(front; ppl = 8, LONG_FRONT..., kw...)
    end
    @test_throws ArgumentError pulse3_problem([80.0; zeros(11); 12.0; 75.0]; ppl = 8, LONG_FRONT...)   # the wait leaves no more room behind
    # the transform-limited pulse exp(−(s/6)²) is 0.01 of its peak at s = ±12.88: a cut nearer than that is refused, by each of the three
    s0 = pulse3_shape(collect(PCASE3.x0))
    @test check_pulse3_time(s0; delay = 13.0, start = 67.0, ahead = 67.0) === s0.envelope
    @test_throws "launches from t = 0 on" check_pulse3_time(s0; delay = 12.7, start = 67.0, ahead = 67.0)             # launched from t = 0 on
    @test_throws "ahead of what the window holds" check_pulse3_time(s0; delay = 24.0, start = 78.0, ahead = 66.7)     # out through the window's front
    @test_throws "the window holds" check_pulse3_time(s0; delay = 24.0, start = 78.0, ahead = 30.0)                   # the cut itself far ahead of the peak or behind it
    @test check_pulse3_time(s0; delay = 24.0, start = 37.0) isa BoundedEnvelope
    @test_throws "after the window passes" check_pulse3_time(s0; delay = 24.0, start = 36.7)                                      # still on when the window passes the antenna
end

if LONG3
    @testset "T-1231 the 3D energy is the budget at every point with no derivative in any parameter, and the share the antenna drives is recorded [A3, WP-087]" begin
        E = budget3(PCASE3.a0_energy)
        a0 = pulse3_a0(pulse3_shape(collect(PCASE3.x0)))
        @test a0 ≈ 1.9434 rtol = 1e-4                                       # the round flat-top of the Gaussian's FWHM: 2.3 % above the Gaussian's 1.9
        for x in [collect(PCASE3.x0), PULSE3_BOX.lo, PULSE3_BOX.hi, pulse3_corner(), random_start3(1), random_start3(2)]
            l = pulse3_problem(x; ppl = 8, float = Float64, tail = TAIL8).lasers[1]
            @test l isa ShapedLaser && l.profile isa ZernikeBeam
            @test laser_energy(l) ≈ E rtol = 8eps()
            @test l.a0 == a0
        end
        E2 = budget3(2.2)
        l2 = pulse3_problem(random_start3(1); ppl = 8, float = Float64, energy = E2).lasers[1]
        @test laser_energy(l2) ≈ E2 rtol = 8eps()
        @test l2.a0 ≈ a0 * 2.2 / 1.9 rtol = 1e-12                                 # another budget scales a₀ as its square root
        xd = duals3(random_start3(3))
        ld = pulse3_problem(xd; ppl = 8, float = Float64).lasers[1]
        @test all(iszero, ForwardDiff.partials(laser_energy(ld))) && all(iszero, ForwardDiff.partials(ld.a0))
        @test ForwardDiff.partials(ld.focus) == ForwardDiff.partials(xd[1])
        # the table's share on the case's 128 × 128 plane against the direct pupil sum, unaberrated and at the worst corner tried
        prob = pulse3_problem(collect(PCASE3.x0); ppl = 8, float = Float64, capacity = 1000)
        st = EMState(prob, trapped3d_numerics(8, 1); record = (), backend = CPU())
        share(x) = (p = tabulate(st, params(pulse3_problem(x; ppl = 8, float = Float64, capacity = 1000, tail = TAIL8))); (launched_share3(p.lasers[1]), p.lasers[1]))
        plane = only(antenna_planes(st))
        k, n = BCASE.pml_y, BCASE.rows
        for x in (collect(PCASE3.x0), pulse3_corner())
            s, l = share(x)
            @test s.interior ≈ direct_share(l, plane, (k + 1):(n - k), (k + 1):(n - k)) rtol = 1e-6
            @test s.box ≈ launched_energy(l) / laser_energy(l) rtol = 1e-12
        end
        s0 = share(collect(PCASE3.x0))[1]
        @test 0.99 < s0.interior < s0.box < 1
        @test 0.88 < share(pulse3_corner())[1].interior < 0.9               # the worst of the 4096 corners at focus 64 and 110 loses 11 %
        @test all(share(random_start3(k))[1].interior > 0.97 for k in 1:4)
    end
else
    skip_long("T-1231")
end

@testset "T-1232 the 3D shaped problem is WP-084's case with the ShapedLaser in place of the Gaussian, and the shape's duals reach the table [WP-084, WP-085, WP-087]" begin
    x = random_start3(2)
    s = pulse3_problem(x; ppl = 8, float = Float64)
    g = trapped3d_problem(PCASE3.duration, TCASE.x0[2], x[1], PCASE3.delay, PCASE3.density; ppl = 8, float = Float64,
                          PCASE3.window_start, PCASE3.t_end, PCASE3.length_wavelengths)
    @test s.cells == g.cells && s.length == g.length && s.dt == g.dt && s.nsteps == g.nsteps
    @test s.species == g.species && s.ionization == g.ionization && s.window == g.window && s.profile == g.profile
    ls, lg = s.lasers[1], g.lasers[1]
    @test ls.position == lg.position && ls.center == lg.center && ls.focus == lg.focus && ls.delay == lg.delay
    @test ls.phase == 0 && pulse3_problem(x; ppl = 8, float = Float64, phase = π).lasers[1].phase == Float64(π)
    @test_throws ArgumentError trapped3d_problem(6.0, 10.0, 80.0, 54.0, 0.072; shape = pulse3_shape(x))      # a shape needs its a0
    # Float32 by default, as the 3D case; duals of Float32 stay Float32 duals through the table
    @test eltype(params(pulse3_problem(x; ppl = 8))) === Float32
    xd32 = [ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32(j == i), 3)) for (i, v) in enumerate(x)]
    @test eltype(params(pulse3_problem(xd32; ppl = 8))) === ForwardDiff.Dual{Nothing,Float32,3}      # the energy and a₀ do not promote the duals to Float64
    @test pulse3_a0(pulse3_shape(xd32)) isa ForwardDiff.Dual{Nothing,Float32,3}
    sh32 = pulse3_shape(xd32)                                                  # plain focus and plasma, a dual shape: the shape sets the element type
    @test eltype(params(trapped3d_problem(6.0, 10.0, 80.0, 54.0, 0.072; ppl = 8, shape = sh32, a0 = pulse3_a0(sh32)))) === ForwardDiff.Dual{Nothing,Float32,3}
    st, p, _ = pulse3_start([ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32((i, j) in ((5, 1), (13, 2))), 2)) for (i, v) in enumerate(x)];
                            merge(SMALL3, (; float = Float32))..., capacity = 1000)
    t = p.lasers[1].profile
    @test t isa PlaneTable && eltype(t.values) === ForwardDiff.Dual{Nothing,Float32,2}
    @test any(v -> !iszero(ForwardDiff.partials(v)[1]), t.values) && all(v -> iszero(ForwardDiff.partials(v)[2]), t.values)   # a mode moves the table, the GDD does not
end

if LONG3
    @testset "T-1233 ForwardDiff through the 3D run gives the objective's gradient: duals in chunks against central differences [A3, A7, WP-087]" begin
        # Three directions, each a mode or a temporal knob that reaches the run only through the table
        # or the envelope: an even mode (z5, astigmatism), a mode odd in y (z8, coma), the GDD; and the
        # projection of the whole duals' gradient on a random direction.
        x0 = random_start3(1)
        dirs = (3, 6, 13)
        Jd = pulse3_small(duals3(x0, dirs))
        J = pulse3_small(x0)
        @test ForwardDiff.value(Jd) ≈ J rtol = 64eps()
        @test J > 0.05
        ad = ForwardDiff.partials(Jd)
        # J has small jumps: along the coma, one of about 4e-8 (2e-7 of J) lies between 2^-18 and 2^-16
        # of its scale from this point, so a step of 2^-16 misses by 1.1 %. The step is small enough that
        # the interval rarely holds one: at 2^-18 all three directions agree to 5e-10.
        for (q, i) in enumerate(dirs)
            h = PULSE3_BOX.scale[i] * 2.0^-18
            xp, xm = copy(x0), copy(x0)
            xp[i] += h; xm[i] -= h
            fd = (pulse3_small(xp) - pulse3_small(xm)) / 2h
            @test ad[q] ≈ fd rtol = 1.0e-5
            @test abs(ad[q]) > 1.0e-3 * J / PULSE3_BOX.scale[i]                # the direction moves J
        end
    end
else
    skip_long("T-1233")
end

if LONG3
    @testset "T-1234 the 3D box's mirrors: modes odd in z have no gradient at the unaberrated pulse, and y → −y pairs the modes with the opposite carrier [A7, WP-087]" begin
        # E along y. z → −z keeps the polarization and the box, so J is even in each mode odd in z
        # (sin mθ), and their partials vanish at the unaberrated pulse to roundoff of the run. y → −y
        # flips E_y, the carrier phase moved by π: J(c, φ) = J(M c, φ + π), M the modes' signs.
        @test odd_z_modes() == [true, false, true, true, false, false, true, true, false, false, false]   # j = 3, 6, 7, 10, 11
        @test count(==(-1), mirror_y_signs()) == 5
        x0 = collect(PCASE3.x0)
        g = ForwardDiff.partials(pulse3_small(duals3(x0, (2, 3, 5, 6)))) .* PULSE3_BOX.scale[[2, 3, 5, 6]]   # z3 and z7 odd in z, z5 and z8 not
        @test abs(g[1]) < 1e-6 * maximum(abs, g) && abs(g[3]) < 1e-6 * maximum(abs, g)
        @test abs(g[2]) > 1e-3 * maximum(abs, g) && abs(g[4]) > 1e-3 * maximum(abs, g)
        x = [80.0; 0.04 .* [(-1)^k for k in 1:11] .+ 0.01 .* (1:11) ./ 11; 3.0; 8.0]
        xm = [x[1]; mirror_y_signs() .* x[2:12]; x[13:14]]
        Jp, Jmπ, Jm = pulse3_small(x), pulse3_small(xm; phase = Float64(π)), pulse3_small(xm)
        @test Jmπ ≈ Jp rtol = 1e-9
        @test abs(Jm - Jp) > 1e-3 * Jp
    end
else
    skip_long("T-1234")
end

@testset "T-1235 the 3D random starts, coordinates, chunks and the store's L-BFGS-B on the 3D box [WP-068, WP-087]" begin
    @test random_start3(3) == random_start3(3) && random_start3(3; seed = 874) != random_start3(3)
    starts = pulse3_starts(PULSE3_OPT_DEFAULTS.starts)
    @test keys(starts) == (:r1, :r2, :r3, :r4)
    w = PULSE3_BOX.hi .- PULSE3_BOX.lo
    for s in values(starts)
        o = [1; 13; 14]
        @test all(PULSE3_BOX.lo[o] .+ 0.1 .* w[o] .<= s[o] .<= PULSE3_BOX.hi[o] .- 0.1 .* w[o])
        @test all(m -> 0 < abs(m) <= 0.05, s[2:12])                       # every mode starts away from zero, within the spread
    end
    @test length(unique(values(starts))) == 4
    modes = reduce(vcat, [s[2:12] for s in values(starts)])
    @test count(<(0), modes) > 10 && count(>(0), modes) > 10                     # the modes start on both sides of zero
    @test pulse3_starts("r1,r3"; seed = 874) == (; r1 = random_start3(1; seed = 874), r3 = random_start3(3; seed = 874))
    @test pulse3_starts("r2"; spread = 0.02).r2[2:12] ≈ 0.4 .* starts.r2[2:12] rtol = 1e-15
    @test round.(starts.r1[[1, 2, 13, 14]]; digits = 4) == round.(random_start3(1)[[1, 2, 13, 14]]; digits = 4)
    @test_throws ErrorException pulse3_starts("r1,base")
    c = BoxCoords(PULSE3_BOX)
    @test c.lo == PULSE3_BOX.lo ./ PULSE3_BOX.scale
    @test free_of(c, z_of(c, starts.r2)) ≈ starts.r2 rtol = 1e-15
    @test grad_z(c, z_of(c, starts.r2), collect(1.0:14.0)) ≈ collect(1.0:14.0) .* PULSE3_BOX.scale rtol = 1e-15
    @test gradient_chunks(14, 4) == [1:4, 5:8, 9:12, 13:14] && gradient_chunks(14, 14) == [1:14] && gradient_chunks(3, 1) == [1:1, 2:2, 3:3]
    # WP-068's store and optimize_start on these coordinates: a concave quadratic with its maximum inside the box
    m = [92.0; collect(range(-0.06, 0.07; length = 11)); -4.0; 10.0]
    Jq(x) = 1.0 - sum(((x .- m) ./ PULSE3_BOX.scale) .^ 2)
    ran = Ref(0)
    store = PointStore(joinpath(mktempdir(), "points"); run = x -> (ran[] += 1; Dict{String,Any}("J" => Jq(x), "gradient" => -2 .* (x .- m) ./ PULSE3_BOX.scale .^ 2, "a0" => 1.94)))
    dir = mktempdir()
    r = optimize_start(store, starts.r3, dir; maxiters = 80, pgtol = 1e-10, coords = c)
    @test r["free"] ≈ m rtol = 1e-6
    @test isfile(joinpath(dir, "result.json")) && ran[] == store.made
    if LONG3
        # the 3D summary's sums are the 2D summary's times Δz, and J is trapped_energy3's
        st = pulse3_state(random_start3(1); SMALL3..., t_end = 90.0)
        s3, s2 = trapped_summary3(st; SMALL3_READ...), trapped_summary(st; SMALL3_READ...)
        hz = Float64(cellsize(st.grid)[3])
        scaled = (:J, :J_born, :J_plasma, :weight_born, :weight_plasma, :fast_born_window, :fast_plasma_window, :dark_weight, :dark_energy)
        @test keys(s3) == keys(s2)
        @test all(k -> k in scaled ? s3[k] == hz * s2[k] : s3[k] == s2[k], keys(s2))
        @test s3.J_plasma > 0 && s3.weight_plasma > 0                             # nonzero sums, so a missing Δz would show
        @test s3.J ≈ trapped_energy3(st; SMALL3_READ...) rtol = 1e-12
    else
        skip_long("T-1235's 3D summary")
    end
end

if LONG3
    @testset "T-1236 a 3D point's record: J and the gradient in chunks of duals, the same partials whatever the chunk, and the shape's numbers [WP-087]" begin
        # the record of a run point at t = 150 with chunks of 2 over three directions only (the
        # others' partials are the same computation), against one run with duals in the three
        x = random_start3(2)
        kw = (; SMALL3..., t_end = 120.0, read = SMALL3_READ)
        rec = pulse3_run_point(x; kw..., grad = true, chunk = 2, directions = [1, 5, 13])
        Jd = pulse3_objective(duals3(x, (1, 5, 13)); SMALL3..., t_end = 120.0, SMALL3_READ...)
        @test rec["J"] == ForwardDiff.value(Jd) && length(rec["J_chunks"]) == 2
        @test rec["J_chunks"][2] ≈ rec["J"] rtol = 64eps()
        @test rec["gradient"][[1, 5, 13]] ≈ collect(ForwardDiff.partials(Jd)) rtol = 64eps()
        @test all(iszero, rec["gradient"][setdiff(1:14, [1, 5, 13])]) && rec["directions"] == [1, 5, 13]
        @test rec["J"] > 0
        @test rec["J"] ≈ pulse3_run_point(x; kw..., grad = false)["J"] rtol = 64eps()
        @test rec["a0"] == pulse3_a0(pulse3_shape(x)) && 0 < rec["strehl"] < 1 && rec["z"] == x ./ PULSE3_BOX.scale
        @test 0 < rec["launched_interior"] < rec["launched_box"] < 1 && rec["envelope_duration"] > PCASE3.duration
        @test rec["cells"] == [96, 48, 48] && rec["chunk"] == 2 && length(rec["seconds_runs"]) == 2
        @test rec["state_eltype"] == string(ForwardDiff.Dual{Nothing,Float64,2})        # the run's own element type, the partials of a chunk
    end
else
    skip_long("T-1236")
end

@testset "T-1527 the 3D driver with some parameters held and other bounds: the box, the starts, what a point is asked for, and a directory that keeps its options, half the box among them [WP-087, WP-118, WP-125]" begin
    options(a...) = first(parse_options(["backend=cpu", "maxiters=30", a...], PULSE3_OPT_DEFAULTS))
    # the defaults are WP-087's, also for options from before these keys
    old = filter(kv -> kv[1] in ("ppl", "nt", "float", "backend", "chunk", "maxiters", "pgtol", "starts", "seed", "spread"), options())
    for o in (options(), old)
        @test pulse3_box(o) == (; lo = PULSE3_BOX.lo, hi = PULSE3_BOX.hi, scale = PULSE3_BOX.scale)
        @test opt_starts3(o) == pulse3_starts(PULSE3_OPT_DEFAULTS.starts)
        c = pulse3_config(o)
        @test (c.objective, c.wait, c.tail, c.length_wavelengths, c.rows) == ("trapped", 0.0, PULSE3_TAIL, PCASE3.length_wavelengths, 128) && pulse3_package(o) == "WP-087"
    end
    x1 = [100.0; zeros(9); 0.02; 0.0; 20.0; -50.0]
    x1[10], x1[11] = 0.02, 0.0                                             # z12 is the tenth
    free = [1, 10, 13, 14]
    @test string.(collect(PCASE3.names))[free] == ["focus", "z12", "gdd", "tod"]
    o = options("objective=quality", "free=focus,z12,gdd,tod", "gdd=-12:30", "tod=-90:30", "wait=36", "tail=1e-3", "length_wavelengths=18", "rows=160", "starts=r2", "from=" * join(x1, ","))
    b = pulse3_box(o)
    held = setdiff(1:14, free)
    @test b.lo[held] == b.hi[held] == collect(PCASE3.x0)[held] && (b.lo[free], b.hi[free]) == ([64.0, -0.1, -12.0, -90.0], [110.0, 0.1, 30.0, 30.0])
    @test pulse3_free("tod,focus") == [1, 14] && pulse3_free("all") == 1:14
    @test_throws "some of" pulse3_free("focus,z4")
    # half the box: only the parameters of a pulse symmetric in z are free, the others start and stay at zero
    @test pulse3_free("even") == pulse3_free("even"; mirror = 1) == [1; 1 .+ findall(.!odd_z_modes()); 13; 14] && pulse3_free(o) == free
    @test_throws "symmetric in z" pulse3_free("all"; mirror = 1)
    @test_throws "z7" pulse3_box(options("mirror=1", "free=focus,z7"))
    @test_throws "0 or 1" pulse3_free("even"; mirror = 2)
    @test all(iszero, opt_starts3(options("mirror=1", "free=even")).r1[1 .+ findall(odd_z_modes())])
    @test pulse3_config(options("mirror=1", "free=even")).mirror && !pulse3_config(options()).mirror && !pulse3_config(old).mirror
    @test_throws "lo:hi" pulse3_box(merge(o, Dict("gdd" => "30:-12")))
    f = pulse3_box(merge(o, Dict("focus_hi" => 200.0)))
    @test f.hi == [200.0; b.hi[2:end]] && f.lo == b.lo && f.scale == b.scale
    @test_throws "upper bound" pulse3_box(merge(o, Dict("focus_hi" => 210.0)))
    s = opt_starts3(o)
    @test keys(s) == (:r2, :x1) && s.x1 == x1 && s.r2[held] == collect(PCASE3.x0)[held] && 0 < abs(s.r2[10]) <= 0.05
    @test all(b.lo[free] .< s.r2[free] .< b.hi[free])
    @test_throws "outside the box" opt_starts3(merge(o, Dict("tod" => "-30:30")))
    # every corner of the wider chirp fits the case's time with this wait and tail, and not without them
    corner(g, t) = (x = collect(Float64, PCASE3.x0); x[13] = g; x[14] = t; pulse3_shape(x))
    w = (; delay = PCASE3.delay + 36, start = PCASE3.window_start + 36, ahead = pulse3_ahead(; length_wavelengths = 18), tail = 1e-3)
    @test all(check_pulse3_time(corner(g, t); w...) isa PulseShapes.TemporalEnvelope for g in (-12, 0, 30), t in (-90, 0, 30))
    @test_throws ArgumentError check_pulse3_time(corner(30, -90))
    # the driver on a quadratic whose maximum lies in the wider box: the held parameters stay, and the point is asked for the free ones' partials
    m = collect(Float64, PCASE3.x0); m[free] = [92.0, -0.04, 21.0, -55.0]
    asked, held_time = Any[], (; wait = 36.0, tail = 1e-3, length_wavelengths = 18)
    function point(x; objective, directions, grad, wait, tail, length_wavelengths, rows, kw...)
        push!(asked, (; objective, directions, grad, wait, tail, length_wavelengths, rows))
        g = zeros(14); g[directions] = (-2 .* (x .- m) ./ PULSE3_BOX.scale .^ 2)[directions]
        S = 3.0 - sum(abs2, (x .- m) ./ PULSE3_BOX.scale)
        return Dict{String,Any}("J" => S, "free" => x, "gradient" => g, "a0" => 1.94, "seconds" => 0.0, "quality" => S, "quality_born" => S, "quality_charge" => 0.25, "quality_energy" => 14.0,
                                "quality_width" => 7.0, "quality_electrons" => 80.0, "J_trapped" => 0.5, "J_born" => 0.5, "J_plasma" => 0.0, "strehl" => 0.95,
                                "launched_interior" => 0.98, "envelope_duration" => 7.0, "dark_weight" => 0.0, "dark_energy" => 0.0)
    end
    dir = joinpath(mktempdir(), "run")
    main_pulse3_opt(dir, o; point)
    @test all(==((; objective = "quality", directions = free, grad = true, held_time..., rows = 160)), asked)
    res = load_results(dir)
    @test sort(collect(keys(res))) == ["r2", "x1"] && all(r -> isapprox(r["free"], m; rtol = 1e-3) && r["free"][held] == m[held], values(res))
    mf = TOML.parsefile(joinpath(dir, "manifest.toml"))
    @test mf["work_package"] == "WP-118" && mf["parameters"]["box"]["hi"] == b.hi && mf["parameters"]["start_points"]["x1"] == x1
    # the report: the metric's name and parts, and no bound for the held parameters or inside the wider box
    out = mktempdir()
    pulse3_report(out, dir)
    t = read(joinpath(out, "tables.md"), String)
    row = only(filter(startswith("| x1 | "), split(split(t, "\nThe metric S")[1], '\n')))
    @test occursin("| S | S/S_ref |", t) && split(row, " | ")[9] == "none"
    @test occursin("| x1 | 3.0 | 0.25 | 14.0 | 7.0 | 80.0 | 3.0 | 0.5 |", t) && isfile(joinpath(out, "pulse3d_paths.png"))
    @test pulse3_on_bounds([110.0; zeros(11); 12.0; -90.0], b) == "focus=hi, tod=lo"
    n = length(asked)
    main_pulse3_opt(dir, o; point)
    @test length(asked) == n                                                # done starts are not run again
    for (k, v) in ("objective" => "trapped", "free" => "all", "focus_hi" => 130.0, "gdd" => "-12:40", "wait" => 50.0, "tail" => 1e-6, "length_wavelengths" => 20, "rows" => 128, "ppl" => 32, "mirror" => 1)
        @test_throws "was run with $k" main_pulse3_opt(dir, merge(o, Dict(k => v)); point)
    end
    @test_throws "was run from" main_pulse3_opt(dir, merge(o, Dict("from" => "")); point)
    # the ablations of an optimum whose flipped TOD the run's time does not hold: that one is left out at every phase, and the report says so
    corner_x = [m[1:12]; 30.0; -90.0]
    ab = pulse3_ablation_plan(["x1" => (corner_x, 3.0)], ablation_phases(2); ppl = 16, held_time...)
    @test ab.left_out == [("x1", "todflip")] && length(ab.plan) == 12 && length(unique(q.id for q in ab.plan)) == 12
    @test all(q -> pulse3_problem(q.x; ppl = 16, held_time...) !== nothing, ab.plan[1:6])
    @test_throws ArgumentError pulse3_problem([corner_x[1:13]; 90.0]; ppl = 16, held_time...)
    @test isempty(pulse3_ablation_plan(["x1" => ([m[1:12]; 10.0; 25.0], 3.0)], [0.0]; ppl = 16, wait = 0.0, tail = PULSE3_TAIL, length_wavelengths = PCASE3.length_wavelengths).left_out)
    mkpath(joinpath(dir, "ablate"))
    for q in ab.plan
        open(io -> JSON.print(io, merge(point(q.x; objective = "quality", directions = free, grad = false, held_time..., rows = 160), q.what, Dict("phase" => q.phase))), joinpath(dir, "ablate", q.id * ".json"), "w")
    end
    pulse3_report(out, dir)
    @test occursin(r"\| x1 \| mean \| -?[0-9][^\n]* \| – \|\n", read(joinpath(out, "tables.md"), String))
    # the check's random directions stay in the parameters whose partials the records have
    d = random_direction(1; free)
    @test all(iszero, d[held]) && all(!iszero, d[free]) && sum(abs2, d) ≈ 1
    jobs = pulse3_check_jobs(["best" => (m, ones(14))], Dict{String,Any}("steps" => "5", "directions" => 2); free)
    @test Dict(jobs)["best-d2-s5-p"][:d] == d
end

if LONG3
    @testset "T-1528 a 3D point's record under objective = quality: J and the gradient are the metric's, with the cell's volume in its charge, and WP-087's J beside it [WP-087, WP-118]" begin
        x = random_start3(2)
        small = (; SMALL3..., energy = 8 * budget3(PCASE3.a0_energy))       # enough energy that the small box ionizes and counts the dopant's electrons beside the plasma's
        kw = (; small..., read = SMALL3_READ)
        rec = pulse3_run_point(x; kw..., grad = true, chunk = 2, directions = [1, 13], objective = "quality")
        st = pulse3_state(duals3(x, (1, 13)); small...)
        q = beam_quality(st; SMALL3_READ...)
        @test rec["J"] == rec["quality"] == ForwardDiff.value(q.S) > 0 && rec["objective"] == "quality"
        @test rec["gradient"][[1, 13]] ≈ collect(ForwardDiff.partials(q.S)) rtol = 64eps()
        @test all(!iszero, rec["gradient"][[1, 13]]) && all(iszero, rec["gradient"][setdiff(1:14, [1, 13])])
        @test rec["J_trapped"] ≈ value_of(trapped_energy3(st; SMALL3_READ...)) rtol = 64eps()
        @test rec["quality_charge"] ≈ rec["weight_born"] + rec["weight_plasma"] rtol = 1e-12     # both in n_c(c/ω₀)³
        born = pulse3_run_point(x; kw..., grad = true, chunk = 2, directions = [1, 13], objective = "quality_born")
        qb = beam_quality(st; SMALL3_READ..., plasma = false)
        @test born["J"] == born["quality_born"] == rec["quality_born"] == ForwardDiff.value(qb.S) > 0 && born["quality"] == rec["quality"] != born["J"]
        @test born["gradient"][[1, 13]] ≈ collect(ForwardDiff.partials(qb.S)) rtol = 64eps()
        @test all(!iszero, born["gradient"][[1, 13]])
        @test born["quality_born_charge"] ≈ born["weight_born"] rtol = 1e-12
        @test_throws ArgumentError pulse3_run_point(x; kw..., objective = "emittance")
    end
else
    skip_long("T-1528")
end

@testset "T-1529 the comparison of optima: every carrier phase of one shape under its label, means with their range, in the figure's data and the table [WP-118]" begin
    mktempdir() do dir
        record(k; tod = -20.0) = Dict{String,Any}("phase" => k * π / 4, "free" => [140.0; zeros(11); 12.0; tod], "quality" => 2.0 - k, "quality_born" => 0.5, "J_trapped" => 1.0, "quality_energy" => 10.0,
                                                  "quality_width" => 5.0, "quality_electrons" => 100.0 + k, "dark_weight" => 0.0, "spectrum" => Dict("de" => 0.5, "born" => [0.0, 1.0, 4.0, 1.0], "plasma" => [0.0, 0.0, 8.0]))
        put(name, r) = open(io -> JSON.print(io, r), joinpath(dir, name), "w")
        foreach(k -> put("x1-p$k.json", record(k)), 1:-1:0)
        put("x10-p0.json", record(3)); put("manifest.json", 1)              # neither is one of x1's
        recs = quality3_records(joinpath(dir, "x1-"))
        @test [r["phase"] for r in recs] == [0, π / 4]
        @test_throws "no records" quality3_records(joinpath(dir, "x2-"))
        main_quality3([joinpath(dir, "out"), "a=$(joinpath(dir, "x1-"))"])
        row = split(readlines(joinpath(dir, "out", "compare.md"))[end], " | ")
        @test row[1:4] == ["| a", "140.0, 0.0, 12.0, -20.0", "1.5 (1.0–2.0)", "0.5 (0.5–0.5)"] && row[end] == "100.0 |"
        side = JSON.parsefile(joinpath(dir, "out", "pulse3d_quality.json"))["a"]
        width = 0.5 * MC2_MEV
        @test side["S"] == [2.0, 1.0] && sum(side["dQdE_pC_per_MeV"]) * width ≈ 14WEIGHT3_PC && sum(side["dQdE_dopant_pC_per_MeV"]) * width ≈ 6WEIGHT3_PC
        put("x1-p1.json", record(1; tod = 0.0))
        @test_throws "several shapes" quality3_records(joinpath(dir, "x1-"))
    end
end

@testset "T-1621 the 3D driver under the barrier-suppressed rate: every point and every later series runs with the optimization's law, and a directory keeps the one it has [WP-128]" begin
    options(a...) = first(parse_options(["backend=cpu", "maxiters=20", "starts=r2", "free=focus,z12,gdd,tod", a...], PULSE3_OPT_DEFAULTS))
    @test options()["law"] == "adk" && pulse3_config(delete!(options(), "law")).law == "adk"                  # a run from before the option had ADK
    @test [pulse3_package(options(a...)) for a in ((), ("objective=quality",), ("law=tong-lin",), ("law=tong-lin", "objective=quality"))] == ["WP-087", "WP-118", "WP-128", "WP-128"]
    m = collect(Float64, PCASE3.x0); m[[1, 10, 13, 14]] = [92.0, -0.04, 4.0, -10.0]
    laws = String[]
    function point(x; law, grad, ppl, nt, float, kw...)
        push!(laws, law)
        J = 3.0 - sum(abs2, (x .- m) ./ PULSE3_BOX.scale)
        return Dict{String,Any}("J" => J, "free" => x, "gradient" => grad ? -2 .* (x .- m) ./ PULSE3_BOX.scale .^ 2 : nothing, "a0" => 1.94, "seconds" => 0.0, "law" => law,
                                "ppl" => ppl, "nt" => nt, "eltype" => string(float))
    end
    mktempdir() do top
        dir = joinpath(top, "run")
        main_pulse3_opt(dir, options("law=tong-lin"); point)
        @test length(laws) > 3 && all(==("tong-lin"), laws)
        mf = TOML.parsefile(joinpath(dir, "manifest.toml"))
        @test mf["work_package"] == "WP-128" && mf["parameters"]["law"] == "tong-lin" && pulse3_config(mf["parameters"]).law == "tong-lin"
        n = length(laws)
        @test_throws "was run with law = tong-lin" main_pulse3_opt(dir, options(); point)
        @test length(laws) == n
        # a series of plain runs takes the law of its configuration, and refuses records of the other
        plan = [(; id = "r2-p0", x = m, phase = 0.0, what = Dict{String,Any}("start" => "r2"))]
        d, cfg = joinpath(dir, "plain"), pulse3_config(mf["parameters"])
        pulse3_plain_runs("spectra", d, mf["parameters"], cfg, plan; run = point)
        @test laws[end] == "tong-lin" && JSON.parsefile(joinpath(d, "r2-p0.json"))["law"] == "tong-lin"
        @test pulse3_check_records(d, plan, cfg; cfg.wait, cfg.tail, cfg.length_wavelengths) === nothing
        for other in ((; law = "adk"), (; rows = 160))
            @test_throws "not one of the runs" pulse3_check_records(d, plan, merge(cfg, other); cfg.wait, cfg.tail, cfg.length_wavelengths)
        end
        @test TOML.parsefile(joinpath(d, "manifest.toml"))["work_package"] == "WP-128"
        # a record from before the law was recorded is ADK's, and the box's width is a record's cells over nt
        f = joinpath(d, "r2-p0.json"); r = JSON.parsefile(f)
        records(new) = open(io -> JSON.print(io, new, 2), f, "w")
        records(delete!(copy(r), "law"))
        @test_throws "not one of the runs" pulse3_check_records(d, plan, cfg; cfg.wait, cfg.tail, cfg.length_wavelengths)
        @test pulse3_check_records(d, plan, merge(cfg, (; law = "adk")); cfg.wait, cfg.tail, cfg.length_wavelengths) === nothing
        records(merge(r, Dict("nt" => 2, "cells" => [192, 2BCASE.rows, 2BCASE.rows])))
        @test pulse3_check_records(d, plan, merge(cfg, (; nt = 2)); cfg.wait, cfg.tail, cfg.length_wavelengths) === nothing
        # a series is not continued across a change of the case's times
        records(r)
        mp = TOML.parsefile(joinpath(d, "manifest.toml"))
        mp["parameters"]["pulse"]["delay"] += 2
        open(io -> TOML.print(io, mp), joinpath(d, "manifest.toml"), "w")
        @test_throws "manifest has delay" pulse3_plain_runs("spectra", d, mf["parameters"], cfg, plan; run = point)
        # the commands that run plain points at the optimum: the check, the ablations, the spectra and the chirp map
        o(defaults, a...) = first(parse_options(collect(String, a), defaults))
        for (sub, n, command) in (("check", 8, () -> main_pulse3_check(dir, o(PULSE3_CHECK_DEFAULTS, "steps=5", "directions=2"); run = point)),
                                  ("ablate", 7, () -> main_pulse3_ablate(dir, o(PULSE3_ABLATE_DEFAULTS, "phases=1"); run = point)),
                                  ("spectra", 2, () -> main_pulse3_spectra(dir, o(PULSE3_ABLATE_DEFAULTS, "phases=1"); run = point)),
                                  ("chirpmap", 2, () -> main_pulse3_chirpmap(dir, o(PULSE3_CHIRPMAP_DEFAULTS, "phases=1", "gdd=4", "tod=-15,0"); run = point)))
            empty!(laws)
            redirect_stdout(command, devnull)
            @test length(laws) == n && all(==("tong-lin"), laws)
            files = filter(endswith(".json"), readdir(joinpath(dir, sub); join = true))
            @test length(files) == n && all(f -> JSON.parsefile(f)["law"] == "tong-lin", files)
            sub == "check" && continue                                            # its manifest is the optimization's
            ms = TOML.parsefile(joinpath(dir, sub, "manifest.toml"))
            @test (ms["work_package"], ms["parameters"]["law"]) == ("WP-128", "tong-lin")
        end
    end
end

@testset "T-1622 the scores of the same shapes under both rates: what runs, and the table's ratios at equal carrier phase [WP-128]" begin
    mktempdir() do top
        x = collect(Float64, PCASE3.x0); x[[1, 10, 13, 14]] = [110.0, -0.07, 6.0, 20.0]
        shape = joinpath(top, "result.json")
        open(io -> JSON.print(io, Dict("free" => x, "start" => x .+ 1, "J" => 0.6)), shape, "w")
        @test pulse3_score_points(["r5=$shape"]) == [("reference", collect(PCASE3.x0)), ("r5", x)]
        @test_throws "<label>=<record.json>" pulse3_score_points([shape])
        @test_throws "<label>=<record.json>" pulse3_score_points(["r-5=$shape"])
        @test_throws "label of its own" pulse3_score_points(["reference=$shape"])
        shape2 = joinpath(top, "result2d.json")
        open(io -> JSON.print(io, Dict("free" => x[1:5])), shape2, "w")
        @test_throws "5 parameters, not 14" pulse3_score_points(["r5=$shape2"])
        @test all(k -> PULSE3_SCORE_DEFAULTS[k] == PULSE3_OPT_DEFAULTS[k], (:ppl, :nt, :float, :backend, :rows, :mirror, :wait, :tail, :length_wavelengths))     # an optimum is scored as it was found
        @test (PULSE3_SCORE_DEFAULTS.laws, PULSE3_SCORE_DEFAULTS.phases) == ("adk,tong-lin", 4)
        ran = Any[]
        # Every quantity falls with the phase under ADK, and grows by a factor of its own under the other rate that differs between the two phases: a ratio of means, or one quantity in another's place, would be another number.
        base = Dict("J_trapped" => 1.0, "quality" => 2.0, "quality_born" => 3.0, "quality_charge" => 5.0, "quality_born_charge" => 7.0, "quality_energy" => 11.0, "dark_weight" => 13.0, "dark" => 17.0)
        gain = Dict("J_trapped" => 1.5, "quality" => 2.0, "quality_born" => 3.0, "quality_charge" => 4.0, "quality_born_charge" => 5.0, "quality_energy" => 6.0, "dark_weight" => 7.0, "dark" => 8.0)
        value(k, law, p) = base[k] * (p == 0 ? 1.0 : 0.25) * (law == "adk" ? 1.0 : gain[k] * (p == 0 ? 1.0 : 2.0))
        function run(x; phase, law, rows, mirror, wait, tail, length_wavelengths, ppl, nt, float, objective, grad, kw...)
            push!(ran, (; x, phase, law, rows, mirror, wait, grad, objective))
            r = Dict{String,Any}(k => value(k, law, phase) for k in keys(base) if k != "dark")
            dark = value("dark", law, phase)
            return merge(r, Dict{String,Any}("J" => 100.0, "spectrum" => Dict("de" => 0.2, "dark" => [0.25dark, 0.75dark]), "free" => x, "law" => law, "objective" => objective, "ppl" => ppl, "nt" => nt,
                                             "eltype" => string(float), "cells" => [192, rows * nt, rows * nt ÷ (mirror ? 2 : 1)], "mirror" => mirror, "seconds" => 0.0))
        end
        o(a...) = first(parse_options(["backend=cpu", "phases=2", "rows=160", "wait=36", a...], PULSE3_SCORE_DEFAULTS))
        dir = joinpath(top, "scores")
        main_pulse3_score(dir, ["r5=$shape"], o(); run)
        @test length(ran) == 8 && all(r -> !r.grad && r.rows == 160 && r.wait == 36 && r.objective == "trapped" && !r.mirror, ran)
        @test sort(unique((r.law, r.phase, r.x) for r in ran)) == sort([(l, p, y) for l in ("adk", "tong-lin") for p in (0.0, π / 2) for y in (collect(PCASE3.x0), x)])
        mf = TOML.parsefile(joinpath(dir, "tong-lin", "manifest.toml"))
        @test mf["work_package"] == "WP-128" == TOML.parsefile(joinpath(dir, "adk", "manifest.toml"))["work_package"]
        @test (mf["parameters"]["law"], mf["parameters"]["rows"], mf["parameters"]["shapes"]["r5"]) == ("tong-lin", 160, x)
        main_pulse3_score(dir, ["r5=$shape"], o(); run)
        @test length(ran) == 8                                                    # nothing runs twice
        @test_throws "not one of the runs" main_pulse3_score(dir, ["r5=$shape"], o("rows=128"); run)
        # with half the box (WP-125): every run has it, and a directory keeps to one of the two
        @test_throws "not one of the runs" main_pulse3_score(dir, ["r5=$shape"], o("mirror=1"); run)
        @test_throws "mirror is 0 or 1" main_pulse3_score(joinpath(top, "half"), ["r5=$shape"], o("mirror=2"); run)
        whole = length(ran)
        main_pulse3_score(joinpath(top, "half"), ["r5=$shape"], o("mirror=1"); run)
        @test length(ran) == whole + 8 && all(r -> r.mirror, ran[(whole + 1):end])
        @test [(s.label, s.rows) for s in score_sets([joinpath(top, "half")])] == [("reference", 160), ("r5", 160)]
        @test_throws "laws is" main_pulse3_score(dir, ["r5=$shape"], o("laws=bsi"); run)
        @test_throws "laws is" main_pulse3_score(dir, ["r5=$shape"], o("laws=adk,adk"); run)
        out = joinpath(top, "out")
        main_scores([out, dir])
        t = split(read(joinpath(out, "scores.md"), String), '\n')
        both(k, law; unit = 1.0) = p3range([unit * value(k, law, p) for p in (0.0, π / 2)]; d = 3)
        row(law, name) = "| r5 | 160 | 110.0, -0.07, 6.0, 20.0, 0.0 | $name | " * join([both("J_trapped", law), both("quality", law), both("quality_born", law), both("quality_charge", law; unit = WEIGHT3_PC),
                                                                                       both("quality_energy", law), both("dark", law; unit = WEIGHT3_PC), both("dark_weight", law; unit = WEIGHT3_PC)], " | ") * " |"
        @test filter(startswith("| r5 |"), t) == [row("adk", "ADK"), row("tong-lin", "Tong–Lin"),
                                                  "| r5 | " * join([p3range([gain[k], 2gain[k]]; d = 3) for k in ("J_trapped", "quality", "quality_born", "quality_born_charge")], " | ") * " |"]
        @test findfirst(startswith("| reference"), t) < findfirst(startswith("| r5"), t)
        header = filter(startswith("| shape |"), t)
        @test [count("|", l) for l in header] == [count("|", row("adk", "ADK")), 6]
        side = JSON.parsefile(joinpath(out, "pulse3d_scores.json"))
        @test side["r5"]["J_trapped tong-lin"] == [1.5, 0.75] && side["r5"]["quality adk"] == [2.0, 0.5] && isfile(joinpath(out, "pulse3d_scores.png"))
        @test law_ratio(r -> 0.0, only(filter(s -> s.label == "r5", score_sets([dir]))).records, "tong-lin", "adk") == "–"
        # shapes run in boxes of two widths: the reference, which every directory has, and a shape in both stand once per box
        narrow, other = joinpath(top, "narrow"), joinpath(top, "other.json")
        open(io -> JSON.print(io, Dict("free" => x .* 0.9)), other, "w")
        main_pulse3_score(narrow, ["r5=$shape", "r1=$other"], o("rows=128"); run)
        sets = score_sets([dir, narrow])
        @test [(s.label, s.rows) for s in sets] == [("reference (160)", 160), ("r5 (160)", 160), ("reference (128)", 128), ("r1", 128), ("r5 (128)", 128)]
        main_scores([joinpath(top, "two"), dir, narrow])
        t2 = read(joinpath(top, "two", "scores.md"), String)
        @test occursin("| reference (160) | 160 |", t2) && occursin("| reference (128) | 128 |", t2) && length(JSON.parsefile(joinpath(top, "two", "pulse3d_scores.json"))) >= 5
        @test_throws "a box of 160 cells is in more than one directory" score_sets([dir, dir])
        renamed = joinpath(top, "renamed")
        main_pulse3_score(renamed, ["r5=$other"], o("rows=128"); run)
        @test_throws "r5 names another shape" score_sets([dir, renamed])
        @test_throws "no directory of a rate law" score_sets([mktempdir()])
        # two laws that did not run alike are not compared
        f = joinpath(dir, "adk", "r5-p1.json"); r = JSON.parsefile(f)
        for change in ("phase" => 1.0, "ppl" => 24, "nt" => 2, "cells" => [192, 128, 128], "wait" => 0.0, "tail" => 0.5, "length_wavelengths" => 99, "eltype" => "Float64")
            @test r[change[1]] != change[2]
            open(io -> JSON.print(io, merge(r, Dict(change))), f, "w")
            @test_throws "not run alike" score_sets([dir])
        end
        open(io -> JSON.print(io, r), f, "w")
        p0 = joinpath(dir, "adk", "r5-p0.json"); r0 = JSON.parsefile(p0)                 # another shape at every phase
        foreach(((g, q),) -> open(io -> JSON.print(io, merge(q, Dict("free" => x .+ 1))), g, "w"), ((f, r), (p0, r0)))
        @test_throws "not run alike" score_sets([dir])
        open(io -> JSON.print(io, r0), p0, "w")
        open(io -> JSON.print(io, merge(r, Dict("law" => "tong-lin"))), f, "w")
        @test_throws "another law" score_sets([dir])
        rm(f); rm(joinpath(dir, "adk", "r5-p0.json"))
        @test_throws "finish the series" score_sets([dir])
    end
end

if LONG3
    @testset "T-1623 a 3D point under the barrier-suppressed rate: the dopant's electrons differ from ADK's, and the duals' gradient is the central difference [A3, A7, WP-063, WP-128]" begin
        # the small box of T-1528, with enough energy that it ionizes the dopant and counts its electrons
        x = random_start3(2)
        kw = (; SMALL3..., energy = 8 * budget3(PCASE3.a0_energy), read = SMALL3_READ, objective = "quality_born")
        rec = pulse3_run_point(x; kw..., grad = true, chunk = 2, directions = [1, 13], law = "tong-lin")
        adk = pulse3_run_point(x; kw..., grad = false)
        @test rec["law"] == "tong-lin" && adk["law"] == "adk" && rec["weight_born"] > 0 && adk["weight_born"] > 0
        @test abs(rec["weight_born"] / adk["weight_born"] - 1) > 1e-3
        for i in (1, 13)
            h = PULSE3_BOX.scale[i] * 2.0^-16
            f(s) = (y = copy(x); y[i] += s * h; pulse3_run_point(y; kw..., grad = false, law = "tong-lin")["J"])
            @test rec["gradient"][i] ≈ (f(1) - f(-1)) / 2h rtol = 1.0e-3
        end
    end
else
    skip_long("T-1623")
end

@testset "T-1237 the 3D check's directions and central differences from records [WP-087]" begin
    o = Dict{String,Any}("steps" => "5,7", "directions" => 3)
    x = random_start3(4)
    g = collect(range(-1.0, 2.0; length = 14))
    jobs = pulse3_check_jobs(["best" => (x, g)], o)
    @test length(jobs) == 3 * 2 * 2
    c = BoxCoords(PULSE3_BOX)
    gz = grad_z(c, z_of(c, x), g)
    j1 = Dict(jobs)["best-d1-s5-p"]
    @test j1[:d] ≈ gz ./ sqrt(sum(abs2, gz)) rtol = 1e-15
    @test j1[:projection] ≈ sqrt(sum(abs2, gz)) rtol = 1e-14
    @test j1[:x] ≈ free_of(c, z_of(c, x) .+ 2.0^-5 .* j1[:d]) rtol = 1e-15
    @test Dict(jobs)["best-d2-s7-m"][:d] == random_direction(1)
    @test sum(abs2, random_direction(2)) ≈ 1 rtol = 1e-14
    # a linear J along the directions: the central difference is the projection
    cdir = mktempdir()
    for (id, j) in jobs
        zj = z_of(c, j[:x])
        Jv = 1.0 + sum(gz .* (zj .- z_of(c, x))) * (j[:direction] == 3 ? 1.1 : 1.0)
        open(io -> JSON.print(io, Dict("J" => Jv, "point" => j[:point], "direction" => j[:direction], "step" => j[:step], "sign" => j[:sign], "projection" => j[:projection])),
             joinpath(cdir, id * ".json"), "w")
    end
    rows = pulse3_check_rows(cdir, "best")
    @test length(rows) == 6 && [r["direction"] for r in rows] == [1, 1, 2, 2, 3, 3]
    @test all(r -> r["relative"] < 1e-9, rows[1:4]) && all(r -> isapprox(r["relative"], 0.1; rtol = 1e-6), rows[5:6])
    @test isempty(pulse3_check_rows(cdir, "reference"))
end

@testset "T-1238 the 3D ablations: the optimum again, without its modes, with the balanced spherical mode alone, without its chirp or a part of it, and a rerun that keeps only its own records [WP-087]" begin
    x = [110.0; collect(range(-0.05, 0.05; length = 11)); 6.5; 24.0]
    a = Dict(pulse3_ablations(x))
    @test first.(pulse3_ablations(x)) == ["optimum", "modes0", "z12", "chirp0", "gdd0", "tod0", "todflip"] && a["optimum"] == x
    i12 = 1 + findfirst(==(12), PCASE3.modes)
    @test a["modes0"] == [110.0; zeros(11); 6.5; 24.0]
    @test a["z12"][i12] == x[i12] && a["z12"][[1:(i12 - 1); (i12 + 1):14]] == a["modes0"][[1:(i12 - 1); (i12 + 1):14]]
    @test a["chirp0"] == [x[1:12]; 0.0; 0.0]
    @test a["gdd0"] == [x[1:12]; 0.0; 24.0] && a["tod0"] == [x[1:12]; 6.5; 0.0] && a["todflip"] == [x[1:12]; 6.5; -24.0]
    m = pulse3_chirp_points(x, [4.0, 8.0], [-15.0, 0.0])
    @test first.(m) == ["g1t1", "g1t2", "g2t1", "g2t2"] && last.(m) == [[x[1:12]; g; t] for g in (4.0, 8.0) for t in (-15.0, 0.0)]
    @test pulse3_chirp_list(x, "14.17:-15.8,20:0") == [("g14.17t-15.8", [x[1:12]; 14.17; -15.8]), ("g20.0t0.0", [x[1:12]; 20.0; 0.0])]
    @test_throws ArgumentError pulse3_chirp_list(x, "14.17")
    @test ablation_phases(4) ≈ [0, π / 4, π / 2, 3π / 4] && ablation_phases(1) == [0]
    @test x == [110.0; collect(range(-0.05, 0.05; length = 11)); 6.5; 24.0]       # the optimum itself is left as it was
    # a rerun continues its own series and refuses records of another one, whose names can be the same, before the manifest changes
    mktempdir() do dir
        d = joinpath(dir, "chirpmap")
        base = pulse3_config(first(parse_options(["backend=cpu"], PULSE3_OPT_DEFAULTS)))
        n = Ref(0)
        ran = Any[]
        function stub(x; phase, ppl, nt, float, wait, tail, length_wavelengths, kw...)
            n[] += 1
            push!(ran, (wait, tail, length_wavelengths))
            return Dict{String,Any}("J" => 1.0, "free" => x, "ppl" => ppl, "nt" => nt, "eltype" => string(float), "seconds" => 0.0)
        end
        series(gdds; phases = 2, cfg = base, kw...) = pulse3_plain_runs("chirpmap", d, Dict{String,Any}("gdd" => gdds), cfg,
            [(; id = "$name-p$(k - 1)", x = y, phase, what = Dict{String,Any}("start" => "r5")) for (k, phase) in enumerate(ablation_phases(phases)) for (name, y) in pulse3_chirp_points(x, gdds, [0.0])];
            run = stub, kw...)
        redirect_stdout(devnull) do
            series([4.0, 8.0])
        end
        @test n[] == 4 && all(==((0.0, PULSE3_TAIL, 12)), ran)               # what the runs get is what their records state
        manifest = read(joinpath(d, "manifest.toml"))
        @test_throws "not one of the runs" series([16.0, 20.0])            # the same names, other chirps
        @test_throws "not one of the runs" series([4.0])                   # a record the manifest would no longer cover
        @test_throws "not one of the runs" series([4.0, 8.0]; phases = 4)  # p1 is π/2 in the records and π/4 here
        @test_throws "not one of the runs" series([4.0, 8.0]; wait = 42.0)
        @test_throws "not one of the runs" series([4.0, 8.0]; tail = 1e-5)
        @test_throws "not one of the runs" series([4.0, 8.0]; cfg = merge(base, (; objective = "quality")))
        @test_throws "not one of the runs" series([4.0, 8.0]; length_wavelengths = 24)
        @test_throws "not one of the runs" series([4.0, 8.0]; cfg = merge(base, (; mirror = true)))
        @test n[] == 4 && read(joinpath(d, "manifest.toml")) == manifest
        rm(joinpath(d, "g2t1-p1.json"))
        redirect_stdout(devnull) do
            series([4.0, 8.0])
        end
        @test n[] == 5 && length(filter(endswith(".json"), readdir(d))) == 4
        @test JSON.parsefile(joinpath(d, "g2t1-p1.json"))["phase"] == π / 2
        f = joinpath(d, "g1t1-p0.json")                                    # a record of the untrimmed case states no window
        old = JSON.parsefile(f)
        open(io -> JSON.print(io, delete!(copy(old), "length_wavelengths")), f, "w")
        @test_throws "not one of the runs" series([4.0, 8.0])
        @test_throws "holds runs already" refuse_records(d)
        @test refuse_records(joinpath(dir, "new")) === nothing === refuse_records(d; but = readdir(d))
    end
    # a mean is over one finished series of phases, and the map's table takes pairs that fill no grid
    rec(g, t, phase, J) = Dict{String,Any}("start" => "r5", "gdd" => g, "tod" => t, "phase" => phase, "J" => J)
    recs = [rec(g, t, phase, J) for (g, t, J) in ((12.0, 0.0, 0.25), (16.0, 5.0, 0.5)) for phase in ablation_phases(2)]
    pair(r) = (r["gdd"], r["tod"])
    @test phase_count(recs, pair) == 2 && phase_count(recs[1:1], pair) == 1
    @test_throws "finish the series" phase_count(recs[1:3], pair)
    @test_throws "one series only" phase_count([rec(12.0, 0.0, p, 1.0) for p in (0.0, π / 2, π / 2, 3π / 4)], pair)   # two phases over the first of four
    @test_throws "no runs" phase_count([], pair)
    t = sprint(pulse3_chirpmap_table, recs)
    @test occursin("| 12.0 | 0.25 (0.25–0.25) | – |", t) && occursin("| 16.0 | – | 0.5 (0.5–0.5) |", t) && occursin("J's mean over the 2 carrier phases", t)
    @test occursin("S's mean over the 2 carrier phases", sprint(pulse3_chirpmap_table, [merge(r, Dict("objective" => "quality")) for r in recs]))
    @test occursin("S_born's mean over the 2 carrier phases", sprint(pulse3_chirpmap_table, [merge(r, Dict("objective" => "quality_born")) for r in recs]))
end

@testset "T-1552 a run directory of the 3D case before its trims is refused, a new one's manifest states them [WP-121]" begin
    o = Dict{String,Any}(string(k) => v for (k, v) in pairs(PULSE3_OPT_DEFAULTS))
    o["backend"] = "cpu"
    mktempdir() do dir
        d = pulse3_manifest(joinpath(dir, "new"), o)
        m = TOML.parsefile(joinpath(d, "manifest.toml"))
        @test [m["parameters"]["pulse"][k] for k in ("delay", "window_start", "t_end", "length_wavelengths")] == [24.0, 78.0, 270.0, 12]
        @test pulse3_config(m["parameters"]).ppl == 16 && pulse3_manifest(d, o) == d
        for k in ("delay", "window_start", "t_end", "length_wavelengths")   # each alone
            other = deepcopy(m["parameters"])
            other["pulse"][k] += 2
            @test_throws k pulse3_config(other)
        end
        # the manifests of WP-087's runs hold the delay alone, 54
        foreach(k -> delete!(m["parameters"]["pulse"], k), ("window_start", "t_end", "length_wavelengths"))
        m["parameters"]["pulse"]["delay"] = 54.0
        open(io -> TOML.print(io, m), joinpath(d, "manifest.toml"), "w")
        @test_throws "at the commit its manifest names" pulse3_config(m["parameters"])
        @test_throws "at the commit its manifest names" pulse3_manifest(d, o)
        m["parameters"]["pulse"]["delay"] = 24.0
        @test_throws "window_start" pulse3_config(m["parameters"])
    end
end

@testset "T-1239 the trapped electrons' spectrum sums to J, and the published beam metric on spectra of known width [WP-087, WP-125]" begin
    # a Gaussian spectrum of rms σ about E0: ΔE = 2√(2 ln 2)·σ, and erf(√(ln 2)) = 0.7610 of the charge between the half-height points
    de, E0, σ = 0.1, 40.0, 2.0
    q = [exp(-(((i - 0.5) * de - E0) / σ)^2 / 2) for i in 1:800]
    m = peak_metric(3 .* q ./ sum(q), de)
    @test m.energy ≈ E0 atol = de
    @test m.width ≈ 2 * sqrt(2 * log(2)) * σ rtol = 2e-3
    @test m.charge ≈ 3 * 0.7610 rtol = 2e-2
    @test m.S ≈ sqrt(m.charge) * m.energy / m.width
    # smoothing adds its width in quadrature
    @test peak_metric(q, de; smooth = 1.5).width ≈ 2 * sqrt(2 * log(2)) * hypot(σ, 1.5) rtol = 2e-3
    # a spectrum that does not fall to half below its peak takes twice the upper half width; one that ends at its peak still has a width
    @test peak_metric([1.0, 0.9, 0.8, 0.1], 1.0).width ≈ 2 * (2.5 + (0.8 - 0.5) / 0.7 - 0.5)
    @test peak_metric([0.0, 0.0, 1.0], 1.0).width ≈ 1
    @test peak_metric(Float64[], 1.0).S == 0 == peak_metric([0.0, 0.0], 1.0).S
    @test energy_histogram([0.05, 0.15, 0.17, 0.95], [1.0, 2.0, 3.0, 0.0], 0.1) == [1.0, 5.0]
    # the counted electrons of a small 2D run: their weights times their energies are J, and their number the summary's
    read = (; rise = (0.2, 1.0), fade = BCASE.fade)
    st = pulse_state([80.0, 0.05, -0.05, 2.0, 5.0]; ppl = 8, ny = 1, t_end = 190.0, float = Float64)
    s = beam_spectrum(st; read..., de = 0.01)
    t = trapped_summary(st; read...)
    @test t.J > 0
    total(k) = sum(s[k]; init = 0.0)
    energy(k) = sum((i - 0.5) * s["de"] * w for (i, w) in enumerate(s[k]); init = 0.0)
    @test total("born") ≈ t.weight_born rtol = 1e-4
    @test total("plasma") ≈ t.weight_plasma rtol = 1e-4
    @test energy("born") + energy("plasma") ≈ t.J atol = 0.5 * s["de"] * (total("born") + total("plasma"))
    # the dark current: this small run's fastest plasma electron has u_x < 1, so it is read with thresholds that select some
    slow = (; rise = (0.05, 0.1), fade = (40.0, 52.0))
    s, t = beam_spectrum(st; slow..., de = 0.01), trapped_summary(st; slow...)
    @test t.dark_weight > 1
    # `dark` holds both kinds of electrons and the summary's weight the plasma's only
    @test t.dark_weight * (1 - 1e-4) <= total("dark") <= (t.dark_weight + t.fast_born_window) * (1 + 1e-4)
    @test energy("dark") ≈ t.dark_energy atol = 0.5 * s["de"] * total("dark") + t.fast_born_window * t.ux_max_born
    # the born electrons alone: with u_x > 1 no plasma electron is left, and a bucket past the window's end leaves them all dark
    born = (; rise = (0.2, 1.0), fade = (1e3, 2e3))
    s, t = beam_spectrum(st; born..., de = 0.01), trapped_summary(st; born...)
    @test t.fast_born_window > 0 == t.fast_plasma_window
    @test total("dark") ≈ t.fast_born_window rtol = 1e-4
    # half the 3D box: twice its electrons, and across the plane the images' opposite angles
    hst = first(pulse3_start(collect(Float64, PCASE3.x0); SMALL3..., t_end = 90.0, mirror = true, capacity = 100))
    e = hst.species[1]
    e.u[1] .= 3; e.u[2] .= 0.3; e.u[3] .= 0.6
    near = (; rise = (0.2, 1.0), fade = (7.1, 7.2))
    s, t = beam_spectrum(hst; near...), trapped_summary3(hst; near...)
    @test total("plasma") ≈ t.weight_plasma rtol = 1e-4
    @test t.weight_plasma ≈ 2 * prod(cellsize(hst.grid)) * sum(e.w[e.status .== ALIVE]) rtol = 1e-12
    @test s["angle_y"] ≈ 0.1 && s["rms_y"] < 1e-12 && s["angle_z"] == 0 && s["rms_z"] ≈ 0.2
    # and the driver's point runs in half the box when it is asked to, and its record says so
    for mirror in (false, true)
        r = pulse3_run_point(collect(Float64, PCASE3.x0); SMALL3..., t_end = 8.0, capacity = 100, grad = false, mirror, read = near)
        @test r["cells"] == [96, 48, mirror ? 24 : 48] && r["mirror"] === mirror
    end
end
