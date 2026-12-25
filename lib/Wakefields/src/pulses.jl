# The pulse-shape cases of WP-087, which lived in scripts/optim/pulse2d_case.jl and pulse3d_case.jl:
# WP-065's trapped-electron case in 2D (`cases/pulse-2d.toml`) and WP-084's in 3D
# (`cases/pulse-3d.toml`) with the plasma and the laser energy fixed and the pulse's shape free,
# their shapes, a₀, problems and objectives, and the figures of merit their points record.

"The 2D pulse-shape case of WP-087, `cases/pulse-2d.toml`: [`BORN_CASE`](@ref)'s problem with a shaped pulse at the energy of [`TRAPPED_CASE`](@ref)'s base point."
const PULSE_CASE = read_case(case_file("pulse-2d"))

"The 3D pulse-shape case of WP-087, `cases/pulse-3d.toml`: [`TRAPPED_3D_CASE`](@ref) with a shaped pulse at the energy of its base point."
const PULSE_3D_CASE = read_case(case_file("pulse-3d"))

"""
Fixed parameters of the WP-087 case beyond [`TCASE`](@ref) and [`BCASE`](@ref) (A1 units).

- The plasma is WP-065's at its base density `density` (n_c), with the dopant at
  `TCASE.dopant_fraction` of it; the delay is the base point's `delay`; the energy is the budget
  of a₀ = `a0_energy` at WP-065's base pulse (waist 10, duration 6), [`budget`](@ref).
- The near field is `SuperGaussianPupil(; radius, order)` across a lens of numerical aperture
  `na`, summed over `samples` rays ([`PulseShapes.PupilBeam`](@ref)). Its amplitude at the
  aperture's edge is exp(−(1/radius)^(2·order)) ≈ 5·10⁻⁵, and `na` puts the unaberrated focus's
  intensity FWHM at the base Gaussian's, 10·√(2 ln 2) ≈ 11.8 c/ω₀ (T-1180). At the same
  energy its a₀ is 1.898, the Gaussian's 1.9 to 0.1 %. Of the unaberrated pulse's power, 0.4 %
  (focus at 64) to 1.4 % (at 110) falls outside the rows inside the y absorbers at the antenna
  plane, and up to 3.5 % at the box's corners ([`launched_fraction`](@ref)): the flat-top's edge
  diffracts, and the aberrations steepen the rays.
- The spectrum is Gaussian with the transform-limited `duration` of the base pulse, through
  [`PulseShapes.SpectralEnvelope`](@ref) with `spectral_samples` points.
- `modes` are the Legendre modes the optimizer moves. P₁ (tilt) and P₂ (defocus) stay at zero:
  tilt steers the beam off the axis and defocus moves the focus, which `focus` already does.
  P₃ is odd in y, P₄ even.
- `x0` is the unaberrated, transform-limited pulse focused at the base point's 80; `names` and
  `scale` name each parameter and give the scale of z = x ./ scale in the optimizer's problem.
"""
const PCASE = let c = PULSE_CASE, u = c.pulse, o = c.optimization
    (a0_energy = first(o.budgets), density = c.plasma.density, delay = c.laser.delay, duration = c.laser.duration, na = u.na, radius = u.radius,
     order = u.order, samples = u.samples, spectral_samples = u.spectral_samples, modes = u.modes, x0 = (c.laser.focus, u.aberrations..., u.gdd, u.tod),
     names = o.parameters, scale = o.scale)
end

"""
The optimizer's box (WP-087): the focus over WP-068's 64 to 110, each mode within ±0.3 waves (an
rms wavefront error of 0.3/√(2n + 1), 0.11 waves for P₃ and 0.10 for P₄), the GDD within ±12 and the TOD within ±30 (1/ω₀² and 1/ω₀³). At the corners
of the spectral phase the pulse still starts after t = 0 and ends before the window passes the
antenna (`check_pulse_time`, T-1180). The modes' bound keeps the power the antenna's interior rows
launch above 96 % at every corner (T-1181): at ±0.4 the worst corner, focused at 110, loses 6 %.
"""
const PULSE_BOX = (lo = collect(PULSE_CASE.optimization.lo), hi = collect(PULSE_CASE.optimization.hi), scale = collect(PCASE.scale))

"""
    pulse_shape(x) -> (; profile, envelope)

The pulse's transverse profile and temporal envelope at the five parameters `x` (focus, P₃, P₄,
GDD, TOD), in their promoted element type: a [`PulseShapes.PupilBeam`](@ref) with the aberration
of mode n at `x[1 + k]` for the k-th of `PCASE.modes` and zero for the others, and a
[`PulseShapes.SpectralEnvelope`](@ref). The focus is the laser's, not the shape's.
"""
function pulse_shape(x)
    length(x) == length(PCASE.x0) || throw(ArgumentError("pulse_shape takes the $(length(PCASE.x0)) parameters, got $(length(x))"))
    T = promote_type(map(typeof, Tuple(x))...)
    n = maximum(PCASE.modes)
    aberrations = ntuple(m -> (k = findfirst(==(m), PCASE.modes); k === nothing ? zero(T) : T(x[1 + k])), n)
    profile = PupilBeam(; na = T(pulse_na()), amplitude = SuperGaussianPupil(; radius = T(PCASE.radius), order = PCASE.order),
                        aberrations, samples = PCASE.samples)
    k = length(PCASE.modes)
    envelope = SpectralEnvelope(; duration = T(PCASE.duration), gdd = T(x[2 + k]), tod = T(x[3 + k]), samples = PCASE.spectral_samples)
    return (; profile, envelope)
end

"""
    focal_fwhm(na; radius, order, samples) -> FWHM

The intensity FWHM in y of the unaberrated focus of the case's near field through a lens of
numerical aperture `na`, by bisection on |U(0, y)|² = 1/2 (the focus is 1 on the axis and falls
monotonically to its first zero).
"""
function focal_fwhm(na; radius = PCASE.radius, order = PCASE.order, samples = PCASE.samples)
    b = PupilBeam(; na, amplitude = SuperGaussianPupil(; radius, order), samples)
    f(y) = abs2(first(PulseShapes.profile(b, 0.0, y))) - 0.5
    lo, hi = 0.0, 1 / na
    while f(hi) > 0                               # doubled until past the half-maximum, short of the first zero at about π/(na·radius)
        lo, hi = hi, 2 * hi
    end
    for _ in 1:80
        m = (lo + hi) / 2
        f(m) > 0 ? (lo = m) : (hi = m)
    end
    return 2 * (lo + hi) / 2
end

"The case's numerical aperture, `PCASE.na`: the one whose unaberrated focus has the base Gaussian's intensity FWHM, to 2·10⁻⁶ (T-1180)."
pulse_na() = PCASE.na

"""
    pulse_a0(shape; energy = budget()) -> a₀

The a₀ at which a [`ShapedLaser`](@ref) of `shape` carries `energy` per unit length in z
(`laser_energy`, polarized in the plane), in the shape's element type. The energy of the phase-only
shape does not depend on the free parameters, so neither does a₀, exactly: its partials are zero.
"""
function pulse_a0(shape; energy = budget(PCASE.a0_energy))
    # the unit laser in the shape's element type, so that a Float32 dual stays one
    T = typeof(shape.profile.na)
    unit = ShapedLaser(; a0 = one(T), delay = T(PCASE.delay), focus = T(PCASE.x0[1]), polarization = zero(T), phase = zero(T),
                       position = zero(T), center = zero(T), shape.profile, shape.envelope)
    return sqrt(convert(T, energy) / laser_energy(unit))
end

"""
    check_pulse_time(shape; delay = PCASE.delay, start = BCASE.start)

Refuses a pulse that has not started at t = 0 or has not ended when the window passes the antenna
plane (the window starts at `start`): its centroid ± six of its durations
([`PulseShapes.envelope_extent`](@ref)) must lie in [−delay, start − delay].
"""
function check_pulse_time(shape; delay = PCASE.delay, start = BCASE.start)
    c, h = map(v -> Float64(ForwardDiff.value(v)), PulseShapes.envelope_extent(shape.envelope))
    c - 6h >= -delay && c + 6h <= start - delay ||
        throw(ArgumentError("the pulse (centroid $c, duration $h) does not start after t = 0 and end before the window passes the antenna at delay $delay"))
    return nothing
end

"""
    pulse_problem(x; energy, ppl, ny, capacity, phase, kw...) -> EMProblem{2}

The case at the five parameters `x` (focus, P₃, P₄, GDD, TOD): WP-065's problem at the base
density and delay with the [`ShapedLaser`](@ref) of [`pulse_shape`](@ref) at [`pulse_a0`](@ref)
in place of the Gaussian, and [`trapped_capacity`](@ref) slots by default; `phase` the laser's
carrier phase (the case's 0 when `nothing`; a₀ does not depend on it, WP-099); the other keywords
as [`born_problem`](@ref).
"""
function pulse_problem(x; energy = budget(PCASE.a0_energy), ppl::Integer = BCASE.ppl, ny::Integer = 1,
                       capacity::Integer = trapped_capacity(ppl, ny), phase = nothing, kw...)
    shape = phase === nothing ? pulse_shape(x) : (; pulse_shape(x)..., phase)
    check_pulse_time(shape)
    a0 = pulse_a0(shape; energy)
    F = typeof(float(ForwardDiff.value(a0)))
    density = F(PCASE.density)
    return born_problem(a0, F(TCASE.dopant_fraction) * density; shape, focus = x[1], delay = F(PCASE.delay), duration = F(PCASE.duration),
                        density, ppl, ny, capacity, kw...)
end

"""
The case's state after its run at the five parameters `x`: the run of [`pulse_problem`](@ref)'s
problem (and its keywords) on `backend` with `gather` ([`born_numerics`](@ref)).
"""
pulse_state(x; ppl::Integer = BCASE.ppl, ny::Integer = 1, backend = CPU(), gather = nothing, kw...) =
    run_to_end(start_of(pulse_problem(x; ppl, ny, kw...); ppl, ny, backend, gather))

"The objective at the five parameters: WP-065's [`trapped_energy`](@ref) of the run (keywords of [`pulse_problem`](@ref), `fade` and `rise`)."
pulse_objective(x; fade = TCASE.fade, rise = TCASE.rise, kw...) = trapped_energy(pulse_state(x; kw...); fade, rise)

"""
    launched_fraction(prob) -> (; box, interior)

The share of the profile's power ([`PulseShapes.profile_moments`](@ref), the integral of |U|² over
all y) that falls on the antenna's rows at the antenna plane: over the whole box height (`box`)
and over the rows inside the y absorbers (`interior`). An aberrated pupil's wings that leave the
box are energy the budget counts and the box never launches (#487), so a point well below 1 is
not at the fixed energy. It is a share of the incident profile, not a measurement of the run: in a
vacuum run the box holds `box` of the energy to 0.3 % (relative to the base Gaussian, which removes
the antenna's own discretization), and the interior rows hold more than `interior`, since the
converging beam carries part of what the absorber rows launch inward (T-1187). The flat-top's
ringing reaches the box's y walls at 4 % (focus 80) to 18 % (the worst corner) of the peak field;
in a box 1.5 times as high (`rows = 192`) the objective changes by −2.3 to +1.2 % at four points at
λ₀/16, within the box's other errors (J changes by tens of percent from λ₀/16 to λ₀/32, WP-065).
"""
function launched_fraction(prob; absorber_cells::Integer = BCASE.pml_y * round(Int, BCASE.dy * prob.cells[2] / Float64(ForwardDiff.value(prob.length[2]))))
    :mirror in prob.boundaries && throw(ArgumentError("launched_fraction reads the rows of a whole box, not of a half one with a mirror plane"))
    l = prob.lasers[1]
    b = PulseShapes.convert_eltype(Float64, l.profile)
    ξ = Float64(ForwardDiff.value(l.position)) - Float64(ForwardDiff.value(l.focus))
    hy = Float64(ForwardDiff.value(prob.length[2])) / prob.cells[2]
    yc = Float64(ForwardDiff.value(l.center))
    power = first(PulseShapes.profile_moments(b))
    rows = [abs2(first(PulseShapes.profile(b, ξ, (j - 0.5) * hy - yc))) * hy for j in 1:prob.cells[2]]
    inner = (absorber_cells + 1):(prob.cells[2] - absorber_cells)
    return (; box = sum(rows) / power, interior = sum(rows[inner]) / power)
end

"""
    strehl(shape) -> S

The Strehl ratio of the shape's focus in vacuum: the peak of |U|² over the focal plane's y,
relative to the unaberrated beam's 1, on a grid of 2001 points over ±3 FWHM refined by golden
section around its largest sample.
"""
function strehl(shape)
    b = PulseShapes.convert_eltype(Float64, shape.profile)
    I(y) = abs2(first(PulseShapes.profile(b, 0.0, y)))
    w = 3 * TCASE.x0[2] * sqrt(2 * log(2))
    ys = range(-w, w; length = 2001)
    k = argmax(I.(ys))
    lo, hi = ys[max(k - 1, 1)], ys[min(k + 1, end)]
    g = (sqrt(5) - 1) / 2
    for _ in 1:60
        a, c = hi - g * (hi - lo), lo + g * (hi - lo)
        I(a) > I(c) ? (hi = c) : (lo = a)
    end
    return I((lo + hi) / 2)
end

"""
Fixed parameters of the 3D case beyond [`TCASE`](@ref), [`BCASE`](@ref) and the 3D case of
[`trapped3d_problem`](@ref) (A1 units).

- The plasma is the 3D case's at its base density `density` (n_c), with the dopant at
  `TCASE.dopant_fraction` of it; the delay, the window's start and length and the end are the case's
  own, trimmed (WP-121); the energy is the round
  Gaussian's budget of a₀ = `a0_energy` at the base pulse (waist 10, duration 6), [`budget3`](@ref).
- The near field is `SuperGaussianPupil(; radius, order)` across a lens of numerical aperture
  `na`, the 2D pilot's near field made round: its amplitude at the rim is ≈ 5·10⁻⁵, and `na` puts
  the unaberrated focus's intensity FWHM at the round base Gaussian's, 10·√(2 ln 2) ≈ 11.8 c/ω₀
  (T-1230). The pupil sum has `radial` × `angular` samples ([`PulseShapes.ZernikeBeam`](@ref)),
  enough to resolve the beam over the box's whole cross-section at every point of the box
  ([`PulseShapes.quadrature_radius`](@ref), T-1230).
- The spectrum is Gaussian with the transform-limited `duration` of the base pulse, through
  [`PulseShapes.SpectralEnvelope`](@ref) with `spectral_samples` points.
- `modes` are the Zernike modes (OSA/ANSI j) the optimizer moves; j = 1, 2 (tilts) and 4 (defocus)
  are not free, since tilts steer the beam off the axis and defocus moves the focus, which `focus`
  already does; j = 12 is the spherical mode balanced against defocus ([`spherical_balance`](@ref)),
  so j = 4 carries its balance and is zero otherwise. With E along y (polarization 0), the modes with m < 0 (sin mθ: 3, 6, 7, 10, 11) are
  odd under the mirror z → −z, which keeps the polarization, so their gradient vanishes at an
  unaberrated pulse (T-1233); a mode odd under y → −y is paired with the opposite carrier phase.
- `x0` is the unaberrated, transform-limited pulse focused at the base point's 80; `names` and
  `scale` name each parameter and give the scale of z = x ./ scale in the optimizer's problem.
"""
const PCASE3 = let c = PULSE_3D_CASE, u = c.pulse, o = c.optimization
    (a0_energy = first(o.budgets), density = c.plasma.density, delay = c.laser.delay, window_start = c.window.start, t_end = c.time.t_end,
     length_wavelengths = c.grid.length_wavelengths, duration = c.laser.duration, na = u.na, radius = u.radius,
     order = u.order, radial = u.radial, angular = u.angular, spectral_samples = u.spectral_samples, modes = u.modes,
     x0 = (c.laser.focus, u.aberrations..., u.gdd, u.tod), names = o.parameters, scale = o.scale)
end

"""
The optimizer's box (the 3D half of WP-087): the focus over WP-068's 64 to 110, each Zernike mode
within ±`PULSE3_MODE_BOUND` waves rms, the GDD within ±12 and the TOD within ±30 (1/ω₀² and 1/ω₀³),
the 2D pilot's spectral box. Eleven modes at their bounds together are a wavefront of about a third
of a wave rms, whose wings leave the box's cross-section: the share of the energy driven inside the
transverse absorbers is 99.2 % at the unaberrated pulse (98 % at focus 110) and falls to 88.5 % at
the worst of the box's corners (`questions/wp-087-pulse-shape-study.md` §8, T-1231), so every
point records its share ([`launched_share3`](@ref)).
"""
const PULSE3_MODE_BOUND = PULSE_3D_CASE.optimization.hi[2]
const PULSE3_BOX = (lo = collect(PULSE_3D_CASE.optimization.lo), hi = collect(PULSE_3D_CASE.optimization.hi), scale = collect(PCASE3.scale))

"""
    pulse3_even() -> indices

The case's parameters that keep the pulse symmetric about the plane z = 0 of its axis and its polarization, so
that half the box can stand for the whole (`mirror = true`, WP-125): all but the Zernike modes with m < 0.
"""
pulse3_even() = filter(i -> !(2 <= i <= 1 + length(PCASE3.modes) && zernike_odd(PCASE3.modes[i - 1], 3)), 1:pulse3_nparams())

"The number of the case's parameters, 14."
pulse3_nparams() = length(PCASE3.x0)

"""
    pulse3_shape(x; na = pulse3_na(), quadrature = (PCASE3.radial, PCASE3.angular)) -> (; profile, envelope)

The pulse's transverse profile and temporal envelope at the fourteen parameters `x` (focus, the
modes of `PCASE3.modes`, GDD, TOD), in their promoted element type: a
[`PulseShapes.ZernikeBeam`](@ref) with the aberration of mode j at `x[1 + k]` for the k-th of
`PCASE3.modes`, −α·x for j = 4 with x the spherical mode's ([`spherical_balance`](@ref)), and zero
for j = 1, 2, and a [`PulseShapes.SpectralEnvelope`](@ref). The focus is
the laser's, not the shape's. `quadrature` is the pupil sum's radial nodes and angular points
(the CPU tests take fewer on their smaller box).
"""
function pulse3_shape(x; na = pulse3_na(), quadrature = (PCASE3.radial, PCASE3.angular))
    length(x) == pulse3_nparams() || throw(ArgumentError("pulse3_shape takes the $(pulse3_nparams()) parameters, got $(length(x))"))
    T = promote_type(map(typeof, Tuple(x))...)
    n = maximum(PCASE3.modes)
    c = ntuple(m -> (k = findfirst(==(m), PCASE3.modes); k === nothing ? zero(T) : T(x[1 + k])), n)
    aberrations = ntuple(m -> m == 4 ? -T(PULSE3_BALANCE) * c[12] : c[m], n)     # the spherical mode balanced against defocus
    profile = ZernikeBeam(; na = T(na), amplitude = SuperGaussianPupil(; radius = T(PCASE3.radius), order = PCASE3.order), aberrations,
                          radial = quadrature[1], angular = quadrature[2])
    k = length(PCASE3.modes)
    envelope = SpectralEnvelope(; duration = T(PCASE3.duration), gdd = T(x[2 + k]), tod = T(x[3 + k]), samples = PCASE3.spectral_samples)
    return (; profile, envelope)
end

"""
    spherical_balance(; radius, order, nodes = 256) -> α

The defocus in the case's near field's Z₁₂ (primary spherical aberration): the coefficient of Z₄
in the least-squares fit of Z₁₂ by piston and Z₄ over the pupil, weighted by the field's
amplitude, ρ·a(ρ) dρ, on `nodes` Gauss–Legendre nodes. Zernike modes are orthogonal over the
uniform disk, not over this flat-top, whose amplitude falls off before the rim: there 0.1 waves
of Z₁₂ alone move the beam's on-axis peak by about 45 c/ω₀, nearly the focus box's width (the
physics breaker of WP-087's 3D half). So the case's mode j = 12 is Z₁₂ − α·Z₄, whose
amplitude-weighted defocus is zero: to first order in the wavefront it keeps the peak at `focus`
and the focus parameter and the mode do not trade for each other (T-1230).
"""
function spherical_balance(; radius = PCASE3.radius, order = PCASE3.order, nodes::Integer = 256)
    a = SuperGaussianPupil(; radius, order)
    s = sz4 = sz12 = s44 = s412 = 0.0
    for i in 1:nodes
        ρ, wρ = radial_node(nodes, i, Float64)
        w = ρ * wρ * PulseShapes.pupil_amplitude(a, ρ)
        z4, z12 = zernike(4, ρ, 0.0), zernike(12, ρ, 0.0)
        s += w; sz4 += w * z4; sz12 += w * z12; s44 += w * z4^2; s412 += w * z4 * z12
    end
    return (s412 / s - sz4 * sz12 / s^2) / (s44 / s - (sz4 / s)^2)
end

"The case's balance of Z₁₂ against defocus, [`spherical_balance`](@ref)."
const PULSE3_BALANCE = spherical_balance()

"""
    focal_fwhm3(na; radius, order, radial, angular) -> FWHM

The intensity FWHM along y of the unaberrated round focus of the case's near field through a lens
of numerical aperture `na`, by bisection on |U(0, y, 0)|² = 1/2 (1 on the axis, falling
monotonically to its first zero).
"""
function focal_fwhm3(na; radius = PCASE3.radius, order = PCASE3.order, radial = 32, angular = 64)
    b = ZernikeBeam(; na, amplitude = SuperGaussianPupil(; radius, order), radial, angular)
    f(y) = abs2(first(PulseShapes.profile(b, 0.0, y, 0.0))) - 0.5
    lo, hi = 0.0, 1 / na
    while f(hi) > 0
        lo, hi = hi, 2 * hi
    end
    for _ in 1:80
        m = (lo + hi) / 2
        f(m) > 0 ? (lo = m) : (hi = m)
    end
    return 2 * (lo + hi) / 2
end

"The case's numerical aperture, `PCASE3.na`: the one whose unaberrated round focus has the base Gaussian's intensity FWHM, to 10⁻⁶ (T-1230)."
pulse3_na() = PCASE3.na

"The 3D antenna's laser of `shape` at a₀ = 1 with the case's delay and `focus`, in the element type `T` (the shape's), its center the 3D case's axis (only the energy and the shape are read from it)."
pulse3_unit(shape; T = typeof(shape.profile.na), focus = PCASE3.x0[1], rows::Integer = BCASE.rows) =
    ShapedLaser(; a0 = one(T), delay = T(PCASE3.delay), focus = T(focus), polarization = zero(T), phase = zero(T), position = 0.0,
                center = (rows * π / 8, rows * π / 8), shape.profile, shape.envelope)

"""
    pulse3_a0(shape; energy = budget3()) -> a₀

The a₀ at which a 3D [`ShapedLaser`](@ref) of `shape` carries `energy` (`laser_energy`), in the
shape's element type (a Float32 dual stays one: the energy and the unit laser are taken in it). A
phase-only shape's energy does not depend on the free parameters, so neither does a₀, exactly: its
partials are zero.
"""
function pulse3_a0(shape; energy = budget3(PCASE3.a0_energy))
    T = typeof(shape.profile.na)
    return sqrt(convert(T, energy) / laser_energy(pulse3_unit(shape; T)))
end

"""
    BoundedEnvelope(inner, first, last)

The envelope `inner` of a pulse known to lie within the times `first` to `last` after its
reference time: the same field, with that interval as its [`PulseShapes.envelope_extent`](@ref) in
place of `inner`'s, which counts the slow side of a TOD on both sides.
"""
struct BoundedEnvelope{T,E<:PulseShapes.TemporalEnvelope} <: PulseShapes.TemporalEnvelope
    inner::E
    first::T
    last::T
end

@inline PulseShapes.envelope(e::BoundedEnvelope, s) = PulseShapes.envelope(e.inner, s)
PulseShapes.envelope_moments(e::BoundedEnvelope) = PulseShapes.envelope_moments(e.inner)
PulseShapes.envelope_energy(e::BoundedEnvelope) = PulseShapes.envelope_energy(e.inner)
PulseShapes.envelope_extent(e::BoundedEnvelope) = ((e.first + e.last) / 2, (e.last - e.first) / 12)
PulseShapes.parameter_names(e::BoundedEnvelope) = PulseShapes.parameter_names(e.inner)
PulseShapes.parameter_values(e::BoundedEnvelope) = PulseShapes.parameter_values(e.inner)
PulseShapes.with_parameter_values(e::BoundedEnvelope, v::Tuple) = BoundedEnvelope(PulseShapes.with_parameter_values(e.inner, v), e.first, e.last)

"""
The most that the envelope of a 3D pulse may reach, in units of the transform-limited peak, where the
run cuts it ([`check_pulse3_time`](@ref)). Every corner of the optimizer's box stays below it, the
largest cut being the front's at GDD ±12 with TOD −30, 0.7 % at λ₀/16 (T-1550) and 1.8 % at the tests'
λ₀/8, where that corner is refused; what such cuts do to J is in WP-121.
"""
const PULSE3_TAIL = 1.0e-2

"""
How far the front of the 3D pulse-shape case's window lies ahead of the antenna plane at its start,
at Δx = λ₀/`ppl`. At the tests' λ₀/8 the plane stands its least number of cells in, 2.4 further than
at λ₀/16 and finer, and the front cuts the pulse that much nearer to its peak.
"""
function pulse3_ahead(; ppl::Integer = 16, length_wavelengths = PCASE3.length_wavelengths)
    A = PULSE_3D_CASE.laser.antenna
    return 2π * (length_wavelengths - max(A.cells / A.cells_per_wavelength, A.min_cells / ppl))
end

"""
    check_pulse3_time(shape; delay, start, ahead, tail = PULSE3_TAIL)

Refuses a pulse that the 3D run would cut where its envelope is not small. The run launches it from
t = 0, its peak at `delay`; the window starts at `start` with its front `ahead` of the antenna plane
([`pulse3_ahead`](@ref)), a hard edge until then, which reflects what was launched before `start − ahead`;
and the antenna is passed soon after `start`, which has to come after the peak. The envelope (sampled at 256 times over a further
`delay` ahead of the cut, and over a further `start − delay` behind it) must stay below `tail` of the
transform-limited peak outside the time in between. Returns the envelope to run: the shape's own, or, where six of its durations after the
centroid reach past `start` (a TOD stretches the pulse on one side only, which the duration counts on
both), its [`BoundedEnvelope`](@ref) on the run's interval, which the engine's own check reads.
"""
function check_pulse3_time(shape; delay = PCASE3.delay, start = PCASE3.window_start, ahead = pulse3_ahead(), tail = PULSE3_TAIL)
    c, h = map(v -> Float64(ForwardDiff.value(v)), PulseShapes.envelope_extent(shape.envelope))
    outside(s) = (z = PulseShapes.envelope(shape.envelope, s); hypot(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))))
    start > delay || throw(ArgumentError("the window starts at $start, before the pulse's peak has left the antenna at $delay"))
    first, last = max(0, start - ahead) - delay, start - delay
    before, after = maximum(outside, range(first - delay, first; length = 256)), maximum(outside, range(last, 2 * last; length = 256))
    before < tail ||
        throw(ArgumentError("the pulse's envelope reaches $before of its transform-limited peak ahead of what " *
                            (start > ahead ? "the window holds when it starts, and at most $tail is let through: lengthen the window (`length_wavelengths`)" :
                             "the antenna launches from t = 0 on, and at most $tail is let through: start the run earlier before the pulse (`wait`)")))
    after < tail || throw(ArgumentError("the pulse's envelope still reaches $after of its transform-limited peak after the window passes the antenna, and at most $tail is let through"))
    c + 6h <= last && return shape.envelope
    T = typeof(ForwardDiff.value(shape.envelope.duration))
    return BoundedEnvelope(shape.envelope, T(-delay), T(last))
end

"""
    pulse3_problem(x; energy, phase, wait, tail, length_wavelengths, window_start, quadrature, ppl, nt, rows, float, kw...) -> EMProblem{3}

The 3D case at the fourteen parameters `x`: [`trapped3d_problem`](@ref) at the base density and
delay with the [`ShapedLaser`](@ref) of [`pulse3_shape`](@ref) at [`pulse3_a0`](@ref) and the
carrier `phase` in place of the Gaussian, its pupil sum on `quadrature` samples; the other
keywords as `trapped3d_problem`'s (Float32 and the case's rate `law` by default, as there), `mirror = true` among them, the half box
of a pulse without the modes odd in z ([`pulse3_even`](@ref)). `wait` delays the pulse, the
window's start and the end by the same time: the same run that much later, which gives a pulse with
a long front time to be launched, and `length_wavelengths` is the window's length, whose front has to
hold it. `tail` goes to [`check_pulse3_time`](@ref).
"""
function pulse3_problem(x; energy = budget3(PCASE3.a0_energy), phase = 0.0, wait = 0.0, tail = PULSE3_TAIL, quadrature = (PCASE3.radial, PCASE3.angular), ppl::Integer = 16,
                        nt::Integer = 1, rows::Integer = BCASE.rows, float::Type{<:AbstractFloat} = Float32,
                        t_end = PCASE3.t_end + wait, length_wavelengths::Integer = PCASE3.length_wavelengths, window_start = PCASE3.window_start + wait, kw...)
    shape = pulse3_shape(x; quadrature)
    delay = PCASE3.delay + wait
    envelope = check_pulse3_time(shape; delay, start = window_start, ahead = pulse3_ahead(; ppl, length_wavelengths), tail)
    a0 = pulse3_a0(shape; energy)
    return trapped3d_problem(PCASE3.duration, TCASE.x0[2], x[1], delay, PCASE3.density; float, ppl, nt, rows, t_end, window_start, length_wavelengths,
                             shape = (; shape..., envelope, phase), a0, kw...)
end

"""
    pulse3_start(x; backend, ppl, nt, gather, kw...) -> (st, p, prob)

The case's state at its start at the fourteen parameters `x` on `backend`, its parameters with the
laser's table built on the state ([`tabulate`](@ref)), and its problem ([`pulse3_problem`](@ref)'s
keywords).
"""
function pulse3_start(x; backend = CPU(), ppl::Integer = 16, nt::Integer = 1, gather = CompensatedGather(; k = 1), kw...)
    prob = pulse3_problem(x; ppl, nt, kw...)
    return trapped3d_start(prob; backend, ppl, nt, gather)
end

"The state at the end of the case's run at `x` ([`pulse3_start`](@ref)'s keywords)."
pulse3_state(x; kw...) = run_to_end(pulse3_start(x; kw...))

"The objective at the fourteen parameters: the 3D case's [`trapped_energy3`](@ref) of the run (keywords of [`pulse3_start`](@ref), `fade` and `rise`)."
pulse3_objective(x; fade = TCASE.fade, rise = TCASE.rise, kw...) = trapped_energy3(pulse3_state(x; kw...); fade, rise)

"""
    launched_share3(laser; absorber_cells = BCASE.pml_y) -> (; box, interior)

The share of a tabulated 3D laser's energy ([`laser_energy`](@ref)) that the antenna drives
through the box's cross-section ([`launched_energy`](@ref), `box`) and through the rows and layers
inside the transverse absorbers (`interior`), from its table. An aberrated pupil's wings that
leave the cross-section are energy the budget counts and the box never launches, so a point well
below 1 is not at the fixed energy. With a mirror plane at the lower face of an axis (WP-125) both are the
whole box's, whose layers on the two sides are the table's, and only the upper face has an absorber.
"""
function launched_share3(l; absorber_cells::Integer = BCASE.pml_y)
    V = Float64.(Array(ForwardDiff.value.(l.profile.values)))
    a0 = Float64(ForwardDiff.value(l.a0))
    E = Float64(ForwardDiff.value(laser_energy(l)))
    t = l.profile
    k = absorber_cells
    ny, nz = size(V, 1), size(V, 2)
    w = a0^2 / 2 * Float64(ForwardDiff.value(PulseShapes.envelope_energy(l.envelope))) * Float64(ForwardDiff.value(t.plane.dx[2])) * Float64(ForwardDiff.value(t.plane.dx[3]))
    sθ, cθ = sincos(Float64(ForwardDiff.value(l.polarization)))
    d = Int(t.plane.mirror)
    # how often row or layer i of an axis counts for a component at a node (or not) along it
    copies(axis, node, i) = axis == d ? (node && i == 1 ? 1 : 2) : 1
    part(p, nodes, J, K) = sum(copies(2, nodes[1], i) * copies(3, nodes[2], j) * sum(abs2, view(V, i, j, p)) for i in J, j in K)
    s(J, K) = w * (cθ^2 * part(1:2, (false, true), J, K) + sθ^2 * part(7:8, (true, false), J, K))
    inner(axis, n) = (axis == d ? 1 : k + 1):(n - k)
    return (; box = s(1:ny, 1:nz) / E, interior = s(inner(2, ny), inner(3, nz)) / E)
end

"""
    strehl3(shape) -> S

The Strehl ratio of the shape's focus in vacuum: the peak of |U|² over the focal plane, relative to
the unaberrated beam's 1, from a grid of 25 × 25 points over ±1.5 FWHM refined by a compass search
around its largest sample.
"""
function strehl3(shape)
    b = PulseShapes.convert_eltype(Float64, shape.profile)
    I(y, z) = abs2(first(PulseShapes.profile(b, 0.0, y, z)))
    w = 1.5 * TCASE.x0[2] * sqrt(2 * log(2))
    ys = range(-w, w; length = 25)
    best = argmax(((y, z),) -> I(y, z), ((y, z) for y in ys, z in ys))
    y, z = best
    f = I(y, z)
    s = step(ys) / 2
    while s > 1e-6
        moved = false
        for (dy, dz) in ((s, 0.0), (-s, 0.0), (0.0, s), (0.0, -s))
            g = I(y + dy, z + dz)
            g > f && ((y, z, f) = (y + dy, z + dz, g); moved = true; break)
        end
        moved || (s /= 2)
    end
    return f
end
