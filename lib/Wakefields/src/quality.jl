# The beam metric √Q·E/ΔE of the trapped electrons (WP-118): the merit that Backhouse et al.
# (Phys. Rev. Accel. Beams 28, 121301 (2025)) optimized in an experiment, in a form that can be
# differentiated. It rewards a narrow spectrum, which WP-065's J does not.

"The rms energy resolution (mₑc²) that [`beam_quality`](@ref) reads the spectrum with by default: 0.5 MeV, the smoothing of WP-087's `peak_metric`."
const QUALITY_RESOLUTION = 0.5e6 / ELECTRON_REST_ENERGY_EV

"FWHM over the equivalent width Q²/∫q² of a Gaussian spectrum q: 2√(2 ln 2)/(2√π), about 0.664."
const FWHM_OVER_EQUIVALENT = sqrt(2 * log(2) / π)

"""
    spectrum_quality(energies, weights; resolution = QUALITY_RESOLUTION) -> (; S, charge, energy, width, electrons)

The metric S = √Q·E/ΔE of electrons of kinetic energies `energies` and weights `weights`, from
their spectrum q(ε), a sum of Gaussians of rms `resolution`:

- Q (`charge`) is ∫q dε, the sum of the weights;
- E (`energy`) is ∫ε·q² dε / ∫q² dε, the mean energy weighted by the spectrum's height;
- ΔE (`width`) is `FWHM_OVER_EQUIVALENT`·Q²/∫q² dε, the width of a box of the spectrum's charge and
  of its q-weighted mean height, scaled so that a Gaussian spectrum of rms s has its own full width
  at half maximum, 2√(2 ln 2)·√(s² + `resolution`²).

The published metric takes E at the spectrum's highest point, ΔE between its half-height points and
Q between them, which jump when another bump of the spectrum becomes the highest or crosses the half
height. These three are smooth in every energy and weight as long as there is any charge. They read
a spectrum of one peak as the published metric does, with two differences. Charge far from the peak
leaves E and ∫q² alone but counts in Q, so S falls with it as Q^(−3/2), where the published metric
ignores it. Two separate peaks of similar height give an E between them, where the published
metric takes the higher one. The resolution bounds S from a few electrons of one energy, whose
spectrum would otherwise have no width.

`electrons` is the effective number of macro-particles, (Σw)²/Σw². A run whose charge sits in a few
heavy ones (the plasma's own electrons weigh several hundred times the dopant's) has a small one, and
its S is then that of a few samples and not of a resolved beam.

The integrals are sums over a grid of half a `resolution`, on which the products of two Gaussians
integrate to roundoff; each electron reaches 8 `resolution` to either side. They run on the host in
Float64 whatever the inputs' precision, since a running sum over 10⁷ electrons in Float32 is off by
tens of percent; the result is Float64, with the inputs' partials. Everything is zero without weight.
An electron of zero weight counts when its weight has a derivative. A weight that is negative or not
finite, or a counted electron whose energy is not finite, is an `ArgumentError`: such a run is broken,
and leaving the electron out would score it as a run without trapped charge.
"""
function spectrum_quality(energies, weights; resolution = QUALITY_RESOLUTION)
    resolution > 0 || throw(ArgumentError("the energy resolution must be positive, got $resolution"))
    length(energies) == length(weights) || throw(ArgumentError("$(length(energies)) energies but $(length(weights)) weights"))
    T = promote_type(eltype(energies), eltype(weights), Float64)
    σ = Float64(resolution)
    Δ = σ / 2
    reach = 16
    node(e) = round(Int, ForwardDiff.value(e) / Δ)
    all(w -> 0 <= ForwardDiff.value(w) < Inf, weights) || throw(ArgumentError("an electron's weight is negative or not finite"))
    counted = findall(!iszero, weights)                 # not a zero weight with a derivative
    all(i -> isfinite(ForwardDiff.value(energies[i])), counted) || throw(ArgumentError("a counted electron's energy is not finite"))
    all(i -> iszero(ForwardDiff.value(weights[i])), counted) && return (; S = zero(T), charge = zero(T), energy = zero(T), width = zero(T), electrons = 0.0)
    lo, hi = extrema(i -> node(energies[i]), counted)
    q = zeros(T, hi - lo + 2reach + 1)                  # q[k] at the energy (lo − reach + k − 1)·Δ
    at(k) = (lo - reach + k - 1) * Δ
    norm = 1 / (σ * sqrt(2π))
    for i in counted
        e, w = convert(T, energies[i]), convert(T, weights[i])
        k0 = node(e) - lo + reach + 1
        for k in (k0 - reach):(k0 + reach)
            q[k] += norm * w * exp(-((at(k) - e) / σ)^2 / 2)
        end
    end
    charge = sum(i -> convert(T, weights[i]), counted)
    I2 = Δ * sum(abs2, q)
    energy = Δ * sum(at(k) * q[k]^2 for k in eachindex(q)) / I2
    width = FWHM_OVER_EQUIVALENT * charge^2 / I2
    electrons = ForwardDiff.value(charge)^2 / sum(i -> Float64(ForwardDiff.value(weights[i]))^2, counted)
    return (; S = sqrt(charge) * energy / width, charge, energy, width, electrons)
end

"""
    beam_quality(st; fade = TCASE.fade, rise = TCASE.rise, plasma = true, resolution = QUALITY_RESOLUTION) -> (; S, charge, energy, width, electrons)

[`spectrum_quality`](@ref) of the electrons WP-065's J counts in a 2D or 3D state, the ionization's
and the plasma's together (`plasma = false`: the ionization's alone), each with its weight
w·S(x)·R(u_x) times the cell's volume ([`trapped_energy`](@ref)); a state with a mirror plane counts
for its whole box (`mirror_copies`). `charge` is in n_c·(c/ω₀)^N, `energy` and `width` in mₑc².
"""
function beam_quality(st; fade = TCASE.fade, rise = TCASE.rise, plasma::Bool = true, resolution = QUALITY_RESOLUTION)
    check_fade(st, fade)
    check_rise(rise)
    h = cellsize(st.grid)
    parts = map(s -> counted_electrons(s, h, fade, rise), (ionization_electrons(st), (plasma ? st.species : ())...))
    k = mirror_copies(st)
    q = spectrum_quality(reduce(vcat, map(first, parts)), k .* reduce(vcat, map(last, parts)); resolution)
    return merge(q, (; electrons = k * q.electrons))
end

# The weight that J gives a slot, without its energy: zero for a free slot.
@inline function slot_counted(status, c1, o1, u1, w, h1, lo, hi, ulo, uhi)
    x = (c1 - 1 + o1) * h1
    return ifelse(status == ALIVE, w * smooth_rise(x, lo, hi) * smooth_rise(u1, ulo, uhi), zero(w))
end

"""
    counted_electrons(s, h, fade, rise) -> (energies, weights)

The kinetic energies and J's weights (times the cell's volume) of a species' counted electrons, on
the host: every slot but those whose weight and its derivative are zero, so that a NaN stays in.
"""
function counted_electrons(s, h, fade, rise)
    T = eltype(s.w)
    w = Array(slot_counted.(s.status, s.cell[1], s.offset[1], s.u[1], s.w, h[1], T(fade[1]), T(fade[2]), T(rise[1]), T(rise[2])))
    e = Array((@. sqrt(1 + s.u[1]^2 + s.u[2]^2 + s.u[3]^2) - 1))
    keep = findall(!iszero, w)
    return e[keep], prod(h) .* w[keep]
end
