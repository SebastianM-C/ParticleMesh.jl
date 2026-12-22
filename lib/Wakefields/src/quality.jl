# The beam metric √Q·E/ΔE of the trapped electrons (WP-118): the merit that Backhouse et al.
# (Phys. Rev. Accel. Beams 28, 121301 (2025)) optimized in an experiment, in a form that can be
# differentiated. It rewards a narrow spectrum, which WP-065's J does not.

"The rms energy resolution (mₑc²) that [`beam_quality`](@ref) reads the spectrum with by default: 0.26 MeV."
const QUALITY_RESOLUTION = 0.5

"FWHM over the equivalent width Q²/∫q² of a Gaussian spectrum q: 2√(2 ln 2)/(2√π), about 0.664."
const FWHM_OVER_EQUIVALENT = sqrt(2 * log(2) / π)

"""
    spectrum_quality(energies, weights; resolution = QUALITY_RESOLUTION) -> (; S, charge, energy, width)

The metric S = √Q·E/ΔE of electrons of kinetic energies `energies` and weights `weights`, from
their spectrum q(ε), a sum of Gaussians of rms `resolution`:

- Q (`charge`) is ∫q dε, the sum of the weights;
- E (`energy`) is ∫ε·q² dε / ∫q² dε, the mean energy weighted by the spectrum's height, which sits
  near its peak;
- ΔE (`width`) is `FWHM_OVER_EQUIVALENT`·Q²/∫q² dε, the width of a box of the spectrum's charge and
  of its q-weighted mean height, scaled so that a Gaussian spectrum of rms s has its own full width
  at half maximum, 2√(2 ln 2)·√(s² + `resolution`²).

The published metric takes E at the spectrum's highest point, ΔE between its half-height points and
Q between them, which jump when another bump of the spectrum becomes the highest or crosses the half
height. These three are smooth in every energy and weight, and unlike an rms spread they follow the
peak and not the tail around it. The resolution is also what bounds S from few electrons of one
energy, whose spectrum would otherwise have no width.

The integrals are sums over a grid of half a `resolution`, on which the products of two Gaussians
integrate to roundoff; each electron reaches 8 `resolution` to either side. S is zero without weight.
"""
function spectrum_quality(energies, weights; resolution = QUALITY_RESOLUTION)
    resolution > 0 || throw(ArgumentError("the energy resolution must be positive, got $resolution"))
    T = promote_type(eltype(energies), eltype(weights))
    σ = convert(real_type(T), resolution)
    Δ = σ / 2
    reach = 16
    node(e) = round(Int, ForwardDiff.value(e) / Δ)
    counted = findall(w -> ForwardDiff.value(w) > 0, weights)
    isempty(counted) && return (; S = zero(T), charge = zero(T), energy = zero(T), width = zero(T))
    lo, hi = extrema(i -> node(energies[i]), counted)
    q = zeros(T, hi - lo + 2reach + 1)                  # q[k] at the energy (lo − reach + k − 1)·Δ
    at(k) = (lo - reach + k - 1) * Δ
    norm = 1 / (σ * sqrt(2 * convert(typeof(σ), π)))
    for i in counted
        k0 = node(energies[i]) - lo + reach + 1
        for k in (k0 - reach):(k0 + reach)
            q[k] += norm * weights[i] * exp(-((at(k) - energies[i]) / σ)^2 / 2)
        end
    end
    charge = sum(weights[i] for i in counted)
    I2 = Δ * sum(abs2, q)
    energy = Δ * sum(at(k) * q[k]^2 for k in eachindex(q)) / I2
    width = convert(typeof(σ), FWHM_OVER_EQUIVALENT) * charge^2 / I2
    return (; S = sqrt(charge) * energy / width, charge, energy, width)
end

real_type(::Type{T}) where {T<:Real} = T
real_type(::Type{<:ForwardDiff.Dual{<:Any,V}}) where {V} = real_type(V)

"""
    beam_quality(st; fade = TCASE.fade, rise = TCASE.rise, resolution = QUALITY_RESOLUTION) -> (; S, charge, energy, width)

[`spectrum_quality`](@ref) of the electrons WP-065's J counts in a 2D or 3D state, the ionization's
and the plasma's together, each with its weight w·S(x)·R(u_x) times the cell's volume
([`trapped_energy`](@ref)). `charge` is in n_c·(c/ω₀)^N, `energy` and `width` in mₑc².
"""
function beam_quality(st; fade = TCASE.fade, rise = TCASE.rise, resolution = QUALITY_RESOLUTION)
    check_fade(st, fade)
    check_rise(rise)
    h = cellsize(st.grid)
    parts = map(s -> counted_electrons(s, h, fade, rise), (ionization_electrons(st), st.species...))
    return spectrum_quality(reduce(vcat, map(first, parts)), reduce(vcat, map(last, parts)); resolution)
end

# The weight that J gives a slot, without its energy: zero for a free slot.
@inline function slot_counted(status, c1, o1, u1, w, h1, lo, hi, ulo, uhi)
    x = (c1 - 1 + o1) * h1
    return ifelse(status == ALIVE, w * smooth_rise(x, lo, hi) * smooth_rise(u1, ulo, uhi), zero(w))
end

"The kinetic energies and J's weights (times the cell's volume) of a species' counted electrons, on the host."
function counted_electrons(s, h, fade, rise)
    T = eltype(s.w)
    w = Array(slot_counted.(s.status, s.cell[1], s.offset[1], s.u[1], s.w, h[1], T(fade[1]), T(fade[2]), T(rise[1]), T(rise[2])))
    e = Array((@. sqrt(1 + s.u[1]^2 + s.u[2]^2 + s.u[3]^2) - 1))
    keep = findall(x -> ForwardDiff.value(x) > 0, w)
    return e[keep], prod(h) .* w[keep]
end
