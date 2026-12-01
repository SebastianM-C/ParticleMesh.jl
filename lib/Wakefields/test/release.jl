# The release of a level on the axis of a vacuum pulse, and the MCTDHF reference rate of N⁵⁺ it is
# held against (WP-101): T-1361 (rate_fidelity.jl) and the report's driver
# (scripts/resolution/laws.jl) include this file, so that the test and the report compute the
# same numbers. Plain Julia on Wakefields' unit layer, passed in as `A`.

"""
    axis_release(W, a0; Ecut = 0, τ = 6, n = 20_000, T = 30) -> P

The release P = 1 − exp(−∫W(|E(t)|)dt) of a level of rate `W(E)` (1/ω₀, E in mₑcω₀/e) on the
axis of the pulse E(t) = a₀·exp(−t²/τ²)·cos t, by the midpoint rule on `n` points over |t| ≤ `T`,
with the rate taken as zero below `Ecut`.
"""
function axis_release(W, a0; Ecut = 0.0, τ = 6.0, n::Integer = 20_000, T = 30.0)
    s, dt = 0.0, 2T / n
    for i in 1:n
        t = -T + (i - 0.5) * dt
        E = abs(a0 * exp(-t^2 / τ^2) * cos(t))
        s += E >= Ecut ? W(E) * dt : 0.0
    end
    return -expm1(-s)
end

"""
    mctdhf_reference(A, wavelength) -> (; E, W, Wref, Wsmooth, Ebs)

The MCTDHF static-field rates of N⁵⁺ of Lötstedt, Ciappina and Yamanouchi (`A.TONG_LIN`, the
table `tong_lin.toml`) in the engine's units for a laser of vacuum `wavelength` (m): the table's
fields `E` (mₑcω₀/e), its rates `W` (1/ω₀), the rate `Wref(E)` between them, linear in ln W
against 1/E (the tunnelling exponent's variable) and zero below the table's first field, the same
rate `Wsmooth(E)` from the polynomial through the five points of ln W against 1/E (smooth, to show
that a result does not hang on the choice of the piecewise rate), and the field `Ebs` at which
N⁵⁺'s barrier is gone.
"""
function mctdhf_reference(A, wavelength)
    au_field, au_rate = A.field_unit_au(wavelength), A.photon_energy(wavelength) / A.FINE_STRUCTURE^2
    ion = only(filter(r -> r["element"] == "N", A.TONG_LIN["mctdhf"]["ions"]))
    E = ion["scaled_field"] .* ion["Z"]^3 ./ 8 ./ au_field
    W = Float64.(ion["rate"]) ./ au_rate
    function Wref(e)
        e < E[1] && return 0.0
        k = clamp(searchsortedlast(E, e), 1, length(E) - 1)
        x0, x1 = 1 / E[k], 1 / E[k + 1]
        return exp(log(W[k]) + (1 / e - x0) * (log(W[k + 1]) - log(W[k])) / (x1 - x0))
    end
    c = [x^j for x in 1 ./ E, j in 0:(length(E) - 1)] \ log.(W)
    Wsmooth(e) = e < E[1] ? 0.0 : exp(evalpoly(1 / e, c))
    Ebs = A.tong_lin_numbers(A.ionization_energy(:N, 6), 6; alpha = 0, wavelength).barrier_field
    return (; E, W, Wref, Wsmooth, Ebs)
end

"""
    release_laws(A, wavelength) -> NamedTuple of levels

N⁵⁺ → N⁶⁺ under the three conventions WP-101 compares, without a cutoff: `adk` (FBPIC's, the case
law `"adk"`), `tong_lin` (Tong and Lin's level with its fit's conventions, the case law
`"tong-lin"`) and `fit_without_factor` (the fit's tunnelling rate without the factor).
"""
release_laws(A, wavelength) = (adk = A.adk_level(Float64, :N, 6; wavelength, cutoff = 1.0e6),
                               tong_lin = A.tong_lin_level(Float64, :N, 6; wavelength, cutoff = 1.0e6),
                               fit_without_factor = A.adk_level(Float64, :N, 6; wavelength, lstar = 0, electrons = 2, cutoff = 1.0e6))
