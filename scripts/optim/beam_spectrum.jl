# WP-087: the energy spectrum of a run's trapped electrons, and the beam metric of the published
# spectral-phase experiment (Backhouse et al., Phys. Rev. Accel. Beams 28, 121301 (2025)) on it,
# so that a point can be scored with that metric next to J. Included by pulse3d_opt.jl and
# pulse2d_frames.jl; data only.

using ForwardDiff: ForwardDiff
using Wakefields: Wakefields, ionization_electrons, smooth_rise, back_band_end, TCASE
using ParticleMeshElectromagnetic: ALIVE, cellsize, mirror_copies, mirror_edges, mirror_axis

"The alive particles of a species as plain Float64: the positions in the window (one vector per axis), u (three), γ − 1 and the weight."
function species_phase_space(s, h)
    f(a) = Float64.(ForwardDiff.value.(Array(a)))
    alive = Array(s.status) .== ALIVE
    x = map((c, o, hd) -> (Array(c)[alive] .- 1 .+ f(o)[alive]) .* hd, s.cell, s.offset, Tuple(h))
    u = map(a -> f(a)[alive], s.u)
    return (; x, u, energy = sqrt.(1 .+ u[1] .^ 2 .+ u[2] .^ 2 .+ u[3] .^ 2) .- 1, w = f(s.w)[alive])
end

"Weights `w` summed over bins of width `de` from 0 in the energies `e`, up to the last bin with weight."
function energy_histogram(e, w, de)
    q = zeros(isempty(e) ? 0 : floor(Int, maximum(e) / de) + 1)
    for i in eachindex(e)
        q[floor(Int, e[i] / de) + 1] += w[i]
    end
    k = findlast(>(0), q)
    return k === nothing ? Float64[] : q[1:k]
end

"""
    beam_spectrum(st; fade, rise, de = 0.2) -> Dict

The energy spectra (bins of `de` in mₑc² from 0) of the electrons J counts, with its weights
S(x)·R(u_x) (`born` from the ionization, `plasma` from the plasma), so that Σ q·E over the bins is J
to the bin's width; and of the dark current (`dark`, both kinds, u_x above `rise[2]` between the
back band and `fade[1]`), which leaves the plasma with the beam and J leaves out. The weights carry
the cell's volume, as J does. With them the weighted mean and rms of the angles u_y/u_x and u_z/u_x
of the counted electrons, in radians. A state with a mirror plane (WP-125) counts for its whole box: twice the
weights, and across the plane the images' opposite angles, so a mean of zero there.
"""
function beam_spectrum(st; fade = TCASE.fade, rise = TCASE.rise, de = 0.2)
    h = Float64.(ForwardDiff.value.(cellsize(st.grid)))
    v = prod(h) * mirror_copies(st)
    plane = mirror_axis(mirror_edges(st))
    band = back_band_end(st)
    weights(q) = v .* q.w .* smooth_rise.(q.x[1], fade[1], fade[2]) .* smooth_rise.(q.u[1], rise[1], rise[2])
    isdark(q) = (q.u[1] .> rise[2]) .& (q.x[1] .>= band) .& (q.x[1] .< fade[1])
    b = species_phase_space(ionization_electrons(st), h)
    ps = [species_phase_space(s, h) for s in st.species]
    plasma = (; energy = reduce(vcat, (p.energy for p in ps)), w = reduce(vcat, (weights(p) for p in ps)))
    all_ = [b; ps]
    counted = (; w = reduce(vcat, weights.(all_)), ty = reduce(vcat, (q.u[2] ./ q.u[1] for q in all_)), tz = reduce(vcat, (q.u[3] ./ q.u[1] for q in all_)))
    keep = counted.w .> 0
    W = sum(counted.w[keep])
    mean_of(t) = W > 0 ? sum(counted.w[keep] .* t[keep]) / W : 0.0
    my, mz = plane == 2 ? 0.0 : mean_of(counted.ty), plane == 3 ? 0.0 : mean_of(counted.tz)
    r(q) = round.(q; sigdigits = 5)
    return Dict{String,Any}("de" => de, "born" => r(energy_histogram(b.energy, weights(b), de)), "plasma" => r(energy_histogram(plasma.energy, plasma.w, de)),
                            "dark" => r(energy_histogram(reduce(vcat, (q.energy[isdark(q)] for q in all_)), reduce(vcat, (v .* q.w[isdark(q)] for q in all_)), de)),
                            "angle_y" => my, "angle_z" => mz, "rms_y" => sqrt(mean_of((counted.ty .- my) .^ 2)), "rms_z" => sqrt(mean_of((counted.tz .- mz) .^ 2)))
end

"""
    peak_metric(q, de; smooth = 0) -> (; energy, width, charge, S)

Backhouse et al.'s merit S = √Q·E/ΔE of a spectrum `q` (charge per bin of width `de` from 0): E the
energy of the highest dQ/dE, ΔE the full width at half its height, twice the upper half width when
the spectrum does not fall to half below the peak, and Q the charge between the half-height points
(the paper says "the charge in the peak" and not where the peak ends). Their cut against the
detector's background has no counterpart. `smooth` is the rms width, in `q`'s energy units, of a
Gaussian the spectrum is convolved with first, a stand-in for a spectrometer's resolution and for
the noise of few macro-particles. In `q`'s units: √weight for S, 0 for an empty spectrum.
"""
function peak_metric(q, de; smooth = 0)
    (isempty(q) || sum(q) <= 0) && return (; energy = 0.0, width = 0.0, charge = 0.0, S = 0.0)
    if smooth > 0
        m = ceil(Int, 4smooth / de)
        g = [exp(-(k * de / smooth)^2 / 2) for k in (-m):m]
        g ./= sum(g)
        at(i) = 1 <= i <= length(q) ? q[i] : 0.0
        q = [sum(g[k + m + 1] * at(i - k) for k in (-m):m) for i in 1:(length(q) + m)]
    end
    e(i) = (i - 0.5) * de
    k = argmax(q)
    half = q[k] / 2
    # the half-height points, linear between the bins' centres; past the last bin the spectrum is 0
    up = findnext(<(half), q, k)
    hi = up === nothing ? e(length(q)) + de * (1 - half / q[end]) : e(up) - de * (half - q[up]) / (q[up - 1] - q[up])
    dn = findprev(<(half), q, k)
    lo = dn === nothing ? 2e(k) - hi : e(dn) + de * (half - q[dn]) / (q[dn + 1] - q[dn])
    charge = sum(q[i] for i in eachindex(q) if lo <= e(i) <= hi)
    return (; energy = e(k), width = hi - lo, charge, S = sqrt(charge) * e(k) / (hi - lo))
end
