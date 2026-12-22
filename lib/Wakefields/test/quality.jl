# The beam metric √Q·E/ΔE (src/quality.jl, WP-118): the smooth form against its closed forms, against
# the published reading of a spectrum, and of a run's electrons. Included by runtests.jl after cases2d.jl.
using Wakefields: spectrum_quality, beam_quality, QUALITY_RESOLUTION, species_arrays, pulse_state, smooth_rise
using ParticleMeshElectromagnetic: ionization_electrons, cellsize

const FWHM = 2 * sqrt(2 * log(2))

"n electrons of equal weight whose energies are the midpoint quantiles of a uniform distribution."
box_energies(lo, hi, n) = [lo + (hi - lo) * (i - 0.5) / n for i in 1:n]

"Weights of a Gaussian of rms s and total charge Q around m, at energies of spacing s/50 over ±8 s."
function gaussian_electrons(Q, m, s)
    e = collect(range(m - 8s, m + 8s; step = s / 50))
    w = exp.(-((e .- m) ./ s) .^ 2 ./ 2)
    return e, Q .* w ./ sum(w)
end

"The published reading of electrons' spectrum at resolution σ: E at its highest point and ΔE between the half-height points, on a fine grid."
function peak_reading(e, w, σ)
    g = range(minimum(e) - 6σ, maximum(e) + 6σ; step = σ / 40)
    q = [sum(w .* exp.(-((x .- e) ./ σ) .^ 2 ./ 2)) for x in g]
    k = argmax(q)
    lo, hi = findprev(<(q[k] / 2), q, k), findnext(<(q[k] / 2), q, k)
    return (; energy = g[k], width = g[hi] - g[lo])
end

@testset "T-1520 the metric of a spectrum: a Gaussian's √Q·E/FWHM, two lines and a box in closed form, any order, and its gradient [A3, A7, WP-118]" begin
    σ = QUALITY_RESOLUTION
    for T in (Float32, Float64), (Q, m, s) in ((0.01, 20.0, 3.0), (2.5, 9.0, 0.7))
        e, w = gaussian_electrons(Q, m, s)
        r = spectrum_quality(T.(e), T.(w))
        width = FWHM * sqrt(s^2 + σ^2)
        tol = 200 * eps(T)
        @test r.S isa T && r.width isa T
        @test r.charge ≈ Q rtol = tol
        @test r.energy ≈ m rtol = tol
        @test r.width ≈ width rtol = tol
        @test r.S ≈ sqrt(Q) * m / width rtol = tol
    end
    # one energy: the resolution is the width, wherever the energy lies between the grid's nodes
    for e in (5.0, 5.03, 5.11, 5.2499)
        r = spectrum_quality([e], [0.3])
        @test r.width ≈ FWHM * σ rtol = 1e-12
        @test r.energy ≈ e rtol = 1e-12
    end
    # two lines: ∫q² = (a² + b² + 2ab·c)/(2√π σ), ∫ε q² = (a²·x + b²·y + 2ab·c·(x + y)/2)/(2√π σ), c = exp(−(x − y)²/4σ²)
    a, b, x, y, σ2 = 0.4, 0.1, 6.0, 7.1, 0.6
    c = exp(-(x - y)^2 / (4σ2^2))
    H = a^2 + b^2 + 2a * b * c
    r = spectrum_quality([x, y], [a, b]; resolution = σ2)
    @test r.energy ≈ (a^2 * x + b^2 * y + a * b * c * (x + y)) / H rtol = 1e-12
    @test r.width ≈ sqrt(2 * log(2) / π) * (a + b)^2 * 2 * sqrt(π) * σ2 / H rtol = 1e-12
    # a box of width L ≫ σ has the equivalent width L/(1 − σ·2/(√π·L)): ∫q² = (Q/L)²·(L − 2σ/√π)
    L = 8.0
    r = spectrum_quality(box_energies(10.0, 10.0 + L, 20_000), fill(1 / 20_000, 20_000))
    @test r.width ≈ sqrt(2 * log(2) / π) * L^2 / (L - 2σ / sqrt(π)) rtol = 1e-7
    # the order of the electrons and electrons of no weight do not matter, √Q does
    e, w = gaussian_electrons(0.02, 15.0, 2.0)
    r = spectrum_quality(e, w)
    @test spectrum_quality(reverse(e), reverse(w)).S ≈ r.S rtol = 1e-13
    @test spectrum_quality([e; 1000.0; -3.0], [w; 0.0; 0.0]) == r
    @test spectrum_quality(e, 4 .* w).S ≈ 2 * r.S rtol = 1e-13
    @test spectrum_quality(Float64[], Float64[]).S === 0.0 && spectrum_quality([3.0], [0.0]).S === 0.0
    @test_throws ArgumentError spectrum_quality(e, w; resolution = 0.0)
    # the gradient in each electron's energy and weight, against central differences
    es, ws = [7.0, 9.3, 9.9, 10.4, 13.0], [0.1, 0.3, 0.5, 0.2, 0.15]
    f(v) = spectrum_quality(v[1:5], v[6:10]).S
    v = [es; ws]
    g = ForwardDiff.gradient(f, v)
    for i in eachindex(v)
        d = [j == i ? 1e-5 : 0.0 for j in eachindex(v)]
        @test g[i] ≈ (f(v .+ d) - f(v .- d)) / 2e-5 rtol = 1e-7
    end
end

@testset "T-1521 the metric follows the spectrum's peak where an rms spread follows its tail [A7, WP-118]" begin
    σ = QUALITY_RESOLUTION
    e, w = gaussian_electrons(1.0, 20.0, 1.2)
    te = box_energies(4.0, 16.0, 2000)
    rms(e, w) = (m = sum(w .* e) / sum(w); sqrt(sum(w .* (e .- m) .^ 2) / sum(w)))
    for share in (0.1, 0.3)
        ee, ww = [e; te], [w; fill(share / 2000, 2000)]
        p = peak_reading(ee, ww, σ)
        r = spectrum_quality(ee, ww)
        @test r.energy ≈ p.energy rtol = 0.02                       # near the peak; the mean energy is not
        @test abs(sum(ee .* ww) / sum(ww) - p.energy) > 2 * abs(r.energy - p.energy)
        @test p.width < r.width < FWHM * sqrt(rms(ee, ww)^2 + σ^2)   # between the published reading and the rms
        @test r.width < 1.02 * (1 + share)^2 * p.width               # the tail's charge enters through Q² alone
    end
end

@testset "T-1522 a run's metric is that of the electrons J counts, with its derivative through the run, in Float32 as in Float64 [A3, A8, WP-118]" begin
    x = [96.0, 0.02, -0.05, 4.0, -8.0]
    read = (; rise = (0.5, 3.0), fade = Wakefields.BCASE.fade)
    run(x; kw...) = pulse_state(x; ppl = 8, t_end = 190.0, capacity = 60_000, kw...)
    st = run(x)
    h = cellsize(st.grid)
    ps = [species_arrays(s, h[1]) for s in (ionization_electrons(st), st.species...)]
    ws = [prod(h) .* p.w .* smooth_rise.(p.x, read.fade...) .* smooth_rise.(p.ux, read.rise...) for p in ps]
    r = beam_quality(st; read...)
    d = spectrum_quality(reduce(vcat, (p.energy for p in ps)), reduce(vcat, ws))
    @test r.S > 0
    @test r.S ≈ d.S rtol = 1e-12
    @test sum(sum(w .* p.energy) for (w, p) in zip(ws, ps)) ≈ trapped_energy(st; read...) rtol = 1e-12
    s = trapped_summary(st; read...)
    @test r.charge ≈ s.weight_born + s.weight_plasma rtol = 1e-12
    @test_throws ArgumentError beam_quality(st; fade = (0.0, 1.0))
    @test_throws ArgumentError beam_quality(st; rise = (3.0, 3.0))
    @test beam_quality(run(Float32.(x); float = Float32, energy = Float32(Wakefields.budget(Wakefields.PCASE.a0_energy))); read...).S ≈ r.S rtol = 1e-3
    # one run with duals in the five directions against central differences
    dual = beam_quality(run([ForwardDiff.Dual{Nothing}(x[i], ntuple(j -> Float64(i == j), 5)) for i in 1:5]); read...).S
    @test ForwardDiff.value(dual) ≈ r.S rtol = 1e-12
    for i in 1:5
        δ = Wakefields.PULSE_BOX.scale[i] * 1e-6
        at(q) = beam_quality(run([j == i ? x[j] + q : x[j] for j in 1:5]); read...).S
        @test ForwardDiff.partials(dual, i) ≈ (at(δ) - at(-δ)) / 2δ rtol = 1e-4
    end
end
