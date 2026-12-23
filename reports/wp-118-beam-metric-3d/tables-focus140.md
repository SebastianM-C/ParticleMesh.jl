Run `wp118-pulse3d-quality-f140` at commit `5c5c85fcc4906e4e88c7d1168ed59e8f2c3a5d93`: ppl 16, nt 1, Float32, cuda, CompensatedGather(k = 1), chunk 4, maxiters 20, pgtol 0.015625 of the reference gradient, seed 873, spread 0.05, na 0.371536.

Reference (unaberrated, transform-limited, focus 80): S = 0.07577, a₀ = 1.943, 106.0 s.

x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).

| start | card | start x | optimum x | S | S/S_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | NVIDIA GeForce RTX 5090 | 110.0, -0.1, 21.6, -73.2, 0.0 | 140.0, -0.02016, 11.01, -27.72, 0.0 | 2.3 | 30.3 | 0.996 | 8.22 | focus=hi | Success | 12 | 56 | 2.2 |

The metric S = √Q·E/ΔE (`beam_quality`) at the reference and the optima: Q in n_c(c/ω₀)³, E and ΔE in mₑc², the effective number of macro-electrons that carry Q, S of the dopant's electrons alone, and WP-087's J:

| point | S | Q | E | ΔE | macro-electrons | S, dopant only | J |
|---|---|---|---|---|---|---|---|
| reference | 0.07577 | 0.003167 | 5.454 | 4.051 | 2007.0 | 0.07577 | 0.01748 |
| x1 | 2.3 | 2.161 | 11.12 | 7.105 | 261.6 | 0.4285 | 23.62 |

Optima, every parameter:

| start | focus | z3 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12 | z13 | z14 | gdd | tod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | 140.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.0202 | 0.0 | 0.0 | 11.0 | -27.7 |

NVIDIA GeForce RTX 5090: 56 points, median 24.7 s each.

Lowest launched share inside the absorbers over all 109 points: 0.9108.

Check (`pulse3d_opt.jl check`: plain runs at x ± h·d in z, d1 the gradient's direction and d2, d3 random) at x1's optimum ("best") and at the reference:

| point | direction | h | central difference | dual projection | ratio |
|---|---|---|---|---|---|
| best | d1 | 2^-5 | -1.7584 | 2.4948 | -0.705 |
| best | d1 | 2^-7 | -2.5596 | 2.4948 | -1.03 |
| best | d2 | 2^-5 | -0.37875 | -1.9206 | 0.197 |
| best | d2 | 2^-7 | 2.0464 | -1.9206 | -1.07 |
| best | d3 | 2^-5 | 0.77613 | -0.34322 | -2.26 |
| best | d3 | 2^-7 | 1.1211 | -0.34322 | -3.27 |
| reference | d1 | 2^-5 | 0.44225 | 0.42927 | 1.03 |
| reference | d1 | 2^-7 | 0.45567 | 0.42927 | 1.06 |
| reference | d2 | 2^-5 | 0.239 | 0.22722 | 1.05 |
| reference | d2 | 2^-7 | 0.241 | 0.22722 | 1.06 |
| reference | d3 | 2^-5 | 0.19881 | 0.1907 | 1.04 |
| reference | d3 | 2^-7 | 0.19483 | 0.1907 | 1.02 |

Spectra (`pulse3d_opt.jl spectra`: the reference and the optima again): means over the 4 carrier phases kπ/4, with the range of J and S; S = √Q·E/ΔE of the trapped electrons' spectrum (`peak_metric`, smoothed by 0.5 MeV rms), E its peak, ΔE its FWHM and Q the charge inside, at 800 nm; dark is the charge with u_x > 5 behind the first bucket, which neither J nor S counts:

| point | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|
| reference | 0.0136 (0.00965–0.0175) | 0.0383 (0.0291–0.0457) | 2.66 | 2.33 | 1.13 | 0.0 |
| x1 | 16.81 (11.2–23.6) | 1.57 (0.893–2.06) | 5.52 | 2.94 | 655.0 | 2610.0 |

