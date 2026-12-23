Run `wp118-pulse3d-quality-polish` at commit `8d21563b030aa5080472671a61c4903222e7def9`: ppl 16, nt 1, Float32, cuda, CompensatedGather(k = 1), chunk 4, maxiters 15, pgtol 0.015625 of the reference gradient, seed 873, spread 0.05, na 0.371536.

Reference (unaberrated, transform-limited, focus 80): S = 0.07606, a₀ = 1.943, 183.0 s.

x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).

| start | card | start x | optimum x | S | S/S_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | NVIDIA GeForce RTX 5090 | 110.0, -0.1, 21.6, -73.2, 0.0 | 110.0, -0.09977, 21.5, -73.14, 0.007804 | 0.4211 | 5.54 | 0.919 | 15.3 | focus=hi | MaxIters | 15 | 31 | 0.0216 |

The metric S = √Q·E/ΔE (`beam_quality`) at the reference and the optima: Q in n_c(c/ω₀)³, E and ΔE in mₑc², the effective number of macro-electrons that carry Q, S of the dopant's electrons alone, and WP-087's J:

| point | S | Q | E | ΔE | macro-electrons | S, dopant only | J |
|---|---|---|---|---|---|---|---|
| reference | 0.07606 | 0.003171 | 5.454 | 4.038 | 2012.0 | 0.07606 | 0.01751 |
| x1 | 0.4211 | 0.04156 | 12.62 | 6.111 | 13060.0 | 0.4211 | 0.4907 |

Optima, every parameter:

| start | focus | z3 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12 | z13 | z14 | gdd | tod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | 110.0 | -1.61e-6 | -0.000979 | 3.19e-7 | 1.21e-5 | 0.00736 | -7.19e-5 | 4.53e-8 | 2.75e-6 | -0.0998 | 0.00241 | 0.000126 | 21.5 | -73.1 |

NVIDIA GeForce RTX 5090: 31 points, median 91.6 s each.

Lowest launched share inside the absorbers over all 32 points: 0.9906.

Check (`pulse3d_opt.jl check`: plain runs at x ± h·d in z, d1 the gradient's direction and d2, d3 random) at x1's optimum ("best") and at the reference:

| point | direction | h | central difference | dual projection | ratio |
|---|---|---|---|---|---|
| best | d1 | 2^-5 | 0.89904 | 0.79129 | 1.14 |
| best | d1 | 2^-7 | 0.88628 | 0.79129 | 1.12 |
| best | d2 | 2^-5 | 0.25118 | 0.21561 | 1.16 |
| best | d2 | 2^-7 | 0.24065 | 0.21561 | 1.12 |
| best | d3 | 2^-5 | 0.22444 | 0.20791 | 1.08 |
| best | d3 | 2^-7 | 0.22579 | 0.20791 | 1.09 |
| reference | d1 | 2^-5 | 0.44535 | 0.45273 | 0.984 |
| reference | d1 | 2^-7 | 0.44562 | 0.45273 | 0.984 |
| reference | d2 | 2^-5 | 0.14348 | 0.14256 | 1.01 |
| reference | d2 | 2^-7 | 0.14148 | 0.14256 | 0.992 |
| reference | d3 | 2^-5 | 0.10554 | 0.10713 | 0.985 |
| reference | d3 | 2^-7 | 0.1075 | 0.10713 | 1.0 |

Spectra (`pulse3d_opt.jl spectra`: the reference and the optima again): means over the 4 carrier phases kπ/4, with the range of J and S; S = √Q·E/ΔE of the trapped electrons' spectrum (`peak_metric`, smoothed by 0.5 MeV rms), E its peak, ΔE its FWHM and Q the charge inside, at 800 nm; dark is the charge with u_x > 5 behind the first bucket, which neither J nor S counts:

| point | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|
| reference | 0.0136 (0.00968–0.0175) | 0.0386 (0.0294–0.046) | 2.66 | 2.32 | 1.14 | 0.0 |
| x1 | 0.4938 (0.491–0.497) | 0.339 (0.327–0.35) | 6.8 | 2.57 | 16.3 | 0.0 |

