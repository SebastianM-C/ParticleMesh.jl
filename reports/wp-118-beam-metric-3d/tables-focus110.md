Run `wp118-pulse3d-quality` at commit `8d21563b030aa5080472671a61c4903222e7def9`: ppl 16, nt 1, Float32, cuda, CompensatedGather(k = 1), chunk 4, maxiters 20, pgtol 0.015625 of the reference gradient, seed 873, spread 0.05, na 0.371536.

Reference (unaberrated, transform-limited, focus 80): S = 0.07606, a₀ = 1.943, 87.6 s.

x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).

| start | card | start x | optimum x | S | S/S_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | NVIDIA GeForce RTX 5090 | 90.8, -0.0199, 8.69, -13.0, 0.0 | 110.0, -0.09834, 21.06, -69.61, 0.0 | 0.4196 | 5.52 | 0.922 | 14.8 | focus=hi | Success | 14 | 29 | 0.00388 |
| r4 | NVIDIA GeForce RTX 5090 | 102.0, 0.0126, -1.3, -59.5, 0.0 | 110.0, -0.1, 21.58, -73.15, 0.0 | 0.4206 | 5.53 | 0.92 | 15.3 | focus=hi, z12=lo | Success | 18 | 72 | 0.00344 |
| x1 | NVIDIA GeForce RTX 5090 | 110.0, -0.075, 20.0, -60.0, 0.0 | 110.0, -0.1, 21.31, -62.36, 0.0 | 0.4199 | 5.52 | 0.92 | 14.1 | focus=hi, z12=lo | MaxIters | 20 | 70 | 0.0323 |

The metric S = √Q·E/ΔE (`beam_quality`) at the reference and the optima: Q in n_c(c/ω₀)³, E and ΔE in mₑc², the effective number of macro-electrons that carry Q, S of the dopant's electrons alone, and WP-087's J:

| point | S | Q | E | ΔE | macro-electrons | S, dopant only | J |
|---|---|---|---|---|---|---|---|
| reference | 0.07606 | 0.003171 | 5.454 | 4.038 | 2012.0 | 0.07606 | 0.01751 |
| r1 | 0.4196 | 0.04262 | 12.64 | 6.22 | 13130.0 | 0.4196 | 0.5031 |
| r4 | 0.4206 | 0.04152 | 12.62 | 6.116 | 13090.0 | 0.4206 | 0.4894 |
| x1 | 0.4199 | 0.04082 | 12.64 | 6.08 | 13450.0 | 0.4199 | 0.4835 |

Optima, every parameter:

| start | focus | z3 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12 | z13 | z14 | gdd | tod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 110.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.0983 | 0.0 | 0.0 | 21.1 | -69.6 |
| r4 | 110.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.1 | 0.0 | 0.0 | 21.6 | -73.2 |
| x1 | 110.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.1 | 0.0 | 0.0 | 21.3 | -62.4 |

NVIDIA GeForce RTX 5090: 171 points, median 25.6 s each.

Lowest launched share inside the absorbers over all 247 points: 0.977.

Spectra (`pulse3d_opt.jl spectra`: the reference and the optima again): means over the 4 carrier phases kπ/4, with the range of J and S; S = √Q·E/ΔE of the trapped electrons' spectrum (`peak_metric`, smoothed by 0.5 MeV rms), E its peak, ΔE its FWHM and Q the charge inside, at 800 nm; dark is the charge with u_x > 5 behind the first bucket, which neither J nor S counts:

| point | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|
| r1 | 0.5063 (0.503–0.51) | 0.343 (0.325–0.358) | 6.87 | 2.58 | 16.6 | 0.0 |
| r4 | 0.4928 (0.489–0.496) | 0.342 (0.329–0.354) | 6.8 | 2.54 | 16.3 | 0.0 |
| reference | 0.0136 (0.00968–0.0175) | 0.0386 (0.0294–0.046) | 2.66 | 2.32 | 1.14 | 0.0 |
| x1 | 0.4871 (0.484–0.49) | 0.34 (0.323–0.359) | 6.82 | 2.55 | 16.1 | 0.0 |

