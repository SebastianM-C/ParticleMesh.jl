Run `optim-pulse3d-opt-5090` at commit `353d6bd96433bd9c3ef49865258ea17bde9e0867`: ppl 16, nt 1, Float32, cuda, CompensatedGather(k = 1), chunk 4, maxiters 20, pgtol 0.015625 of the reference gradient, seed 873, spread 0.05, na 0.371536.

Reference (unaberrated, transform-limited, focus 80): J = 0.01747, a₀ = 1.943, 808.0 s.

x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).

| start | card | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | NVIDIA GeForce RTX 5090 | 90.8, -0.0199, -0.176, 8.52, 0.0945 | 110.0, -0.07589, 6.948, 24.49, 0.02497 | 0.6071 | 34.8 | 0.95 | 7.07 | focus=hi | MaxIters | 20 | 35 | 0.08 |
| r2 | NVIDIA GeForce RTX 5090 | 88.1, 0.00802, 7.06, -22.8, 0.126 | 110.0, -0.07304, 12.0, -17.94, 0.031 | 0.5837 | 33.4 | 0.953 | 7.33 | focus=hi, gdd=hi | MaxIters | 20 | 35 | 0.171 |
| r3 | NVIDIA GeForce RTX 5090 | 69.2, 0.0315, 0.763, 23.9, 0.0589 | 69.19, 0.03147, 0.7626, 23.88, 0.05892 | 0.0001191 | 0.00682 | 0.96 | 6.08 | none | Success | 0 | 1 | 0.00365 |
| r4 | NVIDIA H100 NVL | 102.0, 0.0126, -5.89, -14.7, 0.11 | 110.0, -0.07457, 6.835, 11.43, 0.01162 | 0.5922 | 33.9 | 0.953 | 6.43 | focus=hi | MaxIters | 20 | 32 | 0.0504 |
| r5 | NVIDIA GeForce RTX 5090 | 73.4, 0.0124, 7.05, 15.7, 0.0653 | 110.0, -0.07725, 5.891, 30.0, 0.01126 | 0.6165 | 35.3 | 0.95 | 7.48 | focus=hi, tod=hi | MaxIters | 20 | 31 | 0.02 |

Optima, every parameter:

| start | focus | z3 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12 | z13 | z14 | gdd | tod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 110.0 | 0.0104 | -0.0192 | 0.000574 | -0.00477 | 0.00479 | -1.12e-5 | -0.000666 | 0.00221 | -0.0759 | -0.00979 | -0.00107 | 6.95 | 24.5 |
| r2 | 110.0 | -0.0243 | 0.00867 | 0.00266 | -0.00581 | 0.00962 | -0.00121 | -0.00197 | -0.0112 | -0.073 | 0.00531 | 0.00112 | 12.0 | -17.9 |
| r3 | 69.2 | -0.00539 | 0.0229 | -0.0308 | -0.00587 | 5.45e-5 | 0.0245 | 0.0216 | 0.0157 | 0.0315 | 0.0212 | 0.0132 | 0.763 | 23.9 |
| r4 | 110.0 | 0.00549 | -0.00138 | -0.000898 | -0.00575 | -0.0028 | 0.000281 | -0.00453 | 0.00228 | -0.0746 | 0.000318 | -0.00595 | 6.83 | 11.4 |
| r5 | 110.0 | -0.00585 | 0.000227 | -0.00113 | -0.00337 | 0.00163 | 0.00338 | -0.00225 | -0.00286 | -0.0772 | 0.00148 | -0.0071 | 5.89 | 30.0 |

NVIDIA GeForce RTX 5090: 102 points, median 773.0 s each.

NVIDIA H100 NVL: 32 points, median 587.0 s each.

Lowest launched share inside the absorbers over all 135 points: 0.9666.

Check (`pulse3d_opt.jl check`: plain runs at x ± h·d in z, d1 the gradient's direction and d2, d3 random) at r1's optimum ("best") and at the reference:

| point | direction | h | central difference | dual projection | ratio |
|---|---|---|---|---|---|
| best | d1 | 2^-5 | 1.7828 | 1.8261 | 0.976 |
| best | d1 | 2^-7 | 1.7475 | 1.8261 | 0.957 |
| best | d2 | 2^-5 | 0.41783 | 0.45115 | 0.926 |
| best | d2 | 2^-7 | 0.38785 | 0.45115 | 0.86 |
| best | d3 | 2^-5 | 0.44108 | 0.45671 | 0.966 |
| best | d3 | 2^-7 | 0.43905 | 0.45671 | 0.961 |
| reference | d1 | 2^-5 | 0.26087 | 0.25938 | 1.01 |
| reference | d1 | 2^-7 | 0.26199 | 0.25938 | 1.01 |
| reference | d2 | 2^-5 | 0.079533 | 0.079954 | 0.995 |
| reference | d2 | 2^-7 | 0.080259 | 0.079954 | 1.0 |
| reference | d3 | 2^-5 | 0.060744 | 0.060276 | 1.01 |
| reference | d3 | 2^-7 | 0.060358 | 0.060276 | 1.0 |

Ablations (`pulse3d_opt.jl ablate`: plain runs at each optimum, again and with a part of the shape removed, on the ablation's commit):

| start | J in the optimization | optimum again | no modes | balanced spherical mode alone | no GDD and TOD |
|---|---|---|---|---|---|
| r1 | 0.6071 | 0.6071 | 0.4878 | 0.6089 | 0.4293 |
| r2 | 0.5837 | 0.5837 | 0.4596 | 0.587 | 0.4306 |
| r4 | 0.5922 | 0.5922 | 0.4757 | 0.5934 | 0.4308 |
| r5 | 0.6165 | 0.6165 | 0.4922 | 0.6167 | 0.4314 |

