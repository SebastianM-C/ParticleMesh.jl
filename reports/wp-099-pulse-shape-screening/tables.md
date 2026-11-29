Sobol run `optim-pulse2d-sobol-4080` at commit `c837f44a4b41dbebd77c316b6e2545a46146daf8`: 32 points, ppl 32, ny 2, Float32, cuda, compensated gather; WP-087's optimizer points from `optim-pulse2d-opt-4080` (260 points). Unit coordinates u ∈ [−1, 1]⁵ over the box, half-widths 23.0, 0.3, 0.3, 12.0, 30.0 (focus, aberration3, aberration4, gdd, tod).

Active subspace of J, Sobol design (32 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 0.00803 | 0.00539 to 0.0128 | 0.566 | 0.28, 0.9 | -0.21, 0.085, 0.95, 0.2, -0.039 |
| 2 | 0.00417 | 0.00161 to 0.00655 | 0.294 | 0.3, 0.82 | 0.4, 0.47, -0.12, 0.77, -0.048 |
| 3 | 0.00174 | 0.000454 to 0.00247 | 0.122 | 0.17, 0.34 | -0.0067, 0.86, 0.032, -0.51, 0.019 |
| 4 | 0.000194 | 2.43e-5 to 0.000254 | 0.0137 | 0.23, 0.6 | -0.62, 0.14, -0.17, 0.25, 0.71 |
| 5 | 5.01e-5 | 2.83e-6 to 6.33e-5 | 0.00354 | – | 0.64, -0.13, 0.22, -0.18, 0.7 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.0784, aberration3 0.16, aberration4 0.519, gdd 0.232, tod 0.0102.

Active subspace of ln J, Sobol design (30 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 87.0 | 41.1 to 144.0 | 0.983 | 0.021, 0.046 | -0.3, -0.0079, 0.95, -0.12, -0.0092 |
| 2 | 0.893 | 0.619 to 1.37 | 0.0101 | 0.25, 0.67 | 0.15, 0.35, 0.17, 0.91, 0.085 |
| 3 | 0.504 | 0.256 to 0.648 | 0.00569 | 0.15, 0.33 | 0.14, 0.9, 0.0048, -0.35, -0.21 |
| 4 | 0.107 | 0.039 to 0.135 | 0.00121 | 0.14, 0.46 | -0.57, 0.25, -0.17, -0.039, 0.76 |
| 5 | 0.0235 | 0.00469 to 0.0301 | 0.000266 | – | 0.74, -0.056, 0.21, -0.2, 0.61 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.0871, aberration3 0.00599, aberration4 0.883, gdd 0.0231, tod 0.0012.

Active subspace of J, optimizer points (260 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 0.00805 | 0.00451 to 0.0155 | 0.555 | 0.15, 0.69 | 0.43, 0.2, 0.045, 0.87, -0.11 |
| 2 | 0.00383 | 0.00289 to 0.00472 | 0.264 | 0.18, 0.5 | -0.25, 0.18, 0.95, 0.03, -0.00013 |
| 3 | 0.00224 | 0.00121 to 0.00262 | 0.154 | 0.052, 0.22 | -0.049, 0.94, -0.19, -0.15, 0.25 |
| 4 | 0.000327 | 0.000248 to 0.000374 | 0.0225 | 0.043, 0.14 | 0.75, 0.11, 0.19, -0.46, -0.42 |
| 5 | 5.69e-5 | 4.16e-5 to 6.43e-5 | 0.00393 | – | 0.43, -0.19, 0.15, -0.072, 0.87 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.133, aberration3 0.167, aberration4 0.246, gdd 0.43, tod 0.023.

Active subspace of ln J, optimizer points (260 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 5.14 | 2.99 to 7.71 | 0.943 | 0.012, 0.037 | -0.32, -0.019, 0.94, -0.1, -0.0013 |
| 2 | 0.229 | 0.125 to 0.424 | 0.0421 | 0.12, 0.39 | 0.34, 0.22, 0.22, 0.89, -0.089 |
| 3 | 0.065 | 0.0428 to 0.077 | 0.0119 | 0.065, 0.23 | -0.085, 0.96, -0.029, -0.17, 0.22 |
| 4 | 0.0124 | 0.00829 to 0.0146 | 0.00227 | 0.05, 0.18 | 0.77, 0.1, 0.22, -0.41, -0.43 |
| 5 | 0.00211 | 0.00143 to 0.00241 | 0.000388 | – | 0.43, -0.17, 0.14, -0.069, 0.87 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.104, aberration3 0.0132, aberration4 0.837, gdd 0.0437, tod 0.00164.

Active subspace of J, both (292 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 0.00761 | 0.00452 to 0.0145 | 0.526 | 0.15, 0.88 | 0.42, 0.22, 0.063, 0.87, -0.1 |
| 2 | 0.00427 | 0.00329 to 0.00511 | 0.295 | 0.15, 0.44 | -0.26, 0.13, 0.96, 0.022, -0.0086 |
| 3 | 0.0022 | 0.00137 to 0.00258 | 0.152 | 0.049, 0.17 | -0.049, 0.95, -0.14, -0.18, 0.23 |
| 4 | 0.000329 | 0.000261 to 0.00038 | 0.0228 | 0.043, 0.13 | 0.74, 0.096, 0.19, -0.45, -0.46 |
| 5 | 5.96e-5 | 4.4e-5 to 6.77e-5 | 0.00412 | – | 0.46, -0.18, 0.16, -0.089, 0.85 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.127, aberration3 0.166, aberration4 0.276, gdd 0.409, tod 0.0216.

Active subspace of ln J, both (290 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 13.6 | 7.8 to 20.3 | 0.969 | 0.015, 0.029 | -0.3, -0.012, 0.95, -0.11, -0.0065 |
| 2 | 0.293 | 0.188 to 0.461 | 0.0209 | 0.11, 0.36 | 0.28, 0.26, 0.2, 0.9, -0.036 |
| 3 | 0.106 | 0.0762 to 0.13 | 0.00754 | 0.11, 0.25 | 0.016, 0.96, -0.016, -0.28, 0.046 |
| 4 | 0.0329 | 0.0176 to 0.0434 | 0.00235 | 0.076, 0.2 | 0.68, -0.053, 0.18, -0.26, -0.66 |
| 5 | 0.00622 | 0.00322 to 0.00782 | 0.000443 | – | 0.61, -0.093, 0.18, -0.17, 0.75 |

Per parameter, the mean square of the derivative in u (the diagonal of C, a derivative-based global sensitivity) over its sum: focus 0.093, aberration3 0.00851, aberration4 0.867, gdd 0.0303, tod 0.00136.

The wavefront as focus: J's derivative in P_n against (dx_peak/dP_n)·∂J/∂focus, which it would equal if the mode acted only through the vacuum peak's position x_peak.

| points | J | mode | samples | median abs(dx_peak/dP_n) | Σ(actual − predicted)²/Σ actual² | correlation | median actual/predicted |
|---|---|---|---|---|---|---|---|
| Sobol design | all | P₄ | 32 | 188.0 | 0.788 | 0.517 | 1.23 |
| Sobol design | < 0.05 | P₄ | 19 | 187.0 | 0.0292 | 0.995 | 1.24 |
| Sobol design | ≥ 0.15 | P₄ | 4 | 183.0 | 1.28 | 0.532 | -3.12 |
| Sobol design | all | P₃ | 32 | 11.5 | 0.833 | 0.555 | 0.236 |
| Sobol design | < 0.05 | P₃ | 19 | 10.7 | 1.14 | -0.311 | 0.724 |
| Sobol design | ≥ 0.15 | P₃ | 4 | 4.19 | 1.03 | -0.484 | -43.0 |
| optimizer points | all | P₄ | 260 | 178.0 | 3.06 | 0.246 | -0.0305 |
| optimizer points | < 0.05 | P₄ | 17 | 182.0 | 0.0309 | 0.999 | 1.23 |
| optimizer points | ≥ 0.15 | P₄ | 228 | 178.0 | 6.77 | 0.0512 | -0.0569 |
| optimizer points | all | P₃ | 260 | 2.34 | 0.988 | 0.342 | -18.3 |
| optimizer points | < 0.05 | P₃ | 17 | 4.13 | 0.945 | 0.232 | 1.39 |
| optimizer points | ≥ 0.15 | P₃ | 228 | 2.31 | 0.984 | 0.427 | -20.2 |

The angle between the first active direction W₁ and the direction ∇ᵤx_peak that moves the vacuum peak (degrees; the median over the samples' ∇ᵤx_peak, and at the unaberrated pulse):

| points | of | samples | median angle | at the unaberrated pulse |
|---|---|---|---|---|
| Sobol design | J | 32 | 16.8 | 17.2 |
| Sobol design | ln J | 30 | 9.31 | 9.41 |
| optimizer points | J | 260 | 82.4 | 82.4 |
| optimizer points | ln J | 260 | 7.36 | 7.7 |
| optimizer points with J ≥ 0.15 | J | 228 | 87.8 | 87.7 |
| optimizer points with J ≥ 0.15 | ln J | 228 | 88.0 | 87.9 |

At the named points (WP-087's records), the vacuum peak and J's derivatives in the modes against the peak's prediction (per wave):

| point | mode | x_peak | dx_peak/dP_n | ∂J/∂P_n | (dx_peak/dP_n)·∂J/∂focus |
|---|---|---|---|---|---|
| reference | P₄ | 80.0 | -174.0 | -0.388 | -0.327 |
| reference | P₃ | 80.0 | 2.66e-14 | 0.0127 | 4.99e-17 |
| r1 | P₄ | 130.8 | -178.0 | -0.00462 | -0.113 |
| r1 | P₃ | 130.8 | -0.416 | -0.0163 | -0.000265 |
| r2 | P₄ | 130.6 | -179.0 | 0.00164 | -0.191 |
| r2 | P₃ | 130.6 | 4.25 | -0.117 | 0.00454 |
| r3 | P₄ | 133.9 | -179.0 | 0.181 | -0.104 |
| r3 | P₃ | 133.9 | 3.91 | -0.168 | 0.00226 |
| r4 | P₄ | 130.7 | -178.0 | 0.00609 | -0.22 |
| r4 | P₃ | 130.7 | 0.899 | -0.00794 | 0.00112 |
| r5 | P₄ | 130.5 | -178.0 | 0.0122 | -0.27 |
| r5 | P₃ | 130.5 | 2.11 | -0.0367 | 0.00321 |

Carrier phase, 8 phases 2πk/8, Float32 at ppl 32, ny 2, cuda:

| point | x | J(φ = 0) | WP-087's J | mean_φ J | min_φ J | max_φ J | mean / reference mean | min / reference max | dark-current weight over φ |
|---|---|---|---|---|---|---|---|---|---|
| reference | 80.0, 0.0, 0.0, 0.0, 0.0 | 0.02501 | 0.02501 | 0.03021 | 0.02501 | 0.03537 | 1.0 | 0.707 | 0.0 to 0.0 |
| r1 | 110.0, -0.005805, -0.1185, 10.48, -30.0 | 0.2263 | 0.2263 | 0.2152 | 0.2041 | 0.2263 | 7.12 | 5.77 | 0.17 to 0.66 |
| r2 | 110.0, 0.05972, -0.1169, 10.29, -27.4 | 0.2199 | 0.2199 | 0.2104 | 0.199 | 0.2214 | 6.97 | 5.63 | 0.16 to 0.68 |
| r3 | 110.0, 0.04774, -0.1354, 6.537, -1.337 | 0.1973 | 0.1973 | 0.204 | 0.1873 | 0.2202 | 6.75 | 5.29 | 0.022 to 0.54 |
| r4 | 110.0, 0.01263, -0.1178, 9.753, -28.78 | 0.2252 | 0.2252 | 0.2144 | 0.2031 | 0.2256 | 7.1 | 5.74 | 0.16 to 0.66 |
| r5 | 110.0, 0.0299, -0.1168, 9.376, -22.19 | 0.2214 | 0.2214 | 0.213 | 0.2011 | 0.2253 | 7.05 | 5.68 | 0.16 to 0.59 |

Mirror check at the reference (P₃ = 0, so J(φ + π) = J(φ)): largest |J(φ_k + π) − J(φ_k)|/J(φ_k) over k = 2.1e-5.

Median seconds per phase run: 83.9; per Sobol run: 57.8.
