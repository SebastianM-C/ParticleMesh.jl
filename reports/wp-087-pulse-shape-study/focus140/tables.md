Run `optim-pulse2d-opt140-4080` at commit `d444695ad2496f7f6ab74d1fa940ac4d7c2dc8b8`: ppl 32, ny 2, Float64, cuda, compensated gather, maxiters 25, pgtol 0.015625 of the reference gradient, seed 87, na 0.325556.

Reference (unaberrated, transform-limited, focus 80): J = 0.02501, dJ/dz = 0.1501, 0.003179, -0.09698, 0.02084, 0.0009695 (focus, aberration3, aberration4, gdd, tod), a₀ = 1.898, 106.0 s.

| start | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points run | max proj. grad. (z) | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 77.7, -0.0366, -0.0597, 2.81, 8.85 | 128.8, 0.01156, -0.03996, 10.09, -27.9 | 0.2671 | 10.7 | 0.995 | 8.06 | none | MaxIters | 25 | 54 | 3.84 | 4861 |
| r2 | 72.2, 0.162, 0.0393, 5.35, 15.6 | 116.1, -0.02151, -0.09033, 9.434, -28.29 | 0.2283 | 9.13 | 0.973 | 7.98 | none | MaxIters | 25 | 52 | 0.0667 | 4774 |
| r3 | 96.9, -0.0441, 0.216, 5.45, 15.0 | 118.2, 0.04299, -0.08198, 8.579, -18.77 | 0.2218 | 8.87 | 0.976 | 6.75 | none | MaxIters | 25 | 51 | 0.0342 | 4751 |
| r4 | 75.7, -0.123, 0.0208, -1.5, -20.5 | 140.0, 0.01899, 0.003468, 10.56, -28.13 | 0.2304 | 9.21 | 0.999 | 8.18 | focus=hi | MaxIters | 25 | 43 | 0.0444 | 3859 |
| r5 | 80.5, -0.079, 0.0912, -0.523, 1.33 | 140.0, 0.01042, 0.003333, 9.398, -29.46 | 0.3755 | 15.0 | 1.0 | 8.1 | focus=hi | MaxIters | 25 | 59 | 0.392 | 5241 |

260 points run with duals in five directions, median 90.3 s each; lowest launched share in the interior rows over all points 0.954926.

