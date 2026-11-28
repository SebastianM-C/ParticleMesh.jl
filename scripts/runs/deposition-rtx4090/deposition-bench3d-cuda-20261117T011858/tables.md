64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 4.88 (2.33) | 5.53 (2.64) |  |
| atomics 4 × 4 × 4, sorted particles | 4.33 (2.06) | 4.87 (2.32) |  |
| atomics 6 × 6 × 6, shuffled particles | 21.4 (10.2) | 21.9 (10.4) |  |
| atomics 6 × 6 × 6, sorted particles | 16.5 (7.88) | 22.4 (10.7) |  |
| coloured tiles S = 5 | 255 (122) | 392 (187) | 378 (180) |
| coloured tiles S = 8 | 992 (473) | 1445 (689) | 1404 (670) |
| engine sort_by_cell! | 1.13 (0.54) | 1.34 (0.64) | 2.16 (1.03) |
| incremental sort, copied back | 5.13 (2.45) | 6.85 (3.26) | 8.78 (4.19) |
| incremental sort, two buffers | 4.85 (2.31) | 6.57 (3.13) | 7.79 (3.72) |
| tiles S = 1 | 21.1 (10.0) | 35.8 (17.1) | 59.8 (28.5) |
| tiles S = 2 | 14.4 (6.85) | 29.4 (14.0) | 47.3 (22.6) |
| tiles S = 4 | 37.3 (17.8) | 47.7 (22.8) | 30.4 (14.5) |
| tiles S = 8 | 184 (87.7) | 372 (178) | 286 (136) |
