128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 43.8 (2.61) | 55.9 (3.33) |  |
| atomics 4 × 4 × 4, sorted particles | 34.4 (2.05) | 44.9 (2.67) |  |
| atomics 6 × 6 × 6, shuffled particles | 209 (12.4) | 271 (16.1) |  |
| atomics 6 × 6 × 6, sorted particles | 163 (9.72) | 239 (14.2) |  |
| coloured tiles S = 5 | 720 (42.9) | 836 (49.8) | 779 (46.5) |
| coloured tiles S = 8 | 2095 (125) | 3755 (224) | 3447 (205) |
| engine sort_by_cell! | 10.2 (0.61) | 10.8 (0.65) | 12.3 (0.74) |
| incremental sort, copied back | 19.4 (1.16) | 21.8 (1.3) | 24.3 (1.45) |
| incremental sort, two buffers | 18.7 (1.12) | 20.7 (1.23) | 22.4 (1.34) |
| tiles S = 1 | 70.4 (4.2) | 97.1 (5.79) | 135 (8.03) |
| tiles S = 2 | 55.7 (3.32) | 70.0 (4.17) | 112 (6.69) |
| tiles S = 4 | 73.0 (4.35) | 85.8 (5.11) | 117 (6.98) |
| tiles S = 8 | 444 (26.5) | 474 (28.2) | 448 (26.7) |
