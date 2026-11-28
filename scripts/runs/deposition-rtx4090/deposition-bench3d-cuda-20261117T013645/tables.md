64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 4.9 (2.34) | 5.48 (2.62) |  |
| atomics 4 × 4 × 4, sorted particles | 4.25 (2.03) | 4.88 (2.33) |  |
| atomics 6 × 6 × 6, shuffled particles | 21.5 (10.2) | 21.9 (10.4) |  |
| atomics 6 × 6 × 6, sorted particles | 16.4 (7.82) | 22.4 (10.7) |  |
| engine sort_by_cell! | 1.13 (0.54) | 1.34 (0.64) | 2.15 (1.03) |
| incremental sort, scatter form, copied back | 4.24 (2.02) | 5.46 (2.6) | 7.16 (3.41) |
| incremental sort, scatter form, two buffers | 3.93 (1.88) | 4.96 (2.36) | 6.42 (3.06) |
| patch in registers, 5 × 6 × 6 per component | 2.69 (1.28) | 13.7 (6.52) | 109 (52.1) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 1.65 (0.78) | 7.02 (3.35) | 34.7 (16.5) |
| tiles S = 2 | 14.3 (6.82) | 29.3 (14.0) | 47.4 (22.6) |
| tiles S = 4 | 37.3 (17.8) | 47.6 (22.7) | 30.3 (14.5) |
