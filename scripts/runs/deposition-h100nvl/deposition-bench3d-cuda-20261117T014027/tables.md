128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 43.8 (2.61) | 56.0 (3.34) |  |
| atomics 4 × 4 × 4, sorted particles | 34.5 (2.05) | 45.0 (2.68) |  |
| atomics 6 × 6 × 6, shuffled particles | 209 (12.4) | 272 (16.2) |  |
| atomics 6 × 6 × 6, sorted particles | 164 (9.75) | 238 (14.2) |  |
| engine sort_by_cell! | 10.2 (0.61) | 10.9 (0.65) | 12.3 (0.73) |
| incremental sort, scatter form, copied back | 19.6 (1.17) | 22.9 (1.36) | 25.5 (1.52) |
| incremental sort, scatter form, two buffers | 18.8 (1.12) | 21.7 (1.29) | 23.6 (1.41) |
| patch in registers, 5 × 6 × 6 per component | 11.6 (0.69) | 66.6 (3.97) | 339 (20.2) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 6.63 (0.4) | 12.1 (0.72) | 175 (10.4) |
| tiles S = 2 | 56.1 (3.34) | 70.0 (4.17) | 113 (6.71) |
| tiles S = 4 | 72.8 (4.34) | 85.8 (5.11) | 117 (6.99) |
