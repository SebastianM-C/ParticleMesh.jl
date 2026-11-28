128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 38.7 (2.31) | 98.2 (5.85) |
| atomics 4 × 4 × 4, sorted particles | 34.0 (2.03) | 40.1 (2.39) |
| atomics 6 × 6 × 6, shuffled particles | 167 (9.95) | 311 (18.5) |
| atomics 6 × 6 × 6, sorted particles | 133 (7.96) | 187 (11.2) |
| engine sort_by_cell! | 18.9 (1.13) | 21.8 (1.3) |
| incremental sort, scatter form, copied back | 37.5 (2.24) | 47.3 (2.82) |
| incremental sort, scatter form, two buffers | 35.3 (2.1) | 43.7 (2.6) |
| patch in registers, 5 × 6 × 6 per component | 19.4 (1.16) | 102 (6.07) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 11.6 (0.69) | 48.4 (2.89) |
| tiles S = 2 | 153 (9.11) | 250 (14.9) |
| tiles S = 4 | 152 (9.08) | 253 (15.1) |
