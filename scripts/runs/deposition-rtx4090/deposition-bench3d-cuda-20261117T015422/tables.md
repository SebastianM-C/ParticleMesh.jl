64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| engine sort: keys and sortperm! alone | 0.67 (0.32) | 0.67 (0.32) | 0.67 (0.32) |
| engine sort_by_cell! | 1.13 (0.54) | 1.34 (0.64) | 2.17 (1.03) |
| incremental sort, permutation form, copied back | 1.67 (0.8) | 2.03 (0.97) | 2.82 (1.34) |
| incremental sort, permutation form, the permutation alone | 1.06 (0.51) | 1.07 (0.51) | 1.07 (0.51) |
| incremental sort, permutation form, two buffers | 1.37 (0.65) | 1.53 (0.73) | 1.97 (0.94) |
