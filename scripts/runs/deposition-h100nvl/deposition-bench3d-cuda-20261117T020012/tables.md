128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| engine sort: keys and sortperm! alone | 7.42 (0.44) | 7.42 (0.44) | 7.42 (0.44) |
| engine sort_by_cell! | 10.2 (0.61) | 10.9 (0.65) | 12.3 (0.74) |
| incremental sort, permutation form, copied back | 8.98 (0.54) | 9.63 (0.57) | 11.1 (0.66) |
| incremental sort, permutation form, the permutation alone | 6.45 (0.38) | 6.44 (0.38) | 6.45 (0.38) |
| incremental sort, permutation form, two buffers | 8.27 (0.49) | 8.55 (0.51) | 9.22 (0.55) |
