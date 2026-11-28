128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| engine sort: keys and sortperm! alone | 11.4 (0.68) | 11.4 (0.68) |
| engine sort_by_cell! | 19.0 (1.13) | 21.8 (1.3) |
| incremental sort, permutation form, copied back | 13.6 (0.81) | 16.5 (0.98) |
| incremental sort, permutation form, the permutation alone | 7.88 (0.47) | 7.88 (0.47) |
| incremental sort, permutation form, two buffers | 11.5 (0.69) | 12.9 (0.77) |
