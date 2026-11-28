256 × 256 × 256 cells, 8 particles per cell, 134217728 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` |
|---|---|
| engine sort: keys and sortperm! alone | 75.4 (0.56) |
| engine sort_by_cell! | 93.3 (0.69) |
| incremental sort, permutation form, copied back | 70.9 (0.53) |
| incremental sort, permutation form, the permutation alone | 51.9 (0.39) |
| incremental sort, permutation form, two buffers | 65.9 (0.49) |
