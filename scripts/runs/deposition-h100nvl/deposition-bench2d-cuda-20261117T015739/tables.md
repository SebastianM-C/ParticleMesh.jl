Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| engine sort: keys and sortperm! alone | 1.91 | 1.91 | 1.9 | 1.92 |
| engine sort_by_cell! | 2.54 | 2.7 | 2.86 | 3.31 |
| incremental sort, permutation form, copied back | 0.89 | 1.03 | 1.19 | 1.65 |
| incremental sort, permutation form, the permutation alone | 0.3 | 0.31 | 0.31 | 0.31 |
| incremental sort, permutation form, two buffers | 0.71 | 0.76 | 0.83 | 1.04 |

