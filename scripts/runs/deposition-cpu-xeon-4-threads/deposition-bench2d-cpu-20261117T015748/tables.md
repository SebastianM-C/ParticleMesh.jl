Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| engine sort: keys and sortperm! alone | 13.9 | 14.2 | 14.0 | 14.6 |
| engine sort_by_cell! | 24.3 | 34.6 | 37.4 | 59.7 |
| engine: patch + reduce | 16.0 | 15.6 | 89.7 | 102 |
| engine: patch kernel alone | 14.4 | 13.5 | 86.4 | 93.0 |
| incremental sort, copied back | 10.6 | 17.0 | 29.1 | 49.9 |
| incremental sort, permutation form, copied back | 14.1 | 24.0 | 31.2 | 56.4 |
| incremental sort, permutation form, the permutation alone | 5.42 | 5.36 | 5.39 | 5.27 |
| incremental sort, permutation form, two buffers | 8.51 | 9.47 | 12.0 | 16.0 |
| incremental sort, scatter form, copied back | 12.0 | 21.1 | 28.8 | 51.5 |
| incremental sort, scatter form, two buffers | 7.06 | 6.94 | 9.03 | 10.8 |
| incremental sort, two buffers | 4.77 | 4.67 | 6.51 | 10.3 |
| patch, factored stencil | 13.8 | 16.7 | 65.7 | 83.1 |
| patch, nearest-node binning (5 × 5) | 12.1 | 14.1 | 58.5 | 69.7 |
| patch, nearest-node binning, factored stencil | 11.8 | 12.8 | 45.2 | 52.1 |
| patch, nearest-node binning, one component per launch | 21.1 | 22.2 | 59.9 | 72.8 |
| patch, one component per launch | 28.5 | 35.5 | 97.5 | 129 |

