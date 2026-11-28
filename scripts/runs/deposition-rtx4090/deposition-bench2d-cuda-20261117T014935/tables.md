Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| engine sort: keys and sortperm! alone | 0.076 | 0.077 | 0.075 | 0.076 |
| engine sort_by_cell! | 0.13 | 0.14 | 0.13 | 0.15 |
| incremental sort, permutation form, copied back | 0.14 | 0.14 | 0.13 | 0.14 |
| incremental sort, permutation form, the permutation alone | 0.047 | 0.044 | 0.045 | 0.045 |
| incremental sort, permutation form, two buffers | 0.081 | 0.075 | 0.073 | 0.075 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| engine sort: keys and sortperm! alone | 0.33 | 0.34 | 0.33 | 0.34 |
| engine sort_by_cell! | 0.52 | 0.61 | 0.69 | 1.09 |
| incremental sort, permutation form, copied back | 0.38 | 0.53 | 0.7 | 1.18 |
| incremental sort, permutation form, the permutation alone | 0.11 | 0.11 | 0.1 | 0.11 |
| incremental sort, permutation form, two buffers | 0.23 | 0.32 | 0.41 | 0.64 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| engine sort: keys and sortperm! alone | 2.83 | 2.83 | 2.81 | 2.82 |
| engine sort_by_cell! | 3.98 | 4.6 | 5.36 | 7.44 |
| incremental sort, permutation form, copied back | 1.39 | 2.16 | 2.85 | 4.81 |
| incremental sort, permutation form, the permutation alone | 0.4 | 0.4 | 0.4 | 0.44 |
| incremental sort, permutation form, two buffers | 0.88 | 1.33 | 1.68 | 2.69 |

