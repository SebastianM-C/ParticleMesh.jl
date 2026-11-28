Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.71 | 1.35 |  |  |
| atomics 4 × 4, sorted particles | 0.74 | 1.14 |  |  |
| atomics 4 × 4, state of a Fast run | 0.75 | 1.15 |  |  |
| coloured tiles S = 16 | 139 | 217 | 240 | 477 |
| coloured tiles S = 5 | 21.9 | 55.4 | 99.3 | 134 |
| coloured tiles S = 8 | 42.8 | 90.5 | 85.5 | 199 |
| engine atomics, shuffled particles | 0.67 | 1.17 |  |  |
| engine atomics, sorted particles | 0.79 | 1.04 |  |  |
| engine atomics, state of a Fast run | 0.86 | 1.05 |  |  |
| engine resort_by_cell! | 0.35 | 0.48 | 0.58 | 0.91 |
| engine sort: keys and sortperm! alone | 0.48 | 0.48 | 0.44 | 0.44 |
| engine sort: keys, sort! (merge sort) and decode alone | 0.47 | 0.47 | 0.43 | 0.43 |
| engine sort: keys, sort! (radix sort) and decode alone | 0.42 | 0.41 | 0.39 | 0.39 |
| engine sort_by_cell! | 0.62 | 0.73 | 0.82 | 1.15 |
| engine sort_by_cell!, node bins | 0.62 | 0.76 | 0.87 | 1.24 |
| engine sort_by_cell!, node bins, from the cells' order | 0.62 | 0.77 | 0.86 | 1.25 |
| engine sort_by_cell!, workspace with append | 0.61 | 0.73 | 0.82 | 1.17 |
| engine: patch + reduce | 0.18 | 1.47 | 13.8 | 52.4 |
| engine: patch + reduce, 1 per launch | 0.39 | 2.05 | 15.4 | 67.1 |
| engine: patch + reduce, 2 per launch | 0.31 | 1.69 | 14.6 | 60.0 |
| engine: patch + reduce, node bins | 0.15 | 1.18 | 7.07 | 31.5 |
| engine: patch + reduce, node bins on y | 0.14 | 1.35 | 10.2 | 40.5 |
| engine: patch kernel alone | 0.17 | 1.4 | 14.2 | 52.2 |
| incremental sort, copied back | 1.03 | 2.31 | 2.88 | 3.96 |
| incremental sort, permutation form, copied back | 0.49 | 0.69 | 0.93 | 1.62 |
| incremental sort, permutation form, the permutation alone | 0.14 | 0.14 | 0.14 | 0.13 |
| incremental sort, permutation form, two buffers | 0.31 | 0.42 | 0.53 | 0.91 |
| incremental sort, scatter form, copied back | 1.14 | 2.49 | 3.32 | 4.58 |
| incremental sort, scatter form, two buffers | 0.97 | 2.1 | 2.89 | 3.89 |
| incremental sort, two buffers | 0.86 | 2.04 | 2.45 | 3.19 |
| patch, factored stencil | 0.19 | 1.53 | 2.43 | 17.3 |
| patch, nearest-node binning (5 × 5) | 0.15 | 1.11 | 7.12 | 31.0 |
| patch, nearest-node binning, factored stencil | 0.15 | 1.11 | 0.83 | 8.69 |
| patch, nearest-node binning, one component per launch | 0.35 | 1.91 | 0.85 | 5.48 |
| patch, one component per launch | 0.4 | 2.25 | 0.97 | 7.68 |
| push | 0.087 | 0.67 | 0.44 | 6.05 |
| tiles S = 1 | 1.85 | 2.59 | 6.44 | 7.35 |
| tiles S = 1, cell frame | 4.55 | 5.23 | 13.6 | 19.9 |
| tiles S = 16 | 42.5 | 84.0 | 77.2 | 178 |
| tiles S = 2 | 2.85 | 5.0 | 4.63 | 7.14 |
| tiles S = 4 | 12.7 | 18.6 | 15.3 | 24.1 |
| tiles S = 8 | 26.0 | 61.8 | 67.5 | 78.7 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 2.92 | 4.79 |  |  |
| atomics 4 × 4, sorted particles | 2.95 | 4.66 |  |  |
| atomics 4 × 4, state of a Fast run | 3.26 | 4.65 |  |  |
| coloured tiles S = 16 | 197 | 365 | 412 | 810 |
| coloured tiles S = 5 | 37.9 | 117 | 98.2 | 157 |
| coloured tiles S = 8 | 103 | 265 | 283 | 393 |
| engine atomics, shuffled particles | 2.69 | 4.46 |  |  |
| engine atomics, sorted particles | 3.18 | 4.05 |  |  |
| engine atomics, state of a Fast run | 3.33 | 4.03 |  |  |
| engine resort_by_cell! | 1.23 | 1.71 | 2.27 | 3.53 |
| engine sort: keys and sortperm! alone | 3.22 | 3.22 | 3.22 | 3.24 |
| engine sort: keys, sort! (merge sort) and decode alone | 2.16 | 2.27 | 2.28 | 2.25 |
| engine sort: keys, sort! (radix sort) and decode alone | 1.39 | 1.4 | 1.39 | 1.38 |
| engine sort_by_cell! | 2.19 | 2.78 | 3.16 | 4.94 |
| engine sort_by_cell!, node bins | 2.29 | 2.84 | 3.36 | 5.57 |
| engine sort_by_cell!, node bins, from the cells' order | 2.28 | 2.82 | 3.36 | 5.53 |
| engine sort_by_cell!, workspace with append | 2.21 | 2.72 | 3.22 | 4.96 |
| engine: patch + reduce | 0.93 | 5.7 | 60.3 | 215 |
| engine: patch + reduce, 1 per launch | 1.62 | 7.69 | 69.4 | 276 |
| engine: patch + reduce, 2 per launch | 1.2 | 6.95 | 63.7 | 244 |
| engine: patch + reduce, node bins | 0.68 | 4.55 | 30.9 | 128 |
| engine: patch + reduce, node bins on y | 0.69 | 5.14 | 43.6 | 164 |
| engine: patch kernel alone | 0.68 | 5.39 | 59.7 | 213 |
| incremental sort, copied back | 8.3 | 13.5 | 16.6 | 22.2 |
| incremental sort, permutation form, copied back | 1.87 | 3.1 | 4.43 | 7.83 |
| incremental sort, permutation form, the permutation alone | 0.45 | 0.44 | 0.45 | 0.45 |
| incremental sort, permutation form, two buffers | 1.17 | 1.85 | 2.37 | 3.95 |
| incremental sort, scatter form, copied back | 9.5 | 14.4 | 18.2 | 24.4 |
| incremental sort, scatter form, two buffers | 8.63 | 12.7 | 16.1 | 20.7 |
| incremental sort, two buffers | 7.41 | 11.9 | 14.7 | 18.2 |
| patch, factored stencil | 0.84 | 5.66 | 12.4 | 72.2 |
| patch, nearest-node binning (5 × 5) | 0.7 | 4.64 | 30.5 | 128 |
| patch, nearest-node binning, factored stencil | 0.7 | 4.62 | 3.63 | 37.4 |
| patch, nearest-node binning, one component per launch | 1.51 | 6.56 | 3.49 | 22.4 |
| patch, one component per launch | 1.6 | 7.98 | 3.73 | 30.0 |
| push | 0.48 | 2.65 | 1.71 | 23.0 |
| tiles S = 1 | 8.96 | 11.2 | 29.9 | 27.6 |
| tiles S = 1, cell frame | 19.3 | 19.0 | 53.9 | 65.8 |
| tiles S = 16 | 106 | 261 | 267 | 384 |
| tiles S = 2 | 9.06 | 25.3 | 27.0 | 36.1 |
| tiles S = 4 | 12.6 | 20.6 | 18.0 | 32.0 |
| tiles S = 8 | 50.7 | 77.2 | 66.7 | 102 |

