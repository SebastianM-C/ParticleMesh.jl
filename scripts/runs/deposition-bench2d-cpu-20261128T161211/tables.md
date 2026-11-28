Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 8.59 | 6.81 |  |  |
| atomics 4 × 4, sorted particles | 3.54 | 3.53 |  |  |
| atomics 4 × 4, state of a Fast run | 3.63 | 3.46 |  |  |
| coloured tiles S = 16 | 2.79 | 3.24 | 7.16 | 7.91 |
| coloured tiles S = 5 | 1.04 | 0.91 | 2.33 | 2.69 |
| coloured tiles S = 8 | 1.35 | 2.12 | 6.26 | 6.67 |
| coloured tiles S = 8, work-groups of one | 1.23 | 0.74 | 1.94 | 2.47 |
| engine atomics, shuffled particles | 10.6 | 7.3 |  |  |
| engine atomics, sorted particles | 4.3 | 4.16 |  |  |
| engine atomics, state of a Fast run | 3.7 | 3.27 |  |  |
| engine resort_by_cell! | 1.18 | 1.17 | 1.38 | 1.76 |
| engine sort: keys and sortperm! alone | 1.16 | 0.81 | 0.92 | 0.97 |
| engine sort: keys, sort! (the default sort) and decode alone | 0.62 | 0.57 | 0.57 | 0.68 |
| engine sort_by_cell! | 0.92 | 0.74 | 0.96 | 1.19 |
| engine sort_by_cell!, node bins | 1.06 | 0.81 | 0.98 | 1.53 |
| engine sort_by_cell!, node bins, from the cells' order | 1.05 | 1.05 | 1.17 | 1.67 |
| engine sort_by_cell!, workspace with append | 0.84 | 0.73 | 0.87 | 1.28 |
| engine: patch + reduce | 1.06 | 1.54 | 5.14 | 6.97 |
| engine: patch + reduce, 1 per launch | 1.73 | 2.26 | 6.0 | 10.5 |
| engine: patch + reduce, 2 per launch | 1.75 | 1.78 | 5.95 | 8.54 |
| engine: patch + reduce, node bins | 0.84 | 1.12 | 3.48 | 4.99 |
| engine: patch + reduce, node bins on y | 0.93 | 1.45 | 4.52 | 4.34 |
| engine: patch kernel alone | 0.65 | 0.97 | 4.69 | 5.0 |
| incremental sort, copied back | 1.15 | 1.49 | 1.57 | 2.6 |
| incremental sort, permutation form, copied back | 1.57 | 2.17 | 2.54 | 3.16 |
| incremental sort, permutation form, the permutation alone | 1.11 | 0.97 | 1.0 | 1.12 |
| incremental sort, permutation form, two buffers | 1.15 | 1.2 | 1.57 | 1.55 |
| incremental sort, scatter form, copied back | 1.4 | 1.86 | 2.24 | 3.24 |
| incremental sort, scatter form, two buffers | 0.95 | 1.02 | 1.25 | 1.4 |
| incremental sort, two buffers | 0.5 | 0.63 | 0.67 | 0.72 |
| patch, factored stencil | 1.18 | 1.33 | 4.32 | 6.69 |
| patch, nearest-node binning (5 × 5) | 0.81 | 1.2 | 2.61 | 4.69 |
| patch, nearest-node binning, factored stencil | 0.92 | 1.03 | 3.05 | 4.69 |
| patch, nearest-node binning, one component per launch | 1.26 | 1.58 | 3.49 | 5.77 |
| patch, one component per launch | 1.78 | 2.81 | 8.48 | 9.65 |
| push | 1.08 | 1.23 | 3.06 | 3.3 |
| tiles S = 1 | 1.13 | 1.18 | 2.79 | 3.94 |
| tiles S = 1, cell frame | 1.43 | 2.13 | 5.03 | 8.24 |
| tiles S = 16 | 1.45 | 1.51 | 3.78 | 4.07 |
| tiles S = 2 | 0.81 | 1.02 | 2.36 | 3.73 |
| tiles S = 4 | 0.85 | 0.98 | 2.21 | 2.61 |
| tiles S = 4, work-groups of one | 0.83 | 0.81 | 2.78 | 2.26 |
| tiles S = 8 | 1.09 | 0.87 | 3.22 | 2.36 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 111 | 133 |  |  |
| atomics 4 × 4, sorted particles | 47.1 | 50.1 |  |  |
| atomics 4 × 4, state of a Fast run | 53.1 | 48.0 |  |  |
| coloured tiles S = 16 | 23.3 | 24.3 | 57.8 | 62.5 |
| coloured tiles S = 5 | 16.8 | 17.7 | 32.5 | 42.3 |
| coloured tiles S = 8 | 19.0 | 18.8 | 29.7 | 32.5 |
| coloured tiles S = 8, work-groups of one | 12.6 | 13.9 | 28.7 | 30.7 |
| engine atomics, shuffled particles | 140 | 159 |  |  |
| engine atomics, sorted particles | 51.9 | 61.8 |  |  |
| engine atomics, state of a Fast run | 55.2 | 53.6 |  |  |
| engine resort_by_cell! | 10.4 | 12.5 | 12.6 | 22.4 |
| engine sort: keys and sortperm! alone | 14.7 | 10.6 | 12.6 | 17.0 |
| engine sort: keys, sort! (the default sort) and decode alone | 10.8 | 8.97 | 9.67 | 8.67 |
| engine sort_by_cell! | 16.7 | 13.5 | 16.0 | 25.7 |
| engine sort_by_cell!, node bins | 18.5 | 15.6 | 18.6 | 25.7 |
| engine sort_by_cell!, node bins, from the cells' order | 17.8 | 16.2 | 21.6 | 33.5 |
| engine sort_by_cell!, workspace with append | 14.9 | 15.3 | 17.1 | 22.6 |
| engine: patch + reduce | 16.2 | 16.8 | 55.9 | 81.1 |
| engine: patch + reduce, 1 per launch | 28.9 | 38.7 | 94.9 | 149 |
| engine: patch + reduce, 2 per launch | 24.3 | 30.9 | 86.0 | 103 |
| engine: patch + reduce, node bins | 12.9 | 12.3 | 40.0 | 53.6 |
| engine: patch + reduce, node bins on y | 12.9 | 11.5 | 49.0 | 71.1 |
| engine: patch kernel alone | 12.9 | 14.5 | 51.4 | 73.7 |
| incremental sort, copied back | 13.9 | 17.3 | 25.8 | 52.8 |
| incremental sort, permutation form, copied back | 17.6 | 23.5 | 37.1 | 59.4 |
| incremental sort, permutation form, the permutation alone | 4.54 | 5.16 | 5.13 | 4.76 |
| incremental sort, permutation form, two buffers | 9.96 | 10.3 | 13.3 | 18.3 |
| incremental sort, scatter form, copied back | 16.3 | 19.0 | 27.8 | 54.7 |
| incremental sort, scatter form, two buffers | 7.95 | 6.65 | 9.92 | 12.4 |
| incremental sort, two buffers | 4.54 | 4.63 | 6.39 | 11.0 |
| patch, factored stencil | 15.6 | 15.4 | 58.8 | 79.9 |
| patch, nearest-node binning (5 × 5) | 11.5 | 10.5 | 36.9 | 44.4 |
| patch, nearest-node binning, factored stencil | 11.2 | 10.4 | 38.7 | 43.9 |
| patch, nearest-node binning, one component per launch | 19.3 | 19.8 | 52.6 | 67.7 |
| patch, one component per launch | 33.4 | 34.3 | 88.8 | 109 |
| push | 17.0 | 17.5 | 41.1 | 44.3 |
| tiles S = 1 | 14.2 | 16.1 | 34.7 | 43.8 |
| tiles S = 1, cell frame | 22.8 | 21.5 | 62.8 | 71.2 |
| tiles S = 16 | 11.6 | 13.1 | 29.9 | 51.0 |
| tiles S = 2 | 12.1 | 17.1 | 31.0 | 36.7 |
| tiles S = 4 | 12.9 | 13.2 | 30.5 | 36.7 |
| tiles S = 4, work-groups of one | 14.5 | 12.3 | 29.2 | 33.3 |
| tiles S = 8 | 14.4 | 13.3 | 38.3 | 39.8 |

