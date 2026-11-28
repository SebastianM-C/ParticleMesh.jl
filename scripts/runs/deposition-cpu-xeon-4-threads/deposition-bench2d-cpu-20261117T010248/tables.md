Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 8.33 | 9.81 |  |  |
| atomics 4 × 4, sorted particles | 2.92 | 4.68 |  |  |
| atomics 4 × 4, state of a Fast run | 2.83 | 3.54 |  |  |
| coloured tiles S = 16 | 2.59 | 3.06 | 6.99 | 7.48 |
| coloured tiles S = 5 | 0.98 | 1.09 | 2.2 | 2.97 |
| coloured tiles S = 8 | 1.39 | 1.47 | 4.58 | 4.08 |
| coloured tiles S = 8, work-groups of one | 0.82 | 0.81 | 1.78 | 2.55 |
| engine atomics, shuffled particles | 22.2 | 25.6 |  |  |
| engine atomics, sorted particles | 8.84 | 9.61 |  |  |
| engine atomics, state of a Fast run | 9.48 | 10.2 |  |  |
| engine sort: keys and sortperm! alone | 0.96 | 0.96 | 0.82 | 0.91 |
| engine sort_by_cell! | 1.74 | 2.07 | 2.09 | 4.2 |
| engine: patch + reduce | 1.05 | 1.03 | 5.49 | 7.17 |
| engine: patch kernel alone | 0.77 | 0.74 | 4.75 | 5.41 |
| incremental sort, copied back | 1.13 | 1.69 | 1.82 | 3.09 |
| incremental sort, two buffers | 0.46 | 0.53 | 0.58 | 0.63 |
| patch, factored stencil | 1.0 | 1.5 | 4.11 | 6.09 |
| patch, nearest-node binning (5 × 5) | 0.74 | 0.92 | 3.65 | 4.32 |
| patch, one component per launch | 1.73 | 2.13 | 5.57 | 8.26 |
| push | 0.95 | 1.08 | 2.7 | 2.76 |
| tiles S = 1 | 1.0 | 2.0 | 2.22 | 2.96 |
| tiles S = 1, cell frame | 1.45 | 1.92 | 3.7 | 4.6 |
| tiles S = 16 | 1.48 | 1.73 | 3.59 | 4.2 |
| tiles S = 2 | 0.88 | 0.91 | 1.88 | 2.29 |
| tiles S = 4 | 0.96 | 1.16 | 1.98 | 2.06 |
| tiles S = 4, work-groups of one | 0.99 | 1.16 | 1.79 | 2.08 |
| tiles S = 8 | 1.14 | 0.77 | 1.83 | 2.27 |

