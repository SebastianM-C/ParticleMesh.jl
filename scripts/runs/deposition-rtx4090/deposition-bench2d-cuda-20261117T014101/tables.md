Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.057 | 0.099 |  |  |
| atomics 4 × 4, sorted particles | 0.032 | 0.088 |  |  |
| engine atomics, shuffled particles | 0.15 | 0.36 |  |  |
| engine atomics, sorted particles | 0.082 | 0.33 |  |  |
| engine sort: keys and sortperm! alone | 0.08 | 0.082 | 0.081 | 0.081 |
| engine sort_by_cell! | 0.13 | 0.13 | 0.14 | 0.16 |
| engine: patch + reduce | 0.055 | 0.41 | 0.2 | 1.57 |
| engine: patch kernel alone | 0.048 | 0.4 | 0.18 | 1.53 |
| incremental sort, copied back | 0.1 | 0.11 | 0.13 | 0.17 |
| incremental sort, scatter form, copied back | 0.097 | 0.099 | 0.13 | 0.16 |
| incremental sort, scatter form, two buffers | 0.06 | 0.07 | 0.097 | 0.11 |
| incremental sort, two buffers | 0.076 | 0.084 | 0.097 | 0.12 |
| patch, factored stencil | 0.03 | 0.19 | 0.13 | 0.85 |
| patch, nearest-node binning (5 × 5) | 0.041 | 0.31 | 0.13 | 1.14 |
| patch, nearest-node binning, factored stencil | 0.028 | 0.16 | 0.086 | 0.67 |
| patch, nearest-node binning, one component per launch | 0.052 | 0.4 | 0.091 | 0.77 |
| patch, one component per launch | 0.064 | 0.43 | 0.097 | 1.0 |
| push | 0.022 | 0.065 | 0.044 | 0.18 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.64 | 0.95 |  |  |
| atomics 4 × 4, sorted particles | 0.61 | 0.89 |  |  |
| engine atomics, shuffled particles | 1.96 | 3.72 |  |  |
| engine atomics, sorted particles | 2.2 | 3.62 |  |  |
| engine sort: keys and sortperm! alone | 0.34 | 0.32 | 0.34 | 0.34 |
| engine sort_by_cell! | 0.52 | 0.61 | 0.69 | 1.11 |
| engine: patch + reduce | 0.25 | 2.08 | 3.51 | 12.3 |
| engine: patch kernel alone | 0.24 | 2.03 | 3.45 | 12.1 |
| incremental sort, copied back | 0.69 | 1.76 | 2.29 | 3.16 |
| incremental sort, scatter form, copied back | 0.91 | 1.87 | 2.54 | 3.48 |
| incremental sort, scatter form, two buffers | 0.77 | 1.69 | 2.23 | 2.93 |
| incremental sort, two buffers | 0.58 | 1.56 | 1.99 | 2.64 |
| patch, factored stencil | 0.13 | 0.99 | 2.95 | 10.8 |
| patch, nearest-node binning (5 × 5) | 0.15 | 1.36 | 1.29 | 7.47 |
| patch, nearest-node binning, factored stencil | 0.13 | 0.74 | 0.81 | 6.38 |
| patch, nearest-node binning, one component per launch | 0.28 | 1.32 | 0.7 | 3.73 |
| patch, one component per launch | 0.35 | 1.7 | 0.8 | 4.96 |
| push | 0.19 | 0.48 | 1.06 | 2.35 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 2.41 | 3.27 |  |  |
| atomics 4 × 4, sorted particles | 2.39 | 3.34 |  |  |
| engine atomics, shuffled particles | 7.8 | 14.7 |  |  |
| engine atomics, sorted particles | 9.09 | 13.7 |  |  |
| engine sort: keys and sortperm! alone | 2.83 | 2.82 | 2.83 | 2.83 |
| engine sort_by_cell! | 4.0 | 4.59 | 5.38 | 7.47 |
| engine: patch + reduce | 0.94 | 7.52 | 15.4 | 47.9 |
| engine: patch kernel alone | 0.81 | 7.27 | 15.0 | 47.4 |
| incremental sort, copied back | 5.05 | 7.93 | 10.3 | 13.6 |
| incremental sort, scatter form, copied back | 5.5 | 8.09 | 10.8 | 14.4 |
| incremental sort, scatter form, two buffers | 5.01 | 7.31 | 9.65 | 12.5 |
| incremental sort, two buffers | 4.53 | 7.12 | 9.09 | 11.7 |
| patch, factored stencil | 0.64 | 3.64 | 13.4 | 44.0 |
| patch, nearest-node binning (5 × 5) | 0.69 | 5.3 | 5.39 | 29.9 |
| patch, nearest-node binning, factored stencil | 0.57 | 2.87 | 3.32 | 26.3 |
| patch, nearest-node binning, one component per launch | 2.05 | 3.99 | 2.88 | 13.1 |
| patch, one component per launch | 1.37 | 4.87 | 2.92 | 18.2 |
| push | 0.76 | 1.7 | 4.15 | 8.97 |

