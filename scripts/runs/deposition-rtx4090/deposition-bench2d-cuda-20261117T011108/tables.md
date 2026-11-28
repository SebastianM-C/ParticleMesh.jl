Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.055 | 0.089 |  |  |
| atomics 4 × 4, sorted particles | 0.031 | 0.08 |  |  |
| atomics 4 × 4, state of a Fast run | 0.032 | 0.081 |  |  |
| coloured tiles S = 16 | 14.3 | 31.8 | 31.6 | 79.2 |
| coloured tiles S = 5 | 3.26 | 6.2 | 6.47 | 16.0 |
| coloured tiles S = 8 | 6.34 | 11.8 | 13.0 | 26.3 |
| engine atomics, shuffled particles | 0.14 | 0.33 |  |  |
| engine atomics, sorted particles | 0.076 | 0.31 |  |  |
| engine atomics, state of a Fast run | 0.075 | 0.31 |  |  |
| engine sort: keys and sortperm! alone | 0.079 | 0.076 | 0.08 | 0.079 |
| engine sort_by_cell! | 0.16 | 0.15 | 0.16 | 0.18 |
| engine: patch + reduce | 0.058 | 0.41 | 0.23 | 1.57 |
| engine: patch kernel alone | 0.051 | 0.4 | 0.18 | 1.53 |
| incremental sort, copied back | 0.12 | 0.12 | 0.13 | 0.16 |
| incremental sort, two buffers | 0.079 | 0.088 | 0.097 | 0.12 |
| patch, factored stencil | 0.033 | 0.19 | 0.14 | 0.86 |
| patch, nearest-node binning (5 × 5) | 0.042 | 0.31 | 0.13 | 1.15 |
| patch, one component per launch | 0.065 | 0.44 | 0.097 | 1.0 |
| push | 0.024 | 0.068 | 0.045 | 0.18 |
| tiles S = 1 | 0.29 | 0.41 | 0.45 | 0.61 |
| tiles S = 1, cell frame | 0.54 | 0.43 | 0.81 | 1.03 |
| tiles S = 16 | 8.91 | 12.5 | 12.9 | 22.7 |
| tiles S = 2 | 0.87 | 1.18 | 1.09 | 1.56 |
| tiles S = 4 | 1.62 | 4.01 | 4.39 | 4.97 |
| tiles S = 8 | 2.57 | 5.2 | 4.86 | 11.3 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.63 | 0.96 |  |  |
| atomics 4 × 4, sorted particles | 0.61 | 0.91 |  |  |
| atomics 4 × 4, state of a Fast run | 0.62 | 0.91 |  |  |
| coloured tiles S = 16 | 116 | 192 | 216 | 429 |
| coloured tiles S = 5 | 19.3 | 50.7 | 91.4 | 123 |
| coloured tiles S = 8 | 36.1 | 81.0 | 77.9 | 181 |
| engine atomics, shuffled particles | 1.97 | 3.74 |  |  |
| engine atomics, sorted particles | 2.23 | 3.62 |  |  |
| engine atomics, state of a Fast run | 2.23 | 3.57 |  |  |
| engine sort: keys and sortperm! alone | 0.34 | 0.33 | 0.34 | 0.34 |
| engine sort_by_cell! | 0.52 | 0.62 | 0.69 | 1.12 |
| engine: patch + reduce | 0.25 | 2.09 | 3.52 | 12.3 |
| engine: patch kernel alone | 0.24 | 2.04 | 3.45 | 12.2 |
| incremental sort, copied back | 0.69 | 1.72 | 2.27 | 3.21 |
| incremental sort, two buffers | 0.57 | 1.52 | 1.96 | 2.69 |
| patch, factored stencil | 0.14 | 0.99 | 2.94 | 10.8 |
| patch, nearest-node binning (5 × 5) | 0.15 | 1.36 | 1.27 | 7.4 |
| patch, one component per launch | 0.35 | 1.71 | 0.8 | 4.97 |
| push | 0.19 | 0.48 | 1.06 | 2.34 |
| tiles S = 1 | 1.47 | 3.08 | 5.19 | 7.06 |
| tiles S = 1, cell frame | 3.31 | 4.38 | 9.21 | 14.8 |
| tiles S = 16 | 36.7 | 75.4 | 70.2 | 162 |
| tiles S = 2 | 2.66 | 4.36 | 3.7 | 6.17 |
| tiles S = 4 | 11.8 | 15.6 | 14.2 | 21.8 |
| tiles S = 8 | 23.8 | 56.8 | 62.1 | 72.5 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 2.36 | 3.25 |  |  |
| atomics 4 × 4, sorted particles | 2.41 | 3.36 |  |  |
| atomics 4 × 4, state of a Fast run | 2.43 | 3.39 |  |  |
| coloured tiles S = 16 | 179 | 332 | 375 | 737 |
| coloured tiles S = 5 | 34.9 | 108 | 90.5 | 143 |
| coloured tiles S = 8 | 94.8 | 242 | 260 | 358 |
| engine atomics, shuffled particles | 7.74 | 14.6 |  |  |
| engine atomics, sorted particles | 9.07 | 13.7 |  |  |
| engine atomics, state of a Fast run | 9.01 | 13.6 |  |  |
| engine sort: keys and sortperm! alone | 2.84 | 2.83 | 2.82 | 2.83 |
| engine sort_by_cell! | 4.0 | 4.61 | 5.36 | 7.44 |
| engine: patch + reduce | 0.94 | 7.51 | 15.4 | 47.8 |
| engine: patch kernel alone | 0.8 | 7.25 | 15.0 | 47.2 |
| incremental sort, copied back | 5.06 | 7.94 | 10.3 | 13.7 |
| incremental sort, two buffers | 4.55 | 7.12 | 9.08 | 11.8 |
| patch, factored stencil | 0.65 | 3.64 | 13.4 | 44.0 |
| patch, nearest-node binning (5 × 5) | 0.69 | 5.3 | 5.37 | 29.8 |
| patch, one component per launch | 1.38 | 4.86 | 2.9 | 18.3 |
| push | 0.75 | 1.71 | 4.14 | 8.93 |
| tiles S = 1 | 8.05 | 11.6 | 20.8 | 24.4 |
| tiles S = 1, cell frame | 14.6 | 17.1 | 36.6 | 59.1 |
| tiles S = 16 | 96.8 | 239 | 244 | 351 |
| tiles S = 2 | 6.11 | 11.9 | 21.4 | 30.6 |
| tiles S = 4 | 11.9 | 18.9 | 14.3 | 25.9 |
| tiles S = 8 | 46.8 | 71.2 | 60.5 | 93.7 |

