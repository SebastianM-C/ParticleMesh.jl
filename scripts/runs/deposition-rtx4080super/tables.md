RTX 4080 SUPER, commit 7741bab, run directories deposition-bench2d-cuda-20261117T010724 and deposition-bench3d-cuda-20261117T011743.


Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.056 | 0.09 |  |  |
| atomics 4 × 4, sorted particles | 0.028 | 0.08 |  |  |
| atomics 4 × 4, state of a Fast run | 0.028 | 0.081 |  |  |
| coloured tiles S = 16 | 15.8 | 34.9 | 32.4 | 79.4 |
| coloured tiles S = 5 | 3.22 | 6.13 | 6.57 | 16.1 |
| coloured tiles S = 8 | 6.65 | 12.6 | 13.1 | 26.3 |
| engine atomics, shuffled particles | 0.19 | 0.42 |  |  |
| engine atomics, sorted particles | 0.075 | 0.28 |  |  |
| engine atomics, state of a Fast run | 0.078 | 0.28 |  |  |
| engine sort: keys and sortperm! alone | 0.064 | 0.064 | 0.064 | 0.064 |
| engine sort_by_cell! | 0.11 | 0.11 | 0.11 | 0.13 |
| engine: patch + reduce | 0.049 | 0.38 | 0.21 | 1.53 |
| engine: patch kernel alone | 0.043 | 0.38 | 0.21 | 1.5 |
| incremental sort, copied back | 0.079 | 0.079 | 0.096 | 0.14 |
| incremental sort, two buffers | 0.055 | 0.056 | 0.071 | 0.097 |
| patch, factored stencil | 0.026 | 0.18 | 0.17 | 0.96 |
| patch, nearest-node binning (5 × 5) | 0.04 | 0.26 | 0.13 | 1.12 |
| patch, one component per launch | 0.054 | 0.38 | 0.085 | 0.97 |
| push | 0.018 | 0.061 | 0.057 | 0.33 |
| tiles S = 1 | 0.27 | 0.38 | 0.47 | 0.57 |
| tiles S = 1, cell frame | 0.52 | 0.43 | 0.94 | 1.03 |
| tiles S = 16 | 9.47 | 13.3 | 13.3 | 22.8 |
| tiles S = 2 | 0.85 | 1.15 | 1.07 | 1.53 |
| tiles S = 4 | 1.59 | 4.11 | 4.34 | 4.9 |
| tiles S = 8 | 2.55 | 5.4 | 4.79 | 11.3 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 0.69 | 1.26 |  |  |
| atomics 4 × 4, sorted particles | 0.73 | 1.14 |  |  |
| atomics 4 × 4, state of a Fast run | 0.75 | 1.17 |  |  |
| coloured tiles S = 16 | 119 | 198 | 217 | 433 |
| coloured tiles S = 5 | 19.4 | 51.2 | 91.4 | 123 |
| coloured tiles S = 8 | 36.7 | 82.6 | 78.0 | 182 |
| engine atomics, shuffled particles | 2.26 | 5.05 |  |  |
| engine atomics, sorted particles | 3.22 | 4.87 |  |  |
| engine atomics, state of a Fast run | 3.14 | 4.98 |  |  |
| engine sort: keys and sortperm! alone | 0.46 | 0.46 | 0.46 | 0.46 |
| engine sort_by_cell! | 0.67 | 0.78 | 0.9 | 1.55 |
| engine: patch + reduce | 0.32 | 2.99 | 3.41 | 17.6 |
| engine: patch kernel alone | 0.3 | 2.89 | 3.21 | 18.0 |
| incremental sort, copied back | 1.02 | 2.36 | 2.67 | 4.11 |
| incremental sort, two buffers | 0.86 | 1.96 | 2.37 | 3.24 |
| patch, factored stencil | 0.18 | 1.41 | 2.6 | 16.8 |
| patch, nearest-node binning (5 × 5) | 0.21 | 1.89 | 1.28 | 9.9 |
| patch, one component per launch | 0.38 | 2.05 | 0.97 | 7.26 |
| push | 0.18 | 0.68 | 1.32 | 3.62 |
| tiles S = 1 | 1.71 | 2.33 | 6.32 | 6.74 |
| tiles S = 1, cell frame | 3.83 | 4.67 | 12.3 | 17.2 |
| tiles S = 16 | 37.1 | 78.1 | 70.3 | 171 |
| tiles S = 2 | 2.61 | 4.25 | 4.38 | 6.29 |
| tiles S = 4 | 11.7 | 16.3 | 14.2 | 21.9 |
| tiles S = 8 | 23.9 | 60.3 | 62.0 | 72.5 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 4.01 | 6.66 |  |  |
| atomics 4 × 4, sorted particles | 2.9 | 6.44 |  |  |
| atomics 4 × 4, state of a Fast run | 2.9 | 6.17 |  |  |
| coloured tiles S = 16 | 248 | 353 | 499 | 987 |
| coloured tiles S = 5 | 52.6 | 111 | 115 | 184 |
| coloured tiles S = 8 | 143 | 251 | 341 | 469 |
| engine atomics, shuffled particles | 11.4 | 27.6 |  |  |
| engine atomics, sorted particles | 15.4 | 24.6 |  |  |
| engine atomics, state of a Fast run | 12.6 | 24.1 |  |  |
| engine sort: keys and sortperm! alone | 5.0 | 4.23 | 5.58 | 5.64 |
| engine sort_by_cell! | 7.86 | 9.56 | 11.1 | 15.6 |
| engine: patch + reduce | 1.32 | 11.7 | 19.8 | 97.5 |
| engine: patch kernel alone | 1.13 | 11.6 | 20.1 | 95.6 |
| incremental sort, copied back | 11.8 | 16.5 | 19.6 | 26.3 |
| incremental sort, two buffers | 10.2 | 13.3 | 16.2 | 21.4 |
| patch, factored stencil | 0.84 | 5.48 | 17.2 | 89.2 |
| patch, nearest-node binning (5 × 5) | 0.97 | 8.13 | 7.43 | 51.5 |
| patch, one component per launch | 1.59 | 7.53 | 4.72 | 36.2 |
| push | 0.65 | 2.59 | 6.25 | 19.3 |
| tiles S = 1 | 11.8 | 11.1 | 34.0 | 33.3 |
| tiles S = 1, cell frame | 26.3 | 17.4 | 63.7 | 82.2 |
| tiles S = 16 | 147 | 248 | 324 | 481 |
| tiles S = 2 | 13.5 | 23.7 | 30.2 | 46.8 |
| tiles S = 4 | 17.5 | 19.3 | 21.0 | 39.5 |
| tiles S = 8 | 70.7 | 73.3 | 75.8 | 120 |

## bench3d `tables.md` (complete)

64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 7.84 (3.74) | 8.84 (4.21) |  |
| atomics 4 × 4 × 4, sorted particles | 7.18 (3.42) | 6.77 (3.23) |  |
| atomics 6 × 6 × 6, shuffled particles | 35.8 (17.1) | 35.5 (16.9) |  |
| atomics 6 × 6 × 6, sorted particles | 27.5 (13.1) | 38.6 (18.4) |  |
| coloured tiles S = 5 | 357 (170) | 557 (266) | 533 (254) |
| coloured tiles S = 8 | 1389 (662) | 2054 (979) | 2036 (971) |
| engine sort_by_cell! | 1.54 (0.74) | 1.98 (0.94) | 5.29 (2.52) |
| incremental sort, copied back | 8.85 (4.22) | 11.1 (5.31) | 14.5 (6.9) |
| incremental sort, two buffers | 8.31 (3.96) | 13.5 (6.45) | 13.8 (6.57) |
| tiles S = 1 | 38.7 (18.5) | 73.3 (35.0) | 130 (61.9) |
| tiles S = 2 | 29.4 (14.0) | 58.8 (28.1) | 99.5 (47.5) |
| tiles S = 4 | 51.1 (24.4) | 59.4 (28.3) | 47.1 (22.5) |
| tiles S = 8 | 246 (117) | 485 (231) | 386 (184) |

