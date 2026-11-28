Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 2.87 | 3.26 |  |  |
| atomics 4 × 4, sorted particles | 2.42 | 2.88 |  |  |
| atomics 4 × 4, state of a Fast run | 2.43 | 2.86 |  |  |
| coloured tiles S = 16 | 264 | 317 | 560 | 640 |
| coloured tiles S = 5 | 46.2 | 79.8 | 137 | 84.4 |
| coloured tiles S = 8 | 129 | 244 | 394 | 254 |
| engine atomics, shuffled particles | 9.52 | 14.7 |  |  |
| engine atomics, sorted particles | 9.37 | 13.9 |  |  |
| engine atomics, state of a Fast run | 9.34 | 13.8 |  |  |
| engine sort: keys and sortperm! alone | 1.9 | 1.91 | 1.9 | 1.91 |
| engine sort_by_cell! | 2.54 | 2.69 | 2.86 | 3.32 |
| engine: patch + reduce | 1.11 | 3.19 | 7.23 | 16.2 |
| engine: patch kernel alone | 1.06 | 3.12 | 7.14 | 16.0 |
| incremental sort, copied back | 2.4 | 3.16 | 5.91 | 6.91 |
| incremental sort, two buffers | 2.21 | 2.91 | 5.55 | 6.28 |
| patch, factored stencil | 0.53 | 1.88 | 5.62 | 15.2 |
| patch, nearest-node binning (5 × 5) | 0.75 | 1.54 | 4.1 | 10.4 |
| patch, one component per launch | 0.94 | 1.52 | 2.32 | 7.84 |
| push | 0.56 | 0.7 | 1.47 | 2.48 |
| tiles S = 1 | 4.35 | 4.58 | 9.4 | 10.9 |
| tiles S = 1, cell frame | 6.94 | 8.1 | 22.0 | 23.0 |
| tiles S = 16 | 142 | 228 | 376 | 226 |
| tiles S = 2 | 4.08 | 5.21 | 8.39 | 10.6 |
| tiles S = 4 | 17.4 | 13.0 | 21.0 | 17.5 |
| tiles S = 8 | 68.7 | 54.8 | 92.3 | 55.2 |

