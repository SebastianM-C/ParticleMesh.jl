Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 2.86 | 3.27 |  |  |
| atomics 4 × 4, sorted particles | 2.43 | 2.86 |  |  |
| atomics 4 × 4, state of a Fast run | 2.43 | 2.88 |  |  |
| coloured tiles S = 16 | 264 | 316 | 560 | 640 |
| coloured tiles S = 5 | 46.1 | 79.8 | 137 | 84.7 |
| coloured tiles S = 8 | 129 | 244 | 394 | 254 |
| engine atomics, shuffled particles | 9.54 | 14.6 |  |  |
| engine atomics, sorted particles | 9.28 | 13.9 |  |  |
| engine atomics, state of a Fast run | 9.35 | 13.8 |  |  |
| engine sort: keys and sortperm! alone | 1.91 | 1.91 | 1.9 | 1.91 |
| engine sort_by_cell! | 2.54 | 2.69 | 2.85 | 3.32 |
| engine: patch + reduce | 1.11 | 3.19 | 7.25 | 16.2 |
| engine: patch kernel alone | 1.07 | 3.11 | 7.14 | 16.0 |
| incremental sort, copied back | 2.41 | 3.16 | 5.92 | 6.93 |
| incremental sort, scatter form, copied back | 2.36 | 3.12 | 6.15 | 7.15 |
| incremental sort, scatter form, two buffers | 2.19 | 2.86 | 5.81 | 6.52 |
| incremental sort, two buffers | 2.24 | 2.9 | 5.59 | 6.3 |
| patch, factored stencil | 0.52 | 1.88 | 5.65 | 15.3 |
| patch, nearest-node binning (5 × 5) | 0.75 | 1.55 | 4.08 | 10.4 |
| patch, nearest-node binning, factored stencil | 0.37 | 0.7 | 2.85 | 9.32 |
| patch, nearest-node binning, one component per launch | 1.72 | 1.99 | 2.38 | 3.58 |
| patch, one component per launch | 0.93 | 1.54 | 2.32 | 7.84 |
| push | 0.56 | 0.69 | 1.47 | 2.48 |
| tiles S = 1 | 4.35 | 4.6 | 9.46 | 10.9 |
| tiles S = 1, cell frame | 7.02 | 8.08 | 22.0 | 23.0 |
| tiles S = 16 | 142 | 228 | 376 | 226 |
| tiles S = 2 | 4.06 | 5.13 | 8.44 | 10.6 |
| tiles S = 4 | 17.4 | 12.9 | 20.9 | 17.8 |
| tiles S = 8 | 68.5 | 54.8 | 92.5 | 55.2 |

