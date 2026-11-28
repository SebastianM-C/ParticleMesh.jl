Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` | `Float64` | `Dual{Float32,2}` | `Dual{Float64,2}` |
|---|---|---|---|---|
| atomics 4 × 4, shuffled particles | 125 | 90.7 |  |  |
| atomics 4 × 4, sorted particles | 44.8 | 47.1 |  |  |
| atomics 4 × 4, state of a Fast run | 43.6 | 43.9 |  |  |
| coloured tiles S = 16 | 21.7 | 22.2 | 53.6 | 58.1 |
| coloured tiles S = 5 | 11.6 | 12.6 | 28.6 | 32.9 |
| coloured tiles S = 8 | 10.7 | 11.5 | 30.2 | 29.3 |
| coloured tiles S = 8, work-groups of one | 11.6 | 12.6 | 26.9 | 29.5 |
| engine atomics, shuffled particles | 361 | 358 |  |  |
| engine atomics, sorted particles | 136 | 155 |  |  |
| engine atomics, state of a Fast run | 127 | 153 |  |  |
| engine sort: keys and sortperm! alone | 12.4 | 11.6 | 11.0 | 11.5 |
| engine sort_by_cell! | 23.7 | 26.2 | 35.7 | 50.4 |
| engine: patch + reduce | 13.9 | 13.0 | 70.8 | 105 |
| engine: patch kernel alone | 13.0 | 11.4 | 68.6 | 73.3 |
| incremental sort, copied back | 12.1 | 13.5 | 25.3 | 42.3 |
| incremental sort, two buffers | 3.58 | 3.73 | 5.67 | 9.6 |
| patch, factored stencil | 11.9 | 13.9 | 51.8 | 61.3 |
| patch, nearest-node binning (5 × 5) | 10.2 | 10.2 | 45.4 | 53.1 |
| patch, one component per launch | 23.5 | 27.2 | 76.0 | 90.8 |
| push | 14.5 | 15.7 | 41.5 | 50.1 |
| tiles S = 1 | 12.3 | 13.4 | 29.9 | 37.2 |
| tiles S = 1, cell frame | 18.4 | 19.9 | 53.5 | 64.4 |
| tiles S = 16 | 11.0 | 10.8 | 27.4 | 29.1 |
| tiles S = 2 | 11.2 | 11.7 | 27.2 | 31.1 |
| tiles S = 4 | 11.0 | 11.4 | 27.3 | 29.3 |
| tiles S = 4, work-groups of one | 11.3 | 11.3 | 27.0 | 29.5 |
| tiles S = 8 | 10.7 | 11.4 | 27.3 | 28.9 |

