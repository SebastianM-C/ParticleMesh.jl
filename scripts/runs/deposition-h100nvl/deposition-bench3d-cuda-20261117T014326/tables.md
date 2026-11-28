256 × 256 × 256 cells, 8 particles per cell, 134217728 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 706 (5.26) | 740 (5.52) |
| atomics 4 × 4 × 4, sorted particles | 280 (2.08) | 361 (2.69) |
| engine sort_by_cell! | 93.4 (0.7) | 110 (0.82) |
| incremental sort, scatter form, copied back | 157 (1.17) | 182 (1.35) |
| incremental sort, scatter form, two buffers | 152 (1.13) | 173 (1.29) |
| patch in registers, 5 × 6 × 6 per component | 94.6 (0.7) |  |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 57.7 (0.43) | 111 (0.83) |
| tiles S = 2 | 417 (3.11) |  |
| tiles S = 4 | 460 (3.43) | 568 (4.23) |
