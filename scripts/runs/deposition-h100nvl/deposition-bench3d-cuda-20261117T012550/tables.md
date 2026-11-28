256 × 256 × 256 cells, 8 particles per cell, 134217728 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 705 (5.26) | 740 (5.51) |
| atomics 4 × 4 × 4, sorted particles | 279 (2.08) | 360 (2.68) |
| coloured tiles S = 5 | 913 (6.8) | 1070 (7.97) |
| coloured tiles S = 8 | 3242 (24.2) | 3773 (28.1) |
| engine sort_by_cell! | 93.0 (0.69) | 98.9 (0.74) |
| incremental sort, copied back | 155 (1.15) | 169 (1.26) |
| incremental sort, two buffers | 149 (1.11) | 161 (1.2) |
| tiles S = 2 | 417 (3.1) |  |
| tiles S = 4 | 459 (3.42) | 569 (4.24) |
| tiles S = 8 | 603 (4.49) | 744 (5.54) |
