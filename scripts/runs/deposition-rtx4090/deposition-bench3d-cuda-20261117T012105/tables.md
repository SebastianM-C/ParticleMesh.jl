128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 38.8 (2.31) | 98.2 (5.86) |
| atomics 4 × 4 × 4, sorted particles | 34.0 (2.03) | 39.8 (2.37) |
| atomics 6 × 6 × 6, shuffled particles | 167 (9.95) | 332 (19.8) |
| atomics 6 × 6 × 6, sorted particles | 134 (7.97) | 186 (11.1) |
| coloured tiles S = 5 | 476 (28.4) | 703 (41.9) |
| coloured tiles S = 8 | 1371 (81.7) | 2973 (177) |
| engine sort_by_cell! | 19.0 (1.13) | 21.9 (1.31) |
| incremental sort, copied back | 46.4 (2.76) | 59.5 (3.55) |
| incremental sort, two buffers | 44.0 (2.62) | 55.1 (3.29) |
| tiles S = 2 | 153 (9.14) | 250 (14.9) |
| tiles S = 4 | 152 (9.07) | 253 (15.1) |
| tiles S = 8 | 297 (17.7) | 374 (22.3) |
