128 × 128 × 128 cells, 8 particles per cell, 16777216 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` |
|---|---|---|
| engine sort: keys and sortperm! alone | 11.6 (0.69) | 11.5 (0.69) |
| engine sort: keys, sort! (merge sort) and decode alone | 7.51 (0.45) | 7.27 (0.43) |
| engine sort: keys, sort! (radix sort) and decode alone | 5.15 (0.31) | 4.99 (0.3) |
| engine sort_by_cell! | 19.1 (1.14) | 22.0 (1.31) |
| patch in registers, 5 × 6 × 6 per component | 19.8 (1.18) | 96.0 (5.72) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 11.7 (0.7) | 49.6 (2.96) |
| patch in registers, nearest-node binning, straight-line stencil, 1 planes per launch | 29.7 (1.77) | 106 (6.29) |
| patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch | 20.3 (1.21) | 72.7 (4.34) |
| patch in registers, nearest-node binning, straight-line stencil, 3 planes per launch | 17.4 (1.04) | 66.0 (3.93) |
| patch in registers, nearest-node binning, straight-line stencil, all planes per launch | 11.6 (0.69) | 49.6 (2.95) |
| tiles S = 2 | 154 (9.15) | 251 (14.9) |
| tiles S = 4 | 153 (9.12) | 254 (15.1) |
