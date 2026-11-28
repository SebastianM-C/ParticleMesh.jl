64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| engine sort: keys and sortperm! alone | 0.65 (0.31) | 0.66 (0.32) | 0.67 (0.32) |
| engine sort: keys, sort! (merge sort) and decode alone | 0.6 (0.28) | 0.6 (0.29) | 0.6 (0.29) |
| engine sort: keys, sort! (radix sort) and decode alone | 0.61 (0.29) | 0.63 (0.3) | 0.63 (0.3) |
| engine sort_by_cell! | 1.13 (0.54) | 1.33 (0.63) | 2.16 (1.03) |
| patch in registers, 5 × 6 × 6 per component | 2.71 (1.29) | 13.6 (6.47) | 111 (52.8) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 1.7 (0.81) | 7.01 (3.34) | 37.7 (18.0) |
| patch in registers, nearest-node binning, straight-line stencil, 1 planes per launch | 4.68 (2.23) | 16.0 (7.62) | 11.2 (5.36) |
| patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch | 3.12 (1.49) | 11.2 (5.33) | 9.87 (4.71) |
| patch in registers, nearest-node binning, straight-line stencil, 3 planes per launch | 2.61 (1.24) | 9.61 (4.58) | 12.8 (6.12) |
| patch in registers, nearest-node binning, straight-line stencil, all planes per launch | 1.72 (0.82) | 7.02 (3.35) | 28.7 (13.7) |
| tiles S = 1 | 21.3 (10.2) | 36.0 (17.2) | 60.0 (28.6) |
| tiles S = 2 | 14.5 (6.91) | 29.6 (14.1) | 47.5 (22.7) |
| tiles S = 4 | 37.9 (18.1) | 48.4 (23.1) | 30.9 (14.7) |
