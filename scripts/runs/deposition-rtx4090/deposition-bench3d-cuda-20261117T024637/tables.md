96 × 96 × 96 cells, 8 particles per cell, 7077888 particles. Milliseconds per call (nanoseconds per particle).

| | `Dual{Float32,3}` |
|---|---|
| engine sort: keys and sortperm! alone | 4.47 (0.63) |
| engine sort: keys, sort! (merge sort) and decode alone | 2.88 (0.41) |
| engine sort: keys, sort! (radix sort) and decode alone | 2.21 (0.31) |
| engine sort_by_cell! | 11.2 (1.58) |
| patch in registers, 5 × 6 × 6 per component | 372 (52.6) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 117 (16.6) |
| patch in registers, nearest-node binning, straight-line stencil, 1 planes per launch | 35.2 (4.97) |
| patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch | 31.2 (4.4) |
| patch in registers, nearest-node binning, straight-line stencil, 3 planes per launch | 41.6 (5.88) |
| patch in registers, nearest-node binning, straight-line stencil, all planes per launch | 94.4 (13.3) |
| tiles S = 2 | 162 (23.0) |
| tiles S = 4 | 158 (22.3) |
