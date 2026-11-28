64 × 64 × 64 cells, 8 particles per cell, 2097152 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 6.12 (2.92) | 6.95 (3.31) |  |
| atomics 4 × 4 × 4, sorted particles | 5.17 (2.46) | 7.16 (3.41) |  |
| atomics 6 × 6 × 6, shuffled particles | 27.7 (13.2) | 28.9 (13.8) |  |
| atomics 6 × 6 × 6, sorted particles | 22.9 (10.9) | 32.9 (15.7) |  |
| coloured tiles S = 5 | 290 (138) | 450 (215) | 446 (212) |
| coloured tiles S = 8 | 1142 (544) | 1673 (798) | 1668 (795) |
| engine Fast, shuffled particles | 7.09 (3.38) | 9.4 (4.48) |  |
| engine Fast, sorted particles | 6.85 (3.27) | 8.66 (4.13) |  |
| engine Reference, by cells, 1 planes per launch | 9.64 (4.6) | 44.2 (21.1) | 28.5 (13.6) |
| engine Reference, by cells, 2 planes per launch | 6.04 (2.88) | 29.0 (13.8) | 33.7 (16.1) |
| engine Reference, by cells, default planes per launch | 3.28 (1.56) | 27.5 (13.1) | 27.5 (13.1) |
| engine Reference, by node bins, 1 planes per launch | 7.41 (3.53) | 31.4 (15.0) | 17.1 (8.16) |
| engine Reference, by node bins, 2 planes per launch | 4.16 (1.98) | 19.7 (9.4) | 13.8 (6.57) |
| engine Reference, by node bins, default planes per launch | 2.11 (1.01) | 12.2 (5.81) | 14.3 (6.8) |
| engine resort_by_cell! | 1.23 (0.59) | 1.55 (0.74) | 2.37 (1.13) |
| engine sort: keys and sortperm! alone | 0.91 (0.43) | 0.9 (0.43) | 0.92 (0.44) |
| engine sort: keys, sort! (merge sort) and decode alone | 0.87 (0.42) | 0.88 (0.42) | 0.89 (0.42) |
| engine sort: keys, sort! (radix sort) and decode alone | 0.7 (0.34) | 0.71 (0.34) | 0.71 (0.34) |
| engine sort_by_cell! | 1.22 (0.58) | 1.53 (0.73) | 2.46 (1.17) |
| engine sort_by_cell!, workspace with append | 1.22 (0.58) | 1.53 (0.73) | 2.44 (1.17) |
| incremental sort, copied back | 7.04 (3.35) | 10.7 (5.11) | 13.8 (6.56) |
| incremental sort, permutation form, copied back | 2.01 (0.96) | 2.57 (1.22) | 3.78 (1.8) |
| incremental sort, permutation form, the permutation alone | 1.22 (0.58) | 1.21 (0.58) | 1.21 (0.58) |
| incremental sort, permutation form, two buffers | 1.61 (0.77) | 1.95 (0.93) | 2.66 (1.27) |
| incremental sort, scatter form, copied back | 6.17 (2.94) | 9.0 (4.29) | 12.1 (5.78) |
| incremental sort, scatter form, two buffers | 6.46 (3.08) | 8.22 (3.92) | 9.9 (4.72) |
| incremental sort, two buffers | 7.09 (3.38) | 10.4 (4.96) | 13.4 (6.38) |
| patch in registers, 5 × 6 × 6 per component | 3.23 (1.54) | 19.9 (9.51) | 171 (81.6) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 2.05 (0.98) | 12.0 (5.73) | 36.6 (17.4) |
| patch in registers, nearest-node binning, straight-line stencil, 1 planes per launch | 6.92 (3.3) | 25.7 (12.3) | 16.9 (8.05) |
| patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch | 4.43 (2.11) | 16.8 (8.03) | 14.3 (6.82) |
| patch in registers, nearest-node binning, straight-line stencil, 3 planes per launch | 3.33 (1.59) | 14.9 (7.1) | 16.8 (8.01) |
| patch in registers, nearest-node binning, straight-line stencil, all planes per launch | 2.01 (0.96) | 10.9 (5.19) | 26.6 (12.7) |
| tiles S = 1 | 30.2 (14.4) | 60.0 (28.6) | 103 (49.0) |
| tiles S = 2 | 23.5 (11.2) | 49.9 (23.8) | 80.5 (38.4) |
| tiles S = 4 | 41.0 (19.5) | 53.0 (25.3) | 37.0 (17.6) |
| tiles S = 8 | 204 (97.5) | 408 (194) | 319 (152) |
