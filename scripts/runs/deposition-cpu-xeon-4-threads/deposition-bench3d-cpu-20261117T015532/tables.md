48 × 48 × 48 cells, 8 particles per cell, 884736 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| engine sort: keys and sortperm! alone | 11.5 (13.0) | 12.1 (13.7) | 13.5 (15.2) |
| engine sort_by_cell! | 26.5 (30.0) | 30.1 (34.0) | 47.8 (54.0) |
| incremental sort, copied back | 22.9 (25.8) | 31.1 (35.2) | 51.7 (58.4) |
| incremental sort, permutation form, copied back | 21.6 (24.4) | 31.3 (35.4) | 47.0 (53.1) |
| incremental sort, permutation form, the permutation alone | 11.5 (13.0) | 11.4 (12.9) | 11.9 (13.4) |
| incremental sort, permutation form, two buffers | 15.7 (17.7) | 16.7 (18.9) | 22.9 (25.9) |
| incremental sort, scatter form, copied back | 27.0 (30.5) | 36.3 (41.0) | 55.6 (62.8) |
| incremental sort, scatter form, two buffers | 20.4 (23.0) | 24.5 (27.7) | 32.3 (36.5) |
| incremental sort, two buffers | 16.0 (18.1) | 18.4 (20.8) | 25.2 (28.4) |
| patch in registers, 5 × 6 × 6 per component | 82.2 (92.9) | 111 (126) | 438 (496) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 46.5 (52.6) | 57.7 (65.3) | 255 (288) |
| tiles S = 4 | 28.0 (31.6) | 30.1 (34.0) | 97.6 (110) |
| tiles S = 4, work-groups of one | 27.5 (31.1) | 29.5 (33.4) | 95.1 (107) |
