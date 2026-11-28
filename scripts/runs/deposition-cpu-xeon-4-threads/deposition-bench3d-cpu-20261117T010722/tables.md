48 × 48 × 48 cells, 8 particles per cell, 884736 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 372 (421) | 350 (396) |  |
| atomics 4 × 4 × 4, sorted particles | 155 (175) | 152 (172) |  |
| atomics 6 × 6 × 6, shuffled particles | 1151 (1301) | 1394 (1575) |  |
| atomics 6 × 6 × 6, sorted particles | 701 (792) | 713 (805) |  |
| coloured tiles S = 5 | 32.8 (37.1) | 35.7 (40.4) | 110 (124) |
| coloured tiles S = 8 | 90.0 (102) | 96.0 (109) | 298 (337) |
| coloured tiles S = 8, work-groups of one | 22.7 (25.7) | 24.6 (27.8) | 74.7 (84.4) |
| engine sort_by_cell! | 23.0 (26.0) | 36.0 (40.7) | 48.4 (54.7) |
| incremental sort, copied back | 18.0 (20.3) | 32.4 (36.7) | 47.2 (53.3) |
| incremental sort, two buffers | 16.0 (18.1) | 22.3 (25.2) | 24.9 (28.2) |
| tiles S = 1 | 81.9 (92.6) | 101 (114) | 195 (220) |
| tiles S = 2 | 28.2 (31.8) | 35.3 (39.9) | 94.3 (107) |
| tiles S = 4 | 24.2 (27.4) | 26.5 (29.9) | 80.7 (91.2) |
| tiles S = 4, work-groups of one | 21.4 (24.2) | 25.6 (28.9) | 77.6 (87.7) |
| tiles S = 8 | 23.4 (26.5) | 25.1 (28.4) | 76.2 (86.2) |
