48 × 48 × 48 cells, 8 particles per cell, 884736 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` | `Float64` | `Dual{Float32,3}` |
|---|---|---|---|
| atomics 4 × 4 × 4, shuffled particles | 348 (393) | 378 (427) |  |
| atomics 4 × 4 × 4, sorted particles | 153 (173) | 161 (182) |  |
| atomics 6 × 6 × 6, shuffled particles | 1328 (1501) | 1413 (1597) |  |
| atomics 6 × 6 × 6, sorted particles | 727 (822) | 765 (865) |  |
| coloured tiles S = 5 | 33.1 (37.4) | 36.4 (41.1) | 117 (133) |
| coloured tiles S = 8 | 89.9 (102) | 94.2 (107) | 305 (344) |
| coloured tiles S = 8, work-groups of one | 22.7 (25.7) | 29.9 (33.8) | 79.1 (89.4) |
| engine Fast, shuffled particles | 559 (631) | 712 (805) |  |
| engine Fast, sorted particles | 182 (206) | 220 (249) |  |
| engine Reference, by cells, 1 planes per launch | 258 (292) | 330 (373) | 853 (964) |
| engine Reference, by cells, 2 planes per launch | 203 (230) | 209 (236) | 609 (688) |
| engine Reference, by cells, default planes per launch | 84.8 (95.9) | 162 (183) | 879 (994) |
| engine Reference, by node bins, 1 planes per launch | 122 (138) | 151 (171) | 484 (547) |
| engine Reference, by node bins, 2 planes per launch | 76.7 (86.7) | 101 (115) | 345 (390) |
| engine Reference, by node bins, default planes per launch | 53.4 (60.3) | 56.1 (63.4) | 350 (395) |
| engine resort_by_cell! | 26.8 (30.3) | 31.1 (35.2) | 35.3 (39.9) |
| engine sort: keys and sortperm! alone | 14.9 (16.8) | 13.2 (15.0) | 14.1 (15.9) |
| engine sort: keys, sort! (the default sort) and decode alone | 7.77 (8.78) | 7.58 (8.56) | 7.49 (8.47) |
| engine sort_by_cell! | 12.4 (14.0) | 20.9 (23.6) | 23.4 (26.5) |
| engine sort_by_cell!, workspace with append | 14.9 (16.9) | 21.2 (23.9) | 27.2 (30.7) |
| incremental sort, copied back | 22.3 (25.2) | 39.6 (44.8) | 58.7 (66.3) |
| incremental sort, permutation form, copied back | 29.9 (33.7) | 33.5 (37.9) | 51.8 (58.6) |
| incremental sort, permutation form, the permutation alone | 13.0 (14.7) | 10.5 (11.8) | 10.1 (11.4) |
| incremental sort, permutation form, two buffers | 20.2 (22.9) | 17.2 (19.4) | 23.3 (26.3) |
| incremental sort, scatter form, copied back | 38.9 (43.9) | 39.0 (44.1) | 49.7 (56.1) |
| incremental sort, scatter form, two buffers | 23.4 (26.5) | 30.2 (34.1) | 31.1 (35.1) |
| incremental sort, two buffers | 14.4 (16.3) | 23.2 (26.2) | 33.6 (38.0) |
| patch in registers, 5 × 6 × 6 per component | 104 (118) | 167 (189) | 407 (460) |
| patch in registers, nearest-node binning, 4 × 5 × 5 per component | 42.7 (48.3) | 77.3 (87.4) | 232 (262) |
| patch in registers, nearest-node binning, straight-line stencil, 1 planes per launch | 94.6 (107) | 140 (158) | 415 (469) |
| patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch | 64.4 (72.8) | 94.9 (107) | 331 (375) |
| patch in registers, nearest-node binning, straight-line stencil, 3 planes per launch | 59.4 (67.1) | 101 (115) | 277 (313) |
| patch in registers, nearest-node binning, straight-line stencil, all planes per launch | 40.0 (45.2) | 50.8 (57.5) | 257 (290) |
| tiles S = 1 | 93.0 (105) | 107 (121) | 209 (236) |
| tiles S = 2 | 35.1 (39.7) | 36.3 (41.0) | 125 (141) |
| tiles S = 4 | 24.3 (27.4) | 31.4 (35.5) | 107 (121) |
| tiles S = 4, work-groups of one | 23.1 (26.1) | 36.7 (41.5) | 98.7 (112) |
| tiles S = 8 | 23.4 (26.5) | 24.9 (28.2) | 77.4 (87.5) |
