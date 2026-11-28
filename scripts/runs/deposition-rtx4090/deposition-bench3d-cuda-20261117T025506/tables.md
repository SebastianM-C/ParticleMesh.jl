192 × 192 × 192 cells, 8 particles per cell, 56623104 particles. Milliseconds per call (nanoseconds per particle).

| | `Float32` |
|---|---|
| engine sort: keys and sortperm! alone | 42.5 (0.75) |
| engine sort: keys, sort! (merge sort) and decode alone | 27.3 (0.48) |
| engine sort: keys, sort! (radix sort) and decode alone | 22.3 (0.39) |
| engine sort_by_cell! | 67.7 (1.19) |
