Size S: 224 × 64 cells, 4 particles per cell, 56571 alive. Milliseconds per call.

| | `Float32` |
|---|---|
| engine sort: keys and sortperm! alone | 0.091 |
| engine sort: keys, sort! (merge sort) and decode alone | 0.078 |
| engine sort: keys, sort! (radix sort) and decode alone | 0.23 |
| engine sort_by_cell! | 0.19 |

Size M: 448 × 128 cells, 16 particles per cell, 911383 alive. Milliseconds per call.

| | `Float32` |
|---|---|
| engine sort: keys and sortperm! alone | 0.33 |
| engine sort: keys, sort! (merge sort) and decode alone | 0.31 |
| engine sort: keys, sort! (radix sort) and decode alone | 0.37 |
| engine sort_by_cell! | 0.51 |

Size L: 448 × 512 cells, 16 particles per cell, 3645492 alive. Milliseconds per call.

| | `Float32` |
|---|---|
| engine sort: keys and sortperm! alone | 2.9 |
| engine sort: keys, sort! (merge sort) and decode alone | 1.26 |
| engine sort: keys, sort! (radix sort) and decode alone | 1.12 |
| engine sort_by_cell! | 4.03 |

