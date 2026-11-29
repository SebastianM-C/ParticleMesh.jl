| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per dispatch | local-memory instructions % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.41 | 41.3 | 2.0 | 74.0 | 13563 | 33.1 | 255 | 15.2 | memory_bound |
| 5090 3d-dual4 | flux_patch_3d_kernel | 77.42 | 37.0 | 20.0 | 75.0 | 861 | 13.8 | 255 | 13.2 | memory_bound |
| 5090 3d-dual4 | flux_reduce_3d_kernel | 27.24 | 13.0 | 6.0 | 95.2 | 1025 | 0.0 | 40 | 72.0 | memory_bound |
| 5090 2d-dual4 | flux_patch_2d_kernel | 18.03 | 87.4 | 2.0 | 27.7 | 8567 | 70.3 | 255 | 9.4 | occupancy_limited |
| 5090 3d-f32 | flux_patch_3d_kernel | 11.17 | 45.9 | 6.0 | 77.0 | 345 | 7.2 | 163 | 19.5 | memory_bound |
| 5090 3d-f32 | flux_reduce_3d_kernel | 5.75 | 23.6 | 6.0 | 92.4 | 205 | 0.0 | 40 | 73.2 | memory_bound |
| 5090 3d-f32 | gather_all_kernel | 2.06 | 8.5 | 5.0 | 82.4 | 141 | 0.0 | 40 | 82.6 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.3 | 24.0 | 48.6 | 15 | 0.0 | 39 | 95.4 | memory_bound |
| 5090 2d-f32 | flux_patch_2d_kernel | 0.39 | 32.3 | 2.0 | 12.4 | 68 | 4.0 | 162 | 11.3 | occupancy_limited |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 30.1 | 48.0 | 16.9 | 7 | 0.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.1 | 7 | 0.0 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.3 | 5.0 | 78.2 | 46 | 0.0 | 40 | 76.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.1 | 42.0 | 0.6 | 0 | 0.0 | 22 | 38.0 | latency_bound |

| cell | unprofiled ms per step | kernel ms per step | kernel time % of the step | dispatches per step |
|---|---|---|---|---|
| 5090 2d-dual4 | 17.93 | 20.64 | 115.1 | 203.0 |
| 5090 2d-f32 | 4.93 | 1.21 | 24.5 | 200.0 |
| 5090 3d-dual4 | 215.75 | 209.35 | 97.0 | 364.0 |
| 5090 3d-f32 | 26.66 | 24.32 | 91.2 | 347.0 |
