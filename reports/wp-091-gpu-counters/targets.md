| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per step | local-memory instructions % | of which spills % | active lanes % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.41 | 41.3 | 2.0 | 74.0 | 15274 | 33.1 | 8.1 | 99.8 | 255 | 15.2 | memory_bound |
| 5090 3d-dual4 | flux_patch_3d_kernel | 77.42 | 37.0 | 20.0 | 75.0 | 13869 | 13.8 | 6.2 | 71.6 | 255 | 13.2 | memory_bound |
| 5090 3d-dual4 | flux_reduce_3d_kernel | 27.24 | 13.0 | 6.0 | 95.2 | 6147 | 0.0 | 0.0 | 88.8 | 40 | 72.0 | memory_bound |
| 5090 2d-dual4 | flux_patch_2d_kernel | 18.03 | 87.4 | 2.0 | 27.7 | 15755 | 70.3 | 2.4 | 58.6 | 255 | 9.4 | occupancy_limited |
| 5090 3d-f32 | flux_patch_3d_kernel | 11.17 | 45.9 | 6.0 | 77.0 | 2032 | 7.2 | 0.0 | 76.9 | 163 | 19.5 | memory_bound |
| 5090 3d-f32 | flux_reduce_3d_kernel | 5.75 | 23.6 | 6.0 | 92.4 | 1233 | 0.0 | 0.0 | 90.5 | 40 | 73.2 | memory_bound |
| 5090 3d-f32 | gather_all_kernel | 2.06 | 8.5 | 5.0 | 82.4 | 394 | 0.0 | 0.0 | 100.0 | 40 | 82.6 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.3 | 24.0 | 48.6 | 242 | 0.0 | 0.0 | 100.0 | 39 | 95.4 | memory_bound |
| 5090 2d-f32 | flux_patch_2d_kernel | 0.39 | 32.3 | 2.0 | 12.4 | 151 | 4.0 | 0.0 | 60.4 | 162 | 11.3 | occupancy_limited |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 30.1 | 48.0 | 16.9 | 312 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.1 | 30 | 0.0 | 0.0 | 99.9 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.3 | 5.0 | 78.2 | 190 | 0.0 | 0.0 | 100.0 | 40 | 76.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.1 | 42.0 | 0.6 | 2 | 0.0 | 0.0 | 90.3 | 22 | 38.0 | latency_bound |
