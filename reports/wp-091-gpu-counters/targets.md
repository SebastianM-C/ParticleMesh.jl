| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per step | local-memory instructions % | of which spills % | active lanes % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.44 | 41.2 | 2.0 | 73.8 | 15226 | 33.1 | 8.1 | 99.8 | 255 | 15.1 | memory_bound |
| 5090 3d-dual4 | flux_patch_kernel | 77.68 | 37.1 | 20.0 | 74.9 | 13879 | 13.8 | 6.2 | 71.7 | 255 | 13.3 | memory_bound |
| 5090 3d-rev | rev_active | 52.09 | 50.1 | 169.0 | 15.5 | 1934 | 12.9 | 12.9 | 93.4 | 255 | 44.1 | latency_bound |
| 5090 3d-dual4 | flux_reduce_kernel | 27.2 | 13.0 | 6.0 | 95.4 | 6168 | 0.0 | 0.0 | 94.5 | 40 | 79.8 | memory_bound |
| 5090 3d-rev | aug_fwd | 24.93 | 24.0 | 169.0 | 29.9 | 1797 | 0.4 | 0.4 | 87.5 | 255 | 21.9 | memory_bound |
| 5090 3d-f32 | flux_patch_kernel | 11.24 | 45.5 | 6.0 | 76.9 | 2057 | 7.1 | 0.0 | 77.1 | 163 | 19.7 | memory_bound |
| 5090 3d-rev | flux_patch_kernel | 11.19 | 10.8 | 6.0 | 77.2 | 2064 | 7.2 | 0.0 | 78.9 | 163 | 19.6 | memory_bound |
| 5090 3d-f32 | flux_reduce_kernel | 6.11 | 24.7 | 6.0 | 86.0 | 1229 | 0.0 | 0.0 | 93.9 | 40 | 82.6 | memory_bound |
| 5090 3d-rev | flux_reduce_kernel | 6.11 | 5.9 | 6.0 | 86.2 | 1244 | 0.0 | 0.0 | 93.9 | 40 | 82.9 | memory_bound |
| 5090 2d-dual4 | flux_patch_kernel | 2.74 | 51.6 | 2.0 | 32.1 | 2779 | 19.3 | 15.8 | 58.9 | 255 | 11.0 | occupancy_limited |
| 5090 3d-f32 | gather_all_kernel | 2.04 | 8.3 | 5.0 | 83.0 | 386 | 0.0 | 0.0 | 100.0 | 40 | 80.3 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.2 | 24.0 | 46.6 | 232 | 0.0 | 0.0 | 100.0 | 39 | 95.0 | memory_bound |
| 5090 2d-rev | rev_active | 1.42 | 34.7 | 117.0 | 12.5 | 724 | 0.0 | 0.0 | 89.1 | 199 | 27.6 | latency_bound |
| 5090 2d-rev | aug_fwd | 1.4 | 34.3 | 117.0 | 16.1 | 753 | 0.0 | 0.0 | 86.1 | 130 | 32.7 | mixed |
| 5090 2d-dual4 | push_kernel | 0.95 | 17.9 | 2.0 | 73.6 | 2226 | 19.9 | 10.4 | 99.8 | 255 | 14.9 | memory_bound |
| 5090 2d-dual4 | gather_all_kernel | 0.44 | 8.3 | 5.0 | 73.8 | 980 | 0.0 | 0.0 | 100.0 | 40 | 86.8 | memory_bound |
| 5090 2d-f32 | flux_patch_kernel | 0.39 | 32.3 | 2.0 | 13.9 | 174 | 4.0 | 0.0 | 60.6 | 127 | 16.4 | occupancy_limited |
| 5090 2d-rev | merge_pass_kernel | 0.39 | 9.5 | 48.0 | 16.6 | 323 | 0.0 | 0.0 | 100.0 | 30 | 76.6 | latency_bound |
| 5090 2d-dual4 | merge_pass_kernel | 0.36 | 6.8 | 48.0 | 16.9 | 312 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 29.9 | 48.0 | 16.7 | 310 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-rev | flux_patch_kernel | 0.26 | 6.4 | 2.0 | 23.7 | 200 | 3.9 | 0.0 | 68.2 | 127 | 21.2 | occupancy_limited |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.3 | 30 | 0.0 | 0.0 | 99.9 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.2 | 5.0 | 78.6 | 195 | 0.0 | 0.0 | 100.0 | 40 | 75.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.0 | 42.0 | 0.6 | 2 | 0.0 | 0.0 | 90.3 | 22 | 37.2 | latency_bound |
