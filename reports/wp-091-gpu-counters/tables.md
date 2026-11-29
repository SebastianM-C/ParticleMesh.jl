### Steps

| cell | ms per step, timed under ncu outside the window | ms per step without ncu (median of repeats) | kernel ms per step | kernel time % of the step without ncu | dispatches per step |
|---|---|---|---|---|---|
| 5090 2d-dual4 | 17.93 | 17.88 (2) | 20.64 | 115.4 | 203.0 |
| 5090 2d-f32 | 4.93 | 1.75 (2) | 1.21 | 69.0 | 200.0 |
| 5090 3d-dual4 | 215.75 | 215.2 (2) | 209.35 | 97.3 | 364.0 |
| 5090 3d-f32 | 26.66 | 25.86 (2) | 24.32 | 94.0 | 347.0 |

### 5090 2d-dual4

Cells 448 × 256, 553901 particles alive, window at step 1099 of 1799; kernel time 20.64 ms per step in 203.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_2d_kernel | deposit | 87.4 | 6.9 | 28.9 | 27.7 | 63.8 | 57.8 | 9.4 / 16.7 | 255 | 70.3 | 2.4 | 58.6 | 8727.0 | 0.0 / 0.0 | long_scoreboard 23.8, lg_throttle 13.6, misc 4.2 | occupancy_limited |
| push_kernel | push | 4.6 | 9.7 | 75.4 | 75.4 | 51.8 | 68.3 | 15.0 / 16.7 | 255 | 19.9 | 10.4 | 99.8 | 1244.7 | 0.0 / 0.0 | long_scoreboard 31.7, lg_throttle 2.5, wait 1.2 | memory_bound |
| gather_all_kernel | gather | 2.1 | 5.2 | 75.2 | 74.4 | 77.8 | 50.6 | 89.0 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 565.2 | 0.0 / 0.0 | lg_throttle 513.3, long_scoreboard 164.1, drain 5.8 | memory_bound |
| merge_pass_kernel | sort | 1.8 | 19.4 | 17.1 | 17.0 | 44.4 | 13.0 | 76.5 / 100.0 | 30 | 0.0 | 0.0 | 100.0 | 173.7 | 0.0 / 0.0 | long_scoreboard 36.2, wait 3.9, short_scoreboard 2.2 | latency_bound |

### 5090 2d-f32

Cells 448 × 256, 553901 particles alive, window at step 1099 of 1799; kernel time 1.21 ms per step in 200.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_2d_kernel | deposit | 32.3 | 3.1 | 14.1 | 12.4 | 45.1 | 38.0 | 11.3 / 25.0 | 162 | 4.0 | 0.0 | 60.4 | 83.8 | 0.0 / 0.0 | lg_throttle 5.5, long_scoreboard 4.6, wait 1.8 | occupancy_limited |
| merge_pass_kernel | sort | 30.1 | 19.6 | 17.0 | 16.9 | 44.5 | 12.9 | 76.7 / 100.0 | 30 | 0.0 | 0.0 | 100.0 | 172.6 | 0.0 / 0.0 | long_scoreboard 35.9, wait 3.9, short_scoreboard 2.2 | latency_bound |
| merge_tile_kernel | sort | 8.0 | 49.0 | 21.7 | 9.1 | 50.0 | 52.8 | 64.0 / 100.0 | 40 | 0.0 | 0.0 | 99.9 | 16.5 | 0.0 / 0.0 | wait 3.8, short_scoreboard 1.7, math_pipe_throttle 1.3 | mixed |
| gather_all_kernel | gather | 5.3 | 9.0 | 78.2 | 78.2 | 6.8 | 4.4 | 76.9 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 105.4 | 0.0 / 0.0 | long_scoreboard 103.3, lg_throttle 66.2, mio_throttle 6.4 | memory_bound |
| fill_guards_axis_kernel | guards | 5.1 | 0.1 | 8.5 | 0.6 | 39.2 | 69.2 | 38.0 / 97.3 | 22 | 0.0 | 0.0 | 90.3 | 1.1 | 0.0 / 0.0 | long_scoreboard 26.7, no_instruction 7.2, wait 2.3 | latency_bound |
| pml_correct_kernel | absorbers | 2.1 | 0.7 | 7.8 | 3.7 | 47.2 | 67.7 | 36.5 / 93.6 | 36 | 0.0 | 0.0 | 100.0 | 2.2 | 0.0 / 0.0 | long_scoreboard 21.3, no_instruction 4.5, short_scoreboard 2.4 | latency_bound |
| zero_x_guards_kernel | guards | 2.0 | 0.1 | 11.4 | 0.5 | 0.0 | 82.5 | 42.1 / 100.0 | 36 | 0.0 | 0.0 | 99.2 | 0.3 | 0.0 / 0.0 | no_instruction 12.8, short_scoreboard 6.6, mio_throttle 3.1 | latency_bound |
| push_kernel | push | 1.7 | 27.3 | 48.0 | 48.0 | 68.6 | 46.0 | 65.2 / 75.0 | 56 | 0.0 | 0.0 | 99.6 | 19.6 | 0.0 / 0.0 | long_scoreboard 12.8, wait 2.1, short_scoreboard 1.0 | mixed |
| sort_key_nd_kernel | sort | 1.5 | 9.2 | 43.7 | 43.5 | 0.0 | 5.9 | 77.2 / 100.0 | 36 | 0.0 | 0.0 | 99.9 | 20.1 | 0.0 / 0.0 | long_scoreboard 45.4, short_scoreboard 3.6, wait 2.9 | mixed |
| flux_reduce_2d_kernel | deposit | 1.4 | 10.9 | 76.0 | 76.0 | 21.5 | 7.4 | 45.7 / 62.5 | 42 | 0.0 | 0.0 | 89.8 | 73.4 | 0.0 / 0.0 | long_scoreboard 43.7, wait 1.7, dispatch_stall 0.3 | memory_bound |
| segments_from_keys_kernel | sort | 1.4 | 21.0 | 38.0 | 37.8 | 61.6 | 22.3 | 76.0 / 100.0 | 36 | 0.0 | 0.0 | 94.6 | 16.1 | 0.0 / 0.0 | long_scoreboard 13.6, short_scoreboard 3.4, wait 3.2 | latency_bound |
| perm_from_keys_kernel | sort | 1.2 | 17.1 | 40.0 | 39.7 | 0.0 | 7.2 | 75.2 / 100.0 | 36 | 0.0 | 0.0 | 100.0 | 15.9 | 0.0 / 0.0 | long_scoreboard 20.6, short_scoreboard 4.5, wait 3.2 | mixed |
| pml_shift_kernel | absorbers | 1.1 | 0.5 | 9.7 | 1.6 | 5.2 | 64.5 | 34.8 / 93.8 | 36 | 0.0 | 0.0 | 100.0 | 0.5 | 0.0 / 0.0 | long_scoreboard 16.3, no_instruction 8.0, short_scoreboard 4.3 | latency_bound |
| sharpen_x_kernel | gather | 0.9 | 5.4 | 11.0 | 11.0 | 66.2 | 28.3 | 44.5 / 93.8 | 20 | 0.0 | 0.0 | 94.6 | 2.9 | 0.0 / 0.0 | long_scoreboard 16.7, no_instruction 4.2, mio_throttle 2.3 | latency_bound |
| shift_columns_kernel | window | 0.8 | 4.8 | 10.8 | 10.8 | 34.7 | 36.8 | 42.5 / 93.7 | 36 | 0.0 | 0.0 | 89.4 | 3.0 | 0.0 / 0.0 | long_scoreboard 17.5, no_instruction 5.9, short_scoreboard 4.5 | latency_bound |
| fold_guards_axis_kernel | guards | 0.7 | 0.1 | 8.4 | 0.7 | 60.7 | 76.1 | 37.4 / 97.2 | 16 | 0.0 | 0.0 | 81.6 | 0.2 | 0.0 / 0.0 | long_scoreboard 27.3, no_instruction 5.6, mio_throttle 2.1 | latency_bound |

### 5090 3d-dual4

Cells 224 × 128 × 128, 7390524 particles alive, window at step 596 of 985; kernel time 209.35 ms per step in 364.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| push_kernel | push | 41.3 | 9.3 | 74.0 | 74.0 | 51.5 | 41.8 | 15.2 / 16.7 | 255 | 33.1 | 8.1 | 99.8 | 112883.9 | 0.0 / 0.0 | long_scoreboard 52.0, lg_throttle 3.7, wait 1.4 | memory_bound |
| flux_patch_3d_kernel | deposit | 37.0 | 9.2 | 76.7 | 75.0 | 62.3 | 67.0 | 13.2 / 16.7 | 255 | 13.8 | 6.2 | 71.6 | 102498.0 | 0.0 / 0.0 | lg_throttle 28.4, long_scoreboard 14.5, wait 1.4 | memory_bound |
| flux_reduce_3d_kernel | deposit | 13.0 | 5.9 | 95.2 | 95.2 | 80.3 | 3.1 | 72.0 / 91.7 | 40 | 0.0 | 0.0 | 88.8 | 45431.2 | 0.0 / 0.0 | long_scoreboard 150.1, lg_throttle 10.4, wait 1.8 | memory_bound |
| gather_all_kernel | gather | 3.3 | 4.6 | 83.6 | 83.5 | 77.5 | 56.7 | 94.1 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 10199.9 | 0.0 / 0.0 | lg_throttle 866.6, long_scoreboard 152.0, mio_throttle 8.4 | memory_bound |
| ionize_kernel | ionization | 1.5 | 9.6 | 73.6 | 73.6 | 58.8 | 41.1 | 15.2 / 16.7 | 255 | 33.7 | 8.0 | 99.8 | 3983.3 | 0.0 / 0.0 | long_scoreboard 49.4, lg_throttle 2.6, wait 1.4 | memory_bound |

### 5090 3d-f32

Cells 224 × 128 × 128, 7403250 particles alive, window at step 601 of 985; kernel time 24.32 ms per step in 347.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_3d_kernel | deposit | 45.9 | 6.8 | 77.0 | 77.0 | 39.7 | 50.2 | 19.5 / 25.0 | 163 | 7.2 | 0.0 | 76.9 | 15044.1 | 0.0 / 0.0 | lg_throttle 37.1, long_scoreboard 22.4, wait 1.6 | memory_bound |
| flux_reduce_3d_kernel | deposit | 23.6 | 21.8 | 92.4 | 92.4 | 19.1 | 7.2 | 73.2 / 91.7 | 40 | 0.0 | 0.0 | 90.5 | 9127.0 | 0.0 / 0.0 | long_scoreboard 34.8, wait 1.7, branch_resolving 0.5 | memory_bound |
| gather_all_kernel | gather | 8.5 | 5.0 | 82.4 | 82.4 | 6.2 | 9.0 | 82.6 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 2919.6 | 0.0 / 0.0 | lg_throttle 250.1, long_scoreboard 158.8, mio_throttle 13.0 | memory_bound |
| radix_scatter_chunked_kernel | sort | 8.3 | 51.4 | 63.3 | 48.6 | 14.3 | 71.6 | 95.4 / 100.0 | 39 | 0.0 | 0.0 | 100.0 | 1792.7 | 0.0 / 244893.0 | barrier 3.9, mio_throttle 3.8, membar 2.3 | memory_bound |
| push_kernel | push | 3.0 | 26.6 | 62.9 | 62.9 | 71.8 | 67.3 | 24.4 / 25.0 | 150 | 0.0 | 0.0 | 99.8 | 806.6 | 0.0 / 0.0 | long_scoreboard 6.8, wait 1.3, short_scoreboard 0.5 | memory_bound |
| radix_histogram_atomic_kernel | sort | 2.4 | 14.8 | 85.7 | 85.7 | 0.2 | 54.4 | 90.2 / 100.0 | 16 | 0.0 | 0.0 | 100.0 | 1098.7 | 0.0 / 238398.0 | long_scoreboard 47.8, membar 21.3, barrier 8.7 | memory_bound |
| sort_key_nd_kernel | sort | 1.2 | 12.4 | 88.9 | 87.8 | 0.0 | 0.3 | 93.6 / 100.0 | 36 | 0.0 | 0.0 | 99.8 | 450.3 | 0.0 / 0.0 | long_scoreboard 66.9, wait 3.0, short_scoreboard 2.6 | memory_bound |
| fill_guards_axis_kernel | guards | 0.7 | 5.2 | 16.7 | 15.2 | 38.3 | 39.1 | 50.1 / 95.6 | 20 | 0.0 | 0.0 | 87.7 | 80.0 | 0.0 / 0.0 | long_scoreboard 36.0, no_instruction 5.0, mio_throttle 3.4 | latency_bound |
| yee_b_kernel | field solve | 0.6 | 16.3 | 82.9 | 82.9 | 55.4 | 51.2 | 81.0 / 87.5 | 36 | 0.0 | 0.0 | 100.0 | 205.3 | 0.0 / 0.0 | long_scoreboard 42.3, wait 1.1, math_pipe_throttle 0.9 | memory_bound |
| segments_from_keys_kernel | sort | 0.6 | 40.5 | 82.3 | 82.3 | 62.4 | 20.4 | 78.1 / 100.0 | 36 | 0.0 | 0.0 | 94.5 | 208.1 | 0.0 / 0.0 | long_scoreboard 10.8, wait 3.1, short_scoreboard 3.0 | memory_bound |
| scan_tile_kernel | sort | 0.6 | 13.2 | 37.5 | 35.3 | 26.1 | 60.6 | 54.3 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 141.5 | 0.0 / 0.0 | long_scoreboard 28.0, mio_throttle 9.5, short_scoreboard 6.5 | latency_bound |

