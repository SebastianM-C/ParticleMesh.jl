### Steps

| cell | ms per step, timed under ncu outside the window | ms per step without ncu (runs, or the scan's window) | kernel ms per step | kernel time % of the step without ncu | dispatches per step |
|---|---|---|---|---|---|
| 5090 2d-dual4 | 5.42 | 6.27 (scan, steps 1169 to 1173) | 5.31 | 84.7 | 203.0 |
| 5090 2d-f32 | 4.82 | 1.26 (scan, steps 1169 to 1173) | 1.21 | 96.0 | 200.0 |
| 5090 3d-dual4 | 217.1 | 207.43 (scan, steps 542 to 546) | 209.62 | 101.1 | 364.0 |
| 5090 3d-f32 | 27.4 | 25.51 (scan, steps 640 to 644) | 24.72 | 96.9 | 347.0 |
| 5090 2d-rev | 23.82 | 9.99 (reverse.jl, median of 5 passes at step 1079) | 4.1 | 41.0 | 451.0 |
| 5090 3d-rev | 151.36 | 158.72 (reverse.jl, median of 5 passes at step 591) | 103.99 | 65.5 | 699.0 |

### 5090 2d-dual4

Cells 448 × 256, 553901 particles alive, window at step 1099 of 1799; kernel time 5.31 ms per step in 203.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | deposit | 51.6 | 4.3 | 32.1 | 32.1 | 44.2 | 65.0 | 11.0 / 16.7 | 255 | 19.3 | 15.8 | 58.9 | 1539.4 | 0.0 / 0.0 | long_scoreboard 16.0, lg_throttle 10.9, wait 1.7 | occupancy_limited |
| push_kernel | push | 17.9 | 9.6 | 73.6 | 73.6 | 51.7 | 63.3 | 14.9 / 16.7 | 255 | 19.9 | 10.4 | 99.8 | 1232.8 | 0.0 / 0.0 | long_scoreboard 32.1, lg_throttle 2.9, wait 1.2 | memory_bound |
| gather_all_kernel | gather | 8.3 | 5.4 | 75.2 | 73.8 | 77.8 | 50.9 | 86.8 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 542.7 | 0.0 / 0.0 | lg_throttle 519.3, long_scoreboard 163.2, drain 5.7 | memory_bound |
| merge_pass_kernel | sort | 6.8 | 19.4 | 17.0 | 16.9 | 44.4 | 12.9 | 76.7 / 100.0 | 30 | 0.0 | 0.0 | 100.0 | 173.1 | 0.0 / 0.0 | long_scoreboard 36.1, wait 3.9, short_scoreboard 2.2 | latency_bound |
| flux_reduce_kernel | deposit | 4.2 | 5.4 | 91.9 | 91.9 | 80.9 | 5.5 | 47.3 / 62.5 | 48 | 0.0 | 0.0 | 93.6 | 368.9 | 0.0 / 0.0 | long_scoreboard 106.3, wait 1.7, no_instruction 0.2 | memory_bound |
| fill_guards_axis_kernel | guards | 2.0 | 0.1 | 6.6 | 1.1 | 81.3 | 64.2 | 37.9 / 97.5 | 26 | 0.0 | 0.0 | 77.8 | 2.7 | 0.0 / 0.0 | long_scoreboard 22.9, lg_throttle 17.6, no_instruction 4.7 | latency_bound |
| merge_tile_kernel | sort | 1.8 | 48.8 | 21.6 | 8.7 | 50.0 | 52.8 | 63.6 / 100.0 | 40 | 0.0 | 0.0 | 99.9 | 16.0 | 0.0 / 0.0 | wait 3.8, short_scoreboard 1.7, long_scoreboard 1.3 | mixed |
| zero_x_guards_kernel | guards | 1.0 | 0.1 | 6.1 | 0.3 | 78.7 | 82.6 | 38.0 / 100.0 | 36 | 0.0 | 0.0 | 99.1 | 0.3 | 0.0 / 0.0 | lg_throttle 39.5, drain 26.7, no_instruction 8.7 | latency_bound |
| pml_correct_kernel | absorbers | 0.9 | 1.5 | 10.9 | 9.6 | 88.6 | 66.6 | 35.6 / 94.7 | 40 | 0.0 | 0.0 | 100.0 | 9.3 | 0.0 / 0.0 | long_scoreboard 13.6, lg_throttle 12.9, no_instruction 2.0 | latency_bound |
| ionize_kernel | ionization | 0.8 | 10.6 | 49.6 | 49.6 | 74.7 | 20.3 | 15.7 / 16.7 | 255 | 16.5 | 2.1 | 97.3 | 30.7 | 0.0 / 0.0 | long_scoreboard 10.7, lg_throttle 1.4, wait 1.2 | mixed |

### 5090 2d-f32

Cells 448 × 256, 553901 particles alive, window at step 1099 of 1799; kernel time 1.21 ms per step in 200.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | deposit | 32.3 | 3.1 | 14.8 | 13.9 | 38.7 | 35.7 | 16.4 / 33.3 | 127 | 4.0 | 0.0 | 60.6 | 96.4 | 0.0 / 0.0 | lg_throttle 7.8, long_scoreboard 5.9, wait 1.8 | occupancy_limited |
| merge_pass_kernel | sort | 29.9 | 19.5 | 16.7 | 16.7 | 44.4 | 12.9 | 76.7 / 100.0 | 30 | 0.0 | 0.0 | 100.0 | 171.6 | 0.0 / 0.0 | long_scoreboard 35.7, wait 3.9, short_scoreboard 2.2 | latency_bound |
| merge_tile_kernel | sort | 8.0 | 48.5 | 21.5 | 9.3 | 50.0 | 52.3 | 64.0 / 100.0 | 40 | 0.0 | 0.0 | 99.9 | 16.9 | 0.0 / 0.0 | wait 3.8, short_scoreboard 1.7, long_scoreboard 1.3 | mixed |
| gather_all_kernel | gather | 5.2 | 9.2 | 78.6 | 78.6 | 6.7 | 4.3 | 75.9 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 108.0 | 0.0 / 0.0 | long_scoreboard 101.1, lg_throttle 64.4, mio_throttle 6.4 | memory_bound |
| fill_guards_axis_kernel | guards | 5.0 | 0.1 | 8.2 | 0.6 | 39.2 | 68.6 | 37.2 / 97.3 | 22 | 0.0 | 0.0 | 90.3 | 1.1 | 0.0 / 0.0 | long_scoreboard 26.8, no_instruction 6.1, wait 2.3 | latency_bound |
| pml_correct_kernel | absorbers | 2.0 | 0.7 | 7.3 | 3.4 | 47.6 | 69.1 | 35.8 / 94.1 | 36 | 0.0 | 0.0 | 100.0 | 2.2 | 0.0 / 0.0 | long_scoreboard 21.2, no_instruction 3.8, short_scoreboard 2.4 | latency_bound |
| zero_x_guards_kernel | guards | 1.8 | 0.1 | 10.9 | 0.5 | 0.0 | 83.2 | 42.8 / 100.0 | 36 | 0.0 | 0.0 | 99.2 | 0.3 | 0.0 / 0.0 | no_instruction 12.4, short_scoreboard 6.2, mio_throttle 3.1 | latency_bound |
| flux_reduce_kernel | deposit | 1.7 | 14.5 | 76.6 | 76.6 | 22.0 | 8.0 | 43.7 / 93.7 | 36 | 0.0 | 0.0 | 93.5 | 72.0 | 0.0 / 0.0 | long_scoreboard 35.3, wait 1.8, math_pipe_throttle 0.3 | memory_bound |
| push_kernel | push | 1.7 | 28.2 | 46.6 | 46.6 | 68.6 | 45.9 | 59.8 / 75.0 | 56 | 0.0 | 0.0 | 99.6 | 19.6 | 0.0 / 0.0 | long_scoreboard 14.0, wait 2.1, short_scoreboard 1.0 | mixed |
| sort_key_nd_kernel | sort | 1.4 | 8.8 | 43.4 | 43.2 | 0.0 | 6.2 | 77.6 / 100.0 | 36 | 0.0 | 0.0 | 99.9 | 20.4 | 0.0 / 0.0 | long_scoreboard 47.5, short_scoreboard 3.6, no_instruction 3.3 | mixed |
| segments_from_keys_kernel | sort | 1.4 | 20.5 | 39.2 | 38.9 | 61.2 | 22.2 | 76.3 / 100.0 | 36 | 0.0 | 0.0 | 94.7 | 16.3 | 0.0 / 0.0 | long_scoreboard 14.0, short_scoreboard 3.4, wait 3.2 | latency_bound |
| perm_from_keys_kernel | sort | 1.2 | 17.1 | 40.6 | 40.3 | 0.0 | 7.1 | 73.6 / 100.0 | 36 | 0.0 | 0.0 | 100.0 | 16.0 | 0.0 / 0.0 | long_scoreboard 20.4, short_scoreboard 4.6, wait 3.2 | mixed |
| pml_shift_kernel | absorbers | 1.1 | 0.5 | 9.5 | 1.6 | 5.3 | 66.0 | 34.4 / 93.6 | 36 | 0.0 | 0.0 | 100.0 | 0.5 | 0.0 / 0.0 | long_scoreboard 16.5, no_instruction 6.8, short_scoreboard 4.3 | latency_bound |
| sharpen_x_kernel | gather | 0.9 | 5.1 | 11.3 | 11.3 | 66.2 | 27.9 | 43.1 / 93.8 | 20 | 0.0 | 0.0 | 94.6 | 2.9 | 0.0 / 0.0 | long_scoreboard 18.4, no_instruction 4.8, mio_throttle 2.3 | latency_bound |
| fold_guards_axis_kernel | guards | 0.8 | 0.1 | 8.5 | 0.8 | 61.5 | 69.9 | 36.3 / 97.2 | 16 | 0.0 | 0.0 | 81.5 | 0.2 | 0.0 / 0.0 | long_scoreboard 26.1, no_instruction 5.2, mio_throttle 2.1 | latency_bound |
| shift_columns_kernel | window | 0.8 | 4.2 | 10.2 | 10.2 | 34.8 | 37.2 | 45.9 / 93.8 | 36 | 0.0 | 0.0 | 89.4 | 3.3 | 0.0 / 0.0 | long_scoreboard 17.5, no_instruction 6.1, short_scoreboard 4.5 | latency_bound |

### 5090 3d-dual4

Cells 224 × 128 × 128, 7390524 particles alive, window at step 596 of 985; kernel time 209.62 ms per step in 364.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| push_kernel | push | 41.2 | 9.3 | 73.8 | 73.8 | 51.5 | 42.1 | 15.1 / 16.7 | 255 | 33.1 | 8.1 | 99.8 | 112528.0 | 0.0 / 0.0 | long_scoreboard 52.1, lg_throttle 3.6, wait 1.4 | memory_bound |
| flux_patch_kernel | deposit | 37.1 | 9.2 | 76.4 | 74.9 | 62.3 | 66.9 | 13.3 / 16.7 | 255 | 13.8 | 6.2 | 71.7 | 102571.1 | 0.0 / 0.0 | lg_throttle 28.5, long_scoreboard 14.6, wait 1.4 | memory_bound |
| flux_reduce_kernel | deposit | 13.0 | 8.6 | 95.4 | 95.4 | 80.0 | 4.6 | 79.8 / 91.7 | 40 | 0.0 | 0.0 | 94.5 | 45582.8 | 0.0 / 0.0 | long_scoreboard 103.0, lg_throttle 6.3, wait 2.3 | memory_bound |
| gather_all_kernel | gather | 3.3 | 4.6 | 83.6 | 83.5 | 77.5 | 56.8 | 94.4 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 10212.7 | 0.0 / 0.0 | lg_throttle 864.5, long_scoreboard 152.7, mio_throttle 8.5 | memory_bound |
| ionize_kernel | ionization | 1.5 | 9.5 | 73.0 | 73.0 | 58.8 | 41.3 | 15.0 / 16.7 | 255 | 33.7 | 8.0 | 99.8 | 3980.2 | 0.0 / 0.0 | long_scoreboard 49.7, lg_throttle 2.6, wait 1.4 | memory_bound |

### 5090 3d-f32

Cells 224 × 128 × 128, 7403250 particles alive, window at step 601 of 985; kernel time 24.72 ms per step in 347.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | deposit | 45.5 | 6.8 | 76.9 | 76.9 | 39.6 | 50.0 | 19.7 / 25.0 | 163 | 7.1 | 0.0 | 77.1 | 15229.8 | 0.0 / 0.0 | lg_throttle 37.2, long_scoreboard 22.8, wait 1.5 | memory_bound |
| flux_reduce_kernel | deposit | 24.7 | 32.9 | 86.0 | 86.0 | 19.1 | 10.2 | 82.6 / 91.7 | 40 | 0.0 | 0.0 | 93.9 | 9101.0 | 0.0 / 0.0 | long_scoreboard 29.9, wait 3.3, branch_resolving 0.4 | memory_bound |
| gather_all_kernel | gather | 8.3 | 5.1 | 83.0 | 83.0 | 6.3 | 9.1 | 80.3 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 2860.6 | 0.0 / 0.0 | lg_throttle 241.3, long_scoreboard 158.3, mio_throttle 13.4 | memory_bound |
| radix_scatter_chunked_kernel | sort | 8.2 | 51.7 | 63.1 | 46.6 | 14.2 | 71.5 | 95.0 / 100.0 | 39 | 0.0 | 0.0 | 100.0 | 1713.9 | 0.0 / 244389.0 | barrier 3.9, mio_throttle 3.8, membar 2.3 | memory_bound |
| push_kernel | push | 2.9 | 27.1 | 62.2 | 62.2 | 71.7 | 67.2 | 23.9 / 25.0 | 150 | 0.0 | 0.0 | 99.8 | 779.5 | 0.0 / 0.0 | long_scoreboard 6.8, wait 1.3, short_scoreboard 0.5 | memory_bound |
| radix_histogram_atomic_kernel | sort | 2.4 | 14.7 | 85.7 | 85.7 | 0.2 | 54.3 | 90.6 / 100.0 | 16 | 0.0 | 0.0 | 100.0 | 1110.9 | 0.0 / 237978.0 | long_scoreboard 47.3, membar 21.5, barrier 8.6 | memory_bound |
| sort_key_nd_kernel | sort | 1.2 | 13.4 | 89.7 | 88.5 | 0.0 | 0.3 | 87.4 / 100.0 | 36 | 0.0 | 0.0 | 99.8 | 422.1 | 0.0 / 0.0 | long_scoreboard 67.0, wait 3.0, short_scoreboard 2.6 | memory_bound |
| fill_guards_axis_kernel | guards | 0.7 | 5.1 | 16.7 | 15.3 | 38.3 | 39.4 | 50.1 / 95.7 | 20 | 0.0 | 0.0 | 87.6 | 81.7 | 0.0 / 0.0 | long_scoreboard 36.7, no_instruction 4.2, mio_throttle 3.4 | latency_bound |
| yee_b_kernel | field solve | 0.6 | 16.6 | 82.8 | 82.8 | 55.4 | 51.2 | 78.9 / 87.5 | 36 | 0.0 | 0.0 | 100.0 | 206.1 | 0.0 / 0.0 | long_scoreboard 41.9, wait 1.1, math_pipe_throttle 0.9 | memory_bound |
| segments_from_keys_kernel | sort | 0.6 | 39.7 | 82.0 | 82.0 | 62.6 | 20.5 | 84.5 / 100.0 | 36 | 0.0 | 0.0 | 94.5 | 211.4 | 0.0 / 0.0 | long_scoreboard 10.7, wait 3.1, short_scoreboard 3.0 | memory_bound |
| scan_tile_kernel | sort | 0.5 | 13.6 | 36.8 | 34.5 | 26.0 | 59.5 | 54.9 / 100.0 | 40 | 0.0 | 0.0 | 100.0 | 135.5 | 0.0 / 0.0 | long_scoreboard 27.5, mio_throttle 9.2, short_scoreboard 6.5 | latency_bound |

### 5090 2d-rev

Cells 448 × 256, 534511 particles alive, window at step 1079 of 1799; kernel time 4.1 ms per step in 451.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rev_active | other | 34.7 | 1.3 | 16.4 | 12.5 | 41.7 | 60.8 | 27.6 / 64.5 | 199 | 0.0 | 0.0 | 89.1 | 387.0 | 243542.0 / 0.0 | long_scoreboard 166.8, lg_throttle 24.2, drain 12.5 | latency_bound |
| aug_fwd | other | 34.3 | 3.2 | 43.0 | 16.1 | 63.3 | 87.2 | 32.7 / 59.8 | 130 | 0.0 | 0.0 | 86.1 | 402.6 | 2692.0 / 0.0 | lg_throttle 157.9, long_scoreboard 11.4, drain 5.8 | mixed |
| merge_pass_kernel | sort | 9.5 | 19.6 | 16.7 | 16.6 | 44.4 | 12.9 | 76.6 / 100.0 | 30 | 0.0 | 0.0 | 100.0 | 172.4 | 0.0 / 0.0 | long_scoreboard 35.8, wait 3.9, short_scoreboard 2.2 | latency_bound |
| flux_patch_kernel | deposit | 6.4 | 4.3 | 25.1 | 23.7 | 39.0 | 36.2 | 21.2 / 33.3 | 127 | 3.9 | 0.0 | 68.2 | 106.8 | 0.0 / 0.0 | lg_throttle 7.6, long_scoreboard 6.2, wait 1.8 | occupancy_limited |
| mapreduce_1d_kernel | other | 2.9 | 0.6 | 10.1 | 4.2 | 12.4 | 57.1 | 16.3 / 100.0 | 40 | 0.0 | 0.0 | 98.8 | 13.1 | 0.0 / 0.0 | long_scoreboard 10.0, barrier 5.8, short_scoreboard 4.7 | occupancy_limited |
| merge_tile_kernel | sort | 2.6 | 48.7 | 21.6 | 8.9 | 49.9 | 52.6 | 63.6 / 100.0 | 40 | 0.0 | 0.0 | 99.9 | 16.0 | 0.0 / 0.0 | wait 3.8, short_scoreboard 1.7, long_scoreboard 1.3 | mixed |
| scatter_perm_kernel | sort | 2.5 | 5.0 | 43.9 | 43.6 | 10.9 | 15.5 | 71.5 / 100.0 | 16 | 0.0 | 0.0 | 100.0 | 130.9 | 0.0 / 0.0 | long_scoreboard 91.5, no_instruction 9.1, mio_throttle 3.3 | mixed |
| gather_all_kernel | gather | 2.3 | 7.3 | 72.8 | 72.8 | 7.5 | 3.6 | 97.7 / 100.0 | 26 | 0.0 | 0.0 | 100.0 | 121.9 | 0.0 / 0.0 | long_scoreboard 213.3, mio_throttle 2.0, no_instruction 1.4 | memory_bound |

### 5090 3d-rev

Cells 224 × 128 × 128, 7360238 particles alive, window at step 591 of 985; kernel time 103.99 ms per step in 699.0 dispatches per step.

| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rev_active | other | 50.1 | 2.3 | 20.6 | 15.5 | 39.6 | 67.6 | 44.1 / 58.4 | 255 | 12.9 | 12.9 | 93.4 | 14235.1 | 1.3122274e7 / 0.0 | long_scoreboard 783.9, lg_throttle 730.3, drain 91.5 | latency_bound |
| aug_fwd | other | 24.0 | 6.1 | 74.2 | 29.9 | 81.2 | 90.5 | 21.9 / 34.6 | 255 | 0.4 | 0.4 | 87.5 | 13225.6 | 493707.0 / 0.0 | lg_throttle 121.3, long_scoreboard 11.2, drain 3.4 | memory_bound |
| flux_patch_kernel | deposit | 10.8 | 6.7 | 77.2 | 77.2 | 39.5 | 50.0 | 19.6 / 25.0 | 163 | 7.2 | 0.0 | 78.9 | 15188.4 | 0.0 / 0.0 | lg_throttle 39.1, long_scoreboard 23.5, wait 1.5 | memory_bound |
| flux_reduce_kernel | deposit | 5.9 | 32.7 | 86.2 | 86.2 | 19.0 | 10.2 | 82.9 / 91.7 | 40 | 0.0 | 0.0 | 93.9 | 9154.9 | 0.0 / 0.0 | long_scoreboard 29.9, wait 3.3, branch_resolving 0.4 | memory_bound |
| flux_pullback_3d_kernel | deposit | 2.1 | 55.5 | 55.5 | 25.8 | 90.6 | 83.0 | 24.5 / 25.0 | 145 | 2.1 | 0.0 | 100.0 | 989.0 | 0.0 / 0.0 | long_scoreboard 2.6, wait 1.3, dispatch_stall 0.3 | mixed |
| gather_all_kernel | gather | 2.0 | 5.0 | 83.5 | 83.5 | 7.5 | 7.7 | 79.2 / 100.0 | 26 | 0.0 | 0.0 | 100.0 | 2930.2 | 0.0 / 0.0 | long_scoreboard 415.7, wait 1.3, mio_throttle 0.6 | memory_bound |
| radix_scatter_chunked_kernel | sort | 2.0 | 51.6 | 63.4 | 48.6 | 14.2 | 71.6 | 95.1 / 100.0 | 39 | 0.0 | 0.0 | 100.0 | 1776.4 | 0.0 / 245079.0 | barrier 3.9, mio_throttle 3.8, membar 2.3 | memory_bound |

