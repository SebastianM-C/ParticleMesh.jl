### 2d-dual4

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| kernels busy | 4.53 | 3.67 | 0.812 |
| step, timed (windows 2 on) | 4.67 | 3.81 | 0.815 |
| flux_patch_kernel | 2.36 | 2.32 | 0.981 |
| push_kernel | 0.88 | 0.1 | 0.112 |
| gather_all_kernel | 0.35 | 0.35 | 0.999 |
| merge_pass_kernel | 0.26 | 0.26 | 1.0 |
| flux_reduce_kernel | 0.22 | 0.22 | 1.003 |
| fill_guards_axis_kernel | 0.08 | 0.08 | 1.003 |

Particles alive per species at step 1714: 455350 / 78641 before, 455350 / 78641 after.

### 2d-f32

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| kernels busy | 0.91 | 0.91 | 1.002 |
| step, timed (windows 2 on) | 0.96 | 0.96 | 0.998 |
| flux_patch_kernel | 0.33 | 0.33 | 1.001 |
| merge_pass_kernel | 0.26 | 0.26 | 1.002 |
| merge_tile_kernel | 0.07 | 0.07 | 1.004 |
| gather_all_kernel | 0.05 | 0.05 | 0.999 |
| fill_guards_axis_kernel | 0.04 | 0.04 | 1.002 |
| flux_reduce_kernel | 0.02 | 0.02 | 1.004 |

Particles alive per species at step 1714: 455350 / 78641 before, 455350 / 78641 after.

### 2d-rev

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| reverse kernels busy | 3.4 | 3.39 | 0.998 |
| plain step, timed (windows 2 on) | 1.16 | 1.16 | 1.002 |
| rev_active | 1.23 | 1.23 | 1.0 |
| aug_fwd | 1.14 | 1.13 | 0.995 |
| flux_patch_kernel | 0.34 | 0.34 | 0.996 |
| merge_pass_kernel | 0.26 | 0.26 | 0.998 |
| mapreduce_1d_kernel | 0.08 | 0.08 | 0.998 |
| gather_all_kernel | 0.08 | 0.08 | 1.002 |

Particles alive per species at step 1709: 455269 / 79090 before, 455269 / 79090 after.

### 3d-dual4

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| kernels busy | 209.69 | 123.11 | 0.587 |
| step, timed (windows 2 on) | 211.56 | 124.79 | 0.59 |
| push_kernel | 85.83 | 2.84 | 0.033 |
| flux_patch_kernel | 81.97 | 80.82 | 0.986 |
| flux_reduce_kernel | 27.23 | 27.24 | 1.0 |
| gather_all_kernel | 4.97 | 4.97 | 1.0 |
| ionize_kernel | 3.09 | 0.66 | 0.213 |
| radix_scatter_chunked_kernel | 1.39 | 1.38 | 0.986 |

Particles alive per species at step 941: 7242229 / 132694 before, 7242228 / 132694 after.

### 3d-f32

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| kernels busy | 23.29 | 23.3 | 1.0 |
| step, timed (windows 2 on) | 23.95 | 23.97 | 1.001 |
| flux_patch_kernel | 11.7 | 11.69 | 1.0 |
| flux_reduce_kernel | 6.14 | 6.15 | 1.002 |
| gather_all_kernel | 1.48 | 1.48 | 1.001 |
| radix_scatter_chunked_kernel | 1.37 | 1.37 | 1.0 |
| push_kernel | 0.72 | 0.72 | 0.999 |
| radix_histogram_atomic_kernel | 0.4 | 0.4 | 1.001 |

Particles alive per species at step 941: 7242227 / 132694 before, 7242227 / 132694 after.

### 3d-rev

| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |
|---|---|---|---|
| reverse kernels busy | 96.78 | 96.55 | 0.998 |
| plain step, timed (windows 2 on) | 24.61 | 25.1 | 1.02 |
| rev_active | 47.9 | 47.67 | 0.995 |
| aug_fwd | 22.85 | 22.83 | 0.999 |
| flux_patch_kernel | 11.83 | 11.8 | 0.998 |
| flux_reduce_kernel | 6.13 | 6.17 | 1.007 |
| flux_pullback_3d_kernel | 2.15 | 2.15 | 1.0 |
| gather_all_kernel | 1.63 | 1.63 | 1.001 |

Particles alive per species at step 936: 7242157 / 134448 before, 7242157 / 134448 after.

