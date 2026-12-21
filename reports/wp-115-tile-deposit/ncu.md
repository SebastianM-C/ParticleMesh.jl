| run | kernel | launch | Duration (ms) | Registers Per Thread | Static Shared Memory Per Block (KB) | Block Size | Block Limit Registers | Block Limit Shared Mem | Theoretical Occupancy (%) | Achieved Occupancy (%) | Eligible Warps Per Scheduler | Compute (SM) Throughput (%) | Memory Throughput (%) | DRAM Throughput (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wp115-tiles-ncu-p1 | flux_patch | 1 | 0.918 | 200 | 0 | 256 | 1 | 8 | 16.7 | 12.5 | 0.16 | 10.7 | 71.4 | 71.4 |
| wp115-tiles-ncu-p1 | flux_reduce | 1 | 0.588 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76.8 | 0.44 | 32.6 | 83.1 | 83.1 |
| wp115-tiles-ncu-p1 | flux_patch | 2 | 1.14 | 158 | 0 | 384 | 1 | 8 | 25 | 18.0 | 0.13 | 8.24 | 71.8 | 71.8 |
| wp115-tiles-ncu-p1 | flux_reduce | 2 | 0.591 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76.1 | 0.43 | 32.2 | 82.6 | 82.6 |
| wp115-tiles-ncu-p1 | flux_patch | 3 | 1.14 | 163 | 0 | 384 | 1 | 8 | 25 | 18.2 | 0.13 | 8.22 | 71.7 | 71.7 |
| wp115-tiles-ncu-p1 | flux_reduce | 3 | 0.61 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76.2 | 0.44 | 31.2 | 82.6 | 82.6 |
| wp115-tiles-ncu-p1 | tile_partial_bins | 1 | 1.09 | 179 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.28 | 25.2 | 37.5 | 11.4 |
| wp115-tiles-ncu-p1 | tile_reduce | 1 | 0.0688 | 40 | 0 | 670 | 2 | 8 | 87.5 | 73.1 | 0.78 | 30.4 | 63.8 | 63.8 |
| wp115-tiles-ncu-p1 | tile_partial_bins | 2 | 1.07 | 179 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.27 | 24.2 | 38.1 | 11.6 |
| wp115-tiles-ncu-p1 | tile_reduce | 2 | 0.0787 | 40 | 0 | 670 | 2 | 8 | 87.5 | 73.1 | 0.79 | 26.6 | 65.6 | 65.6 |
| wp115-tiles-ncu-p1 | tile_partial_bins | 3 | 1.11 | 185 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.27 | 24.3 | 36.6 | 11.2 |
| wp115-tiles-ncu-p1 | tile_reduce | 3 | 0.068 | 40 | 0 | 670 | 2 | 8 | 87.5 | 72.4 | 0.79 | 30.7 | 64.2 | 64.2 |
| wp115-tiles-ncu-p8 | flux_patch | 1 | 1.91 | 200 | 0 | 256 | 1 | 8 | 16.7 | 14.4 | 0.25 | 18.6 | 59.7 | 59.7 |
| wp115-tiles-ncu-p8 | flux_reduce | 1 | 0.604 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76.7 | 0.44 | 31.7 | 83.2 | 83.2 |
| wp115-tiles-ncu-p8 | flux_patch | 2 | 1.87 | 158 | 0 | 384 | 1 | 8 | 25 | 20.3 | 0.25 | 18.0 | 70.4 | 70.4 |
| wp115-tiles-ncu-p8 | flux_reduce | 2 | 0.591 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76 | 0.43 | 32.2 | 82.6 | 82.6 |
| wp115-tiles-ncu-p8 | flux_patch | 3 | 1.88 | 163 | 0 | 384 | 1 | 8 | 25 | 20.3 | 0.25 | 18.0 | 70.4 | 70.4 |
| wp115-tiles-ncu-p8 | flux_reduce | 3 | 0.59 | 40 | 0 | 670 | 2 | 8 | 87.5 | 76.3 | 0.43 | 32.2 | 82.7 | 82.7 |
| wp115-tiles-ncu-p8 | tile_partial_bins | 1 | 2.45 | 179 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.24 | 21.0 | 55.1 | 23.8 |
| wp115-tiles-ncu-p8 | tile_reduce | 1 | 0.0784 | 40 | 0 | 670 | 2 | 8 | 87.5 | 73.0 | 0.79 | 26.7 | 66.2 | 66.2 |
| wp115-tiles-ncu-p8 | tile_partial_bins | 2 | 2.42 | 179 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.23 | 20.5 | 55.8 | 23.4 |
| wp115-tiles-ncu-p8 | tile_reduce | 2 | 0.0682 | 40 | 0 | 670 | 2 | 8 | 87.5 | 73.1 | 0.78 | 30.7 | 64.2 | 64.2 |
| wp115-tiles-ncu-p8 | tile_partial_bins | 3 | 2.47 | 185 | 27.9 | 64 | 4 | 3 | 12.5 | 12.4 | 0.23 | 20.6 | 54.6 | 22.8 |
| wp115-tiles-ncu-p8 | tile_reduce | 3 | 0.069 | 40 | 0 | 670 | 2 | 8 | 87.5 | 89.0 | 0.77 | 30.3 | 65.2 | 65.2 |
