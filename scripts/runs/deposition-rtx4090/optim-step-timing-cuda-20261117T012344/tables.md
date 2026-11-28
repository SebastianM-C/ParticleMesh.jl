Seconds per run of 512 steps (NVIDIA GeForce RTX 4090):

| element type | mode | `run!` | push | sort | deposit | window | fields | other |
|---|---|---|---|---|---|---|---|---|
| `Float32` | Reference | 0.37 | 0.01 | 0.09 | 0.03 | 0.05 | 0.05 | 0.15 |
| `Float32` | Fast | 0.35 | 0.01 | 0.0 | 0.06 | 0.06 | 0.06 | 0.15 |
| `Float64` | Reference | 0.79 | 0.03 | 0.09 | 0.22 | 0.05 | 0.05 | 0.37 |
| `Float64` | Fast | 0.7 | 0.04 | 0.0 | 0.17 | 0.06 | 0.06 | 0.37 |
| `Dual{Float32,2}` | Reference | 0.61 | 0.03 | 0.1 | 0.13 | 0.05 | 0.06 | 0.28 |
| `Dual{Float64,2}` | Reference | 2.16 | 0.1 | 0.16 | 0.82 | 0.1 | 0.09 | 1.06 |

Milliseconds per call on the last state:

| element type | `deposit_flux!` | patch kernel | reduce kernel | `sort_by_cell!` (sorted input) |
|---|---|---|---|---|
| `Float32` | 0.06 | 0.05 | 0.01 | 0.16 |
| `Float64` | 0.44 | 0.42 | 0.02 | 0.16 |
| `Dual{Float32,2}` | 0.22 | 0.22 | 0.02 | 0.16 |
| `Dual{Float64,2}` | 1.66 | 1.62 | 0.04 | 0.18 |

Milliseconds per call of the patch kernel per work-group:

| element type | `nothing` | `1` | `8` | `64` | `512` |
|---|---|---|---|---|---|
| `Float32` | 0.05 | 0.3 | 0.06 | 0.05 | 0.1 |
| `Float64` | 0.42 | 3.2 | 0.51 | 0.24 | 0.85 |
| `Dual{Float32,2}` | 0.19 | 8.18 | 1.16 | 0.21 | 0.42 |
| `Dual{Float64,2}` | 1.62 | 17.5 | 2.99 | 1.09 | 3.4 |

Milliseconds per call of the deposition per patch layout:

| element type | `deposit_flux!` StencilMajor | patch StencilMajor | reduce StencilMajor | `deposit_flux!` CellMajor | patch CellMajor | reduce CellMajor |
|---|---|---|---|---|---|---|
| `Float32` | 0.1 | 0.08 | 0.03 | 0.06 | 0.05 | 0.01 |
| `Float64` | 0.49 | 0.47 | 0.03 | 0.47 | 0.46 | 0.02 |
| `Dual{Float32,2}` | 0.34 | 0.31 | 0.04 | 0.24 | 0.23 | 0.02 |
| `Dual{Float64,2}` | 1.79 | 1.77 | 0.05 | 1.79 | 1.75 | 0.05 |
