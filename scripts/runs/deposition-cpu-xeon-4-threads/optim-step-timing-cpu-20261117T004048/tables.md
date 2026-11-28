Seconds per run of 512 steps (4 threads, Intel(R) Xeon(R) Processor @ 2.30GHz):

| element type | mode | `run!` | push | sort | deposit | window | fields | other |
|---|---|---|---|---|---|---|---|---|
| `Float32` | Reference | 3.32 | 0.66 | 1.23 | 0.67 | 0.51 | 0.07 | 0.14 |
| `Float32` | Fast | 6.92 | 0.68 | 0.0 | 5.1 | 0.55 | 0.1 | 0.18 |
| `Float64` | Reference | 3.19 | 0.58 | 1.19 | 0.7 | 0.45 | 0.07 | 0.12 |
| `Float64` | Fast | 5.95 | 0.58 | 0.0 | 4.86 | 0.58 | 0.1 | 0.13 |
| `Dual{Float32,2}` | Reference | 9.63 | 2.65 | 1.42 | 3.4 | 0.62 | 0.1 | 0.39 |
| `Dual{Float64,2}` | Reference | 10.5 | 1.43 | 2.76 | 4.51 | 1.24 | 0.16 | 0.38 |

Milliseconds per call on the last state:

| element type | `deposit_flux!` | patch kernel | reduce kernel | `sort_by_cell!` (sorted input) |
|---|---|---|---|---|
| `Float32` | 1.06 | 0.77 | 0.2 | 0.95 |
| `Float64` | 1.38 | 0.89 | 0.39 | 1.37 |
| `Dual{Float32,2}` | 6.14 | 5.15 | 0.69 | 2.09 |
| `Dual{Float64,2}` | 6.75 | 5.47 | 0.81 | 2.54 |

Milliseconds per call of the patch kernel per work-group:

| element type | `nothing` | `1` | `8` | `64` | `512` |
|---|---|---|---|---|---|
| `Float32` | 1.03 | 1.03 | 1.35 | 1.3 | 1.34 |
| `Float64` | 1.07 | 0.73 | 1.09 | 1.15 | 1.19 |
| `Dual{Float32,2}` | 50.2 | 4.74 | 22.0 | 30.2 | 46.1 |
| `Dual{Float64,2}` | 51.1 | 5.5 | 23.4 | 30.0 | 102.8 |

Milliseconds per call of the deposition per patch layout:

| element type | `deposit_flux!` StencilMajor | patch StencilMajor | reduce StencilMajor | `deposit_flux!` CellMajor | patch CellMajor | reduce CellMajor |
|---|---|---|---|---|---|---|
| `Float32` | 1.39 | 0.96 | 0.26 | 2.45 | 1.75 | 0.44 |
| `Float64` | 1.38 | 0.75 | 0.39 | 3.79 | 1.99 | 0.4 |
| `Dual{Float32,2}` | 5.04 | 4.39 | 0.52 | 5.94 | 5.55 | 0.5 |
| `Dual{Float64,2}` | 6.29 | 5.48 | 0.74 | 8.66 | 8.02 | 0.85 |
