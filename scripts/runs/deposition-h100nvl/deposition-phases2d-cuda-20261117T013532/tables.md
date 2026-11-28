Milliseconds per step (the run's seconds over its steps).

| size | cells | particles at the end | element type | mode | step | push | sort | deposit | window | fields | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L | 448 × 512 | 3645492 | `Float32` | Reference | 5.59 | 0.55 | 2.56 | 1.48 | 0.74 | 0.13 | 0.12 |
| L | 448 × 512 | 3645492 | `Float32` | Fast | 11.2 | 0.56 | 0.0037 | 9.52 | 0.76 | 0.17 | 0.18 |
| L | 448 × 512 | 3645492 | `Float64` | Reference | 8.93 | 0.76 | 3.06 | 3.96 | 0.86 | 0.14 | 0.14 |
| L | 448 × 512 | 3645492 | `Float64` | Fast | 15.5 | 0.69 | 0.0036 | 13.6 | 0.81 | 0.16 | 0.18 |
| L | 448 × 512 | 3645492 | `Dual{Float32,2}` | Reference | 14.9 | 1.66 | 3.26 | 8.66 | 0.93 | 0.19 | 0.22 |
| L | 448 × 512 | 3645492 | `Dual{Float64,2}` | Reference | 26.8 | 2.71 | 3.96 | 18.5 | 1.14 | 0.27 | 0.23 |
