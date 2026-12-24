# First runs on an AMD MI300X: the 3D pulse case and the phases of a step

**Summary.**
- The solver runs on an MI300X through AMDGPU.jl without a change to the engine. J of the 3D pulse case at five pulses is within 2.5·10⁻⁶ relative of its values on an RTX 5090, and four partials within 5·10⁻⁶ or the recorded digits.
- It is slower: 10.5 s a run against 3.9 s, and 55.4 s against 16.5 s with duals of four parameters.
- In the trapped 3D case the push takes 3.1 times as long as on the RTX 5090 (10.7 times with duals) and the deposit 3.9 times (3.5 times). Sort, window and fields take about as long or less.
- The tile deposit (`tile = 4`) makes a step on the MI300X 1.65 times faster in Float32 and 1.40 times with duals.

| | |
|---|---|
| Work packages | the cases of WP-121 and WP-122; goals A4, A6 |
| Code | `scripts/fast3d/trims.jl` at `2badc60e`, `scripts/fast3d/trapped.jl` at `8854163b`, both `dirty = false` |
| Runs | `mi300x-first-runs/` (`result.toml`, `manifest.toml` each) |
| Input hashes | none; the outputs' SHA-256 are in the manifests |
| Environment | Julia 1.13.5, AMDGPU.jl 2.13.1 with its ROCm 10.2 artifacts; one rented AMD Instinct MI300X (192 GB, a virtual function), Intel Xeon Platinum 8470 host |
| Status | measured, one run per row, no independent review |

The RTX 5090 values are those of `wp-121-trims-3d.md` (rows `trimmed`) and `wp-122-tile-deposit.md`. With duals the trapped case ran to t = 200 here and to t = 300 there, so only its phases, taken at the same steps, compare; the whole-run times do not.

Trapped 3D case, ms per step, phases as means of 20 steps:

| card | type | step | push | sort | window | deposit | fields | run |
|---|---|---|---|---|---|---|---|---|
| MI300X | Float32 | reference-sort4 | 3.83 | 0.73 | 0.50 | 11.28 | 0.71 | 19.66 |
| MI300X | Float32 | reference-sort4-tile4 | 3.98 | 0.72 | 0.46 | 3.42 | 0.71 | 11.88 |
| MI300X | Float32 | fast-sort4 | 3.85 | 0.74 | 0.53 | 10.90 | 0.71 | 19.25 |
| RTX 5090 | Float32 | reference-sort4 | 1.25 | 0.79 | 0.40 | 2.93 | 0.66 | 6.37 |
| RTX 5090 | Float32 | reference-sort4-tile4 | 1.26 | 0.79 | 0.41 | 2.34 | 0.68 | 6.13 |
| MI300X | Dual{Float32,4} | reference-sort4 | 47.53 | 1.01 | 0.90 | 51.22 | 1.90 | 110.87 (t = 200) |
| MI300X | Dual{Float32,4} | reference-sort4-tile4 | 45.17 | 0.99 | 0.90 | 17.61 | 1.90 | 78.96 (t = 200) |
| RTX 5090 | Dual{Float32,4} | reference-sort4 | 4.43 | 1.55 | 1.56 | 14.51 | 3.29 | 27.61 |
| RTX 5090 | Dual{Float32,4} | reference-sort4-tile4 | 4.75 | 1.55 | 1.64 | 12.43 | 3.02 | 25.80 |

## Not shown

- Why the push is slow there; no counters were read.
- The package tests on an AMD card, reproducibility of the bits between two runs, 2D, Float64 and reverse mode.
- Any workgroup size but the default.
