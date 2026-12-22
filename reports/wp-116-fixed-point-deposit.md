# WP-116: a deterministic flux deposit by integer atomics

**Summary.**
- A prototype (`scripts/fast3d/fixed.jl`) adds every particle's flux values to the nodes as 64-bit integers with relaxed atomics. Integer sums do not depend on the order, so reruns give the same bits without the per-bin patches of `Reference()` and without a sort in every step.
- In the trapped 3D case on an RTX 5090, with a sort every 4 steps, the phases of a step take 5.2 ms against 24.6 ms with `Reference()` in Float32, and 24.0 against 126 ms with 4 partials: 4.7 and 5.3 times faster.
- In the trapped 2D case the gain is 1.3 times in Float32, 2.0 in Float64 and 3.2 in Float64 with 4 partials.
- The objective and its partials agree with `Reference()` to 1.7·10⁻⁶ relative or better in Float32 and 1.8·10⁻¹² in Float64.
- It keeps 99 MB of scratch in the 3D Float32 case, where `Reference()`'s patches take 2.9 GB (0.5 against 14.7 GB with 4 partials).
- In 2D with 16 particles per cell it is slower than `Reference()`: 7.3 against 5.6 ms for the deposit and its sorts.
- The prototype is not in the engine. A4 describes the reference mode as sort-based, so whether the engine takes it is the owner's decision.

| | |
|---|---|
| Work package | WP-116 (`trace/wp/WP-116-fixed-point-deposit.md`); goals A2, A4, A8 |
| Code | `scripts/fast3d/fixed.jl` at commit `8466a3fa`, `dirty = false` in every manifest |
| Runs | the 15 directories `wp-116-fixed-point-deposit/wp116-*`, each with the run's whole output (`result.toml`) and its `manifest.toml` |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13.5, CUDA backend, one rented NVIDIA GeForce RTX 5090 (driver 595.112.13 and 575 W limit as read on the machine, not in the records; clocks not locked) |
| Status | measured, one run per row; two adversarial checks before the pull request (its description), no independent review |

## Setup

The header of `fixed.jl` describes the fixed-point form and the deposits. In short, a value x becomes `round(x·2^e)`, where a device reduction over the particles gives an `e` that no node's sum can overflow. A Float64 takes two integers.

- `particle` is one work item per particle, all sums in integers: the deposit this report is about.
- `bin` (`bin3`: one launch per component) first sums each bin's particles in float registers, in slot order. It repeats its bits on a rerun, but other sorts give other bits.
- `fast54` is `particle` with float atomics. It is not deterministic.
- `reference` is the engine's own step, which sorts in every step and again when the window moves. `-shift` sorts only when the window moves, `-sortK` every K steps and not at the window's moves.

## Results

The trapped cases (`fixed.jl table`), in ms. The phases are means of 20 steps with a device synchronization after each phase, and "times faster" compares their sums. "run" is the time per step over the other steps of the run. In these runs its clock started at step 4, before the window first moved, and `reference` ran first in each process, so its value probably holds the compilation of the kernels needed later. The ratios of the "run" column (2.2 in 2D Float32, 5.5 in 3D) are therefore too high by an unknown amount. The 3D case has 985 steps and 7.2 million plasma electrons at the end, the 2D case 1799 and 0.46 million.

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2D | Float32 | reference | 0.16 | 0.27 | 0.43 | 0.59 | 0.29 | 1.73 | 1.0 | 2.31 |  | 0 |
| 2D | Float32 | fast54-sort4 | 0.16 | 0.06 | 0.28 | 0.13 | 0.31 | 0.93 | 1.8 | 0.76 | 1.5e-6 | 0 |
| 2D | Float32 | particle-sort4 | 0.16 | 0.06 | 0.3 | 0.44 | 0.34 | 1.31 | 1.3 | 1.04 | 1.7e-6 | 0 |
| 2D | Float32 | particle-shift | 0.17 | 0.0 | 0.41 | 0.46 | 0.27 | 1.31 | 1.3 | 1.01 | 1.5e-6 | 0 |
| 2D | Float64 | reference | 0.41 | 0.3 | 0.59 | 1.9 | 0.4 | 3.59 | 1.0 | 3.9 |  | 0 |
| 2D | Float64 | fast54-sort4 | 0.37 | 0.07 | 0.29 | 0.37 | 0.34 | 1.44 | 2.5 | 0.73 | 1.4e-15 | 0 |
| 2D | Float64 | particle-sort4 | 0.34 | 0.07 | 0.28 | 0.78 | 0.32 | 1.8 | 2.0 | 1.26 | 2.0e-15 | 0 |
| 2D | Float64 | particle-shift | 0.37 | 0.0 | 0.5 | 0.8 | 0.33 | 2.0 | 1.8 | 1.29 | 2.6e-15 | 0 |
| 2D | Dual{Float64,4} | reference | 1.69 | 0.71 | 0.94 | 15.26 | 0.45 | 19.06 | 1.0 | 21.62 |  | 0 |
| 2D | Dual{Float64,4} | particle-shift | 1.66 | 0.0 | 0.89 | 2.85 | 0.42 | 5.82 | 3.3 | 4.93 | 1.8e-12 | 0 |
| 2D | Dual{Float64,4} | particle-sort4 | 1.7 | 0.17 | 0.5 | 3.02 | 0.49 | 5.88 | 3.2 | 4.69 | 1.8e-12 | 0 |
| 3D | Dual{Float32,4} | reference | 5.07 | 5.77 | 6.0 | 106.61 | 2.97 | 126.42 | 1.0 | 126.8 |  | 0 |
| 3D | Dual{Float32,4} | particle-sort4 | 4.48 | 1.43 | 1.52 | 13.72 | 2.81 | 23.97 | 5.3 | 23.62 | 1.4e-6 | 0 |
| 3D | Dual{Float32,4} | particle-shift | 5.88 | 0.0 | 6.37 | 13.32 | 3.01 | 28.58 | 4.4 | 24.44 | 1.2e-6 | 0 |
| 3D | Float32 | reference | 1.05 | 3.09 | 2.9 | 16.77 | 0.81 | 24.61 | 1.0 | 26.47 |  | 0 |
| 3D | Float32 | fast54-sort4 | 1.05 | 0.75 | 0.36 | 1.56 | 0.64 | 4.36 | 5.6 | 3.93 | 4.3e-6 | 0 |
| 3D | Float32 | particle-sort8 | 1.03 | 0.44 | 0.36 | 2.47 | 0.65 | 4.96 | 5.0 | 4.48 | 0.04 | 17913 |
| 3D | Float32 | particle-sort4 | 1.02 | 0.74 | 0.37 | 2.43 | 0.65 | 5.21 | 4.7 | 4.79 | 1.9e-7 | 0 |
| 3D | Float32 | bin-sort4 | 1.05 | 0.75 | 0.45 | 3.4 | 0.74 | 6.4 | 3.8 | 5.13 | 7.6e-7 | 0 |
| 3D | Float32 | particle-shift | 1.02 | 0.0 | 2.67 | 2.3 | 0.65 | 6.64 | 3.7 | 5.51 | 2.5e-7 | 0 |

The deposit alone on a uniform thermal plasma, best of the repeated calls, in ms. 3D is 128³ cells; 2D is 2048² cells at 4 per cell and 1024² at 16. `reference` needs the sort of the "sort" column before every call, the others do not.

| cells | type | per cell | stale steps | sort ms | reference ms | fast ms | fast54 ms | particle ms | bin ms | bin3 ms | reruns bitwise |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2D | Float32 | 16 | 0 | 3.76 | 1.85 | 4.5 | 3.71 | 6.36 | 4.65 |  | true |
| 2D | Float32 | 4 | 0 | 3.78 | 2.94 | 2.15 | 1.77 | 4.9 | 4.07 |  | true |
| 2D | Float64 | 4 | 0 | 4.6 | 14.67 | 4.89 | 4.79 | 11.26 | 15.02 |  | true |
| 3D | Dual{Float32,4} | 1 | 0 | 1.12 | 35.47 |  |  | 4.88 |  | 6.51 | true |
| 3D | Dual{Float32,4} | 8 | 0 | 8.29 | 61.94 |  |  | 35.76 |  | 29.11 | true |
| 3D | Float32 | 1 | 0 | 0.6 | 5.12 | 0.78 | 0.56 | 0.95 | 0.77 |  | true |
| 3D | Float32 | 8 | 0 | 4.21 | 7.57 | 8.03 | 5.67 | 6.52 | 2.75 |  | true |
| 3D | Float32 | 8 | 4 |  |  | 8.73 | 6.08 | 6.86 | 4.29 |  | true |
| 3D | Float64 | 1 | 0 | 0.75 | 12.43 | 1.45 | 1.24 | 2.68 | 5.7 |  | true |
| 3D | Float64 | 8 | 0 | 5.26 | 38.23 | 11.97 | 10.05 | 20.1 | 19.03 |  | true |

- With a sort every 4 steps, the deposit and its sorts take 7.3 ms with `particle` in 2D at 16 per cell (6.36 + 3.76/4) against 5.6 ms with `reference` (1.85 + 3.76), and 7.6 against 11.8 ms in 3D at 8 per cell. The times of `particle` and `bin` are right after a sort; 4 steps later they are 5% and 56% longer in 3D (the "stale" row).
- With a sort every 8 steps, 17913 births of the 3D case found no free slot in time and were delayed, and J changed by 4%. A sort every 4 steps delayed none.

## Verification

T-1490 (`scripts/deposition/test/runtests.jl`), on the CPU backend, for Float32, Float64 with one and two integers, `Dual{Float32,3}` and `Dual{Float64,2}`, at N = 2 and 3:

- every flux value lies within the bound that sets the scale, and a full node of such values stays within 2⁶²;
- the integer sums have the same bits on reruns, for other workgroup sizes, with the components in separate launches, on particles that moved since the last sort, with dead slots, and after a random permutation of the slots;
- all deposits agree with `Reference()` within 100 eps (10⁻¹⁰ for Float64 with one integer).

On the RTX 5090 `particle` and `bin` repeat their bits (last column above).

## Not shown

- One scale serves all particles. Slow or light particles next to one much heavier one keep fewer digits: with one particle 10⁶ times heavier than the others and 2²³ slots, their nodes would be off by about 10⁻⁵ relative (a CPU experiment with the scale of 2²³ slots).
- A whole step with the engine's `Fast()` was not timed, only `fast54`.
- The tests do not check charge conservation. The values are the engine's own flux values, and only their summation differs.
- The reverse pass was not run with it. Its rule for `deposit_flux!` is hand-written and does not differentiate the sums.
- Other GPUs, and the spread between repeated runs, were not measured.
- The prototype reads the scale back on the host, which the engine's rules do not allow (§0.4). An engine version would keep it in a device array.
