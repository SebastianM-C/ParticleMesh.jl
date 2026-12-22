# WP-116: a deterministic flux deposit by integer atomics

**Summary.**
- `Reference()` adds every particle's flux values to the nodes as 64-bit integers with relaxed atomics. Integer sums do not depend on the order, so the fields have the same bits for any order of the particles, without the per-bin patches it used before and without a sort in every step. Both modes sort one step in four (`sort_every = 4`).
- In the trapped 3D case on an RTX 5090 a step takes 6.2 ms against 25.1 ms with the patches in Float32, and 27.0 against 128.8 ms with 4 partials: 4.0 and 4.8 times faster.
- In 2D the phases of a step take 0.92 against 1.69 ms in Float32 and 5.6 against 19.1 ms in Float64 with 4 partials.
- `Fast()` takes 5.3 ms for the 3D Float32 step. The deterministic mode costs 18% more.
- The objective and its partials agree with the patches' to 4.3·10⁻⁶ relative or better in Float32 and to 4.5·10⁻¹³ in Float64.
- The scratch of the 3D Float32 case is 99 MB, where the patches took 2.9 GB (0.5 against 14.7 GB with 4 partials).
- In 2D with 16 particles per cell it is slower than the patches: 7.3 against 5.6 ms for the deposit and its sorts, measured with the prototype.

| | |
|---|---|
| Work package | WP-116 (`trace/wp/WP-116-fixed-point-deposit.md`); goals A2, A4, A8 |
| Code | the engine's step with `scripts/fast3d/trapped.jl`: 3D with partials at commit `7dd65659`, the others at `2821b55a`; the patches with `scripts/fast3d/fixed.jl` at `2662c478`; the prototype with `fixed.jl` at `8466a3fa`; `dirty = false` in every manifest |
| Runs | `wp-116-fixed-point-deposit/`: `wp116b-*-old` the patches, `wp116d-*-new` and `wp116e-*-new` the engine, `wp116-*` the prototype; each with `result.toml` and `manifest.toml` |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13.5, CUDA backend, one rented NVIDIA GeForce RTX 5090 per series (driver 595.112.13, 575 W limit; clocks not locked), AMD EPYC 7V13 host for the engine and the patches, with CPU tests running on other cores |
| Status | measured, one run per row; two adversarial checks before the pull request (its description), no independent review |

## Results

The trapped cases (`trapped.jl table`), in ms. `reference` is the mode with the patches, which sorted in every step. The phases are means of 20 steps with a device synchronization after each phase. "run" is the time per step over the rest of the run, without synchronization between phases. The 3D case has 985 steps and 7.2 million plasma electrons, the 2D case 1799 steps and 0.46 million.

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | Float32 | reference | 1.13 | 2.97 | 2.7 | 16.83 | 0.72 | 24.35 | 1.0 | 25.1 | 1.0 |  | 0 |
| 3D | Float32 | fast-sort4 | 1.04 | 0.79 | 0.38 | 1.5 | 0.65 | 4.36 | 5.58 | 5.26 | 4.78 | 4.1e-6 | 0 |
| 3D | Float32 | reference-sort4 | 1.23 | 0.86 | 0.45 | 2.45 | 0.69 | 5.69 | 4.28 | 6.2 | 4.05 | 8.8e-7 | 0 |
| 3D | Dual{Float32,4} | reference | 8.25 | 5.71 | 6.11 | 105.59 | 5.02 | 130.68 | 1.0 | 128.81 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.46 | 1.54 | 1.53 | 13.61 | 2.81 | 23.95 | 5.46 | 26.98 | 4.77 | 4.3e-6 | 0 |
| 2D | Float32 | reference | 0.15 | 0.25 | 0.41 | 0.59 | 0.29 | 1.69 | 1.0 | 1.99 | 1.0 |  | 0 |
| 2D | Float32 | fast-sort4 | 0.14 | 0.07 | 0.26 | 0.13 | 0.29 | 0.89 | 1.91 | 1.22 | 1.63 | 1.0e-6 | 0 |
| 2D | Float32 | reference-sort4 | 0.13 | 0.07 | 0.25 | 0.18 | 0.29 | 0.92 | 1.85 | 1.26 | 1.58 | 2.4e-6 | 0 |
| 2D | Float64 | fast-sort4 | 0.33 | 0.08 | 0.28 | 0.32 | 0.31 | 1.32 |  | 2.29 |  |  | 0 |
| 2D | Float64 | reference-sort4 | 0.34 | 0.08 | 0.28 | 0.61 | 0.32 | 1.62 |  | 2.57 |  |  | 0 |
| 2D | Dual{Float64,4} | reference | 1.69 | 0.71 | 0.94 | 15.31 | 0.45 | 19.1 | 1.0 | 25.39 | 1.0 |  | 0 |
| 2D | Dual{Float64,4} | reference-sort4 | 1.65 | 0.19 | 0.39 | 2.95 | 0.43 | 5.61 | 3.4 | 13.6 | 1.87 | 4.5e-13 | 0 |

- The "run" values of 2D Float64 and of 2D `Dual{Float64,4}` are not clean: other processes used the card for some seconds of the first two, and the patches' run probably held compilation. Their phases are the better comparison. With the patches the phases of the 2D Float64 step summed to 3.59 ms in the first series (`wp116-trap2d-f64`), 2.2 times the 1.62 ms here.
- With a sort every 8 steps, 17913 births of the 3D case found no free slot in time and were delayed, and J changed by 4% (`wp116-trap3d-f32`). A sort every 4 steps delayed none.

The prototype's deposit alone on a uniform thermal plasma, best of the repeated calls, in ms. 3D is 128³ cells; 2D is 2048² cells at 4 per cell and 1024² at 16. `particle` is the deposit that the engine now has; `reference` is the one with the patches and needs the sort of the "sort" column before every call; `fast54` is `particle` with float atomics; `bin` sums each bin's particles in registers first.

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

- With a sort every 4 steps, the deposit and its sorts take 7.3 ms with `particle` in 2D at 16 per cell (6.36 + 3.76/4) against 5.6 ms with `reference` (1.85 + 3.76), and 7.6 against 11.8 ms in 3D at 8 per cell.

## Verification

On the CPU backend, for Float32, Float64 and duals at N = 1, 2 and 3:

- the flux against the exact sum of its particles' values (T-1310), added to the fields it is given (T-1318);
- the same bits for any order of the slots, sorted or not, with free slots, at every workgroup size (T-1494), and the same fields for any sort period of the step (T-1492);
- no overflow with a full buffer of copies of one particle (T-1495), and a scale from the largest particle in any slot (T-1499);
- two species that share the sums (T-1496), the partial with respect to the time step (T-1497), a plain time step on duals (T-1498).

## Not shown

- One scale serves all particles of a species. In Float32, particles about 10⁶ times lighter than the heaviest one of their species lose digits.
- The engine's 2D runs were made one commit before the sums became fields in one launch per component. With partials that kernel is faster since.
- Other GPUs, and the spread between repeated runs, were not measured.
