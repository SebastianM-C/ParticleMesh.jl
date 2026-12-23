# WP-122: the integer flux deposit tile by tile, as a setting

**Summary.**
- With `EMNumerics(; tile = B)` the particles of a tile of `B` cells per axis sum their integers in a workgroup's shared memory, and the grid gets one add per node of the tile. With the default, `tile = 0`, every particle adds to the grid.
- On an RTX 5090 whole steps of a dense uniform plasma are 1.5 to 1.7 times faster with tiles in Float32 and its duals (3D with 8 particles per cell, 2D with 16), the sort included, and 1.2 times in 2D with 4 per cell.
- In the trapped 3D case a step is 1.04 times faster in Float32 and 1.07 times with 4 partials.
- In the trapped 2D case (0.46 million electrons) tiles are slower: 1.49 against 1.29 ms per step in Float32, 18.1 against 13.5 ms in Float64 with 4 partials.
- In Float64 the uniform cases gain 4% or less.
- The objective agrees with the default's to 2.8·10⁻⁶ relative or better in Float32 and to 8.9·10⁻¹⁵ in Float64. On the CPU backend all bits are the same.

| | |
|---|---|
| Work package | WP-122 (`trace/wp/WP-122-tile-deposit-setting.md`); goals A2, A4, A8 |
| Code | `scripts/fast3d/trapped.jl` at commit `901ddf78`; `dirty = false` in every manifest |
| Runs | `wp-122-tile-deposit/`: `trap*` the trapped cases, `uni<axes>d<particles per cell>-*` the uniform plasmas, `-p4` with 4 partials; each with `result.toml` and `manifest.toml` |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13.5, CUDA backend, one rented NVIDIA GeForce RTX 5090 (driver 595.112.13, 575 W limit; clocks not locked), AMD EPYC 7V13 host, nothing else running on the card |
| Status | measured, one run per row; two adversarial checks before the pull request (its description), no independent review |

## Results

`trapped.jl table`, in ms. `reference-sort4` is the default step, `reference-sort4-tile<B>` the same step with tiles of `B` cells; both sort one step in four. The phases are means of 20 steps with a device synchronization after each phase. "run" is the time per step over the rest of the run, without synchronization between phases. The trapped 3D case has 985 steps and 7.2 million plasma electrons, the 2D case 1799 steps and 0.46 million; the uniform plasmas have 16.8 million particles in 128³, 1024² or 2048² cells, and their "J" is the sum of E₁².

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | Float32 | reference-sort4 | 1.25 | 0.79 | 0.4 | 2.93 | 0.66 | 6.05 | 1.0 | 6.37 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4-tile4 | 1.26 | 0.79 | 0.41 | 2.34 | 0.68 | 5.48 | 1.1 | 6.13 | 1.04 | 2.5e-7 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.43 | 1.55 | 1.56 | 14.51 | 3.29 | 25.34 | 1.0 | 27.61 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4-tile4 | 4.75 | 1.55 | 1.64 | 12.43 | 3.02 | 23.39 | 1.08 | 25.8 | 1.07 | 1.1e-6 | 0 |
| 2D | Float32 | reference-sort4 | 0.15 | 0.07 | 0.25 | 0.19 | 0.28 | 0.93 | 1.0 | 1.29 | 1.0 |  | 0 |
| 2D | Float32 | reference-sort4-tile8 | 0.15 | 0.08 | 0.27 | 0.41 | 0.3 | 1.22 | 0.77 | 1.49 | 0.87 | 2.8e-6 | 0 |
| 2D | Dual{Float64,4} | reference-sort4 | 1.82 | 0.2 | 0.43 | 2.78 | 0.5 | 5.73 | 1.0 | 13.53 | 1.0 |  | 0 |
| 2D | Dual{Float64,4} | reference-sort4-tile8 | 1.8 | 0.2 | 0.44 | 6.77 | 0.47 | 9.67 | 0.59 | 18.09 | 0.75 | 8.9e-15 | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4 | 1.62 | 1.14 | 0.0 | 6.98 | 0.16 | 9.9 | 1.0 | 10.69 | 1.0 |  | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4-tile4 | 1.67 | 1.13 | 0.0 | 3.5 | 0.15 | 6.45 | 1.54 | 7.09 | 1.51 | 0.0 | 0 |
| 3D uniform, 8 per cell | Dual{Float32,4} | reference-sort4 | 6.36 | 2.31 | 0.0 | 37.61 | 1.27 | 47.55 | 1.0 | 50.08 | 1.0 |  | 0 |
| 3D uniform, 8 per cell | Dual{Float32,4} | reference-sort4-tile4 | 6.66 | 2.32 | 0.0 | 18.03 | 1.22 | 28.24 | 1.68 | 30.91 | 1.62 | 0.0 | 0 |
| 3D uniform, 8 per cell | Float64 | reference-sort4 | 12.8 | 1.41 | 0.0 | 21.15 | 0.37 | 35.74 | 1.0 | 35.98 | 1.0 |  | 0 |
| 3D uniform, 8 per cell | Float64 | reference-sort4-tile4 | 12.26 | 1.41 | 0.0 | 20.79 | 0.35 | 34.82 | 1.03 | 35.91 | 1.0 | 0.0 | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4 | 1.08 | 0.99 | 0.0 | 4.39 | 0.12 | 6.58 | 1.0 | 7.08 | 1.0 |  | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4-tile8 | 0.99 | 0.97 | 0.0 | 1.51 | 0.12 | 3.58 | 1.84 | 4.32 | 1.64 | 0.0 | 0 |
| 2D uniform, 16 per cell | Dual{Float32,4} | reference-sort4 | 3.24 | 1.82 | 0.0 | 18.52 | 0.56 | 24.13 | 1.0 | 26.96 | 1.0 |  | 0 |
| 2D uniform, 16 per cell | Dual{Float32,4} | reference-sort4-tile8 | 3.42 | 1.79 | 0.0 | 7.6 | 0.54 | 13.36 | 1.81 | 15.99 | 1.69 | 0.0 | 0 |
| 2D uniform, 16 per cell | Dual{Float64,4} | reference-sort4 | 40.71 | 2.88 | 0.0 | 56.71 | 1.0 | 101.31 | 1.0 | 107.18 | 1.0 |  | 0 |
| 2D uniform, 16 per cell | Dual{Float64,4} | reference-sort4-tile8 | 39.48 | 2.87 | 0.0 | 54.27 | 2.52 | 99.14 | 1.02 | 103.54 | 1.04 | 1.2e-16 | 0 |
| 2D uniform, 4 per cell | Float32 | reference-sort4 | 0.99 | 1.0 | 0.0 | 2.94 | 0.47 | 5.39 | 1.0 | 5.97 | 1.0 |  | 0 |
| 2D uniform, 4 per cell | Float32 | reference-sort4-tile8 | 1.07 | 0.98 | 0.0 | 2.05 | 0.38 | 4.47 | 1.21 | 5.04 | 1.18 | 0.0 | 0 |

- The trapped 3D case has 2 electrons per cell, so fewer adds share a node than in the uniform plasmas.
- A tile without particles costs nothing beyond its launch. In an earlier series at commit `a21ac7dd`, where every tile zeroed and read back its shared memory, the trapped 3D step with tiles took 6.40 ms (6.37 without) and 27.97 ms with 4 partials (27.19 without).

## Verification

- The flux by tiles has the default's bits on the CPU backend for any order of the slots, tiles that moved, particles added since the sort and any workgroup size, at N = 1, 2 and 3 in Float32, Float64 and Dual{Float32,3} (T-1560). On CUDA it has the same bits in Float32 and Float64, and duals differ by at most 0.8 eps of the component's largest value, and its own bits do not depend on the order (T-1568).
- Whole runs with a moving window, its refills and ionization, in 2D and 3D: the default's bits on the CPU backend (T-1566); on CUDA the fields' values showed no difference in these runs (T-1569).
- Enzyme's reverse mode through the sort and the flux gives the bits of the flux's pullback (T-1565).
- The precondition flags are those of the default (T-1350).
- The default has main's bits: 621 of 621 digests of `scripts/digest/digest.jl cuda` agree between `a21ac7dd` and main at `896096d6`.

## Not shown

- Why tiles lose in the trapped 2D case was not measured. A tile is one workgroup however many particles it holds, so the dense places of the wake may keep the card waiting.
- Other tile sizes than 8 in 2D and 4 in 3D in whole steps, other GPUs, and the spread between repeated runs.
