# WP-130: one guard fill per sub-step of the mesh solve

**Summary.**
- On an RTX PRO 6000 Blackwell a step of the trapped 3D case takes 5.77 ms instead of 5.87 ms (1.7 % less), and 24.79 ms instead of 25.15 ms with 4 partials (1.4 % less). In 2D it takes 1.41 ms instead of 1.45 ms (2.8 % less).
- All of it comes from the field update: 0.67 to 0.57 ms in 3D, 3.04 to 2.68 ms with 4 partials, 0.17 to 0.10 ms in 2D.
- Every run keeps its bits: J and its partials are the same numbers, and all 60 digests compared on the card are equal.

| | |
|---|---|
| Work package | WP-130 (`trace/wp/WP-130-one-guard-fill-per-substep.md`); goals A2, A4 |
| Code | `scripts/fast3d/trapped.jl`; `main` at commit `869e961d`, the change at commit `a2054cd6`; `dirty = false` in every manifest |
| Runs | `wp-130-field-update/<case>-<n>-<main or branch>`, each with `result.toml` and `manifest.toml`, in which the home directory is written as `~`; `work_package` is the script's, WP-116 |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13, CUDA backend, one rented NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 580.196.07, 600 W limit; clocks not locked), nothing else running on the card during the timings |
| Status | measured, four runs per case and variant; no independent review |

## Results

`trapped.jl table`, in ms: Float32, `Reference()`, a sort in one step of four. The phases are means of 100 steps with a device synchronization after each phase; "run" is the time per step over the rest of the steps, without synchronization between phases. The first row of a case is `main`, the next two the change, the last `main` again.

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.18 | 0.67 | 4.95 | 1.0 | 5.87 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.18 | 0.57 | 4.85 | 1.02 | 5.77 | 1.02 | 0.0 | 0 |
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.18 | 0.57 | 4.85 | 1.02 | 5.77 | 1.02 | 0.0 | 0 |
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.35 | 2.18 | 0.67 | 4.95 | 1.0 | 5.87 | 1.0 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.24 | 1.35 | 11.71 | 3.04 | 21.85 | 1.0 | 25.15 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.23 | 1.34 | 11.7 | 2.68 | 21.46 | 1.02 | 24.79 | 1.01 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.24 | 1.34 | 11.71 | 2.68 | 21.49 | 1.02 | 24.79 | 1.01 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.24 | 1.35 | 11.71 | 3.04 | 21.84 | 1.0 | 25.15 | 1.0 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.15 | 0.17 | 0.17 | 0.62 | 1.0 | 1.45 | 1.0 |  | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.17 | 0.1 | 0.56 | 1.11 | 1.41 | 1.03 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.17 | 0.1 | 0.56 | 1.11 | 1.41 | 1.03 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.17 | 0.16 | 0.62 | 1.0 | 1.45 | 1.0 | 0.0 | 0 |

The processes ran in the order `main`, the change, the change, `main`, each with every case twice. The table has the second run of each process. The first runs (`-1` and `-3`) are up to 6 % slower and scatter by up to 4 % between processes, `main` and the change alike, so they do not resolve a gain of this size; the second runs of a case and variant agree within 0.1 %.

## Verification

- The digests of `scripts/digest/digest.jl` for the 1D, 2D and 3D steps with layers, a window, ionization, M4, antennas and Zernike beams agree with `main`'s: 60 on this card at the commits above, and 99 on the CPU backend before `main` was last merged in (against `1894a6e`, 19 of them again after).
- T-750, T-1640, T-1641 and T-1642 pass on this card (264 checks).

## Not shown

- Other cards, and a run without absorbing layers, which gains less: the fills that are gone stood behind the layers' corrections (99 fills per 3D step before, 27 after).
