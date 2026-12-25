# WP-131: the step's current is written over its fields

**Summary.**
- On an RTX PRO 6000 Blackwell a step of the trapped 3D case takes 5.71 ms instead of 5.77 ms (1.1 % less), and 24.37 ms instead of 24.79 ms with 4 partials (1.7 % less). In 2D the step gains 0.2 %.
- All of it comes from the deposit: 2.18 to 2.11 ms in 3D, 11.70 to 11.30 ms with 4 partials.
- Every run keeps its bits: J and its partials are the same numbers, and all 60 digests compared on the card are equal.

| | |
|---|---|
| Work package | WP-131 (`trace/wp/WP-131-current-written-over.md`); goals A2, A4 |
| Code | `scripts/fast3d/trapped.jl`; before: commit `a2054cd6` (WP-130 on `main`); after: that commit with this change applied as a patch, which the manifests name by a commit of the rented machine, `2eb651a9`, that exists nowhere else. Its engine code is this change's, file for file. `dirty = false` in every manifest |
| Runs | after: `wp-131-current-written-over/<case>-<n>-branch`; before: `wp-130-field-update/<case>-<n>-branch`; each with `result.toml` and `manifest.toml`, in which the home directory is written as `~`; `work_package` is the script's, WP-116 |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13, CUDA backend, one rented NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 580.196.07, 600 W limit; clocks not locked), nothing else running on the card during the timings |
| Status | measured, four runs per case and variant; no independent review |

## Results

`trapped.jl table`, in ms: Float32, `Reference()`, a sort in one step of four. The phases are means of 100 steps with a device synchronization after each phase; "run" is the time per step over the rest of the steps, without synchronization between phases. The first and the last row of a case are the step before the change, the two between them the change.

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.18 | 0.57 | 4.85 | 1.0 | 5.77 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4 | 1.1 | 0.64 | 0.34 | 2.11 | 0.57 | 4.76 | 1.02 | 5.71 | 1.01 | 0.0 | 0 |
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.11 | 0.57 | 4.79 | 1.01 | 5.71 | 1.01 | 0.0 | 0 |
| 3D | Float32 | reference-sort4 | 1.11 | 0.65 | 0.34 | 2.18 | 0.57 | 4.85 | 1.0 | 5.77 | 1.0 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.23 | 1.34 | 11.7 | 2.68 | 21.46 | 1.0 | 24.79 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.23 | 1.34 | 11.3 | 2.68 | 21.05 | 1.02 | 24.37 | 1.02 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.24 | 1.34 | 11.3 | 2.68 | 21.08 | 1.02 | 24.37 | 1.02 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.51 | 1.24 | 1.34 | 11.71 | 2.68 | 21.49 | 1.0 | 24.79 | 1.0 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.17 | 0.1 | 0.56 | 1.0 | 1.41 | 1.0 |  | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.16 | 0.1 | 0.55 | 1.01 | 1.41 | 1.0 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.16 | 0.11 | 0.56 | 1.0 | 1.41 | 1.0 | 0.0 | 0 |
| 2D | Float32 | reference-sort4 | 0.08 | 0.06 | 0.14 | 0.17 | 0.1 | 0.56 | 1.0 | 1.41 | 1.0 | 0.0 | 0 |

The processes ran in the order of the rows, each with every case twice. The table has the second run of each process; the first runs scatter by more than the gain (`reports/wp-130-field-update.md`).

## Verification

- The digests of `scripts/digest/digest.jl` for the 1D, 2D and 3D steps with layers, a window, ionization, M4, antennas and Zernike beams agree with those of `main` at `869e961d`: 60 on this card, 39 on the CPU backend.
- T-1650 passed on this card (102 checks) before it was extended to two different species, a species by itself and old values with partials; the extended test (126 checks) has run on the CPU backend only.

## Not shown

- Other cards, and `Fast()`, which still fills the fields with zeros first and gains nothing.
- The reverse pass on a GPU: T-1651 and the checkpointed runs' tests hold it on the CPU backend.
