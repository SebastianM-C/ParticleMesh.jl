# WP-127: crowded tiles over several workgroups, and a flux deposit with fewer loads from the stack

**Summary.**
- Steps with tiles are faster than on `main` in the trapped cases: 1.22 times in 2D in Float32 and 1.35 times in Float64 with 4 partials, 1.10 times in 3D in Float32 and 1.07 times with 4 partials, on an RTX PRO 6000 Blackwell.
- Tiles no longer lose in the small 2D case. Against the step without tiles they are 1.02 times faster there in Float32 and 1 % slower in Float64 with 4 partials; in the trapped 3D case they are 1.09 and 1.02 times faster, in the dense uniform plasmas 1.5 times.
- On an RTX 4080 SUPER tiles are 1.13 times faster than the step without them in the trapped 3D case, 1.08 times with 4 partials and 1.06 times in 2D in Float32; on `main` that was 1.05, 1.04 and 0.88.
- The default, without tiles, takes 24.5 ms instead of 25.4 ms in 3D with 4 partials, 2 to 5 % less in the uniform plasmas, and the same within 1.2 % in the other cases.
- J has `main`'s bits without tiles in Float32. With tiles or partials, its value and each partial move by at most 4.5·10⁻⁶ of themselves in Float32 and 1.4·10⁻¹⁵ in Float64.
- Tiles stay a setting, off by default.

| | |
|---|---|
| Work package | WP-127 (`trace/wp/WP-127-split-crowded-tiles.md`); goals A2, A4, A8 |
| Code | `scripts/fast3d/trapped.jl` and `scripts/fast3d/tile_variants.jl`; `main` at commit `869e961d`, the change at commit `19d7b2d1`, and for the runs on the RTX 4080 SUPER at `1e0fff9a`, whose flux code is the same; the `main` of the whole steps there is `094e8ef3`, which `1e0fff9a` contains; `dirty = false` in every manifest |
| Runs | `wp-127-crowded-tiles/`: `<main or branch>-<n>-<case>` with `result.toml` and `manifest.toml`; for each case `main`, the change, then for the trapped cases the change and `main` again; `4080` in a case's name: on the RTX 4080 SUPER. `cpu-*`: a small 2D case on the CPU, in the same order. `variants-*`: the deposit's launches alone (`tile_variants.jl`). `fused-operations`: digests and fluxes with partials without fused multiply-adds (`scripts/digest/unfused.jl`) |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13.5, CUDA backend, one rented NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 580.196.07, 600 W limit; clocks not locked), AMD EPYC 9555 host, nothing else running on the machine during the timings. `*-4080-*`, `variants-*` and `fused-operations`: Julia 1.13.3, an NVIDIA GeForce RTX 4080 SUPER (driver 620.85.02, 320 W limit) that also drives a desktop, Intel Core i9-14900K, no other compute job during the timings |
| Status | measured, two runs per row in the trapped cases and one in the uniform ones; two adversarial checks before the pull request left draft (its description), no independent review |

## Results

`trapped.jl table`, in ms; `19d7b2d1` is the change, `869e961d` is `main`. `reference-sort4` is the default step, `reference-sort4-tile<B>` the same step with tiles of `B` cells. The phases are means of 20 steps with a device synchronization after each phase; "run" is the time per step over the rest of the run, without synchronization between phases. The ratios are against the default step of the change. The trapped 3D case has 985 steps and 7.3 million plasma electrons, the 2D case 1799 steps and 0.46 million; the uniform plasmas have 16.8 million particles, and their "J" is the sum of E₁².

| case | type | step | commit | runs | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2D | Float32 | reference-sort4 | 19d7b2d1 | 2 | 0.08 | 0.07 | 0.15 | 0.16 | 0.17 | 0.63 | 1.0 | 1.53 | 1.0 |  | 0 |
| 2D | Float32 | reference-sort4-tile8 | 19d7b2d1 | 2 | 0.08 | 0.07 | 0.15 | 0.12 | 0.17 | 0.59 | 1.07 | 1.5 | 1.02 | 1.0e-6 | 0 |
| 2D | Float32 | reference-sort4 | 869e961d | 2 | 0.08 | 0.07 | 0.15 | 0.17 | 0.16 | 0.63 | 1.0 | 1.55 | 0.99 | 0.0 | 0 |
| 2D | Float32 | reference-sort4-tile8 | 869e961d | 2 | 0.08 | 0.07 | 0.15 | 0.42 | 0.16 | 0.89 | 0.71 | 1.82 | 0.84 | 2.6e-6 | 0 |
| 2D | Dual{Float64,4} | reference-sort4 | 19d7b2d1 | 2 | 1.93 | 0.18 | 0.29 | 2.75 | 0.52 | 5.66 | 1.0 | 16.07 | 1.0 |  | 0 |
| 2D | Dual{Float64,4} | reference-sort4 | 869e961d | 2 | 1.92 | 0.17 | 0.28 | 2.82 | 0.52 | 5.73 | 0.99 | 16.14 | 1.0 | 1.4e-15 | 0 |
| 2D | Dual{Float64,4} | reference-sort4-tile8 | 19d7b2d1 | 2 | 1.93 | 0.18 | 0.29 | 2.91 | 0.52 | 5.83 | 0.97 | 16.27 | 0.99 | 9.2e-15 | 0 |
| 2D | Dual{Float64,4} | reference-sort4-tile8 | 869e961d | 2 | 1.92 | 0.18 | 0.28 | 8.08 | 0.53 | 10.99 | 0.52 | 21.92 | 0.73 | 9.5e-15 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 19d7b2d1 | 2 | 4.56 | 1.25 | 1.38 | 10.79 | 3.04 | 21.03 | 1.0 | 24.51 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4-tile4 | 19d7b2d1 | 2 | 4.89 | 1.25 | 1.38 | 10.07 | 3.04 | 20.64 | 1.02 | 24.09 | 1.02 | 4.7e-6 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 869e961d | 2 | 4.56 | 1.25 | 1.38 | 11.74 | 3.04 | 21.96 | 0.96 | 25.37 | 0.97 | 1.9e-7 | 0 |
| 3D | Dual{Float32,4} | reference-sort4-tile4 | 869e961d | 2 | 4.89 | 1.25 | 1.38 | 12.24 | 3.03 | 22.78 | 0.92 | 25.88 | 0.95 | 1.5e-6 | 0 |
| 3D | Float32 | reference-sort4 | 19d7b2d1 | 2 | 1.15 | 0.67 | 0.36 | 2.22 | 0.69 | 5.09 | 1.0 | 6.09 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4-tile4 | 19d7b2d1 | 2 | 1.19 | 0.68 | 0.36 | 1.75 | 0.68 | 4.65 | 1.09 | 5.59 | 1.09 | 1.1e-6 | 0 |
| 3D | Float32 | reference-sort4 | 869e961d | 2 | 1.15 | 0.67 | 0.37 | 2.29 | 0.69 | 5.17 | 0.99 | 6.1 | 1.0 | 0.0 | 0 |
| 3D | Float32 | reference-sort4-tile4 | 869e961d | 2 | 1.19 | 0.68 | 0.36 | 2.4 | 0.69 | 5.32 | 0.96 | 6.13 | 0.99 | 3.8e-7 | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4 | 19d7b2d1 | 1 | 0.86 | 0.97 | 0.0 | 3.89 | 0.07 | 5.79 | 1.0 | 6.65 | 1.0 |  | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4-tile8 | 869e961d | 1 | 0.87 | 0.97 | 0.0 | 1.66 | 0.08 | 3.58 | 1.62 | 4.36 | 1.52 | 0.0 | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4-tile8 | 19d7b2d1 | 1 | 0.86 | 0.97 | 0.0 | 1.71 | 0.07 | 3.62 | 1.6 | 4.4 | 1.51 | 0.0 | 0 |
| 2D uniform, 16 per cell | Float32 | reference-sort4 | 869e961d | 1 | 0.87 | 0.97 | 0.0 | 4.21 | 0.08 | 6.12 | 0.95 | 6.98 | 0.95 | 0.0 | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4 | 19d7b2d1 | 1 | 1.67 | 1.06 | 0.0 | 6.5 | 0.16 | 9.38 | 1.0 | 10.2 | 1.0 |  | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4-tile4 | 19d7b2d1 | 1 | 1.73 | 1.05 | 0.0 | 3.0 | 0.16 | 5.93 | 1.58 | 6.69 | 1.52 | 0.0 | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4-tile4 | 869e961d | 1 | 1.72 | 1.05 | 0.0 | 3.6 | 0.16 | 6.53 | 1.44 | 7.28 | 1.4 | 0.0 | 0 |
| 3D uniform, 8 per cell | Float32 | reference-sort4 | 869e961d | 1 | 1.66 | 1.06 | 0.0 | 6.74 | 0.15 | 9.61 | 0.98 | 10.45 | 0.98 | 0.0 | 0 |

The same on the RTX 4080 SUPER, the trapped cases in Float32 and with 4 partials in 3D; `1e0fff9a` is the change, `094e8ef3` is `main`:

| case | type | step | commit | runs | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2D | Float32 | reference-sort4 | 1e0fff9a | 2 | 0.09 | 0.11 | 0.12 | 0.25 | 0.1 | 0.66 | 1.0 | 1.14 | 1.0 |  | 0 |
| 2D | Float32 | reference-sort4-tile8 | 1e0fff9a | 2 | 0.09 | 0.11 | 0.11 | 0.15 | 0.1 | 0.56 | 1.17 | 1.08 | 1.06 | 1.0e-6 | 0 |
| 2D | Float32 | reference-sort4 | 094e8ef3 | 2 | 0.09 | 0.11 | 0.12 | 0.28 | 0.1 | 0.7 | 0.94 | 1.17 | 0.98 | 0.0 | 0 |
| 2D | Float32 | reference-sort4-tile8 | 094e8ef3 | 2 | 0.09 | 0.11 | 0.12 | 0.36 | 0.1 | 0.77 | 0.85 | 1.32 | 0.87 | 2.6e-6 | 0 |
| 3D | Float32 | reference-sort4 | 1e0fff9a | 2 | 2.1 | 1.65 | 0.72 | 4.52 | 1.39 | 10.39 | 1.0 | 11.28 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4-tile4 | 1e0fff9a | 2 | 2.27 | 1.68 | 0.73 | 3.19 | 1.38 | 9.26 | 1.12 | 10.0 | 1.13 | 1.1e-6 | 0 |
| 3D | Float32 | reference-sort4-tile4 | 094e8ef3 | 2 | 2.26 | 1.69 | 0.73 | 4.09 | 1.43 | 10.2 | 1.02 | 10.97 | 1.03 | 3.8e-7 | 0 |
| 3D | Float32 | reference-sort4 | 094e8ef3 | 2 | 2.12 | 1.65 | 0.71 | 4.83 | 1.37 | 10.69 | 0.97 | 11.55 | 0.98 | 0.0 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 1e0fff9a | 2 | 10.94 | 3.12 | 3.81 | 23.91 | 6.46 | 48.24 | 1.0 | 53.57 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4-tile4 | 1e0fff9a | 2 | 11.73 | 3.21 | 3.81 | 19.61 | 6.49 | 44.85 | 1.08 | 49.67 | 1.08 | 4.7e-6 | 0 |
| 3D | Dual{Float32,4} | reference-sort4-tile4 | 094e8ef3 | 2 | 11.72 | 3.12 | 3.79 | 22.83 | 6.49 | 47.95 | 1.01 | 52.58 | 1.02 | 1.5e-6 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 094e8ef3 | 2 | 10.88 | 3.13 | 3.79 | 26.0 | 6.47 | 50.27 | 0.96 | 54.86 | 0.98 | 1.9e-7 | 0 |

- The two runs of a row differ by 0.6 % or less in time on the RTX PRO 6000 and by up to 2.8 % on the RTX 4080 SUPER, and have the same J.
- Where the time went: the electrons that ionization frees gather in few tiles, up to 8554 in one at step 1601 of the 2D case, where the plasma's fullest tile holds 707. On the RTX 4080 SUPER their launch takes 0.29 ms with `main`'s tiles, one workgroup per tile, and 0.040 ms now (0.079 ms without tiles; `variants-2d-f32`).
- A workgroup takes at most 512 slots, half of them from one tile. With 512, 1024 and 2048 the launches of both species take 2.54, 2.72 and 3.03 ms in 3D on the RTX 4080 SUPER, 14.52, 14.19 and 16.57 ms in 3D with 4 partials, 0.107 ms with each in 2D at step 1201, and 0.109, 0.104 and 0.104 ms at step 1601 (`variants-*`). So 512 is the fastest in 3D in Float32 and within 5 % of the fastest elsewhere.
- In the uniform 2D plasma tiles take 4.40 ms instead of `main`'s 4.36 ms, one run each.
- On the CPU backend tiles are slower than the default, and the change makes them slower: 23.0 instead of 18.5 ms per step in the small 2D case (`cpu-*`, 4 threads of a shared Intel Xeon), against 17.7 and 17.0 ms without tiles, means of two runs that differ by up to 7 %.

## Verification

- On the CPU backend the flux by tiles has the default's bits, also with a whole species in one tile, a buffer filled to its last slot and species of 1 to 9 slots (T-1560, T-1611, T-1612, T-1614, T-1615), and so have whole runs with a moving window and ionization in 2D and 3D (T-1566).
- On the same card, at commit `19d7b2d1`, all CUDA testsets pass: 21 of ParticleMeshCore (7275 tests) and 46 of ParticleMeshElectromagnetic (57301). Among them T-1568 compares the flux by tiles with the default's, T-1613 covers crowded tiles and small species, T-1569 compares whole runs with and without tiles, and T-1316 the default's flux with the exact sums of the values.
- The tiles' sums differ from the default's on the card by at most 3.6·10⁻⁷ of the largest sum in the trapped cases (`variants-*`). On `main` they had the default's bits in Float32; now the compiler fuses other multiplies and adds in the tiles' kernel than in the default's. On the CPU backend the bits are still the same.
- Of the 621 Reference digests of `scripts/digest/digest.jl cuda`, 596 agree with `main`'s, all of Float32 and Float64 among them. The other 25 are of Dual{Float32,3}: 12 of the 2D flux, 12 of the 3D flux and one M4 run. They come from fused multiply-adds alone: on the RTX 4080 SUPER 25 of the 84 digests of these three families differ as well, and none does with every fused multiply-add of the compiled kernels that rounds to nearest written as a multiply and an add, where the fluxes with partials have the CPU's bits on both commits. As compiled, `main`'s and the change's fluxes differ by at most 0.89 eps(Float32) of a component's largest entry, in partials only, and each by at most 1.53 eps from the CPU's (`fused-operations`).

## Not shown

- Other cards, and Float64 and uniform plasmas on the RTX 4080 SUPER. WP-122's timings are from an RTX 5090.
- Dense plasmas in Float64 and with partials, which WP-122 timed before this change.
