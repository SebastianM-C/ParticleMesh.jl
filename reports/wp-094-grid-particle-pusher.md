# WP-094: the grid, the particles per cell, the element type, the pusher and the particle shape of the trapped-beam case

**Summary.**
- J of WP-065's trapped-beam case at its base point converges at second order when Δx and Δy are refined together: the observed order is 2.22 from λ₀/32, /48 and /64, and 2.09 from /48, /64 and /96. With Yee and the compensated gather, J is below the continuum estimate J∞ = 0.026635 by 12.2 % at λ₀/16, 2.35 % at /32, 0.99 % at /48 and 0.55 % at /64.
- At λ₀/32, 2×2 plasma and 1×1 dopant particles per cell are converged. Against 4×4 plasma or 2×2 dopant particles J moves by less than 0.01 %; 1×1 plasma lowers it by 0.47 %.
- Float32 changes J by 4.1·10⁻⁵ of J at λ₀/32 and 4.7·10⁻⁴ at /64, and the elasticities by at most 0.013. That is far below the grid's error at every grid, but it grows with resolution.
- M4 with the compensated gather is 3.83 % above J∞ at λ₀/32 and converges at second order from above. With Δy held at λ₀/8 it does not settle on J∞ (−1.80 % at /64 and still falling), and the 3D runs, which hold Δy = Δz = λ₀/8, fall in the same way against 3D Yee. Why its error has the opposite sign to Yee's is open.
- The pushers' differences are the same with the compensated gather as with the grid's fields, to 1.1 points of J. Vay doubles Boris's error at every grid (−3.98 % against −2.35 % at λ₀/32). Quadratic unitary halves it (−1.21 %), and exact rotation and Higuera–Cary sit between, at the same cost. So the runs rule out Vay but do not make Boris the best choice.
- With the compensated gather the cubic shape gives J within 0.52 % of the quadratic one at every grid (0.06 % at λ₀/32); the linear shape is 1.40 % lower at λ₀/32. The cubic shape exists only as a prototype on a branch.
- The waist's elasticity is not converged at λ₀/32 (0.29, against 0.14 at /96). Duration, focus and density are within 0.2 of their values at /96.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-094 (`trace/wp/WP-094-grid-particle-pusher-review.md`); goals A2, A4, A7, A8 |
| Code | `scripts/resolution/gridppc.jl`, `gridppc3d.jl`, `report.jl`, `report_figures.jl` and `scripts/pushers/born_orbits.jl` at this pull request's head; tests T-1280 to T-1285 (`scripts/resolution/test/resolution.jl`, run by `scripts/optim/test/runtests.jl`) |
| Commits | the recorded runs, each `dirty = false` in its manifest: `b950bbd` (2D v2), `bc66046` (3D), `56ac57f` (cg), `1c51505` (pushers, gathers and shapes on the GPU), `db58024` (the same on the CPU box), `8157819` (cubic shape on a cloud CPU); the reruns on this branch: `0735790` (test particles) and `631933e` (the CPU box's request commit, `82930ad` plus the run directory) |
| Runs | `gridppc-v2-5090-v2`, `gridppc-v2-5090-g3`, `gridppc-gpu` (campaign `cg`), `pshape-gpu` (`pusher`, `gather`, `shape`), `pshape1` (CPU box: `gather`, `shape`, `pusher48`), `wp094-pshape-cpu` (`shape`), `wp094-born`, `wp094-cg2` (CPU box: `linear`, `pusher-cg`, `pusher-coarse`); each on the branch named in its `published.toml`, made by `gridppc.jl campaign`, `gridppc3d.jl campaign` and `born_orbits.jl` |
| Input hashes | the SHA-256 of every input in each run's `manifest.toml` under `wp-094-grid-particle-pusher/`, and of every output file in its `published.toml` |
| Environment | Julia 1.13.4 (GPU, cloud CPU) and 1.13.3 (box). Reference mode unless a row says Fast; Float64 unless a row says Float32, except the 3D runs (Float32). NVIDIA GeForce RTX 5090, KernelAbstractions CUDA, AMD Ryzen 9 9950X host; AMD EPYC 9655, 16 threads, KernelAbstractions CPU; Intel Xeon Processor @ 2.10GHz (cloud VM), 2 to 4 threads |
| Data | `wp-094-grid-particle-pusher/summary.json` (every run's scalars, from `report.jl summary`); `grid.png` and `pushers.png` with their JSON sidecars |
| Status | measured; not yet independently reviewed |

## Setup

The case is WP-065's (`scripts/optim/born2d_case.jl`, `trapped2d_case.jl`). A 14 λ₀ moving window carries a pulse at fixed energy per unit length, focused into 0.072 n_c behind a 40 c/ω₀ ramp. Nitrogen at 1 % of the density is ionized (ADK, K shell) in the section x = 108 to 132. J is the kinetic energy of the trapped electrons of the first bucket at t = 300. The point is the base pulse (duration 6, waist 10, focus 80, delay 54) at the budget of a₀ = 1.9. `study_problem` builds the case with what it fixes left open: Δx = λ₀/ppl and Δy = λ₀/(8·ny). At the case's own settings it is the case to the bit (T-1280, T-1283).

The baseline is Yee, the quadratic shape, the compensated gather (WP-067), Boris, Float64, and 2×2 plasma and 1×1 dopant particles per cell, on the diagonal Δy = 2Δx; λ₀/24 is run with Δy = λ₀/16. J∞ is the second-order limit of the baseline from λ₀/64 and /96. Every "%" row is J/J∞ − 1, or J against the run it names on the same grid; every "relative" row is J/J_ref − 1. The elasticities are d ln J/d ln x from ForwardDiff duals in duration, waist, focus and density; the delay stays fixed (WP-065).

The pusher and shape rows use the pusher study's grids, where λ₀/24 has Δy = λ₀/8. Their "corrected" gather is the study's sharpening of the fields at the laser wavenumber, which the engine's `CompensatedGather` reproduces: the same jobs rerun on main give J within 9·10⁻¹⁵ of the study's (the row "engine's gathers on main"). The cubic shape is a prototype of the study's branch, not in the engine. The test-particle rows are `born_orbits.jl`: electrons born at rest in the plane wave of the case's pulse (a₀ = 1.9, no plasma, no grid), pushed at each grid's time step and compared with the exact orbit. The 3D rows are `gridppc3d.jl` in Float32, with Δy = Δz = λ₀/8 at every Δx and 2×1×1 plasma particles per cell, against 3D Yee at λ₀/64.

## Results

![grid](wp-094-grid-particle-pusher/grid.png)

![pushers](wp-094-grid-particle-pusher/pushers.png)

From `report.jl table reports/wp-094-grid-particle-pusher/summary.json` (held to the summary by T-1284):

J∞ = 0.026635 (Yee, compensated gather, λ₀/64 and λ₀/96); the same limit of M4 with the compensated gather: 0.026633; of Yee with the grid's fields (λ₀/48 and λ₀/64): 0.026622. The observed order of the baseline is 2.09 from λ₀/48, /64 and /96 and 2.22 from λ₀/32, /48 and /64; of M4 with the compensated gather 2.01 from λ₀/48, /64 and /96.

| row | unit | λ₀/16 | λ₀/24 | λ₀/32 | λ₀/48 | λ₀/64 | λ₀/96 |
|---|---|---|---|---|---|---|---|
| J, Yee, compensated gather, Δy = 2Δx | J | 0.023378 | 0.024946 | 0.026010 | 0.026372 | 0.026489 | 0.026570 |
| Yee, compensated gather, Δy = 2Δx | % | -12.23 | -6.34 | -2.35 | -0.99 | -0.55 | -0.24 |
| Yee, grid's fields, Δy = 2Δx | % | -44.32 | -22.94 | -12.32 | -5.55 | -3.15 | – |
| Yee, Galerkin + compensated, Δy = 2Δx | % | -10.29 | -5.57 | -1.78 | -0.74 | -0.42 | -0.19 |
| M4, compensated gather, Δy = 2Δx | % | +14.59 | +6.34 | +3.83 | +1.69 | +0.94 | +0.42 |
| M4, grid's fields, Δy = 2Δx | % | -25.75 | -12.18 | -6.65 | -2.98 | -1.68 | – |
| M4, Galerkin + compensated, Δy = 2Δx | % | +17.68 | +7.25 | +4.46 | +1.95 | +1.08 | +0.47 |
| Yee, compensated gather, Δy = λ₀/8 | % | -12.23 | -3.12 | -1.25 | -0.45 | -0.46 | – |
| M4, compensated gather, Δy = λ₀/8 | % | +14.59 | +5.91 | +2.21 | -0.64 | -1.80 | – |
| Float32 against Float64, Yee, compensated | relative | -7.8e-06 | – | -4.1e-05 | -1.3e-04 | -4.7e-04 | – |
| Float32 rerun against Float32 | relative | 0 | – | 0 | 0 | 0 | – |
| Fast (atomics), Float32, largest of 2 runs against Reference | relative | -1.4e-06 | – | +2.3e-06 | +1.9e-06 | +5.3e-06 | – |
| Fast (atomics), Float64, largest of 2 runs against Reference | relative | +1.6e-15 | – | +3.6e-15 | -1.3e-15 | +8.9e-16 | – |
| plasma 1×1 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | -0.47 | – | – | – |
| plasma 4×4 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | +0.00 | – | – | – |
| dopant 2×2 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | -0.01 | – | – | – |
| d ln J / d ln duration, Yee, compensated | ratio | -1.37 | -1.38 | -1.42 | -1.39 | -1.39 | -1.38 |
| d ln J / d ln waist, Yee, compensated | ratio | 0.734 | 0.472 | 0.292 | 0.224 | 0.16 | 0.139 |
| d ln J / d ln focus, Yee, compensated | ratio | 6.98 | 6.45 | 6.27 | 6.16 | 6.13 | 6.09 |
| d ln J / d ln density, Yee, compensated | ratio | 4.82 | 4.64 | 4.58 | 4.56 | 4.75 | 4.74 |
| largest |Δ elasticity|, Float32 against Float64 | ratio | 0.00333 | – | 0.0126 | 0.000901 | 0.00389 | – |
| Higuera–Cary against Boris, grid's fields | % | +0.63 | +0.32 | +0.12 | +0.05 | +0.03 | – |
| Vay against Boris, grid's fields | % | -6.12 | -3.36 | -1.73 | -0.76 | -0.41 | – |
| exact rotation against Boris, grid's fields | % | +1.97 | +0.70 | +0.39 | +0.17 | +0.09 | – |
| quadratic unitary against Boris, grid's fields | % | +7.27 | +2.98 | +1.16 | +0.46 | +0.24 | – |
| Higuera–Cary against Boris, compensated gather | % | +0.85 | +0.43 | +0.11 | +0.05 | – | – |
| Vay against Boris, compensated gather | % | -6.48 | -3.28 | -1.67 | -0.72 | – | – |
| exact rotation against Boris, compensated gather | % | +1.83 | +0.93 | +0.34 | +0.18 | – | – |
| quadratic unitary against Boris, compensated gather | % | +6.17 | +2.86 | +1.16 | +0.45 | – | – |
| CPU (EPYC 9655) against GPU (RTX 5090), largest over the five pushers, grid's fields | relative | – | – | – | +2.2e-15 | – | – |
| linear against quadratic, both corrected | % | -7.15 | -1.01 | -1.40 | -0.59 | -0.33 | – |
| cubic against quadratic, both corrected | % | +0.19 | -0.52 | +0.06 | +0.03 | +0.01 | – |
| linear against quadratic, grid's fields | % | +10.33 | +5.97 | +2.32 | +1.01 | +0.55 | – |
| cubic against quadratic, grid's fields | % | -13.78 | -6.89 | -3.55 | -1.56 | -0.86 | – |
| quadratic, corrected, against J∞ | % | -12.23 | -3.12 | -2.35 | -0.99 | -0.55 | – |
| engine's gathers on main against the shape study's runs, largest over linear and quadratic | relative | +5.1e-15 | -1.3e-15 | -4.6e-15 | +8.9e-15 | – | – |
| test particles, Boris: rms error of x over Δx | ratio | 0.748 | 0.498 | 0.311 | 0.198 | 0.145 | – |
| test particles, Higuera–Cary: rms error of x over Δx | ratio | 0.467 | 0.331 | 0.222 | 0.15 | 0.113 | – |
| test particles, Vay: rms error of x over Δx | ratio | 2.03 | 1.65 | 1.15 | 0.782 | 0.59 | – |
| test particles, exact rotation: rms error of x over Δx | ratio | 0.597 | 0.515 | 0.372 | 0.26 | 0.198 | – |
| test particles, quadratic unitary: rms error of x over Δx | ratio | 0.734 | 0.49 | 0.266 | 0.141 | 0.0925 | – |
| test particles, Boris: rms error of residual u_y over its rms | ratio | 0.0332 | 0.0158 | 0.00759 | 0.00328 | 0.00182 | – |
| test particles, Vay: rms error of residual u_y over its rms | ratio | 0.0211 | 0.00957 | 0.00444 | 0.00186 | 0.00102 | – |
| 3D, Yee, compensated, against 3D Yee at λ₀/64 | % | +31.25 | +3.62 | -1.75 | -0.92 | +0.00 | – |
| 3D, M4, compensated, against 3D Yee at λ₀/64 | % | +3.45 | -3.88 | -4.97 | -6.32 | -6.86 | – |

The pushers against J∞ rather than against Boris, from the same runs with the compensated gather, at λ₀/16, /24, /32 and /48: Boris −12.23, −3.12, −2.35 and −0.99 %; Higuera–Cary −11.49, −2.71, −2.24 and −0.94 %; exact rotation −10.62, −2.23, −2.02 and −0.82 %; quadratic unitary −6.81, −0.36, −1.21 and −0.54 %; Vay −17.92, −6.30, −3.98 and −1.70 %. A λ₀/48 run took 163 s with Boris and 163 s with quadratic unitary on the CPU box. At λ₀/32 the pusher moves the elasticities by up to 0.43 (density 4.59 with Boris, 5.02 with Vay, 4.59 with quadratic unitary).

The runs are reproducible. Every rerun of a run with the same element type, mode and backend repeats it to the bit: the Float32 reruns; the v2 baseline (`b950bbd`) against the same jobs of the cg campaign (`56ac57f`) on the same GPU; the CPU box against the cloud CPU on the cubic runs; and the box's pusher-cg λ₀/16 Vay and pusher λ₀/16 Boris runs against the same jobs run in the cloud container. Across commits that changed the engine, the same job moves by a few ulps: the λ₀/16 Boris job gives 0.014831622926885333 on this branch against 0.01483162292688527 on the cloud CPU at `ddbbc3c`.

## Corrections to the pages

The Grid and Particle Budget page gives J at λ₀/24 as 3.1 % low. That run has Δy = λ₀/8; at Δy = λ₀/16, closer to the diagonal the page's other grids follow, J is 6.34 % low. The page's continuum estimate (0.026630, from the plain gather) differs from J∞ here by 0.02 %, which moves no row by more than 0.02 points. The Pusher and Particle Shape page compared the pushers with the grid's fields; the rows above with the compensated gather change no difference by more than 1.1 points (quadratic unitary at λ₀/16). Its recommendation to keep Boris is not supported by J: quadratic unitary and exact rotation give J closer to J∞ at the same cost (see Open).

## Not shown

`summary.json` keeps every run the table reads and the rest of the campaigns it came with: the energy budgets of a₀ = 2.175 and 2.4, the scans of the Courant number and the birth cadence, the smoothness scans and finite differences of the cg campaign, the M4 gradients and the 3D runs with other particles per cell. The pages' cost measurements (`timing`, `timing2`), the 3D frames, the first version's campaigns with the plain gather (`runs/gridppc-gpu`, `results.tar.gz`) and the `g3b`, `v2b` and `enzyme3d` run branches are not used here. The recorded CPU pusher runs to λ₀/32 (`wp094-pshape-cpu/pusher` on `runs/wp094-pshape-cpu`) came from a dirty tree; `pusher-coarse` reran them on the CPU box at a clean commit and replaces them. The first box request, `runs/wp094-cg`, ran nothing: its steps included the driver from `julia -e`, where the driver's command line does not run.

## Open

- Why M4 with the compensated gather errs above J∞ while Yee errs below, and why with Δy held at λ₀/8 its error keeps growing as Δx is refined (2D: +2.21 %, −0.64 %, −1.80 % at λ₀/32, /48, /64; 3D: −4.97 %, −6.32 %, −6.86 % against 3D Yee). Until that is understood M4 should be refined in y with x, which a 3D run at Δy = Δz = λ₀/8 does not do.
- At fixed Δx, J is not monotone in Δy: at λ₀/24 and /32 the run with Δy = λ₀/8 is closer to J∞ (−3.12 %, −1.25 %) than the run with Δy = λ₀/16 (−6.34 %, −2.35 %). The x and y errors partly cancel at Δy = λ₀/8, so a run on that row is closer to J∞ for the wrong reason.
- Quadratic unitary gives J half as far from J∞ as Boris at λ₀/32 (−1.21 % against −2.35 %) and at /48, at the same cost; exact rotation gives about 0.3 points less error. Neither is tested here beyond J and its gradient on this case, so whether to replace Boris is not settled.
- Float32's error grows with resolution (−7.8·10⁻⁶, −4.1·10⁻⁵, −1.3·10⁻⁴ and −4.7·10⁻⁴ at λ₀/16, /32, /48 and /64); at λ₀/128 it may reach the grid's error.
- The waist's elasticity falls from 0.73 at λ₀/16 to 0.14 at /96 and has not settled; the density's moves from 4.56 at /48 to 4.75 at /64.
- The cubic shape is not in the engine; its rows come from the shape study's prototype.

## Data

Each run directory under `wp-094-grid-particle-pusher/` holds the run's `manifest.toml`, and each run its `published.toml`, which names its run branch and the SHA-256 of every file on it; `scripts/rundata/run-data.sh fetch reports/wp-094-grid-particle-pusher/<run>/published.toml` brings a run back into `scripts/runs/` and checks it. `report.jl summary scripts/runs <summary.json>` rebuilds the summary from the fetched runs (`SOURCES` names the directories), `report.jl table` prints the table, and `report.jl figures` draws the figures.
