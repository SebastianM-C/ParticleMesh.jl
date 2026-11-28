# WP-094: the grid, the particles per cell, the element type, the pusher and the particle shape of the trapped-beam case

**Summary.**
- J of WP-065's trapped-beam case at its base point converges at second order when Δx and Δy are refined together: the observed order is 2.22 from λ₀/32, /48 and /64, and 2.09 from /48, /64 and /96. With Yee and the compensated gather, J is below the continuum estimate J∞ = 0.026635 by 12.2 % at λ₀/16, 2.35 % at /32, 0.99 % at /48 and 0.55 % at /64. J is rough at the 10⁻⁴ level (below), which puts about ±0.05 % on J∞, ±0.3 on the order from λ₀/32, /48 and /64 and ±0.5 on the one from /48, /64 and /96.
- These errors hold only on the path the runs refine along, Δy = 2Δx at Courant number 0.95. Off it, J moves by several points either way: at λ₀/24 and /32 it is 3.12 % and 1.25 % low with Δy = λ₀/8, but 10.30 % and 5.14 % low with Δy = λ₀/32, and at λ₀/32 with half the time step 7.51 % low. A run at λ₀/32 keeps its 2.35 % only with the baseline's Δy and time step.
- At λ₀/32, 2×2 plasma and 1×1 dopant particles per cell are converged for J: against 4×4 plasma or 2×2 dopant particles J moves by less than 0.01 %, and 1×1 plasma lowers it by 0.47 %. For the gradient, 4×4 plasma and 2×2 dopant particles change the duration and density elasticities by less than their spread (below), and the waist and focus elasticities, which have no measured spread, by at most 0.04; 1×1 plasma moves the duration elasticity by 0.06, twice its spread.
- Float32's error in J is systematic and negative and grows faster than the grid's error falls: −4.1·10⁻⁵ of J at λ₀/32, −4.7·10⁻⁴ at /64 and −2.0·10⁻³ at /96 (a run on the CPU box), where the grid's error is 2.4·10⁻³. It reaches the grid's error near λ₀/96. Float32 changes the elasticities by at most 0.013 on λ₀/16 to /64.
- M4 with the compensated gather is 3.83 % above J∞ at λ₀/32 and converges at second order from above, to a limit within 0.01 % of Yee's. With Δy held at λ₀/8 it converges in Δx to a limit of its own: −2.54 % at λ₀/96, and −3.1 to −3.3 % in the second-order limits from λ₀/48 and /64 and from /64 and /96, against −0.39 % and −0.3 to −0.5 % for Yee. Its error at Δy = λ₀/8 is 6 to 9 times Yee's and opposite in sign to its error in Δx; why is open.
- J does not rank the pushers. Their shifts of J add to the field solver's error, and the order turns over with the solver: at λ₀/32 with Yee, Vay is farthest below J∞ and quadratic unitary closest, with M4 Vay is closest (+2.18 %) and quadratic unitary farthest (+5.11 %). On the test particles, which have no grid, Vay's position error is 3.7 times Boris's at λ₀/32, which excludes Vay. Only quadratic unitary has smaller errors than Boris in both position and velocity, and only from λ₀/32 on, at the same cost.
- With the compensated gather the cubic shape gives J within 0.52 % of the quadratic one at every grid (0.06 % at λ₀/32); the linear shape is 1.40 % lower at λ₀/32. The cubic shape exists only as a prototype on a branch.
- The elasticities from the duals are exact derivatives of a rough J: over ±1.6 % in density, a quadratic fit leaves an rms residual of 2.5·10⁻⁴ of J, and its slope gives 4.86 for the density elasticity where the dual gives 4.58 (λ₀/32); in duration the two are −1.45 and −1.42. Differences in the density elasticity below about 0.3 are within that spread. The waist's elasticity falls from 0.73 at λ₀/16 to 0.14 at /96 and has no such scan.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-094 (`trace/wp/WP-094-grid-particle-pusher-review.md`); goals A2, A4, A7, A8 |
| Code | `scripts/resolution/gridppc.jl`, `gridppc3d.jl`, `report.jl`, `report_figures.jl` and `scripts/pushers/born_orbits.jl` at this pull request's head; tests T-1280 to T-1285 (`scripts/resolution/test/resolution.jl`, run by `scripts/optim/test/runtests.jl`) |
| Commits | the recorded runs, each `dirty = false` in its manifest: `b950bbd` (2D v2), `bc66046` (3D), `56ac57f` (cg), `1c51505` (pushers, gathers and shapes on the GPU), `db58024` (the same on the CPU box), `8157819` (cubic shape on a cloud CPU); the reruns on this branch: `0735790` (test particles) `631933e`, `7c65d23` and `55baba1` (the CPU box's request commits: the driver at the commit before each, plus the run directory) |
| Runs | `gridppc-v2-5090-v2`, `gridppc-v2-5090-g3`, `gridppc-gpu` (campaign `cg`), `pshape-gpu` (`pusher`, `gather`, `shape`), `pshape1` (CPU box: `gather`, `shape`, `pusher48`), `wp094-pshape-cpu` (`shape`), `wp094-born`, `wp094-cg2` (CPU box: `linear`, `pusher-cg`, `pusher-coarse`), `wp094-offdiag` and `wp094-review` (CPU box); each on the branch named in its `published.toml`, made by `gridppc.jl campaign`, `gridppc3d.jl campaign` and `born_orbits.jl` |
| Input hashes | the SHA-256 of every input in each run's `manifest.toml` under `wp-094-grid-particle-pusher/`, and of every output file in its `published.toml` |
| Environment | Julia 1.13.4 (GPU, cloud CPU) and 1.13.3 (box). Reference mode unless a row says Fast; Float64 unless a row says Float32, except the 3D runs (Float32). NVIDIA GeForce RTX 5090, KernelAbstractions CUDA, AMD Ryzen 9 9950X host; AMD EPYC 9655, 16 threads, KernelAbstractions CPU; Intel Xeon Processor @ 2.10GHz (cloud VM), 2 to 4 threads |
| Data | `wp-094-grid-particle-pusher/summary.json` (every run's scalars, from `report.jl summary`); `grid.png` and `pushers.png` with their JSON sidecars |
| Status | measured and reviewed; the review's findings are answered in this text |
| Review | two passes by fresh numerics-reviewer sessions, model claude-opus-5-5, 2026-11-28, on `facc018` and on `1ce655b`; findings and the answer to each in `wp-094-grid-particle-pusher/review.md` |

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
| Yee, compensated gather, Δy = λ₀/8 | % | -12.23 | -3.12 | -1.25 | -0.45 | -0.46 | -0.39 |
| M4, compensated gather, Δy = λ₀/8 | % | +14.59 | +5.91 | +2.21 | -0.64 | -1.80 | -2.54 |
| Yee, compensated gather, Δy = λ₀/16 | % | -13.11 | -6.34 | -2.35 | – | – | – |
| Yee, compensated gather, Δy = λ₀/32 | % | -0.01 | -10.30 | -5.14 | – | -0.55 | – |
| Yee, compensated gather, Δy = 2Δx, Courant number 0.48 (λ₀/16) and 0.50 (λ₀/32) | % | +0.59 | – | -7.51 | – | – | – |
| Float32 against Float64, Yee, compensated | relative | -7.8e-06 | – | -4.1e-05 | -1.3e-04 | -4.7e-04 | -2.0e-03 |
| Float32 rerun against Float32 | relative | 0 | – | 0 | 0 | 0 | – |
| Fast (atomics), Float32, largest of 2 runs against Reference | relative | -1.4e-06 | – | +2.3e-06 | +1.9e-06 | +5.3e-06 | – |
| Fast (atomics), Float64, largest of 2 runs against Reference | relative | +1.6e-15 | – | +3.6e-15 | -1.3e-15 | +8.9e-16 | – |
| plasma 1×1 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | -0.47 | – | – | – |
| plasma 4×4 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | +0.00 | – | – | – |
| dopant 2×2 per cell, against plasma 2×2 and dopant 1×1, Yee, compensated | % | – | – | -0.01 | – | – | – |
| d ln J / d ln duration, Yee, compensated | ratio | -1.37 | -1.44 | -1.42 | -1.39 | -1.39 | -1.38 |
| d ln J / d ln waist, Yee, compensated | ratio | 0.734 | 0.4 | 0.292 | 0.224 | 0.16 | 0.139 |
| d ln J / d ln focus, Yee, compensated | ratio | 6.98 | 6.37 | 6.27 | 6.16 | 6.13 | 6.09 |
| d ln J / d ln density, Yee, compensated | ratio | 4.82 | 4.63 | 4.58 | 4.56 | 4.75 | 4.74 |
| rough scan of duration, ±1.6 %: d ln J / d ln duration of a quadratic fit | ratio | – | -1.45 | -1.45 | – | – | – |
| rough scan of duration: the dual's d ln J / d ln duration at its centre | ratio | – | -1.38 | -1.42 | – | – | – |
| rough scan of duration: rms residual about the fit over J | relative | – | +1.0e-04 | +1.1e-04 | – | – | – |
| rough scan of density, ±1.6 %: d ln J / d ln density of a quadratic fit | ratio | – | 5.01 | 4.86 | – | – | – |
| rough scan of density: the dual's d ln J / d ln density at its centre | ratio | – | 4.64 | 4.58 | – | – | – |
| rough scan of density: rms residual about the fit over J | relative | – | +3.1e-04 | +2.5e-04 | – | – | – |
| largest |Δ elasticity|, plasma 1×1 per cell against plasma 2×2 and dopant 1×1 | ratio | – | – | 0.0639 | – | – | – |
| largest |Δ elasticity|, plasma 4×4 per cell against plasma 2×2 and dopant 1×1 | ratio | – | – | 0.0481 | – | – | – |
| largest |Δ elasticity|, dopant 2×2 per cell against plasma 2×2 and dopant 1×1 | ratio | – | – | 0.125 | – | – | – |
| largest |Δ elasticity|, Float32 against Float64 | ratio | 0.00333 | – | 0.0126 | 0.000901 | 0.00389 | – |
| Higuera–Cary against Boris, grid's fields | % | +0.63 | +0.32 | +0.12 | +0.05 | +0.03 | – |
| Vay against Boris, grid's fields | % | -6.12 | -3.36 | -1.73 | -0.76 | -0.41 | – |
| exact rotation against Boris, grid's fields | % | +1.97 | +0.70 | +0.39 | +0.17 | +0.09 | – |
| quadratic unitary against Boris, grid's fields | % | +7.27 | +2.98 | +1.16 | +0.46 | +0.24 | – |
| Higuera–Cary against Boris, compensated gather | % | +0.85 | +0.43 | +0.11 | +0.05 | – | – |
| Vay against Boris, compensated gather | % | -6.48 | -3.28 | -1.67 | -0.72 | – | – |
| exact rotation against Boris, compensated gather | % | +1.83 | +0.93 | +0.34 | +0.18 | – | – |
| quadratic unitary against Boris, compensated gather | % | +6.17 | +2.86 | +1.16 | +0.45 | – | – |
| Higuera–Cary against Boris, M4, compensated gather | % | – | – | +0.15 | – | – | – |
| Vay against Boris, M4, compensated gather | % | – | – | -1.59 | – | – | – |
| exact rotation against Boris, M4, compensated gather | % | – | – | +0.37 | – | – | – |
| quadratic unitary against Boris, M4, compensated gather | % | – | – | +1.23 | – | – | – |
| Boris, M4, compensated gather, against J∞ | % | – | – | +3.83 | – | – | – |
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
| test particles, Higuera–Cary: rms error of residual u_y over its rms | ratio | 0.0371 | 0.0177 | 0.00857 | 0.00371 | 0.00206 | – |
| test particles, Vay: rms error of residual u_y over its rms | ratio | 0.0211 | 0.00957 | 0.00444 | 0.00186 | 0.00102 | – |
| test particles, exact rotation: rms error of residual u_y over its rms | ratio | 0.0393 | 0.0185 | 0.00886 | 0.00382 | 0.00212 | – |
| test particles, quadratic unitary: rms error of residual u_y over its rms | ratio | 0.0415 | 0.0177 | 0.007 | 0.00234 | 0.00109 | – |
| 3D, Yee, compensated, against 3D Yee at λ₀/64 | % | +31.25 | +3.62 | -1.75 | -0.92 | +0.00 | – |
| 3D, M4, compensated, against 3D Yee at λ₀/64 | % | +3.45 | -3.88 | -4.97 | -6.32 | -6.86 | – |

The pushers against J∞, from the same runs with the compensated gather, at λ₀/16, /24, /32 and /48: Boris −12.23, −3.12, −2.35 and −0.99 %; Higuera–Cary −11.49, −2.70, −2.24 and −0.94 %; exact rotation −10.62, −2.23, −2.02 and −0.81 %; quadratic unitary −6.81, −0.36, −1.21 and −0.54 %; Vay −17.92, −6.30, −3.98 and −1.70 %. With M4 at λ₀/32 the same five pushers give +3.83, +3.98, +4.21, +5.11 and +2.18 %. A λ₀/48 run took 163 s with Boris and 163 s with quadratic unitary on the CPU box. The test particles' position error is read at t = 48 (eight pulse durations), after the pulse; the PIC runs go to t = 300, so only the ranking of these errors is used.

The runs are reproducible. Every rerun of a run with the same element type, mode and backend repeats it to the bit, J and gradient: the Float32 reruns; the v2 baseline (`b950bbd`) against the same jobs of the cg campaign (`56ac57f`) on the same GPU; and the CPU box against the cloud CPU on the cubic runs. Between the CPU box and the GPU the same job differs by roundoff: 2.2·10⁻¹⁵ of J over the pushers at λ₀/48, and 2.0·10⁻¹⁵ between the review's Boris run with M4 at λ₀/32 and the v2 run of the same job.

## Corrections to the pages

The Grid and Particle Budget page gives J at λ₀/24 as 3.1 % low. That run has Δy = λ₀/8; at Δy = λ₀/16, closer to the diagonal the page's other grids follow, J is 6.34 % low. Its answer, λ₀/32 with an error of about 2 %, holds only with Δy = λ₀/16 and the time step at 0.95 of the limit; refining Δy alone, or halving the time step, makes the error 5 to 8 % (above). The page's continuum estimate (0.026630, from the plain gather) differs from J∞ here by 0.02 %, which moves no row by more than 0.02 points. The Pusher and Particle Shape page compared the pushers with the grid's fields; the rows above with the compensated gather change no difference by more than 1.1 points (quadratic unitary at λ₀/16). Its advice to avoid Vay is supported by the test particles, not by J: Vay's position error is several times Boris's. Whether to keep Boris is open, since quadratic unitary has smaller errors than Boris in both position and velocity from λ₀/32 on, at the same cost.

## Not shown

`summary.json` keeps every run the table reads and the rest of the campaigns it came with: the energy budgets of a₀ = 2.175 and 2.4, the scans of the Courant number and the birth cadence, the smoothness scans and finite differences of the cg campaign, the M4 gradients and the 3D runs with other particles per cell. The pages' cost measurements (`timing`, `timing2`), the 3D frames, the first version's campaigns with the plain gather (`runs/gridppc-gpu`, `results.tar.gz`) and the `g3b`, `v2b` and `enzyme3d` run branches are not used here. The recorded CPU pusher runs to λ₀/32 (`wp094-pshape-cpu/pusher` on `runs/wp094-pshape-cpu`) came from a dirty tree; `pusher-coarse` reran them on the CPU box at a clean commit and replaces them. Checks run in the cloud container while writing (the box's λ₀/16 runs repeated there to the bit) have no record and are not used. The first box request, `runs/wp094-cg`, ran nothing: its steps included the driver from `julia -e`, where the driver's command line does not run.

## Open

- Why M4's error at Δy = λ₀/8 is 6 to 9 times Yee's and of the opposite sign to its error in Δx. On the diagonal the two cancel in part, so M4 refined in x alone moves away from J∞ before it settles on its fixed-Δy limit. The 3D runs hold Δy = Δz = λ₀/8 and fall in the same way against 3D Yee, whose own runs are not converged at λ₀/64 (+31.25, +3.62, −1.75 and −0.92 % from λ₀/16 to /48).
- At fixed Δx, J falls as Δy is refined at λ₀/24 and /32: from −3.12 % and −1.25 % (Δy = λ₀/8) to −6.34 % and −2.35 % (λ₀/16) and −10.30 % and −5.14 % (λ₀/32). So a run with a coarser Δy than the baseline's is closer to J∞ for the wrong reason, and a 3D run, which holds Δy = Δz = λ₀/8, is not on the path whose errors this report gives.
- How J depends on the time step at a fixed grid, and why the sign of that dependence flips: halving the time step raises J by 12.8 points at λ₀/16 (Δy = λ₀/8, from −12.23 % to +0.59 %) and lowers it by 5.2 points at λ₀/32 (Δy = λ₀/16, from −2.35 % to −7.51 %). Refining Δy alone also shortens the time step, which is likely why J at λ₀/16 swings from −13.11 % (Δy = λ₀/16) to −0.01 % (Δy = λ₀/32): the near match with J∞ there is a cancellation, not convergence.
- Whether quadratic unitary should replace Boris from λ₀/32 on: it is better on the test particles there, but it is tested here only on this case.
- The spread of the waist's and the focus's elasticities: the rough scans cover only the duration and the density, so the waist's change from 0.16 at λ₀/64 to 0.14 at /96 cannot be judged against a spread.
- The cubic shape is not in the engine; its rows come from the shape study's prototype at `1c51505`, `db58024` and `8157819`, and the driver on main cannot rerun them (it accepts shape orders 1 and 2).

## Data

Each run directory under `wp-094-grid-particle-pusher/` holds the run's `manifest.toml`, and each run its `published.toml`, which names its run branch and the SHA-256 of every file on it; `scripts/rundata/run-data.sh fetch reports/wp-094-grid-particle-pusher/<run>/published.toml` brings a run back into `scripts/runs/` and checks it. `report.jl summary scripts/runs <summary.json>` rebuilds the summary from the fetched runs (`SOURCES` names the directories), `report.jl table` prints the table, and `report.jl figures` draws the figures.
