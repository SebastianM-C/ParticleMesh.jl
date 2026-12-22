# WP-087: optimizing the pulse's shape at a fixed plasma and laser energy, 3D

**Summary.**
- L-BFGS-B maximized J (the kinetic energy of the trapped electrons of the first bucket, as in 2D) on WP-084's 3D case at λ₀/16 in Float32, at the energy of the a₀ = 1.9 budget (a₀ = 1.943 at every point). It moved fourteen parameters: the focus, eleven Zernike modes (OSA j = 3, 5 to 14, j = 12 balanced against defocus) on a fixed round super-Gaussian near field, the GDD and the TOD. Five random starts ran, r1 to r3 and r5 on an RTX 5090 and r4 on an H100 NVL.
- Four starts reach J = 0.584 to 0.616, against 0.01747 for the unaberrated, transform-limited pulse focused at 80: 33 to 35 times as much. The best is r5, J = 0.6165. r3 began at focus 69 with J = 1.2·10⁻⁴; its projected gradient (0.0036) was below `pgtol` (0.0040), so L-BFGS-B stopped at the start. r5 replaced it.
- All four optima share the focus on its upper bound of 110 and the balanced spherical mode at −0.073 to −0.077 waves. The other ten modes are small (rms 0.011 to 0.031 waves). The chirp differs between starts: GDD 5.9 to 12 and TOD −18 to +30, with r2's GDD and r5's TOD on their bounds.
- Ablations at each optimum (plain runs on one commit): without the modes J falls by 20 to 21 %. The balanced spherical mode alone keeps all of it (0.03 to 0.6 % more). Without the GDD and TOD J falls by 26 to 30 %, to 0.429 to 0.431 for every start.
- In vacuum the balanced spherical mode keeps the on-axis peak at the focus at 0.95 of the unaberrated one. It moves intensity forward along the beam: at 80 c/ω₀ past the focus the on-axis intensity is 0.415 to 0.420 against 0.368 unaberrated, and 80 c/ω₀ before it 0.326 against 0.368. As in 2D, where the wavefront moved the focus past its bound, the focus sits on its bound and the wavefront pushes the light further along.
- No start converged. Each stopped at 20 iterations with a projected gradient of 0.020 to 0.171 in z, against `pgtol` 0.0040.
- At the reference point the duals agree with central differences of plain runs to within 1 % (steps 2⁻⁵ and 2⁻⁷ along the gradient and two random directions). At r1's optimum the central differences are 2 to 14 % below the duals, and the gap does not shrink with the step. That is unexplained.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-087 (`trace/wp/WP-087-pulse-shape-study.md`); goals A0, A3, A7, A8 |
| Commits | optimization and check `353d6bd` (`dirty = false`); ablations `5932550`; figures and tables rebuilt by the report script at the pull request's head |
| Runs | `optim-pulse3d-opt-5090` on branch `runs/wp087-pulse3d-5090-opt`: `scripts/optim/pulse3d_opt.jl opt` with its defaults, one queue job per start (`starts=rN`), r4 on the H100 and merged into the directory (also on `runs/wp087-pulse3d-h100-r4`), then `opt` with `starts=r1,r2,r3,r4,r5` from the records, `check` and `ablate`; the ablations on branch `runs/wp087-pulse3d-5090-ablate`; `report` |
| Input hashes | SHA-256 of every input in the run's `manifest.toml` under `wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/` (`manifest-r4-h100.toml` for r4) |
| Environment | Julia 1.13.4; NVIDIA GeForce RTX 5090 with an AMD Ryzen 9 9950X host, and for r4 an NVIDIA H100 NVL (cloud, power limit 310 W) with an AMD EPYC 9454 host; KernelAbstractions CUDA, Reference mode, Float32 |
| Figures | `wp-087-pulse-shape-study/3d/pulse3d_paths.png`, `pulse3d_shapes.png`, each with its JSON sidecar, that of the shapes on the run branch that `wp-087-pulse-shape-study/published.toml` names (`scripts/rundata/run-data.sh fetch`) |
| Status | measured; not rerun by a breaker; not independently reviewed, so no number here is to leave the repository before that review |

## Setup

The case is WP-084's 3D trapped-beam case (`scripts/optim/trapped3d_case.jl`) at λ₀/16, Δy = Δz = π/4, two plasma electrons per cell, the compensated gather and Yee. The plasma, the dopant and the energy are fixed, and ADK sets the ionization. The pulse (`scripts/optim/pulse3d_case.jl`) is a `ShapedLaser` with a `ZernikeBeam`. Its near field is the 2D pilot's order-4 super-Gaussian of radius 0.75, made round. The numerical aperture is 0.371536, so that the unaberrated focus has the round base Gaussian's intensity FWHM. The pulse has a `SpectralEnvelope` of duration 6 with GDD and TOD. The modes are in waves of unit rms. Piston, tilts and defocus are left out. Mode 12 is Z₁₂ − α·Z₄ with α = −1.44 (`spherical_balance`), so that it does not move the focus, as plain Z₁₂ does on this pupil. Every parameter is a phase, so a₀ is a constant of the case (T-1231). At every point at least 96.7 % of the energy is driven inside the transverse absorbers (`launched_share3`). The choices are in `questions/wp-087-pulse-shape-study.md` §7 to §9.

The box is:
- focus 64 to 110;
- modes ±0.1 waves;
- GDD ±12 and TOD ±30.

The scaled coordinates are z = x/(80, 0.1 × 11, 10, 25). The starts come from a counter-based hash with seed 873 (`random_start3`). Their focus, GDD and TOD are drawn uniformly over the box, 10 % in from its bounds, and every mode within ±0.05 waves, so that the modes odd in z, whose gradient vanishes at the unaberrated pulse, start away from zero. The unaberrated pulse at focus 80 is run once as the reference and sets `pgtol` to 2⁻⁶ of its largest gradient component in z.

L-BFGS-B runs with `maxiters = 20`. A point is the gradient in chunks: three runs with `Dual{Float32,4}` and one with `Dual{Float32,2}`. WP-068's store records each point by its bits, so the run was split into one queue job per start and resumed from the records.

r4 ran on the H100 at the same commit with the same options. Its first point replayed the RTX 5090's record of the reference point, so its `pgtol` is the same. Its 32 points were then copied into the run directory, and the final `opt` replayed every start from the records without running a point.

The check (`pulse3d_opt.jl check`) runs plain Float32 runs at x ± h·d in z, at r1's optimum (the best start when it ran, before r5) and at the reference. d is the gradient's direction and two random unit directions, and h is 2⁻⁵ and 2⁻⁷. Each is compared with the recorded duals' projection on d.

The ablations (`pulse3d_opt.jl ablate`) run plain Float32 runs at each optimum above the reference, at commit `5932550`, which has `main` merged in:
- the optimum again;
- with every mode set to zero;
- with the balanced spherical mode as the only mode;
- with GDD = TOD = 0.

The optimum's plain rerun there agrees with the J recorded from the duals at `353d6bd` to 5·10⁻⁷.

## Results

![paths](wp-087-pulse-shape-study/3d/pulse3d_paths.png)

![shapes](wp-087-pulse-shape-study/3d/pulse3d_shapes.png)

From `wp-087-pulse-shape-study/3d/tables.md` (printed by `pulse3d_opt.jl report`):

Run `optim-pulse3d-opt-5090` at commit `353d6bd96433bd9c3ef49865258ea17bde9e0867`: ppl 16, nt 1, Float32, cuda, CompensatedGather(k = 1), chunk 4, maxiters 20, pgtol 0.015625 of the reference gradient, seed 873, spread 0.05, na 0.371536.

Reference (unaberrated, transform-limited, focus 80): J = 0.01747, a₀ = 1.943, 808.0 s.

x is given as focus, z12 (balanced), gdd, tod, rms of the other ten modes (waves).

| start | card | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points | max proj. grad. (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | NVIDIA GeForce RTX 5090 | 90.8, -0.0199, -0.176, 8.52, 0.0945 | 110.0, -0.07589, 6.948, 24.49, 0.02497 | 0.6071 | 34.8 | 0.95 | 7.07 | focus=hi | MaxIters | 20 | 35 | 0.08 |
| r2 | NVIDIA GeForce RTX 5090 | 88.1, 0.00802, 7.06, -22.8, 0.126 | 110.0, -0.07304, 12.0, -17.94, 0.031 | 0.5837 | 33.4 | 0.953 | 7.33 | focus=hi, gdd=hi | MaxIters | 20 | 35 | 0.171 |
| r3 | NVIDIA GeForce RTX 5090 | 69.2, 0.0315, 0.763, 23.9, 0.0589 | 69.19, 0.03147, 0.7626, 23.88, 0.05892 | 0.0001191 | 0.00682 | 0.96 | 6.08 | none | Success | 0 | 1 | 0.00365 |
| r4 | NVIDIA H100 NVL | 102.0, 0.0126, -5.89, -14.7, 0.11 | 110.0, -0.07457, 6.835, 11.43, 0.01162 | 0.5922 | 33.9 | 0.953 | 6.43 | focus=hi | MaxIters | 20 | 32 | 0.0504 |
| r5 | NVIDIA GeForce RTX 5090 | 73.4, 0.0124, 7.05, 15.7, 0.0653 | 110.0, -0.07725, 5.891, 30.0, 0.01126 | 0.6165 | 35.3 | 0.95 | 7.48 | focus=hi, tod=hi | MaxIters | 20 | 31 | 0.02 |

Optima, every parameter:

| start | focus | z3 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12 | z13 | z14 | gdd | tod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 110.0 | 0.0104 | -0.0192 | 0.000574 | -0.00477 | 0.00479 | -1.12e-5 | -0.000666 | 0.00221 | -0.0759 | -0.00979 | -0.00107 | 6.95 | 24.5 |
| r2 | 110.0 | -0.0243 | 0.00867 | 0.00266 | -0.00581 | 0.00962 | -0.00121 | -0.00197 | -0.0112 | -0.073 | 0.00531 | 0.00112 | 12.0 | -17.9 |
| r3 | 69.2 | -0.00539 | 0.0229 | -0.0308 | -0.00587 | 5.45e-5 | 0.0245 | 0.0216 | 0.0157 | 0.0315 | 0.0212 | 0.0132 | 0.763 | 23.9 |
| r4 | 110.0 | 0.00549 | -0.00138 | -0.000898 | -0.00575 | -0.0028 | 0.000281 | -0.00453 | 0.00228 | -0.0746 | 0.000318 | -0.00595 | 6.83 | 11.4 |
| r5 | 110.0 | -0.00585 | 0.000227 | -0.00113 | -0.00337 | 0.00163 | 0.00338 | -0.00225 | -0.00286 | -0.0772 | 0.00148 | -0.0071 | 5.89 | 30.0 |

NVIDIA GeForce RTX 5090: 102 points, median 773.0 s each.

NVIDIA H100 NVL: 32 points, median 587.0 s each.

Lowest launched share inside the absorbers over all 135 points: 0.9666.

Check (`pulse3d_opt.jl check`: plain runs at x ± h·d in z, d1 the gradient's direction and d2, d3 random) at r1's optimum ("best") and at the reference:

| point | direction | h | central difference | dual projection | ratio |
|---|---|---|---|---|---|
| best | d1 | 2^-5 | 1.7828 | 1.8261 | 0.976 |
| best | d1 | 2^-7 | 1.7475 | 1.8261 | 0.957 |
| best | d2 | 2^-5 | 0.41783 | 0.45115 | 0.926 |
| best | d2 | 2^-7 | 0.38785 | 0.45115 | 0.86 |
| best | d3 | 2^-5 | 0.44108 | 0.45671 | 0.966 |
| best | d3 | 2^-7 | 0.43905 | 0.45671 | 0.961 |
| reference | d1 | 2^-5 | 0.26087 | 0.25938 | 1.01 |
| reference | d1 | 2^-7 | 0.26199 | 0.25938 | 1.01 |
| reference | d2 | 2^-5 | 0.079533 | 0.079954 | 0.995 |
| reference | d2 | 2^-7 | 0.080259 | 0.079954 | 1.0 |
| reference | d3 | 2^-5 | 0.060744 | 0.060276 | 1.01 |
| reference | d3 | 2^-7 | 0.060358 | 0.060276 | 1.0 |

Ablations (`pulse3d_opt.jl ablate`: plain runs at each optimum, again and with a part of the shape removed, on the ablation's commit):

| start | J in the optimization | optimum again | no modes | balanced spherical mode alone | no GDD and TOD |
|---|---|---|---|---|---|
| r1 | 0.6071 | 0.6071 | 0.4878 | 0.6089 | 0.4293 |
| r2 | 0.5837 | 0.5837 | 0.4596 | 0.587 | 0.4306 |
| r4 | 0.5922 | 0.5922 | 0.4757 | 0.5934 | 0.4308 |
| r5 | 0.6165 | 0.6165 | 0.4922 | 0.6167 | 0.4314 |

## Not shown

The tables of every point, in the run's records and the paths sidecar. The sidecars hold each path's J, gradient, Strehl ratio, launched share, envelope duration and dark current, the vacuum focal-plane, on-axis and envelope curves of each optimum, and the best optimum's wavefront map. J_plasma is zero at every point: all of J is the ionization's electrons. The dark weight (`trapped_summary3`) at the optima ranges from 0.53 (r5) to 3.7 (r2). Two of r1's line-search trials (points 9 and 19) fell to J = 0.003 and 0.024, where the rms of the other modes had jumped to 0.29 and 0.24 waves.

## Open

- No start converged in 20 iterations, and the chirp is weakly determined: four optima with equal J within 6 % lie at GDD 5.9 to 12 and TOD −18 to +30. Two of them sit on a bound of the chirp.
- The focus is on its bound in every start, and the wavefront moves light past it. Whether the modes do anything besides that needs a run with the focus bound raised past the dopant's section, as in 2D.
- At r1's optimum the central differences of plain runs are 2 to 14 % below the duals' projection, with no convergence in the step from 2⁻⁵ to 2⁻⁷. One unverified reading is that J's thresholds (the trapping window) make it piecewise, and that the duals see only the smooth part. It is not checked, and the check did not run at r5's optimum.
- A 3D vacuum run that measures the launched energy against `launched_share3` has not been done.

## Data

`wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/` holds the run's `manifest.toml`, r4's `manifest-r4-h100.toml` and `published.toml`, which names the run branch with every point's record, each start's `result.json`, the check's records and the SHA-256 of each. `ablate-published.toml` names the ablations' branch. `scripts/rundata/run-data.sh fetch reports/wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/published.toml`, and the same with `ablate-published.toml`, bring them back into `scripts/runs/optim-pulse3d-opt-5090/`. `julia +1.13 --project=scripts scripts/optim/pulse3d_opt.jl report reports/wp-087-pulse-shape-study/3d scripts/runs/optim-pulse3d-opt-5090` then rebuilds the figures and tables.
