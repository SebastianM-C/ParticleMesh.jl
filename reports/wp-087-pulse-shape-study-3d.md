# WP-087: optimizing the pulse's shape at a fixed plasma and laser energy, 3D

**Summary.**
- L-BFGS-B maximized J (the kinetic energy of the trapped electrons of the first bucket, as in 2D) on WP-084's 3D case at λ₀/16 in Float32, at the energy of the a₀ = 1.9 budget (a₀ = 1.943 at every point). It moved fourteen parameters: the focus, eleven Zernike modes (OSA j = 3, 5 to 14, j = 12 balanced against defocus) on a fixed round super-Gaussian near field, the GDD and the TOD. Five random starts ran, r1 to r3 and r5 on an RTX 5090 and r4 on an H100 NVL.
- Four starts reach J = 0.584 to 0.616, against 0.01747 for the unaberrated, transform-limited pulse focused at 80: 33 to 35 times as much. The best is r5, J = 0.6165. r3 began at focus 69 with J = 1.2·10⁻⁴; its projected gradient (0.0036) was below `pgtol` (0.0040), so L-BFGS-B stopped at the start. r5 replaced it.
- All four optima share the focus on its upper bound of 110 and the balanced spherical mode at −0.073 to −0.077 waves. The other ten modes are small (rms 0.011 to 0.031 waves). The chirp differs between starts, GDD 5.9 to 12 and TOD −18 to +30, because J has a ridge there: over the map of the two at r5's focus and modes, the best TOD goes from +45 at GDD 4 to −60 at GDD 16, and J stays at 0.59 to 0.60 along it (means over the carrier phase). The box's bound at GDD 12 cut through it. Past the bound J gains nothing: 0.602 at GDD 16, and 0.549 at best at GDD 20, on the map's edge at TOD −60.
- The metric of Backhouse et al.'s experiment, S = √Q·E/ΔE, ranks the same beams differently. It is 0.211 to 0.244 √pC at the four optima and rises along the map with the GDD, from 0.17 to 0.22 at GDD 4 to 0.30 to 0.33 at GDD 20, because the peak narrows from 5.3 to 5.8 MeV to 2.8 MeV. The experiment's own pulse, scaled to this pulse's duration, has 4 % less J than r5 and 26 % more S.
- Neither J nor S counts the electrons of the later wake periods. At the optima they carry 0.9 to 1.7 pC above u_x = 5, against 0.02 to 0.03 pC in the counted peak, so a spectrometer behind this plasma would mostly see them.
- Ablations at each optimum, as means over four carrier phases: without the modes J falls by 21 to 23 %, and the balanced spherical mode alone keeps all of it (up to 1 % more). Without the GDD and TOD it falls by 26 to 27 %, without the GDD alone by 11 to 38 %, without the TOD alone by 2 to 5 %. Changing the TOD's sign costs 6 to 19 %, whichever sign the optimum has.
- The carrier phase moves J at an optimum by up to 4 % around its mean. At the optimization's phase 0 the four optima differ by 6 %, and in the mean by 1.3 % (0.589 to 0.597), so their order is not established.
- In vacuum the balanced spherical mode keeps the on-axis peak at the focus at 0.95 of the unaberrated one. It moves intensity forward along the beam: at 80 c/ω₀ past the focus the on-axis intensity is 0.415 to 0.420 against 0.368 unaberrated, and 80 c/ω₀ before it 0.326 against 0.368. As in 2D, where the wavefront moved the focus past its bound, the focus sits on its bound and the wavefront pushes the light further along.
- No start converged. Each stopped at 20 iterations with a projected gradient of 0.020 to 0.171 in z, against `pgtol` 0.0040.
- At the reference point the duals agree with central differences of plain runs to within 1 % (steps 2⁻⁵ and 2⁻⁷ along the gradient and two random directions). At r1's optimum the central differences are 2 to 14 % below the duals, and the gap does not shrink with the step. That is unexplained.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-087 (`trace/wp/WP-087-pulse-shape-study.md`); goals A0, A3, A7, A8 |
| Commits | optimization and check `353d6bd` (`dirty = false`); ablations `2cce078` and chirp map `8fcd0f3` (`dirty = false`); spectra and frames `1606104` (`dirty = false`); the wide chirp map and the map's spectra `1606104` with `lib/Wakefields/src/pulses.jl` as committed in `f37c685` (`dirty = true`, the file's SHA-256 in the manifests); figures and tables rebuilt by the report script at the pull request's head |
| Runs | `optim-pulse3d-opt-5090` on branch `runs/wp087-pulse3d-5090-opt`: `scripts/optim/pulse3d_opt.jl opt` with its defaults, one queue job per start (`starts=rN`), r4 on the H100 and merged into the directory (also on `runs/wp087-pulse3d-h100-r4`), then `opt` with `starts=r1,r2,r3,r4,r5` from the records, and `check`; the ablations and the chirp map (`ablate` and `chirpmap` with their defaults) on branch `runs/wp087-pulse3d-chirp-phases`; `spectra`, `chirpmap` with `into=chirpmap-spectra` and with `into=chirpmap-wide` on branch `runs/wp087-pulse3d-spectra`; `scripts/optim/pulse3d_frames.jl` on branch `runs/wp087-pulse-frames`; `report` |
| Input hashes | SHA-256 of every input in the run's `manifest.toml` under `wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/` (`manifest-r4-h100.toml` for r4) |
| Environment | Julia 1.13.4 (1.13.5 for the ablations and the chirp map, on a rented card of the same model and host CPU, and for the spectra, the wide map and the frames, on another with an AMD EPYC 7V13 host); NVIDIA GeForce RTX 5090 with an AMD Ryzen 9 9950X host, and for r4 an NVIDIA H100 NVL (cloud, power limit 310 W) with an AMD EPYC 9454 host; KernelAbstractions CUDA, Reference mode, Float32 |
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

The ablations (`pulse3d_opt.jl ablate`) are plain Float32 runs at each optimum above the reference:
- the optimum again;
- with every mode set to zero;
- with the balanced spherical mode as the only mode;
- with GDD = TOD = 0, with GDD = 0, with TOD = 0, and with the TOD's sign changed.

A TOD of the other sign mirrors the envelope in time, with the same peak and duration. It also moves the envelope's peak against the carrier, by 0.4 to 1.4 rad at these optima, and a pulse this short feels its carrier phase. So every ablation runs at the carrier phases 0, π/4, π/2 and 3π/4, and the effect of a part is its effect on the mean. A phase of π flips the field, which only mirrors the run for a wavefront even across the polarization axis. The optimum's rerun at phase 0 agrees with the J recorded from the duals at `353d6bd` to 2·10⁻⁴.

The chirp map (`pulse3d_opt.jl chirpmap`) takes r5's focus and modes and runs GDD 4, 8 and 12 with TOD −30 to 30 in steps of 15, at the same carrier phases.

The wide map (`into=chirpmap-wide`) continues it to GDD 20 and TOD −75 and +45. Such a pulse is longer than the case's window leaves room for, so it starts 42/ω₀ later (`wait=42`), and behind the peak the pulse is cut where its envelope falls below 10⁻⁵ of its peak (`tail=1e-5`). Ahead of the peak the window's front cuts it 31.6/ω₀ from its reference time, where the envelope of the slowest fronts, at TOD −60 and −75, is still 0.3 to 0.9 % of the peak. Its two carrier phases, 0 and π/2, have the four's mean at every point of the first map to within 3·10⁻⁴. The repeated point (12, −30) gives J = 0.6014 against 0.6018. Two of its points are the experiment's pulse in this pulse's units, GDD 14.17 and TOD −15.8, and the same with the TOD's sign changed. The fourth order, 3.6 in those units, is left out.

The spectra bin the first bucket's electrons, with J's own weights, by energy. S follows Backhouse et al.: E is the energy of the highest dQ/dE, ΔE the full width at half maximum, twice the upper half width when the lower side does not fall to half, and Q the charge inside ΔE. The spectrum is smoothed by 0.5 MeV rms first, since it is made of macro-particles. The charge follows from the 3D density at 800 nm. The optima and the reference have spectra at four carrier phases, the first map at phase 0 only.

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

Ablations (`pulse3d_opt.jl ablate`: plain runs at each optimum, again and with a part of the shape removed or the TOD's sign changed, on the ablation's commit): J at the optimization's carrier phase 0, and its mean over the 4 carrier phases kπ/4 with its range:

| start | carrier phase | optimum again | no modes | balanced spherical mode alone | no GDD and TOD | no GDD | no TOD | TOD's sign flipped |
|---|---|---|---|---|---|---|---|---|
| r1 | 0 | 0.607 | 0.4876 | 0.6088 | 0.4292 | 0.5403 | 0.5672 | 0.5034 |
| r1 | mean | 0.5926 (0.575–0.61) | 0.465 (0.443–0.488) | 0.5951 (0.577–0.613) | 0.4341 (0.407–0.461) | 0.5173 (0.495–0.54) | 0.5756 (0.554–0.596) | 0.5241 (0.503–0.546) |
| r2 | 0 | 0.5837 | 0.4595 | 0.587 | 0.4305 | 0.3519 | 0.5671 | 0.5446 |
| r2 | mean | 0.5918 (0.584–0.601) | 0.4632 (0.449–0.477) | 0.5978 (0.587–0.608) | 0.4331 (0.407–0.459) | 0.3682 (0.352–0.385) | 0.5703 (0.561–0.578) | 0.5417 (0.531–0.551) |
| r4 | 0 | 0.5921 | 0.4756 | 0.5933 | 0.4307 | 0.4877 | 0.5669 | 0.5364 |
| r4 | mean | 0.5891 (0.565–0.613) | 0.4544 (0.432–0.476) | 0.5899 (0.566–0.614) | 0.4358 (0.408–0.464) | 0.4783 (0.451–0.506) | 0.5765 (0.554–0.6) | 0.5557 (0.536–0.574) |
| r5 | 0 | 0.6164 | 0.492 | 0.6166 | 0.4313 | 0.5587 | 0.5558 | 0.4634 |
| r5 | mean | 0.597 (0.577–0.616) | 0.469 (0.446–0.492) | 0.597 (0.577–0.617) | 0.4363 (0.409–0.464) | 0.5325 (0.506–0.559) | 0.5655 (0.542–0.589) | 0.485 (0.463–0.507) |

Chirp map (`pulse3d_opt.jl chirpmap`: plain runs at r5's focus and modes): J's mean over the 4 carrier phases kπ/4 with its range:

| GDD | TOD -30.0 | TOD -15.0 | TOD 0.0 | TOD 15.0 | TOD 30.0 |
|---|---|---|---|---|---|
| 4.0 | 0.434 (0.411–0.458) | 0.4835 (0.462–0.506) | 0.5325 (0.507–0.559) | 0.5701 (0.544–0.596) | 0.5911 (0.568–0.614) |
| 8.0 | 0.538 (0.52–0.557) | 0.569 (0.55–0.588) | 0.5871 (0.568–0.606) | 0.5918 (0.571–0.612) | 0.5871 (0.573–0.602) |
| 12.0 | 0.6018 (0.592–0.612) | 0.5951 (0.585–0.605) | 0.5751 (0.566–0.584) | 0.5502 (0.539–0.561) | 0.5261 (0.516–0.536) |

Spectra (`pulse3d_opt.jl spectra`: the reference and the optima again): means over the 4 carrier phases kπ/4, with the range of J and S; S = √Q·E/ΔE of the trapped electrons' spectrum (`peak_metric`, smoothed by 0.5 MeV rms), E its peak, ΔE its FWHM and Q the charge inside, at 800 nm; dark is the charge with u_x > 5 behind the first bucket, which neither J nor S counts:

| point | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|
| r1 | 0.5926 (0.575–0.61) | 0.217 (0.213–0.223) | 6.9 | 5.27 | 27.5 | 1110.0 |
| r2 | 0.5918 (0.584–0.601) | 0.244 (0.237–0.253) | 6.98 | 4.49 | 24.7 | 1720.0 |
| r4 | 0.5891 (0.565–0.613) | 0.211 (0.207–0.218) | 6.87 | 5.49 | 28.3 | 1340.0 |
| r5 | 0.597 (0.577–0.616) | 0.217 (0.209–0.225) | 6.92 | 5.31 | 27.6 | 900.0 |
| reference | 0.01359 (0.00962–0.0175) | 0.0381 (0.0289–0.0461) | 2.63 | 2.32 | 1.13 | 0.0 |

Chirps with spectra (`pulse3d_opt.jl chirpmap` with `into=chirpmap-spectra`, at r5's focus and modes): at the carrier phase 0:

| GDD | TOD | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|---|
| 4.0 | -30.0 | 0.4105 | 0.165 | 6.59 | 5.84 | 21.4 | 2350.0 |
| 4.0 | -15.0 | 0.4617 | 0.174 | 6.49 | 5.76 | 23.8 | 1890.0 |
| 4.0 | 0.0 | 0.5236 | 0.183 | 6.39 | 5.7 | 26.5 | 1320.0 |
| 4.0 | 15.0 | 0.5794 | 0.196 | 6.59 | 5.65 | 28.3 | 718.0 |
| 4.0 | 30.0 | 0.6141 | 0.213 | 6.9 | 5.56 | 29.4 | 35.2 |
| 8.0 | -30.0 | 0.5195 | 0.194 | 6.9 | 5.71 | 25.8 | 2480.0 |
| 8.0 | -15.0 | 0.5498 | 0.2 | 6.8 | 5.57 | 26.9 | 2380.0 |
| 8.0 | 0.0 | 0.5779 | 0.208 | 6.69 | 5.38 | 27.9 | 1800.0 |
| 8.0 | 15.0 | 0.5957 | 0.218 | 6.69 | 5.09 | 27.3 | 1210.0 |
| 8.0 | 30.0 | 0.6015 | 0.23 | 6.8 | 4.83 | 26.6 | 563.0 |
| 12.0 | -30.0 | 0.592 | 0.239 | 7.0 | 4.62 | 24.9 | 2260.0 |
| 12.0 | -15.0 | 0.585 | 0.244 | 6.9 | 4.41 | 24.3 | 2220.0 |
| 12.0 | 0.0 | 0.5694 | 0.248 | 6.9 | 4.28 | 23.7 | 1930.0 |
| 12.0 | 15.0 | 0.5498 | 0.244 | 6.8 | 4.16 | 22.3 | 1500.0 |
| 12.0 | 30.0 | 0.5313 | 0.246 | 6.8 | 4.06 | 21.6 | 909.0 |

Chirps with spectra (`pulse3d_opt.jl chirpmap` with `into=chirpmap-wide`, at r5's focus and modes, the pulse and the window started 42.0/ω₀ later): means over the 2 carrier phases kπ/2, with the range of J and S:

| GDD | TOD | J | S (√pC) | E (MeV) | ΔE (MeV) | Q (fC) | dark (fC) |
|---|---|---|---|---|---|---|---|
| 4.0 | 45.0 | 0.5974 (0.572–0.623) | 0.218 (0.211–0.224) | 6.95 | 5.29 | 27.5 | 530.0 |
| 12.0 | -60.0 | 0.5634 (0.562–0.564) | 0.238 (0.237–0.24) | 7.1 | 4.49 | 22.7 | 1940.0 |
| 12.0 | -45.0 | 0.5898 (0.585–0.595) | 0.243 (0.239–0.246) | 7.1 | 4.54 | 24.0 | 1930.0 |
| 12.0 | -30.0 | 0.6014 (0.591–0.612) | 0.248 (0.239–0.257) | 7.1 | 4.49 | 24.5 | 1730.0 |
| 14.17 | -15.8 | 0.5756 (0.57–0.581) | 0.273 (0.268–0.277) | 7.0 | 3.8 | 21.9 | 1390.0 |
| 14.17 | 15.8 | 0.5038 (0.503–0.505) | 0.248 (0.243–0.252) | 6.85 | 3.87 | 19.6 | 1090.0 |
| 16.0 | -75.0 | 0.5811 (0.58–0.582) | 0.3 (0.292–0.308) | 7.0 | 3.32 | 20.2 | 1160.0 |
| 16.0 | -60.0 | 0.6019 (0.601–0.603) | 0.301 (0.292–0.31) | 7.0 | 3.37 | 21.0 | 1320.0 |
| 16.0 | -45.0 | 0.6011 (0.598–0.604) | 0.298 (0.284–0.313) | 6.95 | 3.39 | 21.1 | 1340.0 |
| 16.0 | -30.0 | 0.5774 (0.574–0.581) | 0.293 (0.28–0.306) | 6.9 | 3.42 | 21.0 | 1300.0 |
| 16.0 | -15.0 | 0.5384 (0.536–0.541) | 0.281 (0.275–0.287) | 6.9 | 3.45 | 19.8 | 1180.0 |
| 20.0 | -60.0 | 0.5491 (0.547–0.551) | 0.33 (0.317–0.342) | 6.75 | 2.82 | 18.9 | 316.0 |
| 20.0 | -45.0 | 0.5177 (0.517–0.519) | 0.315 (0.303–0.328) | 6.69 | 2.83 | 17.8 | 384.0 |
| 20.0 | -30.0 | 0.4716 (0.471–0.472) | 0.303 (0.295–0.311) | 6.69 | 2.85 | 16.7 | 427.0 |

## Published work

Four published optimizations of the spectral phase of a wakefield driver were found, three in experiments and one in simulations. Dann et al. used a genetic algorithm, the others Bayesian optimization. None uses gradients, and none searches wavefront modes beyond the focus together with the spectral phase.

- Backhouse et al. (Phys. Rev. Accel. Beams 28, 121301 (2025)) optimized an experiment (800 nm, 0.8 J, 42 fs FWHM, hydrogen with nitrogen) over the focus and the second to fourth orders of the phase. The metric √Q·E/ΔE rewards a narrow spectrum, which J does not. The optimum is 501 fs², −3317 fs³ and 4485 fs⁴, focused 0.5 mm before the gas cell. The sign of their third order is ours: negative puts the slow slope in front (their Fig. 4(c)). In units of the transform-limited duration τ (from the 42 fs, assumed transform-limited) that is 2·GDD/τ² = 0.79 and TOD/τ³ = −0.07. r2 ends at 0.67 and −0.08, and the map's ridge passes 0.67 and −0.14 and then 0.89 and −0.28.
- Their pulse in this case, at r5's focus and modes, gives J = 0.576 and S = 0.273 √pC. With the TOD's sign changed J falls by 12 % and S by 9 %, so the experiment's sign is the better one here by both measures.
- S would lead this optimization out of its box towards their optimum and past it, since it still rises at GDD 20. In their gas a little more chirp than the optimum traps nothing, because the peak intensity falls below what the ionization needs. This denser plasma shows no such edge up to GDD 20.
- On their beams the two measures disagree outright. The spectra of their Fig. 1(f, g), read off the figure above 30 MeV and good to perhaps 10 %, give 44 to 48 pC, 4.2 to 4.4 mJ and S = 2.0 to 2.7 √pC for the three broad beams, and 6 to 9 pC, 0.7 to 0.9 mJ and 11 to 13 √pC for two of the narrow ones (the paper gives 11 ± 2). J would pick the broad ones.
- In their simulations the chirp has the strongest effect on the spectrum, and at equal a₀ a negative third order gives the better beams, an effect they call more subtle. Here too the GDD does more than the TOD, and a negative TOD is the better one at the GDD nearest theirs. At a smaller GDD the sign turns, a region their scans around one optimum do not cover.
- Their focus moves upstream, which localizes the injection. Ours moves downstream to its bound. That J ignores the energy spread does not explain it, at least in 2D: WP-118's optimization of S itself moves the light downstream too. The cause is open.
- Djordjević et al. (Phys. Plasmas 33, 063101 (2026), arXiv:2512.09125) simulated a channel-guided 30 J, 92 fs pulse. With the GDD, TOD and FOD free, their optimum (−991 fs², −79 fs³, 103 473 fs⁴) raised the charge from 10.3 to 193.7 pC and lowered the mean energy from 9.36 to 7.1 GeV, with the TOD "a relatively minor contribution". Which sign of their GDD is an up-chirp was not established, so the signs are not compared.
- Dann et al. (Phys. Rev. Accel. Beams 22, 041303 (2019)) optimized an experiment (450 mJ, 40 fs FWHM, methane) over the second to fourth orders. From the shortest pulse the charge on the electron spectrometer rose from 54 to 140 pC. The optimum has a positive second and a negative third order and rises slowly in front, the same signs as Backhouse et al.'s. A separate run varied the wavefront with 18 mirror parameters and came to about the beam of the best focal spot.
- Shalloo et al. (Nat. Commun. 11, 6355 (2020), arXiv:2007.14340) optimized an experiment (245 mJ, 45 fs, helium with 1 % nitrogen for the charge) over the focus and the second to fourth orders, in other runs also over the gas density and the cell length. At the best focus and third order, going from the unchirped to the best positively chirped pulse raised the charge by 80 %. They find a small positive chirp and a steep rising edge best, so their chirp has the sign of our optima, and their edge is the opposite of Dann et al.'s and Backhouse et al.'s.
- All these pulses are many cycles long. The one here is about one cycle long (3.0 fs FWHM at 800 nm), so its carrier phase matters and the comparison is of trends, not of numbers.

## Not shown

The tables of every point, in the run's records and the paths sidecar. The sidecars hold each path's J, gradient, Strehl ratio, launched share, envelope duration and dark current, the vacuum focal-plane, on-axis and envelope curves of each optimum, and the best optimum's wavefront map. J_plasma is zero at every point: all of J is the ionization's electrons. The dark weight (`trapped_summary3`) at the optima ranges from 0.53 (r5) to 3.7 (r2). Two of r1's line-search trials (points 9 and 19) fell to J = 0.003 and 0.024, where the rms of the other modes had jumped to 0.29 and 0.24 waves.

## Open

- No start converged in 20 iterations.
- Past GDD 12 only the chirp was scanned, at r5's focus and modes. An optimization with the bound raised could move those too. At GDD 20 the best TOD is at or beyond the map's edge of −60.
- S is measured here, not optimized. WP-118 optimizes it in 2D. The dark charge is not resolved: few macro-particles carry it, so only its size is to be read.
- J is optimized at the carrier phase 0 only.
- The focus is on its bound in every start, and the wavefront moves light past it. Whether the modes do anything besides that needs a run with the focus bound raised past the dopant's section, as in 2D.
- At r1's optimum the central differences of plain runs are 2 to 14 % below the duals' projection, with no convergence in the step from 2⁻⁵ to 2⁻⁷. One unverified reading is that J's thresholds (the trapping window) make it piecewise, and that the duals see only the smooth part. It is not checked, and the check did not run at r5's optimum.
- A 3D vacuum run that measures the launched energy against `launched_share3` has not been done.

## Data

`wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/` holds the run's `manifest.toml`, r4's `manifest-r4-h100.toml` and `published.toml`, which names the run branch with every point's record, each start's `result.json`, the check's records and the SHA-256 of each. Its `ablate/`, `chirpmap/`, `spectra/`, `chirpmap-spectra/` and `chirpmap-wide/` hold the same two files for those runs, and `wp-087-pulse-shape-study/3d/wp087-pulse3d-frames/` for the fields and electrons of the reference, r2 and r5 over the run (`scripts/optim/pulse3d_frames.jl`). `scripts/rundata/run-data.sh fetch reports/wp-087-pulse-shape-study/3d/optim-pulse3d-opt-5090/published.toml`, then the same with the `published.toml` of each of the five folders, bring them back into `scripts/runs/optim-pulse3d-opt-5090/`. `julia +1.13 --project=scripts scripts/optim/pulse3d_opt.jl report reports/wp-087-pulse-shape-study/3d scripts/runs/optim-pulse3d-opt-5090` then rebuilds the figures and tables.
