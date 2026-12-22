# WP-087: optimizing the pulse's shape at a fixed plasma and laser energy, 2D

**Summary.**
- L-BFGS-B maximized WP-065's J (the kinetic energy of the trapped electrons of the first bucket) over the pulse's shape alone, on WP-065's 2D case at 0.072 n_c with the energy of the a₀ = 1.9 budget: the focus, a wavefront of the Legendre modes P₃ and P₄ on a fixed super-Gaussian near field, and the GDD and TOD. The energy, and so a₀ = 1.898, is the same at every point. Five random starts ran at λ₀/32 with the compensated gather on an RTX 4080 SUPER.
- All five starts reach J = 0.197 to 0.226, against 0.0250 at the unaberrated, transform-limited pulse focused at 80: 7.9 to 9.0 times as much. The best is r1's, J = 0.2263 at (focus, P₃, P₄, GDD, TOD) = (110, −0.006, −0.118, 10.48, −30). All of it is the ionization's electrons; the plasma injects none at any point.
- Four of the five starts end at the same pulse: the focus on its upper bound of 110, P₃ near zero (−0.006 to 0.060), P₄ = −0.117 to −0.118, GDD 9.4 to 10.5 and TOD −22 to −30 (J = 0.220 to 0.226). The fifth (r3) ends at focus 110, P₃ 0.048, P₄ −0.135, GDD 6.5 and TOD −1.3, at J = 0.197.
- The wavefront mostly moves the focus beyond its bound. At P₄ ≈ −0.12 the vacuum peak intensity along the beam lies 20.5 to 24 c/ω₀ past the nominal focus, at x ≈ 131, the end of the dopant's section (108 to 132), with 0.98 to 0.99 of the unaberrated peak; the focal-plane Strehl ratio is 0.94 to 0.96.
- With the focus's upper bound raised to 140 and the same starts ("Focus bound at 140"), J reaches 0.222 to 0.375: r5 ends at 0.3755 on the new bound with P₄ = 0.003, r1 at 0.267 at focus 129, and every start puts the vacuum beam's brightest point at 132 to 139.5, at or past the dopant's end. r5's gain is not a resolved result: 0.146 of its J comes from 5 plasma macro-particles, and the dopant's electrons alone give 0.2295. Over four carrier phases its J runs from 0.22 to 2.06, with up to 88 of them ("GDD and TOD one at a time"). It holds at 0.369 to 0.377 when P₄ moves by 0.005 or the GDD by 0.25, and falls to 0.228 at focus 134. No start converged, and r5 is on the bound again.
- At the four common optima the GDD and TOD stretch the envelope from a duration of 6 to 7.3 to 8.4 (`envelope_extent`) and lower its peak intensity by 11 to 13 %.
- No start converged: all five stopped at 25 iterations with a projected gradient of 0.008 to 0.062 in z, against `pgtol` 0.0023. Over the last ten points of each path J varies by less than 0.5 % in all but r3, whose line search still tried far points.
- ForwardDiff's gradient is J's derivative: at the reference, Float64 central differences at 2⁻¹³ of each scale agree with it to 10⁻⁵ to 1.5·10⁻³, and at the best point, where the gradient is near zero, central differences at 2⁻¹⁶ agree to 0.8 to 14 %. At 2⁻¹³ there they differ by up to a factor of 6 (P₃, GDD): near the optimum J has bumps of a few 10⁻⁶ (about 2.5·10⁻⁵ of J) on that scale, larger than its slope.
- The run computed in Float64, although its records say Float32 (see "Setup"); its J equals the CPU's Float64 run to 3·10⁻⁷. A point with duals in five directions took a median 99.5 s on the card.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-087 (`trace/wp/WP-087-pulse-shape-study.md`); goals A0, A3, A7, A8 |
| Commits | optimization `1a1a158` (`dirty = false`); at focus bound 140 and its single runs `d444695` (`dirty = false`); check at 2⁻¹³ `c13b3ea`, at 2⁻¹⁰ and 2⁻¹⁶ `9c91abc` (the box's request commits are those plus the run directory); figures and tables rebuilt by the report script at the pull request's head |
| Runs | `optim-pulse2d-opt-4080` on branch `runs/wp087-pulse2d-4080-opt`, `scripts/optim/pulse2d_opt.jl opt` with its defaults (stopped by the GPU wrapper's 6 h limit during r5 and resumed from its records); the check `pulse2d_opt.jl check scripts/runs/optim-pulse2d-opt-4080 backend=cpu` on the CPU box, branch `runs/wp087-pulse2d-check-cpu`, and with `points=best power=10` and `power=16`, branch `runs/wp087-pulse2d-check-steps-cpu`; `report`; at focus bound 140 `optim-pulse2d-opt140-4080` on branch `runs/wp087-pulse2d-opt140-4080` (`opt ... focus_hi=140 float=64`), and its single runs `wp087-pulse2d-f140-scan` on branch `runs/wp087-pulse2d-f140-scan` (`scripts/optim/pulse2d_frames.jl frames ... float=64 frames=2`, and `vacuum` over the run's store); `wp087-pulse2d-chirp-phases` on the branch of that name under `runs/`, at `74df1a7` (`dirty = false`; `pulse2d_frames.jl frames ... phases=4 backend=cuda float=64 frames=2`, then `table`) |
| Input hashes | SHA-256 of every input in the run's `manifest.toml` under `wp-087-pulse-shape-study/optim-pulse2d-opt-4080/` |
| Environment | Julia 1.13.3; NVIDIA GeForce RTX 4080 SUPER, KernelAbstractions CUDA, Reference mode, Intel Core i9-14900K host; the check on 16 cores of an AMD EPYC 9655, KernelAbstractions CPU, Float64; the runs at four carrier phases on an NVIDIA GeForce RTX 5090 (rented), Julia 1.13.5, Float64; the single runs at focus bound 140 on 4 cores of an Intel Xeon at 2.10 GHz, KernelAbstractions CPU, Float64 |
| Figures | `wp-087-pulse-shape-study/pulse2d_paths.png`, `pulse2d_shapes.png`, and at focus bound 140 `wp-087-pulse-shape-study/focus140/pulse2d_paths.png`, `pulse2d_shapes.png`, each with its JSON sidecar, those of the shapes on the run branch that `wp-087-pulse-shape-study/published.toml` names (`scripts/rundata/run-data.sh fetch`) |
| Status | measured; not rerun by a breaker; not independently reviewed, so no number here is to leave the repository before that review |

## Setup

The case is WP-065's, as WP-068 runs it (`scripts/optim/born2d_case.jl`, `trapped2d_case.jl`) at λ₀/32, Δy = π/8 and the compensated gather, with the density at 0.072 n_c, the delay at 54 and the energy per unit length in z of the a₀ = 1.9 budget at the base Gaussian pulse (waist 10, duration 6). The pulse (`scripts/optim/pulse2d_case.jl`) is a `ShapedLaser` with a `PupilBeam`: a super-Gaussian near field of order 4 and radius 0.75 of the aperture, with numerical aperture 0.3256 so that its unaberrated focus has the base Gaussian's intensity FWHM, and a wavefront of the Legendre modes P₃ and P₄ in waves; and a `SpectralEnvelope` of the base duration with GDD and TOD. Tilt (P₁) and defocus (P₂) are left out, since the first steers the beam and the second duplicates the focus. The near field's amplitude is fixed, so the energy through the pupil, and a₀, do not depend on the phases (T-1181); at every point of the run at least 97.4 % of the power falls on the antenna's interior rows (`launched_fraction`; T-1187 holds it to a vacuum run). The choices and the assumptions behind them are in `questions/wp-087-pulse-shape-study.md`.

`PULSE_BOX` is focus 64 to 110 (WP-068's range), P₃ and P₄ −0.3 to 0.3 waves, GDD −12 to 12 and TOD −30 to 30 (in 1/ω₀² and 1/ω₀³), z = x/(80, 0.25, 0.25, 10, 25). The five starts are drawn uniformly inside the box, 10 % in from its bounds, by a counter-based hash with seed 87 (`random_start`), so they are the same on every machine; the unaberrated pulse at focus 80 is run once as a reference and sets `pgtol` to 2⁻⁶ of its largest gradient component in z. L-BFGS-B (OptimizationLBFGSB) with `maxiters = 25`, each point one run with duals in the five directions, recorded by the point's bits as in WP-068. In 2D with the polarization in the plane, mirroring y flips E_y, which is the carrier phase moved by π, so J(P₃, φ) = J(−P₃, φ + π) (T-1184) and P₃ has a gradient at the unaberrated pulse: the random starts are not needed for a zero gradient there in 2D, as they will be for modes odd in z in 3D.

The run's records say Float32, but the run computed in Float64: at `1a1a158` the a₀ normalization built its unit laser in Float64, which promoted the Float32 duals of every point to `Dual{Float64}`, and the records held the requested type instead of the state's. The parameters and the energy were still rounded to Float32 before the promotion, which is the likely reason J differs from the CPU's Float64 run by 2.6·10⁻⁷ of J at the reference and 2.9·10⁻⁷ at the best point instead of agreeing to roundoff. `c13b3ea` fixes both, and T-1180 checks that Float32 duals stay Float32. The J values stand; the timings are those of Float64.

The check (`pulse2d_opt.jl check`) runs, at the best optimum and at the reference, Float64 at λ₀/32 with duals and with central differences in each direction at 2⁻ᵖ of the direction's scale, on the CPU (`backend=cpu`); at the best optimum also at p = 10 and 16, each step in its own directory (`check_dir`).

## Results

![paths](wp-087-pulse-shape-study/pulse2d_paths.png)

![shapes](wp-087-pulse-shape-study/pulse2d_shapes.png)

From `wp-087-pulse-shape-study/tables.md` (printed by `pulse2d_opt.jl report`):

| start | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points run | max proj. grad. (z) | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 77.7, -0.0366, -0.0597, 2.81, 8.85 | 110.0, -0.005805, -0.1185, 10.48, -30.0 | 0.2263 | 9.05 | 0.955 | 8.37 | focus=hi, tod=lo | MaxIters | 25 | 46 | 0.00841 | 4595 |
| r2 | 72.2, 0.162, 0.0393, 5.35, 15.6 | 110.0, 0.05972, -0.1169, 10.29, -27.4 | 0.2199 | 8.79 | 0.952 | 8.05 | focus=hi | MaxIters | 25 | 46 | 0.0292 | 4577 |
| r3 | 96.9, -0.0441, 0.216, 5.45, 15.0 | 110.0, 0.04774, -0.1354, 6.537, -1.337 | 0.1973 | 7.89 | 0.939 | 6.38 | none | MaxIters | 25 | 64 | 0.0621 | 6312 |
| r4 | 75.7, -0.123, 0.0208, -1.5, -20.5 | 110.0, 0.01263, -0.1178, 9.753, -28.78 | 0.2252 | 9.0 | 0.956 | 8.09 | focus=hi | MaxIters | 25 | 42 | 0.0284 | 4186 |
| r5 | 80.5, -0.079, 0.0912, -0.523, 1.33 | 110.0, 0.0299, -0.1168, 9.376, -22.19 | 0.2214 | 8.85 | 0.955 | 7.29 | focus=hi | MaxIters | 25 | 43 | 0.0395 | 4395 |

h is the envelope's duration as `PulseShapes.envelope_extent` gives it (at least twice the rms, 6 at the transform limit); Strehl is the vacuum focal-plane peak over the unaberrated one.

Check at the best point, Float64 at ppl 32, ny 2, central differences at 2^-10 of each scale (J = 0.226297):

| direction | dJ/dz central differences | dJ/dz ForwardDiff | relative difference |
|---|---|---|---|
| focus | 0.070628 | 0.0509593 | 0.39 |
| aberration3 | -0.0030173 | -0.00408066 | 0.26 |
| aberration4 | -0.00278529 | -0.00115683 | 1.4 |
| gdd | -0.000800382 | -0.00842086 | 0.9 |
| tod | 0.000213483 | -0.00608476 | 1.0 |

Check at the best point, Float64 at ppl 32, ny 2, central differences at 2^-13 of each scale (J = 0.226297):

| direction | dJ/dz central differences | dJ/dz ForwardDiff | relative difference |
|---|---|---|---|
| focus | 0.0485772 | 0.0509593 | 0.047 |
| aberration3 | -0.0278006 | -0.00408066 | 5.8 |
| aberration4 | -0.00158495 | -0.00115683 | 0.37 |
| gdd | -0.0309144 | -0.00842086 | 2.7 |
| tod | -0.0122385 | -0.00608476 | 1.0 |

Check at the reference point, Float64 at ppl 32, ny 2, central differences at 2^-13 of each scale (J = 0.0250134):

| direction | dJ/dz central differences | dJ/dz ForwardDiff | relative difference |
|---|---|---|---|
| focus | 0.14988 | 0.15011 | 0.0015 |
| aberration3 | 0.00317854 | 0.00317861 | 2.2e-5 |
| aberration4 | -0.0969838 | -0.0969849 | 1.1e-5 |
| gdd | 0.0208353 | 0.020843 | 0.00037 |
| tod | 0.000969737 | 0.000969516 | 0.00023 |

Check at the best point, Float64 at ppl 32, ny 2, central differences at 2^-16 of each scale (J = 0.226297):

| direction | dJ/dz central differences | dJ/dz ForwardDiff | relative difference |
|---|---|---|---|
| focus | 0.0435921 | 0.0509593 | 0.14 |
| aberration3 | -0.00421897 | -0.00408066 | 0.034 |
| aberration4 | -0.00114722 | -0.00115683 | 0.0083 |
| gdd | -0.00795245 | -0.00842086 | 0.056 |
| tod | -0.00614013 | -0.00608476 | 0.0091 |

### Focus bound at 140

The same five starts and settings with the focus's upper bound at 140 (`pulse_box(140)`; at its worst corner the antenna's interior rows still launch 93 % of the power, T-1188), computed in Float64 (`float=64`).

![paths at focus bound 140](wp-087-pulse-shape-study/focus140/pulse2d_paths.png)

![shapes at focus bound 140](wp-087-pulse-shape-study/focus140/pulse2d_shapes.png)

From `wp-087-pulse-shape-study/focus140/tables.md`:

| start | start x | optimum x | J | J/J_ref | Strehl | h | on bounds | retcode | iterations | points run | max proj. grad. (z) | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 77.7, -0.0366, -0.0597, 2.81, 8.85 | 128.8, 0.01156, -0.03996, 10.09, -27.9 | 0.2671 | 10.7 | 0.995 | 8.06 | none | MaxIters | 25 | 54 | 3.84 | 4861 |
| r2 | 72.2, 0.162, 0.0393, 5.35, 15.6 | 116.1, -0.02151, -0.09033, 9.434, -28.29 | 0.2283 | 9.13 | 0.973 | 7.98 | none | MaxIters | 25 | 52 | 0.0667 | 4774 |
| r3 | 96.9, -0.0441, 0.216, 5.45, 15.0 | 118.2, 0.04299, -0.08198, 8.579, -18.77 | 0.2218 | 8.87 | 0.976 | 6.75 | none | MaxIters | 25 | 51 | 0.0342 | 4751 |
| r4 | 75.7, -0.123, 0.0208, -1.5, -20.5 | 140.0, 0.01899, 0.003468, 10.56, -28.13 | 0.2304 | 9.21 | 0.999 | 8.18 | focus=hi | MaxIters | 25 | 43 | 0.0444 | 3859 |
| r5 | 80.5, -0.079, 0.0912, -0.523, 1.33 | 140.0, 0.01042, 0.003333, 9.398, -29.46 | 0.3755 | 15.0 | 1.0 | 8.1 | focus=hi | MaxIters | 25 | 59 | 0.392 | 5241 |

r4 and r5 end on the new bound with P₄ ≈ 0, so their vacuum focus is the nominal one (brightest point 139.5); r2 and r3 stop at focus 116 and 118 and keep P₄ at −0.09 and −0.08, which moves their brightest point to 131.9 and 132.5; r1 stops at 128.8 with P₄ −0.04 and its brightest point at 135.8 (the `vacuum` run over the store). TOD stays near its lower bound in four starts. r5's last points jump (J 0.315, 0.034, 0.209, 0.375 at points 57 to 60): the low ones are line-search trials far from the end point (point 58 puts P₃ at 0.21 and the GDD at −8.7).

Single Float64 runs on the CPU (`wp087-pulse2d-f140-scan`, J from each label's JSON) around the end points: r5's end point gives J = 0.375454383315308 against the card's 0.37545438331528. With r5's other four parameters, the focus at 139, 138, 136, 134 and 132 gives 0.3482, 0.3459, 0.3316, 0.2282 and 0.2260; P₄ ∓ 0.005 gives 0.3772 and 0.3691, the GDD ∓ 0.25 gives 0.3741 and 0.3714. r1's focus ∓ 1 gives 0.2338 and 0.2876 against 0.2671, consistent with its projected gradient of 3.8. The dark-current weight (plasma electrons behind the counted region, `trapped_summary`) is 0.62 to 0.67 at every one of these runs, as at the pilot's optima.

### GDD and TOD one at a time

A TOD also moves the envelope's peak against the carrier, and the pulse is about one cycle long, so these runs repeat r1's end point at focus bound 110 and r5's at 140 at the carrier phases 0, π/4, π/2 and 3π/4: as they are, without the TOD, with its sign changed, without the GDD and without both (Float64 on an RTX 5090; the ten runs at phase 0 agree with the CPU's to 5·10⁻¹³). From `wp-087-pulse-shape-study/wp087-pulse2d-chirp-phases/tables.md`:

| point | focus | GDD | TOD | J at phase 0 | J, mean over 4 phases (range) | dopant's electrons | plasma's electrons |
|---|---|---|---|---|---|---|---|
| f110r1chirp0 | 110.0 | 0.0 | 0.0 | 0.1453 | 0.1568 (0.145–0.169) | 0.1568 (0.145–0.169) | 0.0 (0.0–0.0) |
| f110r1gdd0 | 110.0 | 0.0 | -30.0 | 0.1355 | 0.131 (0.119–0.143) | 0.131 (0.119–0.143) | 0.0 (0.0–0.0) |
| f110r1optimum | 110.0 | 10.48 | -30.0 | 0.2263 | 0.2153 (0.204–0.226) | 0.2153 (0.204–0.226) | 0.0 (0.0–0.0) |
| f110r1tod0 | 110.0 | 10.48 | 0.0 | 0.2015 | 0.2051 (0.192–0.218) | 0.2051 (0.192–0.218) | 0.0 (0.0–0.0) |
| f110r1todflip | 110.0 | 10.48 | 30.0 | 0.1731 | 0.1861 (0.173–0.199) | 0.1861 (0.173–0.199) | 0.0 (0.0–0.0) |
| f140r5chirp0 | 140.0 | 0.0 | 0.0 | 0.1517 | 0.1568 (0.142–0.171) | 0.1568 (0.142–0.171) | 0.0 (0.0–0.0) |
| f140r5gdd0 | 140.0 | 0.0 | -29.46 | 0.1397 | 0.1317 (0.123–0.14) | 0.1317 (0.123–0.14) | 0.0 (0.0–0.0) |
| f140r5optimum | 140.0 | 9.398 | -29.46 | 0.3754 | 1.048 (0.215–2.06) | 0.2165 (0.203–0.229) | 0.8317 (0.00157–1.86) |
| f140r5tod0 | 140.0 | 9.398 | 0.0 | 0.2142 | 0.2126 (0.198–0.227) | 0.2126 (0.198–0.227) | 0.0 (0.0–0.0) |
| f140r5todflip | 140.0 | 9.398 | 29.46 | 0.1854 | 0.197 (0.185–0.209) | 0.197 (0.185–0.209) | 0.0 (0.0–0.0) |

- The GDD does most of it: without it J's mean falls by 39 % at r1's point, and without the TOD by 5 %. Changing the TOD's sign costs 14 % there, against 24 % at phase 0 alone.
- r5's J at focus 140 depends on the carrier phase through the plasma's own electrons: they add 1.3 at π/4, 1.9 at π/2 and 0.002 at 3π/4, and none with any of the four other chirps. They are few macro-particles, each of weight 0.00139: the spectra of a repeat of the four runs (`wp087-pulse2d-spectra`, the same J) hold 5 of them at phase 0, about 57 at π/4 and 88 at π/2, and part of one at 3π/4. In the single runs around r5's end point too the plasma's share is 0 at focus 132 and 134 and 0.10 to 0.15 from 136 on, from 4 or 5 of them, while the dopant's stays at 0.226 to 0.230 at phase 0. So the step in J there is a handful of plasma particles entering the counted bucket, not a resolved injection, and with the dopant's electrons alone the raised bound gains nothing that holds over the phase: r5 at 140 has 0.6 % more than r1 at 110 in the mean (0.2165 against 0.2153), and between 1.5 % less and 2.7 % more at the single phases. The dopant's electrons alone put its five chirps in the same order as r1's, with 9 % lost to the changed sign.
- Backhouse et al. (Phys. Rev. Accel. Beams 28, 121301 (2025)) found the same two signs, a positive chirp and a negative third order, by optimizing an experiment with a 42 fs pulse, and the chirp as the stronger effect. The 3D report's "Published work" compares the numbers and says where the sign of the TOD turns.

## Not shown

The rest of `tables.md`: every point the solvers reported. The sidecars hold each path's J, Strehl ratio, launched share, envelope duration and dark-current weight per point, and each optimum's wavefront, focal-plane and on-axis vacuum intensity and envelope. The trapped weight of the born electrons rises from 0.00203 at the reference to 0.0119 at the best point. The flat-top's Fresnel ringing reaches the box's y walls at 4 to 18 % of the peak field; a box 1.5 times as high changes J by −2.3 to +1.2 % at four points at λ₀/16 (`questions/wp-087-pulse-shape-study.md` §6).

## Open

- At focus bound 140, r5 ends on the bound again with J rising towards it (0.332 at 136, 0.375 at 140), so the optimum may lie beyond 140, where the antenna launches less of the power through its interior rows; a larger box in x, or the 3D case, would be needed to follow it. J's step between focus 134 and 136 at r5's other parameters is a few plasma macro-particles, so following it needs more particles per cell first.
- J is optimized at the carrier phase 0 only. At focus 140 it ranges from 0.22 to 2.06 over four phases at r5's end point, so the end points there are optima of that phase and not of the pulse.
- No start converged in 25 iterations, consistent with J's bumps near the optimum being larger than its slope there; the optima are not checked in resolution either (no λ₀/48 run).

## Data

`wp-087-pulse-shape-study/optim-pulse2d-opt-4080/` holds the run's `manifest.toml` and `published.toml`, which names its run branch with every point's record and each start's `result.json` and the SHA-256 of each. `scripts/rundata/run-data.sh fetch reports/wp-087-pulse-shape-study/optim-pulse2d-opt-4080/published.toml` brings it back into `scripts/runs/optim-pulse2d-opt-4080/`, and `julia +1.13 --project=scripts scripts/optim/pulse2d_opt.jl report reports/wp-087-pulse-shape-study scripts/runs/optim-pulse2d-opt-4080` rebuilds the figures and tables. `wp087-pulse2d-check-cpu/` and `wp087-pulse2d-check-steps-cpu/` hold the box's `box-status.toml` and a `published.toml` of the check's records; fetching them after the run puts the checks into its directory, and the report then prints their tables. At focus bound 140: `wp-087-pulse-shape-study/focus140/optim-pulse2d-opt140-4080/` (the run, `pulse2d_opt.jl report reports/wp-087-pulse-shape-study/focus140 scripts/runs/optim-pulse2d-opt140-4080` rebuilds its figures and tables) and `focus140/wp087-pulse2d-f140-scan/` (the single runs and the vacuum peaks of the run's points), each with its `manifest.toml` and `published.toml`. `wp087-pulse2d-chirp-phases/` holds the same two files for the runs at four carrier phases, and their table. `wp087-pulse2d-spectra/` holds them for the repeats with spectra (the reference, r1 and focus 140's r5 at the four phases), and `wp087-pulse2d-frames/` for the fields and electrons of the reference and r1 over the run.
