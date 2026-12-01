# WP-104: where the trapped-beam case's gradient stops following J, and why averaging duals does not mend it

**Summary.**
- In WP-065's trapped-beam case at its base point (Float64, λ₀/16, Reference mode), J read at t = 300 has a smooth density derivative: the dual agrees with central differences within 10 % from a step of 2⁻⁶ of the density with 4×4 plasma particles per cell, and from 2⁻⁹ to 2⁻¹² with 2×2.
- The delay's dual does not follow J once electrons are trapped (J is zero until t ≈ 195). At t = 300 every configuration's difference at 2⁻⁶ is −0.008 to −0.009 in d J/d ln delay, the dual 0.037 to 1.27; they agree only at steps of 2⁻¹⁸ to 2⁻²¹ of the delay.
- The delay is the sum of two large, opposite derivatives: in the carrier phase (+0.76 at 2⁻⁹, q2) and in the envelope's position under a fixed carrier (−0.78). The pulse is about one optical cycle long, and J swings from −27 % to +27 % of its mean as the carrier phase turns, repeating every half cycle; moving both together changes J by only −0.01.
- The dual of the envelope part follows J from 2⁻⁹ with 4×4 particles; the carrier phase part only from 2⁻¹⁸ (2·10⁻⁴ rad), and its dual is 3 % off the 2⁻⁹ difference with 4×4 particles and twice it with 2×2. Any such error swamps the delay's small net slope: the root mean square of the delay's dual error over t = 240 to 300 is 0.39 (q2) and 0.78 (l2) with 2×2 particles, 0.088 (q4) and 0.15 (l4) with 4×4, against a slope of about −0.01.
- Averaging duals does not recover the trend at affordable cost: over a cloud of 16 delays the mean of duals is −0.21 ± 0.24 (width 2⁻⁶) and 0.09 ± 0.15 (2⁻⁹), against J's regression slope −0.0093 and −0.0096; over 8 distinct carrier phases it is −0.68 ± 0.40 against −0.0096 ± 0.0009 for the phase average's difference. A regression over the same values, or two runs at 2⁻⁶, give the trend.
- At WP-087's 2D best point (λ₀/32) the knobs' duals fare better: focus within the 20 % scatter of its differences at 2⁻⁵ to 2⁻¹³, TOD within 20 % of the differences at 2⁻⁵ and 2⁻⁷, GDD 1.6 times them, and the two wavefront terms, the weakest knobs, against them or of the other sign; below 2⁻¹⁰ every knob but focus is rough. So the delay needs a value-based slope, and the pulse knobs' duals carry errors of tens of per cent.

| | |
|---|---|
| Work package | WP-104 (`trace/wp/WP-104-long-horizon-gradients.md`); goals A0, A7 |
| Code | `scripts/optim/horizon2d.jl` (`batch`, `report`, `summary`, `pulse`) and `scripts/optim/horizon2d_report.jl` at this pull request's head; the case keyword `phase` and the numerics keyword `particle_shape` in `lib/Wakefields/src/case.jl` and `cases2d.jl`; test T-1370 (`lib/Wakefields/test/cases2d.jl`) |
| Commits | `0a67beab` (ladder), `133bab94` (phase and envelope), `b5c34911` (remedies): the CPU box's request commits on the run branches `runs/wp104-cpu-{a,b,c}`, each a child of this branch's commit at its submission, `dirty = false`; batch c's 16 phases span a full cycle, where `remedy_jobs` at this pull request's head spreads them over half a cycle |
| Runs | `wp104-pulse2d-steps` (the checks at 2⁻⁵, 2⁻⁷, 2⁻¹⁰ and 2⁻¹³ of WP-087's 2D best point, request commit `f223d30c`; record `wp-104-long-horizon-gradients/box-wp104-pulse2d-steps/`); `wp104-cpu-a` (116 runs: delay and density, q2, l2, q4, l4), `wp104-cpu-b` (phase and envelope, q2 and q4), `wp104-cpu-c` (the remedies, 16 phases over a full cycle of which 8 are distinct, and 16 cloud points per width, q2); records `wp-104-long-horizon-gradients/box-wp104-cpu-{a,b,c}/` |
| Input hashes | the SHA-256 of every input in each `manifest.toml` and of every output in each `published.toml` |
| Environment | Julia 1.13.3, KernelAbstractions CPU on AMD EPYC 9655, 16 threads; Float64, Reference mode, Yee, Boris, Tong–Lin law, compensated gather, 16 cells per λ₀, ny = 1 |
| Data | `horizon2d-steps.png` and `horizon2d-scale.png` with their sidecars `horizon2d-steps.json` (every direction's dual and differences at the last read, the remedy means at every read, the phase swing, the delay dual's error and the tangents' growth) and `horizon2d-scale.json` (the largest agreeing step at every read time), from `horizon2d.jl summary` |
| Status | measured; not independently reviewed |

## Results

`julia +1.13 --project=scripts scripts/optim/horizon2d.jl summary <out> <batch a> <batch b> <batch c>` prints this table. The base point is `TCASE.x0` (duration 6, waist 10, focus 80, delay 54, density 0.072, a₀ 1.9, carrier phase 0); J is the trapped charge over its energy window (all of it born electrons at this point). A direction's θ is its scale: 54 for delay, phase and envelope (the phase in units of 1/ω₀, so that delay = envelope + phase), the base value for density. A step 2^-k is relative to θ. "Agrees" means within 0.1 of the dual, relatively, at that step and at every smaller one.

| direction | configuration | dual | difference 2^-6 | difference 2^-9 | agrees from (t = 200, 250, 300) |
|---|---|---|---|---|---|
| delay | l2 | 1.27 | -0.00873 | -0.0519 | 2^-15, 2^-21, 2^-18 |
| delay | l4 | 0.0472 | -0.00791 | -0.0307 | 2^-15, 2^-24, 2^-21 |
| delay | q2 | 0.563 | -0.00782 | -0.0103 | 2^-12, 2^-18, 2^-18 |
| delay | q4 | 0.0371 | -0.00794 | -0.0167 | 2^-6, 2^-18, 2^-21 |
| phase | q2 | 1.49 | 0.438 | 0.756 | 2^-9, 2^-15, 2^-18 |
| phase | q4 | 0.793 | 0.439 | 0.77 | 2^-9, 2^-15, 2^-18 |
| envelope | q2 | -0.927 | -0.452 | -0.783 | 2^-9, 2^-9, 2^-15 |
| envelope | q4 | -0.756 | -0.451 | -0.783 | 2^-9, 2^-9, 2^-9 |
| density | l2 | 0.102 | 0.127 | 0.111 | 2^-6, 2^-6, 2^-9 |
| density | l4 | 0.134 | 0.134 | 0.142 | 2^-6, 2^-6, 2^-6 |
| density | q2 | 0.127 | 0.136 | 0.14 | 2^-6, 2^-6, 2^-12 |
| density | q4 | 0.134 | 0.138 | 0.138 | 2^-6, 2^-6, 2^-6 |

The remedies at t = 300 (d J/d ln delay, ± standard error): the mean of the duals over 8 carrier phases -0.675 ± 0.402 against the phase average's difference at 2^-6 -0.00962 ± 0.000883 and at 2^-9 -0.0108 ± 0.00603; over a cloud of 16 delays at phase 0, the mean of the duals -0.213 ± 0.244 (σ = 2^-6) and 0.0947 ± 0.152 (σ = 2^-9) against J's regression slope -0.00932 and -0.0096.

Over the carrier phase J at t = 300 ranges from -26.8 % to 26.7 % of its mean over 8 phases, and a phase π later gives the same J to 8.66e-15 relatively.

Root mean square of the delay's dual minus its difference at 2^-6 over t = 240 to 300: l2 0.783, l4 0.151, q2 0.392, q4 0.0882.

The trapped electrons' u_x tangent (90th percentile) grows from t = 200 to 300 by a factor of 7.74 to 9.77 over every configuration and direction.

![d J/d ln θ at t = 300 against the step, per direction and configuration, with the dual at the right](wp-104-long-horizon-gradients/horizon2d-steps.png)

The differences of the delay and the phase approach their duals only below 2⁻¹⁵; the shaded band in the delay panel is the phase-averaged difference at 2⁻⁶ ± 2 standard errors. The phases of the phase average are shared by the plus and minus runs, so the band is a difference of the phase-averaged J, not an average of noisy differences.

![The largest agreeing step 2^-k against the read time](wp-104-long-horizon-gradients/horizon2d-scale.png)

J is zero, or below 10⁻⁶ of its largest value, until t ≈ 195, so no read time before 200 has an agreeing step. At t = 200 the delay agrees from 2⁻⁶ to 2⁻¹⁵ and the phase from 2⁻⁹; both move to 2⁻¹⁵ to 2⁻²⁴ by t = 250; the envelope stays at 2⁻⁹ with 4×4 particles; the density stays at 2⁻⁶ with 4×4 particles and moves to 2⁻⁹ to 2⁻¹² from t = 270 with 2×2 (l2 from t = 270, q2 at t = 300).

The derivatives in the carrier phase and in the envelope's position nearly cancel presumably because moving the whole pulse in time leaves the crests where they are under the envelope, so that only what stays fixed in space (the plasma's ramp, the dopant's section, the window's start) sees the delay. A dual that gets each part to within a few per cent therefore gets the delay wrong in sign. The roughness in the carrier phase is the dual following fine structure of J: the difference in the phase moves from 0.76 (2⁻⁹) through 0.71 (2⁻¹²) and 0.94 (2⁻¹⁵) to the dual's 1.49 (from 2⁻¹⁸, q2), and with 4×4 particles it stays between 0.68 and 0.79 over the same steps. That this structure comes from the discrete particles' birth times near the field's crests, amplified by trapping, is a hypothesis; the fourfold smaller dual error with four times the particles fits it but does not test it. The dual tangent of the trapped electrons' u_x grows 7.7 to 9.8 times from t = 200 to 300 in every direction and configuration, the density's included, so its growth alone does not separate the rough directions from the smooth ones.

## WP-087's 2D optimum

`julia +1.13 --project=scripts scripts/optim/horizon2d.jl pulse <out> <run dir>` prints this table from the checks of `optim-pulse2d-opt-4080` (`pulse2d_opt.jl check ... points=best power=p backend=cpu`, Float64, λ₀/32, ny = 2). The checks run the case as it is at the request commit, with Tong and Lin's rate since WP-101, where the optimization ran with ADK, so J here is not the optimization's.

dJ/dz at WP-087's 2D best point (J = 0.226), z each knob in units of its scale: the dual and central differences at 2^-p

| knob | dual | 2^-5 | 2^-7 | 2^-10 | 2^-13 |
|---|---|---|---|---|---|
| focus | 0.051 | 0.0577 | 0.049 | 0.0706 | 0.0486 |
| aberration3 | -0.00408 | -0.00124 | -0.00464 | -0.00302 | -0.0278 |
| aberration4 | -0.00116 | 0.000716 | 0.00159 | -0.00279 | -0.00158 |
| gdd | -0.00842 | -0.00524 | -0.00521 | -0.0008 | -0.0309 |
| tod | -0.00608 | -0.0075 | -0.00672 | 0.000213 | -0.0122 |

At 2⁻⁵ and 2⁻⁷ the differences of focus, GDD and TOD agree with each other within 15 %; the dual matches them for focus and TOD and is 1.6 times them for GDD. The two wavefront terms' differences disagree with each other at 2⁻⁵ and 2⁻⁷ and with the dual. At 2⁻¹⁰ and 2⁻¹³ GDD, TOD and the wavefront terms scatter by factors of 3 to 10 and change sign; only focus stays within 45 % of its dual. No step below 2⁻¹³ was run, so where the differences meet the duals is not measured.

## Not shown

- WP-087's 2D optimum below 2⁻¹³ and at its other points, WP-043's wake case past 900 steps (#370), the 3D case and resolutions finer than λ₀/16.
- The ladder in duration, waist and focus at the base point; the driver runs them with `dirs=`.
- The optimizer's paths with a value-based slope for the phase-moving knobs.
- Float32 and ulp-level spreads of the dual, which WP-088's thread measured (#622).

## Data

`scripts/rundata/run-data.sh fetch reports/wp-104-long-horizon-gradients/box-wp104-cpu-a/published.toml` (and `-b`, `-c`) brings back the runs (`scripts/runs/wp104-cpu-{a,b,c}/`, one JSON per run with J, its born and plasma parts and, for the dual runs, the tangents at every read time); `horizon2d.jl report <out> <batch>` writes one batch's tables and `horizon2d.jl summary <out> <batches...>` rebuilds this report's figures, sidecars and table.
