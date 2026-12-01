# WP-104: where the trapped-beam case's gradient stops following J, and why averaging duals does not mend it

**Summary.**
- In WP-065's trapped-beam case at its base point (Float64, λ₀/16, Reference mode), J read at t = 300 has a smooth density derivative: the dual agrees with central differences within 10 % from a step of 2⁻⁶ of the density with four times the particles of either species, and from 2⁻⁹ to 2⁻¹² with 2×2 plasma and 1×1 dopant particles per cell.
- The run is the same run later when the pulse's delay and the moving window's start move together, because the plasma is at rest until the pulse reaches it: three steps later, J repeats to 9·10⁻¹⁵, and the window's start alone moves J by at most 6·10⁻⁸. So the delay's slope is J's growth in time, d J/d ln delay = −θ·dJ/dt at the read time (θ = 54), which any run's J(t) gives at no cost: −0.0090 at t = 301, equal to the delay's central difference over ±3 steps to 2·10⁻⁶.
- The delay's dual does not follow J once electrons are trapped (J is zero until t ≈ 195). At t = 300 every configuration's difference at 2⁻⁶ is −0.008 to −0.009, the dual 0.019 to 1.27; they agree only at steps of 2⁻¹⁸ to 2⁻²¹ of the delay.
- The delay is the sum of two large, opposite derivatives: in the carrier phase (+0.76 at 2⁻⁹, 2×2 particles) and in the envelope's position under a fixed carrier (−0.78). The pulse is about one optical cycle long, and at the base point J swings from −27 % to +27 % of its mean as the carrier phase turns, repeating every half cycle. A dual that gets each part within a few per cent gets their −0.01 sum wrong in sign.
- The dopant's particles, whose born electrons make J, set the delay dual's error: its root mean square over t = 240 to 300 is 0.39 with 2×2 plasma and 1×1 dopant particles, 0.37 with four times the plasma's alone, 0.11 with four times the dopant's alone and 0.088 with four times both, against a slope of about −0.01. Over t = 240 to 270 the same four are 0.18, 0.19, 0.12 and 0.093.
- Averaging duals does not recover the trend at affordable cost: over a cloud of 16 delays the mean of duals is −0.21 ± 0.24 (width 2⁻⁶) and 0.09 ± 0.15 (2⁻⁹), against J's regression slope −0.0093 and −0.0096; over 8 distinct carrier phases it is −0.68 ± 0.40 against −0.0096 ± 0.0009 for the phase average's difference.
- At WP-087's 2D best point (λ₀/32, ADK, 2×2 and 1×1 particles) the knobs' duals fare better: focus within the 20 % scatter of its differences at 2⁻⁵ to 2⁻¹³, TOD within 20 % of the differences at 2⁻⁵ and 2⁻⁷, GDD 1.6 times them, and the two wavefront terms, the weakest knobs, against them or of the other sign; below 2⁻¹⁰ every knob but focus is rough.
- More particles do not mend the duals there: up to 8×8 plasma and 4×4 dopant particles per cell, with Tong and Lin's rate, the duals at the best point scatter without settling (focus from −0.010 to 0.104), while the differences at 2⁻⁷ settle once the dopant has 2×2 (focus 0.0587 to 0.0594). At the case's reference point, where the plasma does not inject itself, the duals follow the differences at every count. Tong and Lin's rate gives 6 % more J at the best point and 12 % more at the reference.
- So the delay needs a value-based slope, which J's history gives, and at WP-087's optimum the pulse knobs need differences rather than duals.

| | |
|---|---|
| Work package | WP-104 (`trace/wp/WP-104-long-horizon-gradients.md`); goals A0, A7 |
| Code | `scripts/optim/horizon2d.jl` (`batch`, `report`, `summary`, `pulse`) and `scripts/optim/horizon2d_report.jl` at this pull request's head; the case keywords `phase`, `ppc`, `ion_ppc` and `window_start` and the numerics keyword `particle_shape` in `lib/Wakefields/src/case.jl` and `cases2d.jl`; test T-1370 (`lib/Wakefields/test/cases2d.jl`) |
| Commits | `0a67beab` (ladder), `133bab94` (phase and envelope), `b5c34911` (remedies), `33838685` (time shifts and the species' particle counts apart): the CPU box's request commits on the run branches `runs/wp104-cpu-{a,b,c,d}`, each a child of this branch's commit at its submission, `dirty = false`; batch c's 16 phases span a full cycle, where `remedy_jobs` at this pull request's head spreads them over half a cycle |
| Runs | `wp104-pulse2d-steps` (the checks at 2⁻⁵, 2⁻⁷, 2⁻¹⁰ and 2⁻¹³ of WP-087's 2D best point, request commit `f223d30c`; record `wp-104-long-horizon-gradients/box-wp104-pulse2d-steps/`); `wp104-cpu-a` (116 runs: delay and density, q2, l2, q4, l4), `wp104-cpu-b` (phase and envelope, q2 and q4), `wp104-cpu-c` (the remedies, 16 phases over a full cycle of which 8 are distinct, and 16 cloud points per width, q2), `wp104-cpu-d` (delay and density, q2d and q4p; and six plain q2 runs shifted in time, `kind=symmetry`); records `wp-104-long-horizon-gradients/box-wp104-cpu-{a,b,c,d,d-sym}/`; `wp104-pulse2d-a100` (WP-087's best and reference points over rate laws and particle counts, on an A100), record `wp-104-long-horizon-gradients/wp104-pulse2d-a100/` |
| Input hashes | the SHA-256 of every input in each `manifest.toml` and of every output in each `published.toml` |
| Environment | Julia 1.13.3, KernelAbstractions CPU on AMD EPYC 9655, 16 threads; Float64, Reference mode, Yee, Boris, Tong–Lin law, compensated gather, 16 cells per λ₀, ny = 1; the WP-087 points: Julia 1.13.4, CUDA on an NVIDIA A100 80GB PCIe, 32 cells per λ₀, ny = 2 |
| Data | `horizon2d-steps.png` and `horizon2d-scale.png` with their sidecars `horizon2d-steps.json` (every direction's dual and differences at the last read, the remedy means at every read, the phase swing, the delay dual's error over two windows, the delay's difference against −θ·dJ/dt, the time shifts and the tangents' growth) and `horizon2d-scale.json` (the largest agreeing step at every read time), from `horizon2d.jl summary` |
| Status | measured; not independently reviewed |

## Results

`julia +1.13 --project=scripts scripts/optim/horizon2d.jl summary <out> <batch a> <batch b> <batch c> <batch d> <batch d-sym>` prints this table and the sentences under it. The base point is `TCASE.x0` (duration 6, waist 10, focus 80, delay 54, density 0.072, a₀ 1.9, carrier phase 0); J is the trapped charge over its energy window (all of it born electrons at this point). The configurations: q2 and q4 with the quadratic particle shape and 2×2 plasma and 1×1 dopant particles per cell, or four times both (4×4 and 2×2); l2 and l4 the same with the linear shape; q2d four times the dopant's particles alone (2×2 and 2×2), q4p four times the plasma's alone (4×4 and 1×1). A direction's θ is its scale: 54 for delay, phase and envelope (the phase in units of 1/ω₀, so that delay = envelope + phase), the base value for density. A step 2^-k is relative to θ. "Agrees" means within 0.1 of the dual, relatively, at that step and at every smaller one.

| direction | configuration | dual | difference 2^-6 | difference 2^-9 | agrees from (t = 200, 250, 300) |
|---|---|---|---|---|---|
| delay | l2 | 1.27 | -0.00873 | -0.0519 | 2^-15, 2^-21, 2^-18 |
| delay | l4 | 0.0472 | -0.00791 | -0.0307 | 2^-15, 2^-24, 2^-21 |
| delay | q2 | 0.563 | -0.00782 | -0.0103 | 2^-12, 2^-18, 2^-18 |
| delay | q2d | 0.0189 | -0.00799 | -0.015 | 2^-6, 2^-18, 2^-21 |
| delay | q4 | 0.0371 | -0.00794 | -0.0167 | 2^-6, 2^-18, 2^-21 |
| delay | q4p | 0.46 | -0.0078 | -0.00831 | 2^-12, 2^-18, 2^-18 |
| phase | q2 | 1.49 | 0.438 | 0.756 | 2^-9, 2^-15, 2^-18 |
| phase | q4 | 0.793 | 0.439 | 0.77 | 2^-9, 2^-15, 2^-18 |
| envelope | q2 | -0.927 | -0.452 | -0.783 | 2^-9, 2^-9, 2^-15 |
| envelope | q4 | -0.756 | -0.451 | -0.783 | 2^-9, 2^-9, 2^-9 |
| density | l2 | 0.102 | 0.127 | 0.111 | 2^-6, 2^-6, 2^-9 |
| density | l4 | 0.134 | 0.134 | 0.142 | 2^-6, 2^-6, 2^-6 |
| density | q2 | 0.127 | 0.136 | 0.14 | 2^-6, 2^-6, 2^-12 |
| density | q2d | 0.134 | 0.138 | 0.138 | 2^-6, 2^-6, 2^-6 |
| density | q4 | 0.134 | 0.138 | 0.138 | 2^-6, 2^-6, 2^-6 |
| density | q4p | 0.129 | 0.136 | 0.14 | 2^-6, 2^-6, 2^-6 |

The remedies at t = 300 (d J/d ln delay, ± standard error): the mean of the duals over 8 carrier phases -0.675 ± 0.402 against the phase average's difference at 2^-6 -0.00962 ± 0.000883 and at 2^-9 -0.0108 ± 0.00603; over a cloud of 16 delays at phase 0, the mean of the duals -0.213 ± 0.244 (σ = 2^-6) and 0.0947 ± 0.152 (σ = 2^-9) against J's regression slope -0.00932 and -0.0096.

Over the carrier phase J at t = 300 ranges from -26.8 % to 26.7 % of its mean over 8 phases, and a phase π later gives the same J to 8.66e-15 relatively. This swing is the base point's: the physics breaker's runs at density 0.085, which are not published, gave ±12 %.

Root mean square of the delay's dual minus its difference at 2^-6 over t = 240 to 300: l2 0.783, l4 0.151, q2 0.392, q2d 0.106, q4 0.0882, q4p 0.367; over t = 240 to 270: l2 0.28, l4 0.149, q2 0.183, q2d 0.121, q4 0.0933, q4p 0.193.

The delay's difference at 2^-6 minus −θ·dJ/dt (J's change between reads of the dual run, θ = 54), largest over t = 220 to 300: l2 0.00201, l4 0.00142, q2 0.00187, q2d 0.00173, q4 0.00177, q4p 0.00188.

The whole run 3 steps later (delay and window start moved by 1.0) gives the base run's J at every step from t = 250 to within 8.56e-15 relatively; the window's start alone moved by as much changes J by at most 6.12e-8; the delay alone by as much gives the base run's J that many steps earlier or later to 4.5e-8, so its slope over ±3 steps is −θ·dJ/dt to 1.82e-6 (d J/d ln delay; at t = 301: -0.00901 against -0.00901).

The trapped electrons' u_x tangent (90th percentile) grows from t = 200 to 300 by a factor of 7.68 to 9.77 over every configuration and direction.

![d J/d ln θ at t = 300 against the step, per direction and configuration, with the dual at the right](wp-104-long-horizon-gradients/horizon2d-steps.png)

The differences of the delay and the phase approach their duals only below 2⁻¹⁵; the shaded band in the delay panel is the phase-averaged difference at 2⁻⁶ ± 2 standard errors. The phases of the phase average are shared by the plus and minus runs, so the band is a difference of the phase-averaged J, not an average of noisy differences.

![The largest agreeing step 2^-k against the read time](wp-104-long-horizon-gradients/horizon2d-scale.png)

J is zero, or below 10⁻⁶ of its largest value, until t ≈ 195, so no read time before 200 has an agreeing step. At t = 200 the delay agrees from 2⁻⁶ to 2⁻¹⁵ and the phase from 2⁻⁹; both move to 2⁻¹⁵ to 2⁻²⁴ by t = 250; the envelope stays at 2⁻⁹ with 4×4 particles; the density stays at 2⁻⁶ with four times the particles of either species (q2d, q4p, q4, l4) and moves to 2⁻⁹ to 2⁻¹² from t = 270 with 2×2 (l2 from t = 270, q2 at t = 300).

**Why the delay's two parts cancel.** Until the pulse arrives the plasma is at rest, so moving the pulse's delay and the window's start by the same time gives the same run that much later: batch d's runs reproduce the base run's J three steps later to 9·10⁻¹⁵, and the window's start alone changes J by at most 6·10⁻⁸. The delay alone therefore moves J back along its own history, and its slope is −θ·dJ/dt at the read time; the delay's difference at 2⁻⁶ is −θ·dJ/dt, from J read 10 apart in the dual run, to within 0.002 over t = 220 to 300, and the phase average's and the cloud's value-based slopes (−0.0096 and −0.0093) are the same trend. In the carrier phase and the envelope separately J changes by ±0.8, so a dual that gets each part within a few per cent gets their sum wrong in sign, while J's change in time, which needs no dual, gets it right.

**What sets the dual's error.** The roughness in the carrier phase is the dual following fine structure of J: the difference in the phase moves from 0.76 (2⁻⁹) through 0.71 (2⁻¹²) and 0.94 (2⁻¹⁵) to the dual's 1.49 (from 2⁻¹⁸, q2), and with 4×4 particles it stays between 0.68 and 0.79 over the same steps. The delay dual's error follows the dopant's particles, not the plasma's: q2d's is close to q4's and q4p's close to q2's. J at the base point is born electrons alone, so the error follows the particles that make J; that it comes from their birth times near the field's crests, amplified by trapping, is a hypothesis these runs fit but do not test. Between 2×2 and 4×4 the error falls by about 2 over t = 240 to 270 and by about 4 with the reads at t = 280 to 300. The dual tangent of the trapped electrons' u_x grows 7.7 to 9.8 times from t = 200 to 300 in every direction and configuration, the density's included, so its growth alone does not separate the rough directions from the smooth ones.

## WP-087's 2D optimum

`julia +1.13 --project=scripts scripts/optim/horizon2d.jl pulse <out> <run dir>` prints this table from the checks of `optim-pulse2d-opt-4080` (`pulse2d_opt.jl check ... points=best power=p backend=cpu`, Float64, λ₀/32, ny = 2). The checks run the case as the optimization did, with ADK's rate (the 2D born case's law; only the trapped case moved to Tong and Lin's in WP-101), and J at the best point is the optimization's result to 3·10⁻⁷ relatively (the CPU box against the RTX 4080 SUPER).

dJ/dz at WP-087's 2D best point (J = 0.226), z each knob in units of its scale: the dual and central differences at 2^-p

| knob | dual | 2^-5 | 2^-7 | 2^-10 | 2^-13 |
|---|---|---|---|---|---|
| focus | 0.051 | 0.0577 | 0.049 | 0.0706 | 0.0486 |
| aberration3 | -0.00408 | -0.00124 | -0.00464 | -0.00302 | -0.0278 |
| aberration4 | -0.00116 | 0.000716 | 0.00159 | -0.00279 | -0.00158 |
| gdd | -0.00842 | -0.00524 | -0.00521 | -0.0008 | -0.0309 |
| tod | -0.00608 | -0.0075 | -0.00672 | 0.000213 | -0.0122 |

At 2⁻⁵ and 2⁻⁷ the differences of focus, GDD and TOD agree with each other within 15 %; the dual matches them for focus and TOD and is 1.6 times them for GDD. The two wavefront terms' differences disagree with each other at 2⁻⁵ and 2⁻⁷ and with the dual. At 2⁻¹⁰ and 2⁻¹³ GDD, TOD and the wavefront terms scatter by factors of 3 to 10 and change sign; only focus stays within 45 % of its dual. No step below 2⁻¹³ was run, so where the differences meet the duals is not measured.

## Particle counts and the rate law at WP-087's points

`julia +1.13 --project=scripts scripts/optim/horizon2d.jl pulse <out> scripts/runs/wp104-pulse2d-a100` writes `wp104-pulse2d-a100/pulse-steps.md` (an overview, then one table per case and point) and the figure below. The runs are `pulse2d_opt.jl check` at WP-087's 2D best point and at the case's reference point on a rented NVIDIA A100 80GB PCIe (Float64, λ₀/32, ny = 2, Reference mode, the code at `ffdd85e0`). A case is a rate law, ADK (the case's) or Tong and Lin's barrier-suppressed one, and the plasma's and the dopant's particles per cell. The Tong–Lin cases have the dual and central differences at 2⁻⁷ and 2⁻¹⁰, the ADK cases the dual alone; ADK with 2×2 and 1×1 particles at the best point is the CPU box's check of the section above.

![dJ/dz per knob at the best point (top) and the reference point (bottom): the dual and the differences of every case](wp-104-long-horizon-gradients/wp104-pulse2d-a100/pulse-cases.png)

- **J.** Tong and Lin's rate gives 6 % more J at the best point (0.2397 against 0.2263) and 12 % more at the reference point (0.0279 against 0.0250). With either law, J changes by 3·10⁻⁴ relatively or less from 2×2 and 1×1 particles to 8×8 and 4×4.
- **The reference point.** The duals follow the differences at 2⁻⁷ at every count: focus and aberration4 within 2 %, GDD within 8 %, and the two weakest knobs (aberration3 and TOD, a few per cent of focus's slope) within 34 %. The slopes relative to J differ between the laws by at most 5 % for focus, aberration4 and GDD.
- **The best point.** The differences settle with the dopant's particles: with 2×2 or more, focus's difference at 2⁻⁷ is 0.0587 to 0.0594 and TOD's −0.0064 to −0.0079, and the differences at 2⁻¹⁰ agree with them within 8 % for focus and 33 % for TOD. The duals do not settle with either count: focus's runs from −0.010 to 0.104, GDD's from −0.040 to 0.022 against differences within ±0.0011, and the most particles (8×8 and 4×4) give focus's dual the wrong sign.
- **What differs between the points.** At the best point the plasma injects itself: its electrons above the trapping threshold behind the counted bucket weigh 0.66 to 0.70 (`dark_weight`), some 50 times the born electrons' fast weight in the whole window (0.012), and at the reference point there are none. That this dark current, through its load on the wake, makes the dual follow the chaotic injection rather than J's trend is a hypothesis these runs fit but do not test.

So more particles do not make the dual usable at the optimum, while a difference at 2⁻⁷ with at least 2×2 dopant particles gives consistent slopes for the knobs that matter (focus, TOD). A run with duals at the best point took 91 s with 2×2 and 1×1 particles, 164 s with 4×4 and 2×2 and 428 s with 8×8 and 4×4 on the A100; a plain run 5.4, 14 and 48 s.

## Not shown

- WP-087's 2D optimum below 2⁻¹³ and at points other than its best and the reference, WP-043's wake case past 900 steps (#370), the 3D case and resolutions finer than λ₀/16.
- Whether the dark current is what spoils the dual at WP-087's best point; the ADK cases' differences.
- The ladder in duration, waist and focus at the base point; the driver runs them with `dirs=`.
- More dopant particles than 2×2 per cell, which would show whether the delay dual's error keeps falling with them; other base points than WP-065's (the breaker's runs at density 0.085 are not published).
- The optimizer's paths with a value-based slope for the phase-moving knobs.
- Float32 and ulp-level spreads of the dual, which WP-088's thread measured (#622).

## Data

`scripts/rundata/run-data.sh fetch reports/wp-104-long-horizon-gradients/box-wp104-cpu-a/published.toml` (and `-b`, `-c`, `-d`, `-d-sym`, and `wp104-pulse2d-a100/published.toml`) brings back the runs (`scripts/runs/wp104-cpu-{a,b,c,d,d-sym}/` and `scripts/runs/wp104-pulse2d-a100/`, one JSON per run with J, its born and plasma parts and, for the dual runs, the tangents at every read time); `horizon2d.jl report <out> <batch>` writes one batch's tables and `horizon2d.jl summary <out> <batches...>` rebuilds this report's figures, sidecars and table.
