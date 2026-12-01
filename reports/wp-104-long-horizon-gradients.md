# WP-104: where the trapped-beam case's gradient stops following J, and why averaging duals does not mend it

**Summary.**
- In WP-065's trapped-beam case at its base point (Float64, λ₀/16, Reference mode), J read at t = 300 has a smooth density derivative: the dual agrees with central differences within 10 % from a step of 2⁻⁶ of the density with 4×4 plasma particles per cell (quadratic or linear shape), and from 2⁻⁹ to 2⁻¹² with 2×2; at 2⁻⁶ the difference is within 25 % of the dual in all four configurations.
- The delay's derivative turns rough once electrons are trapped (J is zero until t ≈ 195): from t ≈ 250 the dual agrees with the differences only at steps of 2⁻¹⁸ to 2⁻²¹ of the delay (4·10⁻⁶ to 3·10⁻⁵ of an optical period); at 2⁻⁶ every configuration's difference is −0.008 to −0.009 in d J/d ln delay while the dual ranges from 0.037 to 1.27. Four times the particles and the linear shape do not change this.
- Splitting the delay into the laser's carrier phase and its envelope locates the roughness in the carrier phase: the phase's dual agrees only at 2⁻¹⁸ (about 2·10⁻⁴ rad), while the envelope's agrees from 2⁻⁹ with 4×4 particles (from 2⁻¹⁵ with 2×2).
- Averaging 16 duals does not give the trend. Over a cloud of 16 delays at phase 0 the mean of duals is −0.21 ± 0.24 (cloud width 2⁻⁶) and 0.09 ± 0.15 (2⁻⁹) against J's regression slope −0.0093 and −0.0096: within one standard error, but a standard error 16 to 26 times the slope. Over 16 carrier phases the mean of the delay's duals is −0.675 ± 0.275 against −0.0096 ± 0.0006 for the phase-averaged difference at 2⁻⁶, 2.4 standard errors apart. Values at large steps, or a regression over values, give the trend with 16 runs; a mean of duals would need about ten thousand duals for its standard error to come down to the slope itself.
- So for the delay, and presumably for every knob that moves the carrier phase under the envelope (focus through the Gouy phase, GDD and TOD, wavefront terms; not yet checked), the optimizer needs a slope from values at steps of 2⁻⁶ or larger, not the dual; knobs that do not (density) keep the dual.

| | |
|---|---|
| Work package | WP-104 (`trace/wp/WP-104-long-horizon-gradients.md`); goals A0, A7 |
| Code | `scripts/optim/horizon2d.jl` (`batch`, `report`, `summary`) and `scripts/optim/horizon2d_report.jl` at this pull request's head; the case keywords `phase`, `ppc`, `dopant_ppc` and `particle_shape` in `lib/Wakefields/src/case.jl` and `cases2d.jl`; test T-1370 (`lib/Wakefields/test/cases2d.jl`) |
| Commits | `0a67beab` (ladder), `133bab94` (phase and envelope), `b5c34911` (remedies): the CPU box's request commits on this branch, each `dirty = false` |
| Runs | `wp104-cpu-a` (116 runs: delay and density, q2, l2, q4, l4), `wp104-cpu-b` (phase and envelope, q2 and q4), `wp104-cpu-c` (the remedies, K = 16, q2); records `wp-104-long-horizon-gradients/box-wp104-cpu-{a,b,c}/` |
| Input hashes | the SHA-256 of every input in each `manifest.toml` and of every output in each `published.toml` |
| Environment | Julia 1.13.3, KernelAbstractions CPU on AMD EPYC 9655, 16 threads; Float64, Reference mode, Yee, Boris, Tong–Lin law, compensated gather, 16 cells per λ₀, ny = 1 |
| Data | `horizon2d-steps.png` and `horizon2d-scale.png` with their sidecars `horizon2d-steps.json` and `horizon2d-scale.json` (every direction's dual, differences and largest agreeing step at every read time, and the remedy means), from `horizon2d.jl summary` |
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

The remedies at t = 300, K = 16 (d J/d ln delay, ± standard error): the mean of the duals over the carrier phases -0.675 ± 0.275 against the phase average's difference at 2^-6 -0.00962 ± 0.000604 and at 2^-9 -0.0108 ± 0.00412; over a cloud of delays at phase 0, the mean of the duals -0.213 ± 0.244 (σ = 2^-6) and 0.0947 ± 0.152 (σ = 2^-9) against J's regression slope -0.00932 and -0.0096.

![d J/d ln θ at t = 300 against the step, per direction and configuration, with the dual at the right](wp-104-long-horizon-gradients/horizon2d-steps.png)

The differences of the delay and the phase approach their duals only below 2⁻¹⁵; the shaded band in the delay panel is the phase-averaged difference at 2⁻⁶ ± 2 standard errors. The phases of the phase average are shared by the plus and minus runs, so the band is a difference of the phase-averaged J, not an average of noisy differences.

![The largest agreeing step 2^-k against the read time](wp-104-long-horizon-gradients/horizon2d-scale.png)

J is zero until t ≈ 195 (no read time before 200 is shown, except t = 170 with 4×4 particles, where J is 8·10⁻¹⁷). At t = 200 the delay agrees from 2⁻⁶ to 2⁻¹⁵ and the phase from 2⁻⁹; both move to 2⁻¹⁵ to 2⁻²⁴ by t = 250; the envelope stays at 2⁻⁹ with 4×4 particles; the density stays at 2⁻⁶ with 4×4 particles and moves to 2⁻⁹ to 2⁻¹² from t = 270 with 2×2 (l2 from t = 270, q2 at t = 300).

An interpretation, not tested here: the duals of the delay are large and of either sign while the slope over any step from 2⁻¹⁵ up is small and negative, so J along the carrier phase behaves like a sawtooth whose steep segments are narrower than 2⁻¹⁵ of the delay. A dual sees only the slope of the segment it sits on; a mean of duals reaches the trend only as fast as the segments' slopes, a hundred times the trend, average out, and not at all if the steep parts are jumps, while values see the jumps and the segments alike. That born electrons' sub-cycle release time, amplified by trapping, makes the steep segments is a hypothesis; the dual tangent of the trapped electrons' u_x grows about tenfold from t = 200 to 300 in every direction (the rates in the sidecars), so its growth alone does not separate the rough directions from the smooth ones.

## Not shown

- WP-043's wake case past 900 steps (#370), the 3D case and resolutions finer than λ₀/16.
- The ladder in duration, waist and focus at the base point; the driver runs them with `dirs=`.
- The optimizer's paths with a value-based slope for the phase-moving knobs.
- Float32 and ulp-level spreads of the dual, which WP-088's thread measured (#622).

## Data

`scripts/rundata/run-data.sh fetch reports/wp-104-long-horizon-gradients/box-wp104-cpu-a/published.toml` (and `-b`, `-c`) brings back the runs (`scripts/runs/wp104-cpu-{a,b,c}/`, one JSON per run with J, its born and plasma parts and, for the dual runs, the tangents at every read time); `horizon2d.jl report <out> <batch>` writes one batch's tables and `horizon2d.jl summary <out> <batches...>` rebuilds this report's figures, sidecars and table.
