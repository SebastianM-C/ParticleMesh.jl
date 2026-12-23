# WP-118: optimizing the experiment's beam metric √Q·E/ΔE over the pulse's shape, 3D

**Summary.**
- L-BFGS-B maximized S = √Q·E/ΔE of the trapped electrons (`beam_quality`, the metric of Backhouse et al., Phys. Rev. Accel. Beams 28, 121301 (2025), in a smooth form) on WP-087's 3D case at a fixed laser energy, over the focus, the balanced spherical mode, the GDD and the TOD.
- With the focus up to 110, as in WP-087, S reaches 0.422 (mean over four carrier phases) against 0.334 at the best of J's optima and 0.065 for the unaberrated pulse. By the published reading that is 0.34 √pC against 0.24. Three starts end within 0.3 % of each other, at GDD 21 to 22 and TOD −62 to −73, past WP-087's chirp box.
- This optimum has no dark charge (electrons above u_x = 5 behind the first bucket). J's optima r5 and r2 have 0.9 and 1.7 pC of it, 30 to 70 times the charge in their peak.
- With the focus up to 140 and only the dopant's electrons counted, S reaches 0.705 (0.53 √pC). No plasma electron is counted there at any of the four phases, so this is S of all counted electrons too. Its dark charge is 2.7 pC.
- With the focus up to 140 and every electron counted, the plasma injects its own electrons and S reaches 2.30 at the optimization's phase, 1.82 in the mean. The plasma's electrons carry 85 to 96 % of the charge. Two starts reach it.
- The self-injected beam does not go away with more particles or cells: S is 2.10 with four times the plasma particles and 2.00 at λ₀/32. It depends on the carrier phase (1.45 to 2.30 at x1, 0.76 to 2.28 at x2).
- The gradient fails at the self-injected optimum: central differences disagree with the duals in sign. The point is the best one found, not an optimum of S.
- Every optimum has the focus on its upper bound; those of r4 and x1 at 110 also have the spherical mode on its bound of −0.1 waves.

| | |
|---|---|
| Work package | WP-118 (`trace/wp/WP-118-beam-metric-objective.md`); goals A0, A3, A7 |
| Commits | focus to 110: `8d21563b`; focus to 140: `03b7dadc` (start x1, its phases and part of x2) and `5c5c85fc` (the rest of x2, the check, the dopant's metric), all `dirty = false`; the window check `7adfba05`. From `03b7dadc` on the case is the trimmed one of #702 (window 18 λ₀, `wait=36`, `tail=1e-3`); before, `wait=42`, `tail=2e-5` in the untrimmed one |
| Runs | branch `runs/wp118-pulse3d-quality-5090`: `wp118-pulse3d-quality` (`scripts/optim/pulse3d_opt.jl opt ... objective=quality free=focus,z12,gdd,tod gdd=-12:30 tod=-90:30`, starts r1, r4, x1), `-polish` (from r4's optimum in all fourteen parameters, `spectra`, `check`), `-quality-f140` (`focus_hi=140`, `spectra`, `check`), `-dopant-f140` (`objective=quality_born focus_hi=140`), `-J-optima` (WP-087's run with `spectra` of its optima); scripts and logs of the phases of stopped starts, the convergence and the window check in the `logs/` of each |
| Input hashes | the inputs are fixed by the commit in each run's `manifest.toml` under `wp-118-beam-metric-3d/`; every file's SHA-256 in its `published.toml` |
| Environment | Julia 1.13.5; one rented NVIDIA GeForce RTX 5090, KernelAbstractions CUDA, Reference mode, Float32, λ₀/16, compensated gather |
| Figure | `wp-118-beam-metric-3d/pulse3d_quality.png` with its JSON sidecar |
| Status | measured, one run per point; not independently reviewed, so no number here is to leave the repository before that review |

## Results

![Spectra of the trapped electrons and the metric over the carrier phase](wp-118-beam-metric-3d/pulse3d_quality.png)

Means over the carrier phases 0, π/4, π/2 and 3π/4, with the range (printed by `scripts/optim/pulse3d_quality.jl`):

| point | focus, z12, GDD, TOD | S | S, dopant only | J | E (mₑc²) | ΔE (mₑc²) | S (√pC) | charge in the peak (pC) | dark charge (pC) | fewest macro-electrons |
|---|---|---|---|---|---|---|---|---|---|---|
| unaberrated | 80.0, 0.0, 0.0, 0.0 | 0.0648 (0.0512–0.0761) | 0.0648 (0.0512–0.0761) | 0.0136 (0.00968–0.0175) | 5.45 (5.18–5.77) | 4.16 (3.88–4.39) | 0.0386 (0.0294–0.046) | 0.00114 (0.000778–0.00151) | 0.0 (0.0–0.0) | 1440.0 |
| J's optimum r5 | 110.0, -0.0772, 5.89, 30.0 | 0.319 (0.31–0.323) | 0.319 (0.31–0.323) | 0.597 (0.577–0.616) | 11.3 (11.0–11.6) | 8.35 (8.13–8.49) | 0.217 (0.209–0.225) | 0.0276 (0.0271–0.0282) | 0.9 (0.306–1.36) | 9310.0 |
| J's optimum r2 | 110.0, -0.073, 12.0, -17.9 | 0.334 (0.33–0.339) | 0.334 (0.33–0.339) | 0.592 (0.584–0.601) | 11.6 (11.3–11.8) | 8.09 (8.02–8.14) | 0.244 (0.237–0.253) | 0.0247 (0.0238–0.0253) | 1.72 (1.25–2.11) | 9660.0 |
| S, focus 110 | 110.0, -0.0998, 21.5, -73.1 | 0.422 (0.42–0.423) | 0.422 (0.42–0.423) | 0.494 (0.491–0.497) | 12.6 (12.5–12.6) | 6.12 (6.11–6.14) | 0.339 (0.327–0.35) | 0.0163 (0.0161–0.0166) | 0.0 (0.0–0.0) | 12000.0 |
| S of the dopant, focus 140 | 140.0, -0.0413, 22.8, -76.4 | 0.705 (0.694–0.716) | 0.705 (0.694–0.716) | 0.868 (0.863–0.873) | 13.5 (13.4–13.5) | 4.97 (4.9–5.04) | 0.527 (0.501–0.559) | 0.0281 (0.0276–0.0289) | 2.66 (2.47–2.88) | 12600.0 |
| S, focus 140 (x1) | 140.0, -0.0202, 11.0, -27.7 | 1.82 (1.45–2.3) | 0.474 (0.429–0.52) | 16.8 (11.2–23.6) | 10.0 (7.79–12.0) | 7.14 (6.37–7.79) | 1.57 (0.893–2.06) | 0.655 (0.293–0.947) | 2.61 (2.34–3.0) | 144.0 |
| S, focus 140 (x2) | 140.0, 0.00504, 12.6, -19.2 | 1.56 (0.759–2.28) | 0.478 (0.446–0.51) | 13.6 (5.5–19.8) | 9.19 (8.06–11.2) | 7.32 (5.92–8.82) | 1.12 (0.266–2.17) | 0.624 (0.309–1.01) | 2.37 (1.87–2.88) | 87.6 |

S is in normalized units, with the charge in n_c(c/ω₀)³; S in √pC and the charge in the peak are read off the spectrum as in the paper (`peak_metric`, 0.5 MeV rms, 800 nm). J's optima were found with the focus up to 110 and the GDD up to 12.

The solver's tables are in `wp-118-beam-metric-3d/tables-focus110.md`, `tables-polish.md` and `tables-focus140.md`.
- Freeing the other ten modes at r4's optimum raises S from 0.4206 to 0.4211 at phase 0, with the largest at 0.007 waves.
- Start r2 (S = 0.403) and x2 (0.346) with the focus to 110, x2 with every electron and the start with the dopant's alone were stopped before the solver ended; the table shows the best point each recorded with the focus to 140.
- With the focus at 140, 4 to 5 % of the energy the budget counts falls outside the absorbers' interior, against 1 % at 110.

## Convergence of the self-injected beam

Plain runs at x1's optimum (`logs/converge.log` of `-quality-f140`):

| cells per λ₀ | plasma particles per cell | S, phase 0 | Q | macro-electrons | S, phase π/2 | S, dopant only, phases 0 and π/2 |
|---|---|---|---|---|---|---|
| 16 | 2 | 2.299 | 2.161 | 262 | 1.451 | 0.429, 0.520 |
| 16 | 4 | 1.929 | 2.401 | 587 | 1.348 | 0.432, 0.520 |
| 16 | 8 | 2.101 | 2.111 | 1027 | 1.265 | 0.433, 0.520 |
| 24 | 2 | 1.873 | 2.516 | 454 | 1.373 | 0.397, 0.465 |
| 32 | 2 | 2.002 | 2.638 | 639 | 1.432 | 0.387, 0.451 |

S spreads by 20 % over these runs at phase 0 and by 14 % at π/2, without a trend. S of the dopant's electrons falls by 10 to 13 % from λ₀/16 to λ₀/32. Only Δx was refined, not Δy and Δz. In 2D the same situation left 60 to 70 macro-electrons, which was not a resolved beam (`wp-118-beam-metric-2d.md`).

## Gradient and window

- At the reference, central differences of plain runs agree with the duals to 2 % (untrimmed case) and 6 % (trimmed) at both steps.
- At the optimum with the focus at 110 they are 8 to 16 % larger, and the gap does not shrink with the step. WP-087 found a gap of the same size at J's optimum, there with the differences below the duals. Neither is explained.
- At the self-injected optimum the ratios are −3.3 to 0.2. The solver stopped there with a projected gradient of 2.2 and the message "Success", because its line search found nothing better.
- The gradient at the dopant's optimum was not checked.
- The window's front cuts the long pulses' foot. At r4's optimum S is 0.4202 with the front used and 0.4193 to 0.4194 with a window of 18 to 30 λ₀ and an earlier start; at phase π/2 it is 0.4245 against 0.4210 to 0.4215.

## Not shown

- That the self-injected beam is physical: the transverse grid was not refined, and no other code ran the case.
- The optimum of S averaged over the carrier phase, a focus past 140, and the wavefront's odd modes, which a start without them never reaches.
- That any S here predicts an experiment's: the ionization is ADK without barrier suppression, the case is far smaller than the experiment, and the metric leaves out the dark charge that a spectrometer would see.
