# WP-118: optimizing the experiment's beam metric √Q·E/ΔE over the pulse's shape, 3D

**Summary.**
- L-BFGS-B maximized S = √Q·E/ΔE of the trapped electrons (`beam_quality`, the metric of Backhouse et al., Phys. Rev. Accel. Beams 28, 121301 (2025), in a smooth form) on WP-087's 3D case at a fixed laser energy, over the focus, the balanced spherical mode, the GDD and the TOD.
- With the focus up to 110, as in WP-087, S reaches 0.422 (mean over four carrier phases) against 0.334 at the best of J's optima and 0.065 for the unaberrated pulse. By the published reading that is 0.34 √pC against 0.24. Three starts end within 0.3 % of each other, at GDD 21 to 22 and TOD −62 to −73, past WP-087's chirp box.
- The order holds on finer grids, the value does not: S is 0.41 with Δx refined and 0.47 to 0.48 with Δy and Δz halved, against 0.30 to 0.38 of the dopant's electrons at J's optimum.
- Neither beam is clean. Behind the first bucket S's optimum leaves 0 to 0.23 pC above u_x = 5 (dark charge) on the optimization's grid and 0.5 to 1.7 pC on every finer one, against 0.03 pC counted, at energies up to the beam's own and past it. J's optima leave 0.9 to 2.4 pC.
- With the focus up to 200 and only the dopant's electrons counted, S reaches 0.784 at focus 152, against 0.705 at the best point with the focus up to 140 (both in a box of 160 cells across). With Δy and Δz halved the 0.784 point loses 8 to 13 %. The TOD ends on its lower bound of −90.
- From focus 140 to 170 the plasma injects its own electrons as well, so S of the dopant alone is not the metric of the beam a spectrometer would see there. The box of 128 cells, which the runs with the focus up to 140 used, hides this injection; in boxes of 160 to 224 cells it is there. The optimum with the focus up to 110 has no plasma electron in the first bucket in any box or on any grid run.
- With the focus up to 140 and every electron counted, the plasma injects its own electrons and S reaches 2.30 at the optimization's phase and 1.82 (1.45 to 2.30) in the mean, in a box that is too narrow there; in one of 160 cells the mean is 1.97 (1.44 to 2.40), and with Δy and Δz halved S is 3.98 and 2.33 at two phases against 2.40 and 1.73. No value of it is converged. The plasma's electrons carry 85 to 96 % of the charge. Two starts reach it.
- The gradient fails at the self-injected optimum and at the dopant's optimum near focus 152: central differences disagree with the duals in sign. These points are the best ones found, not optima shown by the gradient.
- With the focus up to 110 or 140 every optimum has it on its upper bound; those of r4 and x1 at 110 also have the spherical mode on its bound of −0.1 waves.

| | |
|---|---|
| Work package | WP-118 (`trace/wp/WP-118-beam-metric-objective.md`); goals A0, A3, A7 |
| Commits | focus to 110: `8d21563b`; focus to 140: `03b7dadc` (start x1, its phases and part of x2) and `5c5c85fc` (the rest of x2, the check, the dopant's metric); focus to 200: `bf2b3210`; all `dirty = false`; the window check `7adfba05`. From `03b7dadc` on the case is the trimmed one of #702 (window 18 λ₀, `wait=36`, `tail=1e-3`); before, `wait=42`, `tail=2e-5` in the untrimmed one |
| Runs | branch `runs/wp118-pulse3d-quality-5090`: `wp118-pulse3d-quality` (`scripts/optim/pulse3d_opt.jl opt ... objective=quality free=focus,z12,gdd,tod gdd=-12:30 tod=-90:30`, starts r1, r4, x1), `-polish` (from r4's optimum in all fourteen parameters, `spectra`, `check`), `-quality-f140` (`focus_hi=140`, `spectra`, `check`), `-dopant-f140` (`objective=quality_born focus_hi=140`), `-J-optima` (WP-087's run with `spectra` of its optima); scripts and logs of the phases of stopped starts, the convergence and the window check in the `logs/` of each. Branch `runs/wp118-pulse3d-focus200-4080`: `wp118-pulse3d-dopant-f200` and `-f200-far` (`objective=quality_born focus_hi=200 rows=160 chunk=2`, one start each), `-f200-after` (plain runs of the checks, with the scripts and logs of the box and focus scans) |
| Input hashes | the inputs are fixed by the commit in each run's `manifest.toml` under `wp-118-beam-metric-3d/`; every file's SHA-256 in its `published.toml` |
| Environment | Julia 1.13.5 on one rented NVIDIA GeForce RTX 5090, Julia 1.13.3 on an NVIDIA GeForce RTX 4080 SUPER for the focus to 200; KernelAbstractions CUDA, Reference mode, Float32, λ₀/16, compensated gather |
| Figures | `wp-118-beam-metric-3d/pulse3d_quality.png` and `focus200/pulse3d_quality.png`, each with its JSON sidecar |
| Review | numerics-reviewer role, model claude-opus-5-6, 2026-12-25, a fresh session: every number recomputed from the spectra or read against the logs, and 27 runs of its own in a wider box and on finer grids, `wp-118-beam-metric-3d/review.md`. Its findings are applied here |
| Status | measured, one run per point, and reviewed; which numbers may be quoted outside the repository, and with which words, is in the review's verdict |

## Results

The runs of this section are in a box of 128 cells across, which is too narrow past a focus of 110 (see "The focus up to 200, in a wider box").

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

S spreads by 20 % over these runs at phase 0 and by 14 % at π/2, without a trend. S of the dopant's electrons falls by 10 to 13 % from λ₀/16 to λ₀/32. These runs are in the box of 128 cells and refine only Δx. With Δy and Δz halved in a box of 160 cells (`box-wp118-review-c`) S is 3.98 at phase 0 and 2.33 at π/2, against 2.40 and 1.73 on the coarser grid, from 3100 macro-electrons or more, and S of the dopant's electrons falls by 13 to 14 %. In 2D the same situation left 60 to 70 macro-electrons, which was not a resolved beam (`wp-118-beam-metric-2d.md`).

## The optimum with the focus up to 110 on finer grids

The review's runs in a box of 160 cells (20 λ₀) across, on an AMD EPYC 9655 (`box-wp118-review-a` and `-b`), S of the dopant's electrons and the dark charge at the phases run:

| grid | phases | S's optimum (r4) | dark charge (pC) | J's optimum (r2), phase 0 | dark charge (pC) |
|---|---|---|---|---|---|
| λ₀/16, Δy = Δz = λ₀/8 | 0, π/4, π/2, 3π/4 | 0.421, 0.422, 0.420, 0.418 | 0.04, 0, 0, 0.23 | 0.329 | 2.3 |
| λ₀/24 | 0, π/2 | 0.408, 0.405 | 0.53, 0.88 | 0.305 | 2.3 |
| λ₀/32 | 0, π/2 | 0.409, 0.406 | 0.60, 1.24 | 0.299 | 2.4 |
| λ₀/16, Δy = Δz = λ₀/16 | 0, π/2 | 0.467, 0.477 | 1.74, 1.71 | 0.379 | 2.0 |

No plasma electron is in the first bucket in these runs, except at J's optimum on the last grid, where S of all electrons is 1.42.

## The focus up to 200, in a wider box

Past a focus of 110 the beam at the antenna outgrows the box of 128 cells across (16 λ₀): a growing part of the budget's energy falls outside the absorbers' interior. `launched_interior` of the runs' records, the share inside:

| shape | 128 cells | 160 (20 λ₀) |
|---|---|---|
| S's optimum (r4), focus 110 | 0.991 | 0.999 |
| the dopant's optimum, focus 140 | 0.960 | 0.994 |
| the same with focus 180 | 0.881 | 0.976 |

`launched_share3` on the CPU at λ₀/16 gives the same four digits for these shapes, and 0.979 and 0.996 for the unaberrated pulse at focus 110. All runs of this section are on an RTX 4080 SUPER at commit `bf2b3210`, with S of the dopant's electrons as the objective (`objective=quality_born`).

**The box.** S of the dopant's electrons, and J of the plasma's own electrons in brackets, at carrier phase 0 (`logs/wp118-box.log`, which has phase π/2 too):

| shape | 128 cells | 160 | 192 | 224 |
|---|---|---|---|---|
| unaberrated, focus 80 | 0.0758 (0) | 0.0775 (0) | 0.0778 (0) | 0.0778 (0) |
| S's optimum (r4), focus 110 | 0.419 (0) | 0.421 (0) | 0.420 (0) | 0.420 (0) |
| the dopant's optimum, focus 140 | 0.694 (0) | 0.696 (12.2) | 0.692 (14.2) | 0.692 (14.3) |
| the same with focus 150 | 0.712 (0) | 0.741 (18.0) | 0.740 (20.7) | 0.739 (21.0) |

- S of the dopant's electrons at 160 cells is within 2 % of its value at 224 at both phases. J of the plasma's electrons at 160 is up to 15 % below.
- At 128 cells no plasma electron is counted at focus 140 and 150, at 160 to 224 cells they dominate the counted charge, and the effective number of macro-electrons falls from 11 700 or more to between 120 and 300. The runs of the table above with the focus at 140 (x1, x2 and the dopant's) are in the box of 128 cells and miss part of the plasma's injection.
- The r4 optimum has 0.04 to 0.06 pC of dark charge at phase 0 from 160 cells on, none at phase π/2, and 0.23 pC at 3π/4 with 160 cells.

**The scan.** With the other parameters of the dopant's optimum held, S of the dopant's electrons at 160 cells is 0.696, 0.741, 0.715, 0.608, 0.459 and 0.151 at focus 140, 150, 160, 170, 180 and 200 (`logs/wp118-probe.log`).

**The optimization**, free in the focus, z12, the GDD and the TOD:

| start | runs | best point (focus, z12, GDD, TOD) | S, dopant only, phase 0 |
|---|---|---|---|
| 150, −0.0413, 22.8, −76.4 | 36 | 151.9, −0.0471, 21.7, −90 (bound) | 0.7726 |
| 165, 0, 20, −50 | 27 | 161.4, 0.0047, 20.3, −50.2 | 0.6654 |

The solver ended neither start. The first was stopped after 17 runs in which S rose by 1e-7, the second by its time limit of 50 minutes. Means over the carrier phases 0, π/4, π/2 and 3π/4 with the range, from `focus200/compare.md`:

![Spectra and the metric over the carrier phase, focus up to 200](wp-118-beam-metric-3d/focus200/pulse3d_quality.png)

| point | S, dopant only | S, all electrons | dark charge (pC) |
|---|---|---|---|
| unaberrated | 0.0662 (0.0525–0.0775) | the same | 0 |
| the dopant's optimum, focus 140 | 0.705 (0.686–0.730) | 1.51 (1.16–1.81) | 2.4 |
| first start, focus 151.9 | 0.784 (0.746–0.819) | 1.71 (1.13–1.99) | 2.2 |
| second start, focus 161.4 | 0.720 (0.665–0.793) | 2.24 (1.88–2.65) | 1.7 |

**Checks at the first start's best point**, phase 0, S of the dopant's electrons against 0.7726: 0.7715 with 224 cells, 0.7728 with twice the plasma particles, 0.789 at λ₀/24 along x. The review ran the finer grids on an AMD EPYC 9655 (`box-wp118-review-c`), at 160 cells: 0.790 at λ₀/32 along x, and with Δy and Δz halved 0.676 at phase 0 and 0.731 at π/2 (0.797 on the coarser grid). There S of all electrons is 3.85 and 2.64, against 1.87 and 1.84, and the dopant's electrons are 1.1 % of the counted charge: how much the plasma injects depends on the transverse grid.

**The gradient there** has the wrong sign. Central differences of plain runs, in the solver's scaled parameters:

| direction | duals | step 2⁻³ | 2⁻⁵ | 2⁻⁷ | 2⁻⁹ |
|---|---|---|---|---|---|
| the gradient's | 0.522 | −0.031 | −0.060 | −0.078 | −0.146 |
| random | −0.308 | 0.059 | 0.095 | 0.102 | 0.129 |

The differences grow as the step shrinks, so they do not give a derivative either. The values themselves vary by 1 to 5 % over steps of 2⁻³. This stopped both line searches. Its cause is not known.

## Gradient and window

- At the reference, central differences of plain runs agree with the duals to 2 % (untrimmed case) and 6 % (trimmed) at both steps.
- At the optimum with the focus at 110 they are 8 to 16 % larger, and the gap does not shrink with the step. WP-087 found a gap of the same size at J's optimum, there with the differences below the duals. Neither is explained.
- At the self-injected optimum the ratios are −3.3 to 0.2. The solver stopped there with a projected gradient of 2.2 and the message "Success", because its line search found nothing better.
- The gradient at the dopant's optimum at focus 140 was not checked.
- The window's front cuts the long pulses' foot. At r4's optimum S is 0.4202 with the front used and 0.4193 to 0.4194 with a window of 18 to 30 λ₀ and an earlier start; at phase π/2 it is 0.4245 against 0.4210 to 0.4215.

## Not shown

- How much charge the self-injected beam has: it grows two- to threefold with the transverse grid refined once, and no other code ran the case.
- J's optima r1, r4 and r5 and the runs of x2 in a box wider than 128 cells.
- Any point refined in all three directions together, or an optimization on a finer transverse grid: the dark charge of S's optimum still grows with it.
- The optimum of S averaged over the carrier phase, a TOD below −90, S of all electrons with the focus past 110 in a box of 160 cells or more, and the wavefront's odd modes, which a start without them never reaches.
- That any S here predicts an experiment's: the ionization is ADK without barrier suppression, the case is far smaller than the experiment, and the metric leaves out the dark charge that a spectrometer would see.
