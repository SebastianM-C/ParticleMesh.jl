# Review of WP-118's 3D report

Independent review by a fresh session (numerics-reviewer brief, model claude-opus-5-6, 2026-12-25) of `reports/wp-118-beam-metric-3d.md` at `24f585f9` (#705), from the published run data and the logs. Charges are at 800 nm, as in the report.

## Verdict

The report's arithmetic is right: every score reproduces from the raw spectra, and 0.42083516 comes back on two CPUs against 0.42083521 on the GPU. The scores are not converged in the transverse grid, and one claim, a beam without dark charge, is wrong.

| claim | holds | may be quoted outside |
|---|---|---|
| optimizing S instead of J raises S of the dopant's electrons at a focus up to 110 | yes, by 23 to 37 % on four grids (phase 0) | yes, as that range, with "the dopant's electrons in the first bucket, at 0.5 MeV rms resolution, dark charge left out" |
| S = 0.42 there | on the optimization's grid only; 0.40 to 0.48 over the grids run | only as that range |
| no dark charge there | no: 0.5 to 1.7 pC on every finer grid, against 0.03 pC counted | no |
| S = 0.784 of the dopant's electrons at focus 152 | on the optimization's grid only; 8 to 13 % lower with a finer transverse grid | no: the dopant's electrons are 1 to 8 % of the counted charge, so no spectrometer would measure it |
| S = 1.8 of the self-injected beam | no: 2.0 in a wide enough box, 2.3 and 4.0 on a finer transverse grid | no |

**Runs still needed** before any single value of S is quoted: r4's optimum and J's r2 with Δx, Δy and Δz refined together, at four carrier phases, until S and the dark charge stop changing (λ₀/24 in x with λ₀/16 across, then λ₀/24 in all three); the optimization of S repeated on a transverse grid of λ₀/16; and one of these points in another code.

## What was checked

- All 817 files named in the eight `published.toml` hash as listed, and each committed manifest is the run's own, `dirty = false`.
- S was recomputed from the recorded spectra (bins of 0.2 mₑc²) with a separate program: the spectrum smoothed by 0.5 MeV rms, Q its sum, E its q²-weighted mean, ΔE from Q²/∫q². All 72 plain runs at several carrier phases agree with their records to 0.9 % at worst (the bins' width), and every mean in the two `compare.md` to 0.2 %. The published reading (peak, full width at half maximum, charge inside) agrees to 2 %, the unit 0.5761 pC to four digits.
- The best point of every optimization, the central differences of both checks, the 37 runs of `-f200-after` against their log, and every number of the tables and lists in the report, against the records or the logs. In the logs S = √Q·E/ΔE holds in every line that prints all four (59 lines).
- The paper cited for the metric exists as cited (doi:10.1103/9gjq-htzn).

## Numbers

| number in the report | recomputed | holds |
|---|---|---|
| S at the optimum with the focus to 110: 0.422 (0.420–0.423) | 0.4216 (0.4195–0.4234) | yes; r1, r4 and x1 give 0.4213 to 0.4219 as means |
| S at J's best optimum r2: 0.334 (0.330–0.339) | 0.3336; r1, r4, r5: 0.318, 0.310, 0.319 | yes |
| S unaberrated: 0.065 (0.051–0.076) | 0.0647 | yes |
| 0.34 against 0.24 √pC | 0.341 against 0.244 | yes |
| S of the dopant at focus 152: 0.784 (0.746–0.819) | 0.7833 (0.7457–0.8188) | yes, as the score of the dopant's electrons alone |
| S of the dopant at focus 140: 0.705 | 0.7047 (128 cells), 0.7052 (160 cells) | yes, the same |
| S of all electrons at x1: 1.82 (1.45–2.30) | 1.819 (1.451–2.301) | as arithmetic only, see 4 |
| the finer runs at x1: 2.10, 2.00, spread 20 % and 14 % | log: 2.101, 2.002, 20 %, 14 % | as arithmetic only, see 4 |

## Reruns on a CPU

Twenty-seven plain runs at the report's points (`box-wp118-review-a`, `-b` and `-c`, each `manifest.toml` and `published.toml`; AMD EPYC 9655, 16 threads, Float32, Reference mode, the code of `24f585f9`), all in a box of 160 cells of λ₀/8 (20 λ₀) across, 2 plasma particles per cell. "Dark" is the charge above u_x = 5 behind the first bucket. "Transverse λ₀/16" halves Δy and Δz.

r4's optimum, S with the focus to 110 (no plasma electron in the first bucket in any run, so S is the dopant's):

| grid | phase | S | S (√pC) | counted charge (pC) | dark charge (pC) | dark macro-electrons | dark above 4 MeV (pC) | highest dark energy (MeV) |
|---|---|---|---|---|---|---|---|---|
| λ₀/16 | 0 | 0.4208 | 0.33 | 0.026 | 0.04 | 4 | 0 | 2.6 |
| λ₀/16 | π/4 | 0.4223 | 0.35 | 0.026 | 0 | 0 | 0 | |
| λ₀/16 | π/2 | 0.4198 | 0.35 | 0.027 | 0 | 0 | 0 | |
| λ₀/16 | 3π/4 | 0.4177 | 0.33 | 0.026 | 0.23 | 23 | 0.12 | 5.1 |
| λ₀/24 | 0 | 0.4081 | 0.34 | 0.028 | 0.53 | 79 | 0.29 | 5.2 |
| λ₀/24 | π/2 | 0.4048 | 0.34 | 0.029 | 0.88 | 131 | 0.68 | 6.9 |
| λ₀/32 | 0 | 0.4090 | 0.34 | 0.029 | 0.60 | 119 | 0.32 | 5.7 |
| λ₀/32 | π/2 | 0.4061 | 0.34 | 0.029 | 1.24 | 246 | 0.95 | 7.2 |
| λ₀/16, transverse λ₀/16 | 0 | 0.4668 | 0.34 | 0.025 | 1.74 | 691 | 1.28 | 8.4 |
| λ₀/16, transverse λ₀/16 | π/2 | 0.4771 | 0.38 | 0.025 | 1.71 | 680 | 1.05 | 8.2 |

At phase 0 on the first grid the same code on 4 threads of an Intel Xeon (2.10 GHz) and on the EPYC gives 0.42083516, and the RTX 4080 SUPER 0.42083521.

The other shapes, all electrons counted unless named:

| shape | grid | phases | S | S, dopant only | dark charge (pC) | fewest effective macro-electrons |
|---|---|---|---|---|---|---|
| J's optimum r2 | λ₀/16 | four | 0.333 (0.329–0.339) | the same | 1.4–2.3 | 9800 |
| J's optimum r2 | λ₀/24 | 0 | 0.305 | the same | 2.3 | 23 100 |
| J's optimum r2 | λ₀/32 | 0 | 0.299 | the same | 2.4 | 38 900 |
| J's optimum r2 | λ₀/16, transverse λ₀/16 | 0 | 1.416 | 0.379 | 2.0 | 489 |
| x1 | λ₀/16 | four | 1.97 (1.44–2.40) | 0.477 (0.413–0.541) | 1.7–2.3 | 256 |
| dopant's optimum, focus 152 | λ₀/16 | 0 | 1.869 | 0.7726 | 2.1 | 225 |
| dopant's optimum, focus 152 | λ₀/32 | 0 | 1.800 | 0.7896 | 2.3 | 585 |
| dopant's optimum, focus 152 | λ₀/16, transverse λ₀/16 | 0, π/2 | 3.854, 2.641 | 0.676, 0.731 | 0.7, 1.1 | 2460 |
| x1 | λ₀/16, transverse λ₀/16 | 0, π/2 | 3.979, 2.329 | 0.358, 0.463 | 0.9, 0.5 | 3130 |

## Findings

1. **The order of the two optima holds for the dopant's electrons, on every grid.** At phase 0 S's optimum scores 28 % above J's best at λ₀/16, 34 % at λ₀/24, 37 % at λ₀/32 and 23 % with the finer transverse grid.
2. **The value 0.42 is not converged.** It falls by 3 % with Δx refined and rises by 11 to 14 % with Δy and Δz halved; the report refines neither at this point. A value of 0.4 to 0.5 is what these runs support. The two directions were not refined together, and the optimization itself ran on the coarsest grid only.
3. **"This optimum has no dark charge" is wrong.** It holds in the box of 128 cells at λ₀/16. In the box of 160 cells there are 0.23 pC at phase 3π/4, a phase the report did not run there, and every finer grid gives 0.5 to 1.7 pC, 19 to 69 times the counted charge, carried by 79 to 691 macro-electrons. Its energies reach past the beam's peak at 6.5 to 7.1 MeV, so an energy cut does not separate it. The amount still grows with the transverse grid.
4. **S scores the first bucket only.** With the dark electrons in the spectrum S at S's optimum is 1.4 to 2.4 on the finer grids and 1.9 to 3.8 at J's best in the box of 160 cells. These are not scores to quote. They show that "0.42 against 0.33" is a statement about the dopant's electrons in the first bucket, not about the beam that leaves the plasma. On the finer transverse grid the plasma also injects into the first bucket at J's optimum, so there the metric as defined, over all counted electrons, puts J's optimum first (1.42 against 0.47).
5. **0.784 is not the score of a beam.** The dopant's electrons are 3.5 to 7.5 % of the counted charge there. All counted electrons give 1.71 (1.13 to 1.99), from 108 to 225 effective macro-electrons. The report says so; outside it the number needs that sentence with it. The optimization ended on a wrong-signed gradient with the TOD on its bound, so it is the best point found. With Δy and Δz halved it falls from 0.773 to 0.676 at phase 0 and from 0.797 to 0.731 at π/2, while S of all electrons rises to 3.85 and 2.64 and the dopant's share of the counted charge falls to 1.1 %. Its lead over the optimum with the focus to 110 shrinks from factors of 1.84 and 1.90 at the two phases to 1.45 and 1.53. Δx refined to λ₀/32 raises it by 2 %.
6. **1.8 should not be used.** The arithmetic of the report's refinement runs is right, but they all sit in the box of 128 cells, too narrow at focus 140, and refine only Δx and the particle count. In the box of 160 cells the mean is 1.97 (1.44 to 2.40). With Δy and Δz halved S goes from 2.40 to 3.98 at phase 0 and from 1.73 to 2.33 at π/2, and the counted charge from 1.5 to 1.8 pC to about 4 pC. The self-injection itself stays, with eight to eleven times the effective macro-electrons, so it is not particle noise; its amount is set by the transverse grid.
7. **Most of the gain over J's optima was already in WP-087's chirp scan.** J's optima were found with the GDD up to 12. At r5's focus and modes with GDD 20 and TOD −60 WP-087 has 0.33 √pC (0.317 to 0.342, two phases), against 0.34 (0.327 to 0.354) here. So the metric's optimization confirms that scan and adds about 3 %, less than the range over the carrier phase; the 40 % over J's optima is the wider chirp box.
8. **The scores belong to the 0.5 MeV resolution.** The smooth S at r4's optimum is 0.489, 0.472, 0.422 and 0.330 for a resolution of 0.15, 0.25, 0.5 and 1 MeV rms, at J's r2 0.364, 0.357, 0.334 and 0.287, and for the dopant at focus 152 0.96, 0.91, 0.78 and 0.56. The order holds, and the gain is 15 to 34 %. Quote the resolution with the score.

## Not checkable from what is published

- The refinement runs at x1, the box scan and the focus scan are log lines without records or spectra, so their charge above and below the peak, and what the dark electrons' energies are, cannot be read.
- The window check's commit `7adfba05` is on no branch of the repository. Its log is there and matches the report.
- Whether the plasma's own injection is physical: no other code ran the case.

## Small corrections

- "from 12 000 or more" macro-electrons in the box section is 11 700 at focus 150 and phase π/2.
