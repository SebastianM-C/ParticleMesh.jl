# Review of WP-118's 3D report

Independent review by a fresh session (numerics-reviewer brief, model claude-opus-5-6, 2026-12-24) of `reports/wp-118-beam-metric-3d.md` at `24f585f9` (#705), from the published run data and the logs. Charges are at 800 nm, as in the report.

## Verdict

Draft: the runs on the CPU box (branches `runs/wp118-review-a`, `-b`, `-c`) are pending, and the verdict waits for them.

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

## Rerun on a CPU

r4's optimum at λ₀/16 in a box of 160 cells and phase 0, on 4 threads of an Intel Xeon (2.10 GHz): S = 0.42083516 against 0.42083521 on the RTX 4080 SUPER, a relative difference of 1.2·10⁻⁷. The runs in wider boxes and on finer grids are pending.

## Findings

1. **S compares the first bucket only, and with the electrons behind it the order turns round.** In the report's box of 128 cells, J's optima carry 0.3 to 2.1 pC of dark charge against 0.03 pC counted. With those electrons in the spectrum S is 2.2 to 2.6 (means) at J's four optima and 0.42 at S's own; by the published reading 1.4 to 2.0 √pC against 0.34. The dark charge is a few low-weight samples (30 to 210 macro-electrons), so these are not scores to quote either. They show that "0.42 against 0.33" is a statement about the electrons of the first bucket, not about the beam that leaves the plasma. The report says the metric leaves the dark charge out, but its summary compares the scores without saying it next to them.
2. **"No dark charge" at the optimum with the focus to 110 depends on the box.** From 160 cells on there are 0.04 to 0.06 pC at phase 0, which is 1.5 to 2.3 times all the counted charge (0.026 pC), carried by 4 to 6 macro-electrons. The report gives the pC and not that ratio. In my rerun at 160 cells these are 4 macro-electrons at 2.4 to 2.6 MeV, well below the beam's peak at 6.7 MeV, so an energy cut separates them; with them S falls from 0.421 to 0.397. Only phases 0 and π/2 were run in a wider box.
3. **0.784 is not the score of a beam.** The dopant's electrons are 3.5 to 7.5 % of the counted charge there. All counted electrons give 1.71 (1.13 to 1.99), from 108 to 225 effective macro-electrons. The report says so; outside it the number needs that sentence with it. It is also a value at λ₀/16 whose optimization ended on a wrong-signed gradient with the TOD on its bound, so it is the best point found.
4. **1.8 should not be used.** The arithmetic of the refinement runs is right, but they all sit in the 128-cell box that the report itself shows to be too narrow at focus 140, and they refine only Δx and the particle count. The one transverse refinement of the report, at another shape, took S of all electrons from 0.72 to 3.19. Four phases were run at the coarsest grid only. A spread of 20 % over runs that share one error does not bound that error.
5. **Most of the gain over J's optima was already in WP-087's chirp scan.** J's optima were found with the GDD up to 12. At r5's focus and modes with GDD 20 and TOD −60 WP-087 has 0.33 √pC (0.317 to 0.342, two phases), against 0.34 (0.327 to 0.354) here. So the metric's optimization confirms that scan and adds about 3 %, less than the range over the carrier phase; the 40 % over J's optima is the wider chirp box.
6. **The scores belong to the 0.5 MeV resolution.** The smooth S at r4's optimum is 0.489, 0.472, 0.422 and 0.330 for a resolution of 0.15, 0.25, 0.5 and 1 MeV rms, at J's r2 0.364, 0.357, 0.334 and 0.287, and for the dopant at focus 152 0.96, 0.91, 0.78 and 0.56. The order holds, and the gain is 15 to 34 %. Quote the resolution with the score.
7. **The headline has no resolution check in the report.** 0.422 and 0.334 are at λ₀/16 only; the refinements are at x1 and at focus 152. The runs that check it are pending.

## Not checkable from what is published

- The refinement runs at x1, the box scan and the focus scan are log lines without records or spectra, so their charge above and below the peak, and what the dark electrons' energies are, cannot be read.
- The window check's commit `7adfba05` is on no branch of the repository. Its log is there and matches the report.
- Whether the plasma's own injection is physical: no other code ran the case.

## Small corrections

- "from 12 000 or more" macro-electrons in the box section is 11 700 at focus 150 and phase π/2.
