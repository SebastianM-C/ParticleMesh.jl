# Review of WP-095 (field solver dispersion)

Reviewer: a fresh `numerics-reviewer` session (claude-opus-5-5), 2026-11-28, at commit d651c02. Verdict: changes requested, four blocking findings, no rerun asked for. It ran T-1290 to T-1293 (88 of 88 pass) and the whole cross-code suite (no failures), reproduced `results.json` from the run data with `lowdisp.jl collect`, regenerated all 49 namelists byte for byte, read Smilei's `MF_Solver2D_{Yee,Lehe,M4}.cpp` and `ParticleCreator.cpp`, and recomputed Lehe's interior bound on an 801² k-grid.

## Findings and answers

**B1. The WP-081 factor 2.37 is not in WP-081.** WP-081's `comparison.json` gives ParticleMesh with the axis-timed envelope over Smilei as 0.4386 on J_trapped (a factor 2.28); this study's factor is 5.570/2.335 = 2.385, and the remainder is mostly this study's Smilei grid and calibration (J 5.570 against WP-081's 5.373).
Answer: the summary now cites 2.28 and names the other 4.6 % and where it comes from.

**B2. The vacuum agreement's tolerance was read off the data and nothing tested it; the plotted floor was a constant.** Sub-window fits show the centroids' offset decays over time and the run differences move by up to 2·10⁻⁴ at λ₀/16.
Answer: `lowdisp.jl` now computes, for every vacuum run, the velocity difference against the reference and its spread over the two halves of the fit window (`slope_difference`, in `results.json` and the vacuum table). T-1294 asserts that every run lies within 1.5 times that spread of the spectrum-averaged relation, and that the k = ω₀ relation misses Yee at λ₀/16 by more than twice it. The figure draws the spread as bars. The summary states the agreement in those terms, and the offset's decay is described in "What the runs support".

**B3. "to 2·10⁻¹⁵" is wrong.** The CPU reruns differ from the GPU campaign by 1.3 to 5.5·10⁻¹⁵ relative.
Answer: corrected to 6·10⁻¹⁵.

**B4. T-1290 does not tell a Lehe stencil with β_xy and β_yx swapped from the right one.**
Answer: T-1290 now checks that Lehe's corner mode (π/Δx, π/Δy) sits at its x-Nyquist value sin²(πΔt/2Δx) at three time steps, which the swapped pair breaks.

## Checked and supported by the reviewer

The stencils' coefficients against Smilei's source and `m4.jl`; the Lehe instability's start on x column 0 near the transverse edges (onsets t ≈ 87 at 0.93 Δx, t ≈ 46 at 0.95 Δx, from `scalars.txt`), now with the rows on the page; J as `trapped_energy` with Smilei's weight n·cell area/ppc, and its agreement with the original Python summaries to 2.4·10⁻¹⁶; the summary's other numbers; and that M4 with the compensated gather moves J away from the converged value (against a Richardson extrapolation of ParticleMesh's λ₀/96 and λ₀/128 runs the λ₀/32 values become about 0.976 for Yee and 1.037 for M4; the page now names that 0.8 % offset of its reference).

Not reviewed: the figures other than `dispersion.png`, and the M4 run at λ₀/64, which finished after the review.
