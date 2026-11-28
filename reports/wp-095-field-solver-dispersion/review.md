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

Not reviewed by the numerics reviewer: the figures other than `dispersion.png`, the M4 run at λ₀/64, which finished after the review, and the breakers' runs below.

## Breakers

Two fresh sessions attacked the branch at 4e94c28 with only the work package and the changed files.

**Mutation breaker.** It planted 46 defects in `lowdisp.jl` and `pm_solver.jl` one at a time; 27 passed every test, nearly all in the path from run outputs to `results.json`, which no test ran. Answer: T-1295 builds a small Smilei run by hand (probe, field dump, tracks) and checks every measure on it; T-1296 recomputes `results.json` from the run data where it is present (it is not in CI, which says so in one line); T-1297 checks `pm_solver.jl`'s numerics against the case's own; T-1290 to T-1293 gained the checks it named (Lehe's limit at the scan's end, the 3D time step, M4's error at Yee's step, `neff`, the window back's floor, the meta files, the summary's numbers). Of the 24 uncaught defects it listed, the 22 that change a result on this data were planted again: 18 now fail in the tests CI runs, and the four that change only `collect_results`'s own arithmetic fail T-1296. It also showed the summary's 2.39 to be 2.385, now 2.36 with the new seeds.

**Physics breaker.** It rederived the relations from Smilei's update formulas (ω to 10⁻¹⁰, the same limits on cells from 1:1 to 8:1), and ran 66 Smilei runs and 5 ParticleMesh runs in Float32. What changed here:
- Lehe's onset follows Yee's Courant limit on every cell shape (3 to 8 % above it) and PML or periodic edges do not remove it: the Lehe bullet and the open item on other edges are rewritten (T-1298).
- The seed spread of J at λ₀/32 is 1.4 % over five seeds, not 0.8 % over three: the two extra seeds per solver are in the table; the solver's 2.5 % stands.
- 2 of 34 vacuum checks lie outside 1.5 half-window spreads, and every M4 run lags its relation by about 0.5·10⁻⁴: stated in the summary, tested in T-1294.
- At Δt = 0.5Δx J does not follow the laser's dispersion (one seed): stated.
- λ₀/96 has Δy = 3Δx, not 2.67Δx; the k = ω₀ shortfall is 6 %, not 10 %; the Smilei/ParticleMesh ratio is against the plain gather (2.12 against the compensated one): corrected.
- Float32 reproduces Float64 to 1.0·10⁻⁶ in all five ParticleMesh cases: in the CPU table.

Its runs are in runs/lowdisp-wp095-reruns, each with its manifest.
