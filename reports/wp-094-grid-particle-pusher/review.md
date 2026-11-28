# Review of WP-094's report

A numerics-reviewer session (model claude-opus-5-5, 2026-11-28) reviewed `reports/wp-094-grid-particle-pusher.md` at `facc018`. Its findings are below as it wrote them, then the answer to each; the line numbers in the findings are those of `facc018`. Its scratch files under `/tmp/numrev/` were in its own session and are not kept.

## Findings

**Numerics review of WP-094 at facc018: changes requested (7 blocking, 3 minor)**

The table and the numbers check out against the raw runs, apart from four prose figures (B7). The blocking findings are about conclusions. The pusher ranking and the M4 fixed-Δy item misread error cancellation, and the elasticity comparisons ignore a measured spread they fall inside. The Float32 extrapolation understates the measured trend. One elasticity column is on a different grid family from its label. Three numbers, or attributions of them, in the reproducibility paragraph are wrong.

Scope: branch `claude/project-thread-65l8rm` at facc018. While I was reviewing, another session merged `main` into this checkout (7baf9ad, efa3fbf, pushed) and left an uncommitted edit to `scripts/resolution/report.jl` (an offdiag source and rows, and the elasticity change in B5). None of that is reviewed here. I changed no file in the repository; my scratch scripts are under /tmp/numrev/.

## What I verified

**Tests.**
- My first run in the shared checkout overlapped that merge (merge at 17:23:04, run 17:23:25 to 17:25:48), so I discarded it.
- I reran on a clean export of facc018 (`git archive` into /tmp/numrev/src, scripts environment instantiated): T-1280 to T-1285 pass, 214 of 214, in 2m02s (JULIA_NUM_THREADS=2).

**Summary and table.**
- `report.jl summary` at facc018, run over `scripts/runs`, rebuilds `summary.json` byte for byte: 523 runs, 12 sources, none left out.
- `report.jl table` on it gives text that occurs verbatim in the report.

**Run records.**
- Every file named in the 8 `published.toml` files hashes correctly (267 files).
- Every committed run manifest is byte-identical to the one in its run directory, each `dirty = false`, at the commits the header names.
- Where the report compares runs across backends or machines, the code was the same: no change in `lib/`, `src/`, the manifests or `gridppc.jl` from 1c51505 to db58024 (CPU against GPU at λ₀/48), or from 8157819 to db58024 (cubic, box against cloud).

**Independent recomputation from the raw JSON** (not summary.json; /tmp/numrev/recompute.py, cg.py, push.py, rough.py):
- J∞ = 0.0266348778. The M4 limit is 0.0266329 and the plain-gather limit 0.0266217.
- Observed orders: 2.217 (λ₀/32, /48, /64), 2.088 (λ₀/48, /64, /96) and 2.012 for M4.
- Every v2 row (Yee and M4; compensated, plain, Galerkin; Δy = λ₀/8) matches.
- So do: Float32 against Float64; both Fast rows; all three particle-per-cell rows; all 24 elasticities; largest Δ elasticity from Float32; all pusher rows with either gather; CPU against GPU (2.2e-15); the shape rows; engine against study; all 7 test-particle rows; both 3D rows.

**Summary bullets, checked against the data.**
- Confirmed: 12.2 / 2.35 / 0.99 / 0.55 %; < 0.01 % and −0.47 %; 4.1e-5, 4.7e-4 and 0.013; +3.83 %; 1.1 points (quadratic unitary at λ₀/16, 7.27 against 6.17); −3.98 / −2.35 / −1.21; 0.52 / 0.06 / −1.40; 0.29 against 0.14.
- The cost and elasticity sentences hold: 163.2 s and 162.7 s; density elasticity 4.585, 5.016 and 4.594.
- Every reproducibility pair the report names repeats to the bit (Float32 and Float64 reruns, v2 against cg, cubic box against cloud including gradients, the two box/cloud-container runs). The pusher-cg-r16x1-vay and pusher-r16x1-boris runs reproduce at 4 and 16 threads, so Reference mode holds across thread counts. Fast against Reference is ≤ 3.6e-15 in Float64 and ≤ 5.3e-6 in Float32, so the two deposition variants agree.

**Supported.** Second-order convergence on the diagonal and J∞ are well supported. Two solvers converge from opposite sides to limits 0.007 % apart, and the Galerkin limit (0.0266337) agrees.

## Blocking

**B1. The pusher conclusions rank pushers by |J − J∞|, which here measures cancellation against the field solver's error, not pusher accuracy.**
- Where: summary bullet 5 (line 8: "Vay doubles Boris's error…", "Quadratic unitary halves it…", "do not make Boris the best choice"); Corrections, last sentence (line 96); Open bullet 3 (line 106).
- The pusher shifts add to the field error: with either gather they agree to within 0.06 points at λ₀/32 and to 1.1 points at λ₀/16.
- Yee's error is negative, so any pusher that raises J looks better. With M4 (+3.83 % at λ₀/32) the same shifts predict:

| pusher | predicted M4 error at λ₀/32 |
|---|---|
| Vay | +2.10 % (closest to J∞) |
| Boris | +3.83 % |
| Higuera–Cary | +3.94 % |
| exact rotation | +4.18 % |
| quadratic unitary | +5.03 % |

- The report makes the same cancellation argument itself for Δy (Open bullet 2).
- The grid-free test particles (`summary.json` "born") do not match the J ranking:
  - Exact rotation is worse than Boris in x error at every grid from λ₀/24 on (0.372 against 0.311 Δx at λ₀/32) and in residual u_y error at every grid (0.0089 against 0.0076 at λ₀/32).
  - Quadratic unitary's u_y error is worse than Boris's at λ₀/16 and /24 (0.0415 against 0.0332; 0.0177 against 0.0158).
  - Higuera–Cary has the smallest x error at λ₀/16 to /32; quadratic unitary has it from λ₀/48 on.
  - The table prints u_y errors only for Boris and Vay; the others' are in the summary only.
- "Vay doubles Boris's error at every grid" is also wrong: the ratios are 1.47, 2.02, 1.69 and 1.72 at λ₀/16, /24, /32 and /48. Vay's exclusion is supported by its test-particle x error (3.7× Boris at λ₀/32), not by J.
- What would settle it: a correction that ranks the pushers by the test particles and cost, not by distance to J∞. Or a cheap check: the five plain pusher-cg jobs with `solver = "m4"` at λ₀/32 (5 CPU-box runs of about 50 s each) should show the ranking flip.

**B2. The M4 fixed-Δy behaviour presented as unexplained is explained by the numbers.**
- Where: summary bullet 4 (line 7: "does not settle on J∞ (−1.80 % at /64 and still falling)"); Open bullet 1 (line 104: "why … its error keeps growing as Δx is refined").
- At fixed Δy no scheme converges to J∞: Yee at Δy = λ₀/8 sits at −0.45 / −0.46 % at λ₀/48 and /64.
- M4 at Δy = λ₀/8 is converging in Δx: the steps shrink from 2.85 to 1.16 points (+2.21, −0.64, −1.80), with observed order 1.57.
- It converges toward a fixed-Δy limit of about −3.3 % (second-order Richardson) to −3.8 % (order 1.57), against Yee's about −0.48 %. Its positive Δx error, which cancelled a negative Δy = λ₀/8 error, vanishes.
- What stays open is narrower: why M4's error at Δy = λ₀/8 is about 7× Yee's and opposite in sign to its Δx error.
- 3D: the trend fits the same transverse error in two directions (about 2 × −2.8 %, plus what is left of the Δx error). But the 3D reference itself is not converged in Δx: 3D Yee against itself at λ₀/64 is non-monotone (+31.25, +3.62, −1.75, −0.92, 0).
- What would settle it: correct both sentences. One cheap run, v2-r96x1-m4-compensated (one GPU job), should give about −2.6 % if the fixed-Δy limit is about −3.3 %.

**B3. The elasticity comparisons are made below the measured spread of the dual derivative.**
- Where: summary bullet 7 (line 10: "within 0.2 of their values at /96"); Open bullet 5 (line 108: "density's moves from 4.56 at /48 to 4.75 at /64"); line 90 ("the pusher moves the elasticities by up to 0.43").
- The cg campaign's rough scans and FD runs (in `summary.json`, "Not shown") show that J is rough at small parameter scales:
  - The rms residual about a quadratic fit over ±1.6 % in density is 2.5e-4 of J at λ₀/32 and 3.1e-4 at λ₀/24.
  - The duals are exact derivatives of that rough J: central FD matches the dual only for h ≤ 2e-5, and at h = 0.0045 it is 6 % higher.
  - At the base point at λ₀/32, the dual density derivative is 1.656. At ±1.6 % density it is 1.745 and 1.724, and the fit slope is 1.754.
  - So the density elasticity is 4.58 by the dual against 4.86 by the fit (at λ₀/24 on r24x1: 4.64 against 5.01). Duration is small (−1.42 against −1.45). Waist and focus have no scan.
- So density-elasticity differences of 0.1 to 0.4 are within this spread: across grids (4.56 to 4.75), across pushers (0.43) and across particles per cell (B4).
- What would settle it: state the spread, from the rough scans, next to the elasticity rows, and correct or remove the comparisons below it. One rough scan in waist and one in focus at λ₀/32 (33 short GPU jobs each, as cg rough) would give their spreads.

**B4. "2×2 plasma and 1×1 dopant particles per cell are converged" is shown for J only.**
- Where: summary bullet 2 (line 5).
- Against the baseline at λ₀/32 (`cg-ppc-r32x2-*-grad`):
  - Dopant 2×2 moves the density elasticity by +0.126 and the focus elasticity by −0.042.
  - Plasma 1×1 moves the duration elasticity by +0.064.
- These are as large as the grid's change in the density elasticity from λ₀/32 to /96 (0.16), and of the order of the B3 spread.
- The case is used for gradient optimization (WP-065), so the standing choice needs either the gradient's sensitivity or the restriction "for J".
- What would settle it: a correction, using data already in `summary.json`.

**B5. Float32: Open bullet 4 (line 107) understates the measured trend.**
- The claim is "at λ₀/128 it may reach the grid's error".
- Float32's relative error is systematic: always negative, and about 100× the Float32 Fast-against-Reference spread.
- It grows with local exponents 2.4 (λ₀/16 to /32), 2.9 (λ₀/32 to /48) and 4.5 (λ₀/48 to /64); the fit from λ₀/32 to /64 gives 3.5.
- Extrapolated with exponent 3.5: 1.9e-3 at λ₀/96 against the grid's 2.4e-3, and 5.3e-3 at λ₀/128, about 4× the grid's error there (about 1.3e-3).
- So it reaches the grid's error near λ₀/96. This limits the standing choice of Float32.
- What would settle it: a correction, or one GPU job, cg-types-r96x6-f32, against cg-grid-r96x6.

**B6. The elasticity rows' λ₀/24 column is on a different grid family from its label and from the Setup.**
- Where: `scripts/resolution/report.jl` line 214, `p == 24 ? 1 : DIAG[p]`, at facc018.
- It reads cg-grid-r24x1-grad (Δy = λ₀/8). Setup (line 28) says the baseline's λ₀/24 is Δy = λ₀/16, and only the pusher and shape rows use λ₀/8.
- The diagonal run cg-grid-r24x2-grad exists, with elasticities −1.440, 0.400, 6.371 and 4.633. The table prints −1.38, 0.472, 6.45 and 4.64.
- Open bullet 5's "0.73 … 0.14" sequence therefore mixes families.
- T-1284 checks only three rows' id mapping, on synthetic data, so this passed.
- What would settle it: use DIAG (the uncommitted working-tree change on the branch does this), and add a T-1284 check that every row's ids have the grid its label or the Setup names.

**B7. Numbers in the prose that do not match the data.**
- Line 90: Higuera–Cary at λ₀/24 is −2.70 % (−2.7049), not −2.71. Exact rotation at λ₀/48 is −0.81 % (−0.8149), not −0.82.
- Line 92: the λ₀/16 Boris pair 0.014831622926885333 / 0.01483162292688527 differs by 36 ulp (4.2e-15 relative), not "a few ulps".
- Line 92: that second run is not "at ddbbc3c". Its manifest (`scripts/runs/wp094-cpu/pshape-cpu/pusher/manifest.toml`) says `dirty = true`.
- Line 92: the box-against-cloud-container pair rests on `scripts/runs/wp094-check/`, which has no manifest and no `published.toml`, so it is not in the record. The bits do match.
- What would settle it: correct the numbers; publish wp094-check or drop it from the sentence.

## Minor

**m1. `summarize()` checks duplicates by J only** (`report.jl` line 89), not the gradient.
- Not reached yet: the only duplicates among the current sources are the nine cubic runs, and I verified that their J and gradients are identical.
- It would matter for a future source that repeats a -grad id.

**m2. No uncertainty is given for J∞ or the observed orders.**
- With J's measured roughness (about 2.5e-4), J∞ carries about ±0.05 % and each three-point order about ±0.3.
- No conclusion rests on a difference that small against J∞: the three limits agree within 0.05 %, and the sub-0.05 % comparisons (cubic, particles per cell) are against runs on the same grid. Second order holds within it.

**m3. The test-particle "rms error of x over Δx" is read at an arbitrary end time (t = 8τ = 48, `born_orbits.jl` line 113).**
- After the pulse, a residual-velocity error makes the x error grow linearly in time, so the absolute level depends on that choice; the PIC runs to t = 300.
- The report draws no conclusion from the absolute level. B1 uses only the ranking, which here agrees with the u_y ranking except for Vay.

## The tests

- T-1280 and T-1283 hold the study's problems to the cases bit for bit, including ionization births (T-1280 asserts births occurred). That is strong evidence for what they claim.
- T-1281 is plumbing (keys reach the numerics, ids are unique).
- T-1282 uses exact band-limited signals, with tolerances tied to the construction.
- T-1284:
  - Its Richardson and order tests are exact on synthetic second-order data, and a wrong exponent would fail.
  - The table-in-report check holds.
  - Row-to-id mapping is tested for only three rows (B6).
  - "Its limits are second-order" means the formula, not the data.
- T-1285:
  - Boris's error ratio window of 3 to 5 per halving separates second order from first (2) and third (8).
  - Two of its exact-orbit checks are true by construction: u_x = u_y²/2, and u_y against A. The x quadrature and the closed-form A(∞) are independent checks.
  - The other four pushers' convergence in `born_orbits.jl` is not tested here.

## What I could not verify

- The "pages" named in Corrections (the Grid and Particle Budget and the Pusher and Particle Shape pages) are not in the repository, so their 3.1 %, 0.026630 and recommendation are unchecked.
- The cubic prototype's code (comp_beta per shape, at 1c51505) I read only in part; its runs I checked only as data.
- Nothing about the commits after facc018.

## Scratch files

- /tmp/numrev/recompute.py: v2 rows, J∞ and orders.
- /tmp/numrev/cg.py: Float32, Fast, particles per cell and elasticities.
- /tmp/numrev/push.py: pushers, shapes, cross-backend and cross-machine comparisons.
- /tmp/numrev/rough.py: dual against FD and against the rough-scan fit.
- /tmp/numrev/test_facc.log: the clean test run.
- /tmp/numrev/summary_facc.json: the rebuilt summary.

## Answers

- **B1.** Corrected. The summary no longer ranks the pushers by J: it says that their shifts add to the field solver's error, and ranks them by the test particles, which exclude Vay by its position error; the Corrections paragraph and the Open bullet on quadratic unitary say the same, and "Vay doubles Boris's error" is gone. The review's check ran on the CPU box (campaign `review`, `runs/wp094-review`): with M4 at λ₀/32 the five pushers give +3.83 (Boris), +3.98 (Higuera–Cary), +2.18 (Vay), +4.21 (exact rotation) and +5.11 % (quadratic unitary) against J∞, against the predicted +3.83, +3.94, +2.10, +4.18 and +5.03 %, so the order turns over as predicted. The table now prints these rows and the test particles' velocity errors for all five pushers.
- **B2.** Corrected. The summary bullet on M4 and the first Open bullet now say that at Δy = λ₀/8 M4 converges in Δx to a limit of its own, and that what is open is why that limit is about 9 times Yee's (about −3.1 % against −0.3 %, the second-order limits from λ₀/64 and /96) and of the other sign to M4's error in Δx. The run the review asked for, v2-r96x1-m4-compensated, gives −2.54 % (predicted about −2.6 %); with it, v2-r96x1-yee-compensated gives −0.39 %. The 3D reference's own non-convergence is in the Open bullet.
- **B3.** Corrected. The table has the rough scans' quadratic fits next to the dual (fit slope, the dual at the scan's centre, rms residual) for the duration and the density at λ₀/24 (Δy = λ₀/8) and /32, and the summary states the spread. The comparisons below it are removed: "within 0.2 of their values at /96", the Open bullet on the density's elasticity from λ₀/48 to /64, and the pushers' 0.43. The waist and focus scans were not run; their spread is an Open bullet.
- **B4.** Corrected. The bullet says "converged for J" and gives the gradient's changes; the table has the largest change of an elasticity per particle setting (0.064 for 1×1 plasma, 0.048 for 4×4, 0.125 for 2×2 dopant).
- **B5.** Corrected. The bullet gives the trend and the measured λ₀/96 value: cg-types-r96x6-f32 against cg-grid-r96x6 is −2.0·10⁻³ (predicted 1.9·10⁻³), against the grid's 2.4·10⁻³ there. That Float32 run is on the CPU box and its Float64 reference on the GPU; the two backends differ by 2·10⁻¹⁵ in Float64, and Float32's difference between them is not measured, but it would have to be hundreds of times the Float32 Fast-against-Reference spread (5·10⁻⁶) to change this. The Open bullet on Float32 is removed, since the run answers it.
- **B6.** Fixed: the elasticity rows read the diagonal grid at every column (λ₀/24 now gives −1.44, 0.40, 6.37 and 4.63), and T-1284 checks that the λ₀/24 column reads r24x2 and not r24x1.
- **B7.** Corrected: −2.70 and −0.81. The sentence on the λ₀/16 Boris pair is removed with the dirty record it cited (that record was already dropped), and the box-against-cloud-container pair is dropped; "Not shown" says that those checks have no record.
- **m1.** Fixed: `summarize` refuses an id met twice with a different J or gradient, and T-1284 checks both.
- **m2.** The summary's first bullet gives the uncertainty (about ±0.05 % on J∞ and ±0.3 on each order).
- **m3.** The Results text says the position error is read at t = 48, after the pulse, and that only its ranking is used.
- **The tests.** T-1285 now checks all five pushers' second-order convergence on the test particles (ratios 3.9 to 4.0 per halving).
