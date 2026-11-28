# WP-094: the grid, the particles per cell, the element type, the pusher and the particle shape of the trapped-beam case

**Summary.**
- J of WP-065's trapped-beam case at its base point (a₀ = 1.9 budget, 0.072 n_c) converges at second order under refinement with Δy = λ₀/16 at every Δx from λ₀/32 up (observed order 2.09 to 2.22). With Yee and the compensated gather J is below the continuum estimate J∞ = 0.026635 by 12.2 % at λ₀/16, 2.35 % at λ₀/32, 0.99 % at λ₀/48 and 0.55 % at λ₀/64.
- At λ₀/32, 2×2 plasma and 1×1 dopant particles per cell change J by less than 0.01 % against 4×4 plasma or 2×2 dopant particles; 1×1 plasma lowers it by 0.47 %.
- Float32 changes J by 4.1·10⁻⁵ of J at λ₀/32 and 4.7·10⁻⁴ at λ₀/64, and the elasticities by at most 0.013, less than the grid's own error at every resolution.
- M4 with the compensated gather is above J∞ by 3.83 % at λ₀/32 and converges at second order from above; with Δy held at λ₀/8 it does not converge to J∞ (−1.80 % at λ₀/64), and the 3D runs, which hold Δy = Δz = λ₀/8, show the same. Why its leading error has the opposite sign to Yee's is open.
- PENDING pusher sentence (Boris, Vay) with the compensated gather.
- PENDING shape sentence (linear, cubic).
- The waist's elasticity is not converged at λ₀/32 (0.29 against 0.14 at λ₀/96); duration, focus and density are within 0.2 of their finest values there.
- The ionization is ADK without barrier suppression and takes no energy from the field (WP-059, WP-063), so the trapped charge is not a physical prediction.

| | |
|---|---|
| Work package | WP-094 (`trace/wp/WP-094-grid-particle-pusher-review.md`); goals A2, A4, A7, A8 |
| Code | `scripts/resolution/gridppc.jl`, `gridppc3d.jl`, `report.jl`, `report_figures.jl`, `scripts/pushers/born_orbits.jl` at this pull request's head; tests T-1280 to T-1285 (`scripts/resolution/test/resolution.jl`, run by `scripts/optim/test/runtests.jl`) |
| Commits | recorded runs, each `dirty = false` in its manifest: `b950bbd` (2D v2), `bc66046` (3D), `56ac57f` (cg), `1c51505` (pushers, gathers and shapes on the GPU), `db58024` (the same on the CPU box), `8157819` (cubic shape on a cloud CPU); reruns on this branch: `0735790` (test particles), PENDING (box) |
| Runs | `gridppc-v2-5090-v2`, `gridppc-v2-5090-g3`, `gridppc-gpu` (campaign `cg`), `pshape-gpu` (`pusher`, `gather`, `shape`), `pshape1` (CPU box: `gather`, `shape`, `pusher48`), `wp094-pshape-cpu` (`shape`), `wp094-born`, `wp094-cg2` (CPU box: `linear`, `pusher-cg`, `pusher-coarse`); each on branch `runs/<run>`, campaigns of `gridppc.jl campaign`, `gridppc3d.jl campaign` and `born_orbits.jl` |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` under `wp-094-grid-particle-pusher/`, and of every output file in its `published.toml` |
| Environment | Julia 1.13.4 (GPU, cloud CPU) and 1.13.3 (box); Reference mode unless a row says Fast. NVIDIA GeForce RTX 5090, KernelAbstractions CUDA, AMD Ryzen 9 9950X host; AMD EPYC 9655, 16 threads, KernelAbstractions CPU; Intel Xeon Processor @ 2.10GHz (cloud VM), 2 to 4 threads |
| Data | `wp-094-grid-particle-pusher/summary.json` (every run's scalars, from `report.jl summary`), `grid.png` and `pushers.png` with their JSON sidecars |
| Status | measured; PENDING review |

## Setup

The case is WP-065's (`scripts/optim/born2d_case.jl`, `trapped2d_case.jl`): a 14 λ₀ moving window, a pulse at fixed energy per unit length focused into 0.072 n_c behind a 40 c/ω₀ ramp, nitrogen at 1 % of the density ionized (ADK, K shell) in the section x = 108 to 132, and J the kinetic energy of the trapped electrons of the first bucket at t = 300. The point is the base pulse (duration 6, waist 10, focus 80, delay 54) at the budget of a₀ = 1.9. `study_problem` builds the case with what it fixes left open (Δx = λ₀/ppl, Δy = λ₀/(8·ny)); at the case's own settings it is the case to the bit (T-1280, T-1283).

The baseline is Yee, the quadratic shape, the compensated gather (WP-067), Boris, Float64, 2×2 plasma and 1×1 dopant particles per cell, on the diagonal Δy = 2Δx (λ₀/24 is run with Δy = λ₀/16). J∞ is the second-order limit of the baseline from λ₀/64 and /96; every "%" row is J/J∞ − 1 or J against the run it names on the same grid, every "relative" row J/J_ref − 1. The elasticities are d ln J/d ln x from ForwardDiff duals in duration, waist, focus and density (the delay stays fixed, WP-065). The pusher and shape rows use the grids of the pusher study (λ₀/24 with Δy = λ₀/8). The test-particle rows are `born_orbits.jl`: electrons born at rest in the plane wave of the case's pulse (a₀ = 1.9, no plasma, no grid), pushed at each grid's time step, against the exact orbit. The 3D rows are `gridppc3d.jl` in Float32, Δy = Δz = λ₀/8 at every Δx and 2×1×1 plasma particles per cell, against 3D Yee at λ₀/64.

## Results

PENDING figures

From `report.jl table reports/wp-094-grid-particle-pusher/summary.json` (held to the summary by T-1284):

PENDING table

## Corrections to the pages

PENDING

## Not shown

PENDING

## Open

PENDING

## Data

PENDING
