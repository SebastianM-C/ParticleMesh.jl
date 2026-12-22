# WP-118: optimizing the experiment's beam metric √Q·E/ΔE over the pulse's shape, 2D

**Summary.**
- L-BFGS-B maximized S = √Q·E/ΔE of the trapped electrons (`beam_quality`), the metric of Backhouse et al. (Phys. Rev. Accel. Beams 28, 121301 (2025)) in a smooth form, over WP-087's five pulse parameters at λ₀/32 and a fixed laser energy. Five random starts and one from WP-087's optimum of J ran.
- The best is the one from J's optimum: S = 0.425 at (focus, P₃, P₄, GDD, TOD) = (110, −0.039, −0.204, 12, −30), against 0.369 at J's optimum and 0.073 for the unaberrated pulse. The random starts end at 0.266 to 0.369.
- Averaged over four carrier phases, with the dopant's electrons only, S is 0.388 against 0.345 at J's optimum, 13 % more. At the carrier phase of the optimization ΔE falls from 6.05 to 4.77 mₑc² and the charge by 19 %, at the same energy (20.5 and 20.7 mₑc²); J falls by 17 %.
- At two of the four phases the plasma injects its own electrons at this optimum, which it does not at the phase of the optimization or at any other optimum. About 60 to 70 effective macro-particles then carry the beam, so S with them (1.08 and 0.73) is not a resolved number.
- The light does not move upstream, as the experiment's does. The vacuum beam's brightest point goes from x = 131 at J's optimum to 146, past the dopant's end at 132; starts r3 and r4 trade the focus (74 and 76) for P₄ on its bound and keep the brightest point at 129 and 131.
- The best optimum lies on three bounds: focus, GDD and TOD. S still rises towards a larger focus and GDD there.
- S has a jump of 1.3·10⁻⁴ of its value at the best optimum, so the solver stops at an edge and central differences at small steps measure the jump ("Gradient").

| | |
|---|---|
| Work package | WP-118 (`trace/wp/WP-118-beam-metric-objective.md`); goals A0, A3, A7 |
| Commits | r3 and r4 at `3015b325`, the other starts at `7c7a27a5`, the carrier phases at `d30f3241`, all `dirty = false`; `spectrum_quality` differs between the first and the others only in refusing bad input |
| Runs | branch `runs/wp118-pulse2d-quality-5090`: `optim-pulse2d-quality-{x1,r1,r2,r5}-5090`, `optim-pulse2d-quality-r3r4` (`scripts/optim/pulse2d_opt.jl opt ... backend=cuda float=64 objective=quality`, x1 with `from=` J's optimum); branch `runs/wp118-pulse2d-phases-cpu`: `optim-pulse2d-quality-phases-cpu` (`scripts/optim/pulse2d_quality.jl phases`, all eight points in one call) |
| Input hashes | the inputs are fixed by the commit in each run's `manifest.toml` under `wp-118-beam-metric-2d/` |
| Environment | Julia 1.13.5; one rented NVIDIA GeForce RTX 5090, AMD EPYC 7V13 host, KernelAbstractions CUDA, Reference mode, Float64, compensated gather; the carrier phases and the check at 2⁻¹⁰ on 4 cores of a cloud CPU (for the phases an Intel Xeon, 2.10 GHz). The same 32 runs on the RTX 5090 (`optim-pulse2d-quality-phases` on the first branch, whose manifest names only the last of its points) give the same S to 3·10⁻¹² of its value |
| Figure | `wp-118-beam-metric-2d/pulse2d_quality.png` with its JSON sidecar |
| Status | measured, one run per point; not independently reviewed, so no number here is to leave the repository before that review |

## Setup

The case, the box and the random starts are WP-087's (`reports/wp-087-pulse-shape-study.md`, "Setup"), with the focus's bound at 110: at 140 the plasma injects a few heavy macro-particles that the optimizer would climb on. The optimization runs at carrier phase 0. S is in normalized units, with the charge in n_c·(c/ω₀)². The spectrum has a resolution of 0.5 MeV rms.

r1, r5 and x1 were stopped before the solver ended: r1 and r5 once S had gained less than 5·10⁻⁴ of its value over 15 points, x1 by hand, on a flat S. Their results are the solver's replay of the recorded points with fewer iterations (`maxiters` 12, 15 and 10 in the manifests).

## Results

![The metric along each start, against J, and against where the light is focused](wp-118-beam-metric-2d/pulse2d_quality.png)

From `wp-118-beam-metric-2d/tables.md` (printed by `pulse2d_quality.jl report`); x is (focus, P₃, P₄, GDD, TOD), j-r1 is J's optimum, s-⟨start⟩ the optima above:

| start | start x | optimum x | S | J | charge | E (mₑc²) | ΔE (mₑc²) | macro-electrons | brightest at x | on bounds | solver, iterations | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 77.7, -0.0366, -0.0597, 2.81, 8.85 | 81.34, -0.01375, -0.2995, 8.987, 12.07 | 0.2688 | 0.1492 | 0.007705 | 20.21 | 6.599 | 11800.0 | 135.8 | none | MaxIters after 12 | 39 |
| r2 | 72.2, 0.162, 0.0393, 5.35, 15.6 | 78.81, 0.1097, -0.3, 5.179, 30.0 | 0.277 | 0.14 | 0.007455 | 19.47 | 6.069 | 11800.0 | 134.3 | aberration4=lo, tod=hi | Success after 18 | 36 |
| r3 | 96.9, -0.0441, 0.216, 5.45, 15.0 | 74.49, 0.04862, -0.3, 10.9, -30.0 | 0.3582 | 0.1745 | 0.008883 | 20.86 | 5.488 | 10400.0 | 129.2 | aberration4=lo, tod=lo | MaxIters after 25 | 66 |
| r4 | 75.7, -0.123, 0.0208, -1.5, -20.5 | 76.34, 0.03581, -0.3, 11.31, -30.0 | 0.3685 | 0.1748 | 0.008893 | 20.83 | 5.329 | 10500.0 | 131.1 | aberration4=lo, tod=lo | MaxIters after 25 | 103 |
| r5 | 80.5, -0.079, 0.0912, -0.523, 1.33 | 84.67, 0.1338, -0.2719, 9.333, 10.24 | 0.2663 | 0.144 | 0.00744 | 20.15 | 6.526 | 11800.0 | 135.2 | none | MaxIters after 15 | 39 |
| x1 | 110.0, -0.00581, -0.118, 10.5, -30.0 | 110.0, -0.03918, -0.2037, 12.0, -30.0 | 0.4247 | 0.188 | 0.009563 | 20.72 | 4.771 | 10600.0 | 146.2 | focus=hi, gdd=hi, tod=lo | Success after 8 | 39 |

| point | x | S, mean over the carrier phases (range) | J | charge | E (mₑc²) | ΔE (mₑc²) | S of the dopant's electrons | fewest macro-electrons |
|---|---|---|---|---|---|---|---|---|
| j-r1 | 110.0, -0.005805, -0.1185, 10.48, -30.0 | 0.345 (0.315 to 0.375) | 0.215 (0.204 to 0.226) | 0.0113 (0.0107 to 0.0118) | 20.2 (19.7 to 20.6) | 6.24 (5.76 to 6.77) | 0.345 (0.315 to 0.375) | 10300.0 |
| reference | 80.0, 0.0, 0.0, 0.0, 0.0 | 0.0827 (0.0734 to 0.0916) | 0.0302 (0.025 to 0.0354) | 0.00237 (0.00197 to 0.00277) | 13.6 (13.2 to 14.0) | 8.01 (7.57 to 8.35) | 0.0827 (0.0734 to 0.0916) | 4160.0 |
| s-r1 | 81.34, -0.01375, -0.2995, 8.987, 12.07 | 0.32 (0.269 to 0.36) | 0.162 (0.149 to 0.175) | 0.00844 (0.0077 to 0.00916) | 20.2 (19.7 to 20.8) | 5.85 (5.37 to 6.6) | 0.32 (0.269 to 0.36) | 10100.0 |
| s-r2 | 78.81, 0.1097, -0.3, 5.179, 30.0 | 0.287 (0.248 to 0.319) | 0.148 (0.139 to 0.158) | 0.00786 (0.00731 to 0.00834) | 20.1 (19.5 to 20.5) | 6.22 (5.68 to 7.01) | 0.287 (0.248 to 0.319) | 9610.0 |
| s-r3 | 74.49, 0.04862, -0.3, 10.9, -30.0 | 0.347 (0.297 to 0.39) | 0.17 (0.16 to 0.18) | 0.00871 (0.00812 to 0.00932) | 20.4 (19.8 to 20.9) | 5.52 (5.01 to 6.23) | 0.347 (0.297 to 0.39) | 10400.0 |
| s-r4 | 76.34, 0.03581, -0.3, 11.31, -30.0 | 0.356 (0.303 to 0.401) | 0.17 (0.161 to 0.18) | 0.00871 (0.00813 to 0.00931) | 20.3 (19.8 to 20.8) | 5.38 (4.86 to 6.11) | 0.356 (0.303 to 0.401) | 10400.0 |
| s-r5 | 84.67, 0.1338, -0.2719, 9.333, 10.24 | 0.308 (0.266 to 0.345) | 0.153 (0.144 to 0.163) | 0.00799 (0.00744 to 0.00858) | 20.1 (19.6 to 20.7) | 5.87 (5.4 to 6.53) | 0.308 (0.266 to 0.345) | 10100.0 |
| s-x1 | 110.0, -0.03918, -0.2037, 12.0, -30.0 | 0.668 (0.425 to 1.08) | 0.778 (0.188 to 1.58) | 0.0457 (0.00956 to 0.0878) | 18.8 (16.2 to 20.7) | 5.09 (4.54 to 6.11) | 0.388 (0.336 to 0.435) | 62.0 |

- r4's line search passed a better point than the one r4 ended at: S = 0.394 at (93.3, 0.032, −0.3, 12, −30). A solver that keeps its best point would have gone on from there.
- The starts that end at a positive TOD (r1, r2, r5) reach at most S = 0.277.
- J's optimum and S's differ in the chirp and in P₄, not in kind: both want the light late, the GDD large and positive and the TOD negative.

## Gradient

dS/dz at the best optimum of `optim-pulse2d-quality-x1-5090`, (110.0, -0.03918, -0.2037, 12.0, -30.0), z = x ./ scale; ppl 32, ny 2, adk, 2×2 plasma and 1×1 dopant particles per cell:

| direction | ForwardDiff | central, 2^-10 | central, 2^-13 | central, 2^-16 |
|---|---|---|---|---|
| focus | 0.255 | 0.121 | 0.513 | 2.07 |
| aberration3 | 0.00118 | 0.0262 | 0.353 | 1.76 |
| aberration4 | -0.00335 | 0.0502 | 0.192 | 1.78 |
| gdd | 0.163 | 0.175 | 0.554 | 1.81 |
| tod | -0.065 | -0.0873 | -0.258 | -1.89 |

At steps of 2⁻¹³ and 2⁻¹⁶ the differences measure a jump. All five directions show the same two values of S, 5.5·10⁻⁵ apart at the smallest step, on the two sides of the point, and the point is on the higher side: L-BFGS-B climbed to the edge and stopped there. At 2⁻¹⁰, where the jump adds 0.03, the GDD agrees to 7 %, the TOD to 26 % and the focus to a factor of 2; the two aberrations, whose slope is near zero, do not agree. The gradient is right where S is smooth (T-1522, at steps of 10⁻⁶ of the scale). Here it says that the GDD, the TOD and the focus push against their bounds, and no more. What changes at the jump was not looked for. The CPU's S at the point is the GPU's to 13 digits.

## Not shown

- A wider chirp or focus range, the average over the carrier phase as the objective, and 3D. In 3D the metric rises past GDD 12 as well (the comparison in WP-087's 3D report).
- That S of the 2D optimum means anything for the experiment's: 2D has no axisymmetric focus, and the trapped charge depends on an ionization model without barrier suppression.
