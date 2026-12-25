# WP-123: gradients against Bayesian optimization on the 3D pulse shape, at equal GPU time

**Summary.**
- WP-087's 3D problem (J, the trapped electrons' energy, at a fixed laser energy, focus up to 110) was searched with L-BFGS-B on dual-number gradients and with Bayesian optimization of plain runs, from the same five random starts, on the same card, once over the focus, the balanced spherical mode, the GDD and the TOD and once over all fourteen parameters. Both methods had the same total GPU time.
- The gradients did not pay for themselves. Both methods find the same best J, 0.62, and the Bayesian search is there sooner.
- The median start passes 90 % of the best J after 2.3 GPU minutes with gradients and 1.5 without them for four parameters, and after 18.4 and 9.1 for fourteen.
- By the clock the lead is smaller. A plain run takes 7.5 GPU seconds and about 11 seconds of wall time, while the gradient jobs took 11 % more wall time than GPU time. The Bayesian jobs took 1.3 (four parameters) and 1.4 times (fourteen) the wall time of the gradient jobs.
- Neither method finds the better optimum from every start. One gradient start of fourteen parameters stopped where it began, at J = 0.0001, because the gradient there is below the stopping tolerance. Two Bayesian starts of fourteen parameters ended in a second optimum at GDD 12 and TOD −30, with J = 0.592 against 0.621.
- J at an optimum moves by up to 4 % with the carrier phase (WP-087), so 0.6206 against 0.6204, or 0.6186 against 0.6214, is no ranking. Times are compared at 90 % of the best J for the same reason.
- A gradient costs 4.6 plain runs for four parameters and about 16 for fourteen, because it is taken forward, in runs with four partials each.

| | |
|---|---|
| Work package | WP-123 (`trace/wp/WP-123-pulse-shape-bayes-3d.md`); goals A0, A3, A7 |
| Commit | `ef82b25e`, `dirty = false`, for every run |
| Runs | branch `runs/wp123-gradients-bayes-4080`, under `scripts/runs/wp123/`: `grad4` and `grad14` (`scripts/optim/pulse3d_bayes.jl gradient`), `bayes4` (`bayes`, budget 1478.3 GPU seconds per start), `bayes14` (2989.3), each with starts r1 to r5; `compare`, the figure and table as the runs' commit draws them |
| Input hashes | the inputs are fixed by the commit in each run's `manifest.toml` under `wp-123-gradients-bayes-3d/`; every file's SHA-256 in its `published.toml` |
| Environment | Julia 1.13.3 on one NVIDIA GeForce RTX 4080 SUPER that also drives a desktop; KernelAbstractions CUDA, Reference mode, Float32, λ₀/16, 128 cells across, compensated gather |
| Figure | `wp-123-gradients-bayes-3d/pulse3d_bayes.png` with its JSON sidecar |
| Status | measured, one search per start and method; not independently reviewed, so no number here is to leave the repository before that review |

## Results

![Best J so far against the GPU time, for every start and for the starts one after another](wp-123-gradients-bayes-3d/pulse3d_bayes.png)

Printed by `scripts/optim/pulse3d_bayes.jl compare` (the shares are of the best J that any run with the same parameters found):

| parameters | method | start | points | GPU min | best J | min to 50 % | min to 90 % | optimizer min |
|---|---|---|---|---|---|---|---|---|
| 4 | L-BFGS-B | r1 | 31 | 17.5 | 0.6206 | 1.1 | 2.2 | — |
| 4 | L-BFGS-B | r2 | 39 | 22.8 | 0.5876 | 1.1 | 2.2 | — |
| 4 | L-BFGS-B | r3 | 19 | 11.2 | 0.6173 | 3.6 | 4.8 | — |
| 4 | L-BFGS-B | r4 | 49 | 28.5 | 0.6204 | 2.3 | 2.3 | — |
| 4 | L-BFGS-B | r5 | 75 | 43.2 | 0.6185 | 1.7 | 2.8 | — |
| 4 | L-BFGS-B | all | 213 | 123.2 | 0.6206 |  |  | — |
| 4 | Bayesian | r1 | 201 | 24.8 | 0.6204 | 1.2 | 1.7 | 0.2 |
| 4 | Bayesian | r2 | 194 | 24.7 | 0.6204 | 1.4 | 1.4 | 0.1 |
| 4 | Bayesian | r3 | 195 | 24.7 | 0.6204 | 1.4 | 1.8 | 0.1 |
| 4 | Bayesian | r4 | 195 | 24.7 | 0.6204 | 1.3 | 1.3 | 0.1 |
| 4 | Bayesian | r5 | 197 | 24.7 | 0.6204 | 0.9 | 1.5 | 0.1 |
| 4 | Bayesian | all | 982 | 123.5 | 0.6204 |  |  | 0.7 |
| 14 | L-BFGS-B | r1 | 28 | 56.5 | 0.6185 | 4.1 | 12.3 | — |
| 14 | L-BFGS-B | r2 | 38 | 77.0 | 0.5848 | 8.1 | 14.2 | — |
| 14 | L-BFGS-B | r3 | 1 | 2.0 | 0.0001 | — | — | — |
| 14 | L-BFGS-B | r4 | 30 | 62.2 | 0.5886 | 16.7 | 20.9 | — |
| 14 | L-BFGS-B | r5 | 25 | 51.3 | 0.6186 | 10.2 | 18.4 | — |
| 14 | L-BFGS-B | all | 122 | 249.1 | 0.6186 |  |  | — |
| 14 | Bayesian | r1 | 409 | 49.9 | 0.6209 | 6.6 | 15.3 | 1.9 |
| 14 | Bayesian | r2 | 410 | 49.9 | 0.6211 | 5.0 | 8.1 | 1.6 |
| 14 | Bayesian | r3 | 406 | 49.9 | 0.6214 | 5.4 | 8.9 | 2.1 |
| 14 | Bayesian | r4 | 413 | 49.9 | 0.5923 | 7.7 | 11.9 | 1.9 |
| 14 | Bayesian | r5 | 415 | 49.9 | 0.5926 | 7.6 | 9.1 | 1.9 |
| 14 | Bayesian | all | 2053 | 249.5 | 0.6214 |  |  | 9.5 |

- "GPU min" is the set-up, the steps and the objective of every run. The last column is the Gaussian process's own work and not all of the time that "GPU min" leaves out: every point also takes 3 to 4 s for its spectrum, the garbage collection and its record (the jobs' wall time less the two columns, over the points).
- Jobs' wall time, start-up included: 8189 s for the gradients and 10362 s for the Bayesian search with four parameters, 16660 s and 23345 s with fourteen.
- With the starts run one after another (the figure's lower row, the mean over every order of them, with the band from the worst to the best order), fourteen parameters give J = 0.48 with gradients and 0.59 without after 1000 GPU seconds, 0.60 and 0.61 after 3000, and 0.619 and 0.621 at the end.
- The Bayesian budget per start is the gradient's mean over the five starts (1478 s and 2989 s). The start that never moved lowers the second one; without it the mean is 3706 s. The four-parameter mean includes 2591 s of start r5, most of it spent on line searches between nearly equal points at its final J.
- With fourteen parameters, the four gradient starts that moved stopped at the limit of 20 iterations with projected gradients of 4 to 13 times the tolerance.
- Except for the gradient start that never moved, every best point has the focus on its upper bound of 110. Those with J near 0.62 have the TOD on its bound of 30, so the box limits J.

## Method

`BayesianEI` (`lib/CaseOptimization/src/bayes.jl`) is a Gaussian process with a Matérn 5/2 kernel and expected improvement, with a length-scale prior that grows with the number of parameters and half of the candidates around the best point (T-1571 holds it to the known optimum of a closed-form function of fourteen parameters). L-BFGS-B is WP-087's, in scaled coordinates. The first point of a Bayesian search is the gradient's start.

## Not shown

- Five starts and one case, at one carrier phase. How the lead depends on the case is not known.
- A search with both, Bayesian first and gradients from its best point, was not run, nor a Bayesian search that uses the gradients.
- The gradient at the reference point, which sets L-BFGS-B's tolerance, is not counted (one point per set).
- With the focus past 110 the plasma injects itself and the box must be wider (WP-118); this comparison says nothing about that range.
- No other Bayesian optimizer was tried.
