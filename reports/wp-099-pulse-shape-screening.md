# WP-099: which pulse-shape knobs move the 2D objective, and whether the optimum survives the carrier phase

**Summary.**
- Over WP-087's 2D box, scaled to [−1, 1] in each knob, three directions carry 98 % of the mean of ∇J∇Jᵀ at 32 Sobol points (shares 0.57, 0.29, 0.12, 0.014, 0.004). Per knob, P₄ carries 52 % of the mean square derivative, the GDD 23 %, P₃ 16 %, the focus 8 % and the TOD 1 %. Which directions these are is not resolved: the bootstrap leaves the first two apart unresolved (median distance 0.28 and 0.30, 95 % up to 0.9), the shares depend on the scaling (in the solver's z coordinates the first share is 0.73), and on WP-087's 260 optimizer points J's first direction rests on one sample that carries 27 % of the matrix and whose gradient a Float32 run on the CPU does not reproduce.
- ln J is nearly a function of one direction, mostly P₄ with some focus, 9° from the direction that moves the vacuum peak of the beam (98 % of its matrix at the 30 Sobol points with J > 0; 7° and 94 % on the optimizer points). This holds over the box, not near the optima: the five Sobol points with J ≤ 5·10⁻⁴ carry 79 % of that matrix, and on the 228 optimizer points with J ≥ 0.15 the first direction of ln J is 88° from the vacuum-peak direction. Where the wavefront puts the vacuum focus decides whether a pulse traps electrons at all, not how much the optima trap.
- P₄ acts as focus where J is small and not near the optima. P₄ moves the vacuum peak by −174 to −179 c/ω₀ per wave. Where J < 0.05, P₄'s derivative is that shift times the focus's derivative to a residual Σ(actual − predicted)²/Σ actual² of 0.03 (correlation 0.995 in both sets); where J ≥ 0.15 the residual is 6.8. At the optima, which all put the peak at x = 130.5 to 133.9 with the focus at its bound of 110, P₄'s derivative is −0.005 to 0.18 per wave against −0.10 to −0.27 from the focus shift: P₄ sits at an optimum of its own.
- Over eight carrier phases, the unaberrated pulse's J runs from 0.0250 (at φ = 0, its minimum) to 0.0354, mean 0.0302, and repeats with period π to 2.1·10⁻⁵, as the mirror symmetry demands. At the five optima J stays between 0.187 and 0.226, mean 0.204 to 0.215. Against the phase-averaged unaberrated pulse the gain is 6.8 to 7.1, not WP-087's 7.9 to 9.1 at φ = 0; the worst phase of an optimum against the best of the unaberrated pulse still gives 5.3 to 5.8.
- The phase moves the dark current at the optima more than J: its weight runs 0.16 to 0.68 over the phases at four optima and 0.02 to 0.54 at r3.
- Near the optima the Float32 duals are not J's derivative. J reproduces between runs and element types to 7·10⁻⁵, but at r3, φ = 7π/4 the phase derivative is −1.49 on the GPU, −0.93 in Float32 on the CPU and −0.036 in Float64 (central differences at h = 10⁻⁶ agree with Float64), and WP-087's Float32 gradients at r1 and r4 differ from this run's, at another commit, by up to twice their largest component. J is rough there at about 2·10⁻³ of its value over phase steps of 0.002, small next to its 15 % swing over the phase, so the phase averages stand and the local derivatives do not. At the unaberrated pulse the phase derivative agrees between Float32 and Float64 to 0.2 % and the five-knob gradients between the two runs to 4·10⁻⁵.

| | |
|---|---|
| Work package | WP-099 (`trace/wp/WP-099-pulse-shape-screening.md`); goals A0, A3, A7, A8 |
| Commits | runs at `c837f44` (`dirty = false`); figures and tables by the report script at the pull request's head |
| Runs | `optim-pulse2d-sobol-4080` on branch `runs/wp099-pulse2d-sobol-4080` (`pulse2d_screen.jl sobol … n=32`); `optim-pulse2d-phase-4080` on branch `runs/wp099-pulse2d-phase-4080` (`pulse2d_screen.jl phase … from=scripts/runs/optim-pulse2d-opt-4080`); WP-087's `optim-pulse2d-opt-4080` (its report's `published.toml`) |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` under `wp-099-pulse-shape-screening/` |
| Environment | Julia 1.13.3; NVIDIA GeForce RTX 4080 SUPER, KernelAbstractions CUDA, Reference mode, Float32 duals, λ₀/32 with Δy = π/8 and the compensated gather, as WP-087; Intel Core i9-14900K host |
| Figures | `wp-099-pulse-shape-screening/screen_subspace.png`, `screen_phase.png`, each with its JSON sidecar; all tables in `tables.md` |
| Status | measured; the CPU cross-checks of the duals, the scalings and the subsets with J ≥ 0.15 or J ≤ 5·10⁻⁴ come from the physics breaker's runs in the cloud container (Float64, not published runs; the pull request lists them); not independently reviewed, so no number here is to leave the repository before that review |

## Setup

The case, the box and the five knobs (focus, P₃, P₄, GDD, TOD) are WP-087's (`scripts/optim/pulse2d_case.jl`). The active subspace (`active_subspace` in `scripts/optim/pulse2d_screen.jl`) is that of J in the box's unit coordinates u ∈ [−1, 1]⁵, so each knob's range in the box weighs the same; it is estimated from the duals' gradients at the first 32 points of a five-dimensional Sobol sequence over the box (origin first, so they are a net) and from WP-087's 260 optimizer points, which cluster on the optimizers' paths. Bootstrap: 2000 resamples by a counter-based generator; the distance of the first k directions is the sine of the largest principal angle to the full sample's. ln J leaves out the two Sobol points with J = 0 (no electron trapped; zero gradient). The vacuum peak (`peak_gradient`) is the maximum of |U|² of the paraxial pupil profile, found by a grid and Newton's method, and differentiated by the implicit function theorem; defocus moves it by exactly 6π/na² per wave (T-1342). The phase runs add the laser's carrier phase φ as a sixth dual direction (T-1343) at φ = 2πk/8 at the unaberrated pulse and at each of WP-087's five optima.

## Results

![subspace](wp-099-pulse-shape-screening/screen_subspace.png)

![phase](wp-099-pulse-shape-screening/screen_phase.png)

From `wp-099-pulse-shape-screening/tables.md` (printed by `pulse2d_screen.jl report`):

Active subspace of J, Sobol design (32 samples):

| k | λ_k | 90 % bootstrap | share of Σλ | distance of first k (median, 95 %) | direction W_k (focus, aberration3, aberration4, gdd, tod) |
|---|---|---|---|---|---|
| 1 | 0.00803 | 0.00539 to 0.0128 | 0.566 | 0.28, 0.9 | -0.21, 0.085, 0.95, 0.2, -0.039 |
| 2 | 0.00417 | 0.00161 to 0.00655 | 0.294 | 0.3, 0.82 | 0.4, 0.47, -0.12, 0.77, -0.048 |
| 3 | 0.00174 | 0.000454 to 0.00247 | 0.122 | 0.17, 0.34 | -0.0067, 0.86, 0.032, -0.51, 0.019 |
| 4 | 0.000194 | 2.43e-5 to 0.000254 | 0.0137 | 0.23, 0.6 | -0.62, 0.14, -0.17, 0.25, 0.71 |
| 5 | 5.01e-5 | 2.83e-6 to 6.33e-5 | 0.00354 | – | 0.64, -0.13, 0.22, -0.18, 0.7 |

P₄ as focus (J's derivative in P₄ against the vacuum peak's shift times ∂J/∂focus; P₃'s rows are in `tables.md`):

| points | J | mode | samples | median abs(dx_peak/dP_n) | Σ(actual − predicted)²/Σ actual² | correlation | median actual/predicted |
|---|---|---|---|---|---|---|---|
| Sobol design | all | P₄ | 32 | 188.0 | 0.788 | 0.517 | 1.23 |
| Sobol design | < 0.05 | P₄ | 19 | 187.0 | 0.0292 | 0.995 | 1.24 |
| Sobol design | ≥ 0.15 | P₄ | 4 | 183.0 | 1.28 | 0.532 | -3.12 |
| optimizer points | all | P₄ | 260 | 178.0 | 3.06 | 0.246 | -0.0305 |
| optimizer points | < 0.05 | P₄ | 17 | 182.0 | 0.0309 | 0.999 | 1.23 |
| optimizer points | ≥ 0.15 | P₄ | 228 | 178.0 | 6.77 | 0.0512 | -0.0569 |

The angle between the first active direction W₁ and the direction ∇ᵤx_peak that moves the vacuum peak (degrees; the median over the samples' ∇ᵤx_peak, and at the unaberrated pulse):

| points | of | samples | median angle | at the unaberrated pulse |
|---|---|---|---|---|
| Sobol design | J | 32 | 16.8 | 17.2 |
| Sobol design | ln J | 30 | 9.31 | 9.41 |
| optimizer points | J | 260 | 82.4 | 82.4 |
| optimizer points | ln J | 260 | 7.36 | 7.7 |
| optimizer points with J ≥ 0.15 | J | 228 | 87.8 | 87.7 |
| optimizer points with J ≥ 0.15 | ln J | 228 | 88.0 | 87.9 |

Carrier phase, 8 phases 2πk/8, Float32 at ppl 32, ny 2, cuda:

| point | x | J(φ = 0) | WP-087's J | mean_φ J | min_φ J | max_φ J | mean / reference mean | min / reference max | dark-current weight over φ |
|---|---|---|---|---|---|---|---|---|---|
| reference | 80.0, 0.0, 0.0, 0.0, 0.0 | 0.02501 | 0.02501 | 0.03021 | 0.02501 | 0.03537 | 1.0 | 0.707 | 0.0 to 0.0 |
| r1 | 110.0, -0.005805, -0.1185, 10.48, -30.0 | 0.2263 | 0.2263 | 0.2152 | 0.2041 | 0.2263 | 7.12 | 5.77 | 0.17 to 0.66 |
| r2 | 110.0, 0.05972, -0.1169, 10.29, -27.4 | 0.2199 | 0.2199 | 0.2104 | 0.199 | 0.2214 | 6.97 | 5.63 | 0.16 to 0.68 |
| r3 | 110.0, 0.04774, -0.1354, 6.537, -1.337 | 0.1973 | 0.1973 | 0.204 | 0.1873 | 0.2202 | 6.75 | 5.29 | 0.022 to 0.54 |
| r4 | 110.0, 0.01263, -0.1178, 9.753, -28.78 | 0.2252 | 0.2252 | 0.2144 | 0.2031 | 0.2256 | 7.1 | 5.74 | 0.16 to 0.66 |
| r5 | 110.0, 0.0299, -0.1168, 9.376, -22.19 | 0.2214 | 0.2214 | 0.213 | 0.2011 | 0.2253 | 7.05 | 5.68 | 0.16 to 0.59 |

## Not shown

In `tables.md`: the same spectra for ln J and for the optimizer points and both sets together, each knob's share of the mean square derivative, the focus test per set and at each named point, and the angles to the vacuum-peak direction. The sidecars hold every sample's gradient, the vacuum peak's position and derivatives, and at each phase J, dJ/dφ, the trigonometric interpolant's derivative, the five-knob gradient and the dark-current weight. The largest projected gradient over the phases at the optima (0.036 to 0.82 in z) is above WP-087's `pgtol` of 0.0023 at every phase, as it already was at φ = 0, where none of the starts converged; r3's 0.82 comes from the Float32 dual at φ = 7π/4, where Float64 gives about 0.022. The sidecar's comparison of the phase dual with the trigonometric interpolant's derivative is not a check of the dual: J is rough in φ, and the dual matches central differences only at steps of 10⁻⁵ or less.

## Open

- The first two directions of J are not resolved from each other by 32 points; the Sobol design extends to 64 with the same command (`n=64`), which was not run, and J's directions depend on the scaling, so a screen near the optima would use a box around them.
- Near the optima the Float32 duals depend on roundoff (#640) and J is rough in φ and in the knobs, so local gradients there serve neither a solver's stopping test nor an average over the phase; WP-104 takes up where the dual stops following J's trend. WP-103's Bayesian baseline gets a box from this screen only through ln J's direction and the per-knob shares, since J's own directions are not resolved.
- The robust gain counts only the carrier phase; pointing, energy and density jitter are not screened.

## Data

`wp-099-pulse-shape-screening/optim-pulse2d-sobol-4080/` and `optim-pulse2d-phase-4080/` hold each run's `manifest.toml` and `published.toml`. `scripts/rundata/run-data.sh fetch reports/wp-099-pulse-shape-screening/<run>/published.toml` brings each run back into `scripts/runs/<run>/`, WP-087's run with its own report's `published.toml`, and `julia +1.13 --project=scripts scripts/optim/pulse2d_screen.jl report reports/wp-099-pulse-shape-screening scripts/runs/optim-pulse2d-opt-4080 scripts/runs/optim-pulse2d-sobol-4080 scripts/runs/optim-pulse2d-phase-4080` rebuilds the figures and tables.
