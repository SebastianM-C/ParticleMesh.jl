# WP-099: which pulse-shape knobs move the 2D objective, and whether the optimum survives the carrier phase

**Summary.**
- Over WP-087's 2D box, scaled to [−1, 1] in each knob, three directions carry 98 % of the mean of ∇J∇Jᵀ at 32 Sobol points: shares 0.57, 0.29, 0.12, 0.014 and 0.004. The bootstrap resolves the three-direction subspace (median distance 0.17), not its first two directions apart (0.28 and 0.30). Per knob, P₄ carries 52 % of the mean square derivative, the GDD 23 %, P₃ 16 %, the focus 8 % and the TOD 1 %. WP-087's 260 optimizer points give the same three-direction share, 97 %.
- ln J is nearly a function of one direction: 98 % of its matrix at the 30 Sobol points with J > 0 (median bootstrap distance 0.02). That direction, mostly P₄ with some focus, lies 9° from the direction that moves the vacuum peak of the beam (7° over the optimizer points). Which order of magnitude J has is set by where the wavefront puts the vacuum focus.
- P₄ moves the vacuum peak by −174 to −179 c/ω₀ per wave, and at the optima it puts the peak at x = 130.5 to 133.9. At the unaberrated pulse, the focus shift accounts for 84 % of P₄'s derivative (−0.327 of −0.388 per wave). At the optima it does not: P₄'s derivative there is −0.005 to 0.18 per wave, while the focus shift alone would give −0.10 to −0.27. So the optimizer stops P₄ where the further focus shift stops paying for the aberration.
- Over eight carrier phases, the unaberrated pulse's J runs from 0.0250 (at φ = 0, its minimum) to 0.0354, mean 0.0302. It repeats with period π to 2.1·10⁻⁵, as the mirror symmetry demands. At the five optima J stays between 0.187 and 0.226, mean 0.204 to 0.215. Against the phase-averaged unaberrated pulse the gain is 6.8 to 7.1, not WP-087's 7.9 to 9.1 at φ = 0; the worst phase of an optimum against the best of the unaberrated pulse still gives 5.3 to 5.8.
- The phase moves the dark current at the optima more than J: its weight runs 0.16 to 0.68 over the phases at four optima and 0.02 to 0.54 at r3.
- At the optima the duals' derivatives are local slopes of a rough J: dJ/dφ jumps between neighbouring phases (−1.49 to 0.34) against a phase trend of at most 0.03, and the gradient in the five knobs at φ = 0 differs from WP-087's Float64 run by up to 2 times its largest component at r1 and r4, while J agrees to 4·10⁻⁵. At the unaberrated pulse the two gradients agree to 4·10⁻⁵.

| | |
|---|---|
| Work package | WP-099 (`trace/wp/WP-099-pulse-shape-screening.md`); goals A0, A3, A7, A8 |
| Commits | runs at `c837f44` (`dirty = false`); figures and tables by the report script at the pull request's head |
| Runs | `optim-pulse2d-sobol-4080` on branch `runs/wp099-pulse2d-sobol-4080` (`pulse2d_screen.jl sobol … n=32`); `optim-pulse2d-phase-4080` on branch `runs/wp099-pulse2d-phase-4080` (`pulse2d_screen.jl phase … from=scripts/runs/optim-pulse2d-opt-4080`); WP-087's `optim-pulse2d-opt-4080` (its report's `published.toml`) |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` under `wp-099-pulse-shape-screening/` |
| Environment | Julia 1.13.3; NVIDIA GeForce RTX 4080 SUPER, KernelAbstractions CUDA, Reference mode, Float32 duals, λ₀/32 with Δy = π/8 and the compensated gather, as WP-087; Intel Core i9-14900K host |
| Figures | `wp-099-pulse-shape-screening/screen_subspace.png`, `screen_phase.png`, each with its JSON sidecar; all tables in `tables.md` |
| Status | measured; physics breaker: see the pull request; not independently reviewed, so no number here is to leave the repository before that review |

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

Carrier phase, 8 phases 2πk/8, Float32 at ppl 32, ny 2, cuda:

| point | x | J(φ = 0) | WP-087's J | mean_φ J | min_φ J | max_φ J | mean / reference mean | min / reference max | max |dJ/dφ dual − interpolant| / max |dJ/dφ| | largest projected gradient over φ (z) |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 80.0, 0.0, 0.0, 0.0, 0.0 | 0.02501 | 0.02501 | 0.03021 | 0.02501 | 0.03537 | 1.0 | 0.707 | 0.41 | 0.184 |
| r1 | 110.0, -0.005805, -0.1185, 10.48, -30.0 | 0.2263 | 0.2263 | 0.2152 | 0.2041 | 0.2263 | 7.12 | 5.77 | 1.0 | 0.162 |
| r2 | 110.0, 0.05972, -0.1169, 10.29, -27.4 | 0.2199 | 0.2199 | 0.2104 | 0.199 | 0.2214 | 6.97 | 5.63 | 0.94 | 0.139 |
| r3 | 110.0, 0.04774, -0.1354, 6.537, -1.337 | 0.1973 | 0.1973 | 0.204 | 0.1873 | 0.2202 | 6.75 | 5.29 | 0.99 | 0.823 |
| r4 | 110.0, 0.01263, -0.1178, 9.753, -28.78 | 0.2252 | 0.2252 | 0.2144 | 0.2031 | 0.2256 | 7.1 | 5.74 | 0.84 | 0.036 |
| r5 | 110.0, 0.0299, -0.1168, 9.376, -22.19 | 0.2214 | 0.2214 | 0.213 | 0.2011 | 0.2253 | 7.05 | 5.68 | 0.95 | 0.173 |

## Not shown

In `tables.md`: the same spectra for ln J and for the optimizer points and both sets together, each knob's share of the mean square derivative, the focus test per set and at each named point, and the angles to the vacuum-peak direction. The sidecars hold every sample's gradient, the vacuum peak's position and derivatives, and at each phase J, dJ/dφ, the trigonometric interpolant's derivative, the five-knob gradient and the dark-current weight. The largest projected gradient over the phases at the optima (0.036 to 0.82 in z) is far above WP-087's `pgtol` of 0.0023 at every phase, as it already was at φ = 0, where none of the starts converged.

## Open

- The first two directions of J are not resolved from each other by 32 points; the Sobol design extends to 64 with the same command (`n=64`), which was not run.
- J's roughness near the optima (here in φ and in the element type) makes local gradients there unreliable for a solver's stopping test and for robust-design averages; a phase average over a few fixed phases, or a smoothed objective, would be the next thing to try.
- The robust gain counts only the carrier phase; pointing, energy and density jitter are not screened.

## Data

`wp-099-pulse-shape-screening/optim-pulse2d-sobol-4080/` and `optim-pulse2d-phase-4080/` hold each run's `manifest.toml` and `published.toml`. `scripts/rundata/run-data.sh fetch reports/wp-099-pulse-shape-screening/<run>/published.toml` brings each run back into `scripts/runs/<run>/`, WP-087's run with its own report's `published.toml`, and `julia +1.13 --project=scripts scripts/optim/pulse2d_screen.jl report reports/wp-099-pulse-shape-screening scripts/runs/optim-pulse2d-opt-4080 scripts/runs/optim-pulse2d-sobol-4080 scripts/runs/optim-pulse2d-phase-4080` rebuilds the figures and tables.
