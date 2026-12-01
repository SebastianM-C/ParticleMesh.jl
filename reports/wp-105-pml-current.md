# WP-105: the PML's convolution on the current in its layer, and a frequency shift at its outer face

Every PML (the open y and z axes, the moving window's back edge) now stretches the current along its layer as it stretches the curl, J/s by the same recursive convolution, and grades α from α_min = α_max/10 at the layer's outer face instead of from zero.

- A static current loop inside a layer, which grew as N² with the plain current, stays at the interior loop's energy for 10⁵ steps at α = 0 and α_max = 0.2, on the y layer and on the back edge.
- Where two layers cross, the second layer convolves the current the first stretched (J/(s_y s_z)); added corrections grew a corner loop as N².
- #343's drifting plasma inside the y layer, 16 × 32 cells over 6000 steps, keeps the field off the layer below the matched layer's at every α (it reached 188 with the plain current at α = 0). It is not below it everywhere: at 32 × 64 cells with 8-cell layers one seed exceeds it by 1.17 at α = 0 ("Limits").
- #357's static window with α_max > 0 is bounded with the default α_min; with α_min = 0 it still grows to 4.1 (α_max = 0.2) and 10.3 (α_max = 1).
- The floor costs reflection: an outgoing wave's R rises by 1.1 to 2.5 times against α_min = 0, as WP-034's discrete theory predicts for the profile.
- Left open: the field on the layer rows of #343's run keeps rising at α = 0 and α_max = 0.2 (to 12.3 and 1.5 over 60000 steps), and the 3D plasma's field off the y and z layers stays 300 to 570 times the matched layer's. Both are far below the plain current's, and neither cause is measured.

| | |
|---|---|
| Work package | WP-105 (goals A2, A4, A7, A8) |
| Commits | the implementation and tests `757fe252`; the script's figures `cdba3b92`, the run's commit |
| Run | `em2d-pml-current-20261201T171640` (`scripts/em2d/pml_current.jl`, commit `cdba3b92`, clean) |
| Input hashes | none outside git: the manifest `wp-105-pml-current/em2d-pml-current-20261201T171640/manifest.toml` has no changed tracked file |
| Environment | Julia 1.13.4, KernelAbstractions CPU backend, Intel Xeon Processor @ 2.10GHz (the model string the CPU reports), 4 vCPUs of a shared cloud VM, 2 threads |
| Figures | `pml_current_loop.png`, `pml_current_plasma.png`, `pml_alpha_floor.png` in the run's directory, each with its JSON sidecar (every row) |
| Status | measured, not independently reviewed; no number here is to leave the repository before that review |

## What changed

- **The current.** In the stretched coordinates Ampère's law takes J̃ = (J_t/s, J_n): the components along the layer divided by the stretch, the normal one as it is, so that ∇̃·J̃ = (1/s)∇·J and charge conservation holds in the stretched frame. In the time domain J/s is J/κ plus the convolution the differences already use, with E's node coefficients, advanced once per step in the E step (`pml_j!`). A steady current then meets the static stretch s(0) = κ + σ/α, so at α = 0 its stretched value is zero instead of a constant that feeds a growing field.
- **Corners.** A component along two layers takes J/(s₁s₂). The E step's current is written back into J on the layer rows, so the next layer in the state's tuple convolves the stretched current. After a step J holds that current on the layer rows.
- **α_min.** The outer face of a layer is a grid node (the back face, the periodic seam). There, with α = 0 and σ > 0, the static stretch is infinite and the node's static field is never restored; it drives the mean of the field beside it (#357). α = α_min + (α_max − α_min)(1 − r)^{m_α}, with `alpha_min = alpha_max/10` by default (`PML`, the case key `alpha_min`). PIConGPU's default α = 0 is unchanged.

## Results

Field energy ½Σ(E² + B²) over the interior, Float64, Reference. Loops: a unit current around one cell held fixed in an empty box (`open_vacuum`, `pml_current_cases.jl`). #343: `open_plasma_2d` on 16 × 32 cells, 4-cell y layers, 6000 steps; the plain-current row is WP-034 §6's run at `17ee7ce`. #357: random fields in `back_lwfa`'s static window, 8-cell back edge, 12000 steps, energy over its start.

| run | with this package | plain current or α_min = 0 |
|---|---|---|
| 2D loop in the y layer, α = 0, 10⁵ steps (interior loop 0.319) | 0.376 | 6.2·10⁷ at 2¹⁴ steps, growing as N² |
| 2D loop in the y layer, α_max = 0.2 (interior 0.319) | 0.324 | grew as N² |
| 2D loop on the back edge, α_max = 0.2 (interior 0.320) | 0.308 | |
| 3D loop in the y–z corner, α_max = 0.2, 2¹⁴ steps (interior 0.206) | 1.2·10⁻³ | 3.9·10⁵ at 2¹¹ steps with the corrections added |
| 3D loop in the back–y–z corner, α_max = 0.2 (interior 0.205) | 1.7·10⁻³ to 1.9·10⁻³ | |
| #343, off the layer at step 6000, PML α = 0 (matched layer 1.07) | 0.525 | 188 |
| #343, off the layer, PML α_max = 0.2 / 1 | 0.290 / 0.231 | 0.93 / 2.3 |
| #343, off the layer, 8-cell PML α = 0 | 0.197 | 83 |
| #343, layer rows at step 6000, PML α = 0 / α_max = 0.2 (matched 0.0013) | 2.57 / 0.75 | 180 / 6.7 |
| #357, largest and last, α_max = 0.2 | 1.06, 0.384 | α_min = 0: 4.13, still rising |
| #357, largest and last, α_max = 1 | 1.06, 0.384 | α_min = 0: 10.3, still rising |
| #357, α = 0; field-free outside | 1.06, 0.392; 1.19, 1.16 | |

α_min = α_max/100 is bounded too (largest 1.06 at both α_max) but ends higher at α_max = 0.2 (0.438) and wanders more; a tenth is the default.

The tests: T-1380 (2D loops, 2¹⁴ steps), T-1381 (#343), T-1382 (#357, 8000 steps, with α_min = 0 required to grow), T-1383 (the correction changes no bit without current in the layer and only the layer rows of the components along it with current), T-1384 (the convolution's closed form under a constant current, to 0.31 of 400·eps), T-1385 (α_min's defaults, profile, case key) and T-1386 (the 3D corners). The reflection against WP-034's discrete theory (T-540, T-576) and every other PML test pass with the new profile, whose theory reads the same α_min.

## Limits

An independent check of the branch (the physics breaker of `.claude/agents/implementer.md`, at `abd5dad4`, Float64 Reference unless noted; its scripts are not in the repository, so these numbers are not reproducible from it). Nothing it ran diverged, and Gauss's law off the layers held to roundoff in every run (0.016 to 0.19 of T-451's and T-473's scales, in 2D, 3D and the moving window, Float32, Fast and Dual included).

- **#343 at finer resolution.** On 32 × 64 cells with 8-cell layers, 24000 steps: seed 7 at α = 0 has its largest field off the layer at 2.80 against the matched layer's 2.39 (1.17, so T-1381's C = 1 would fail there), and stays above it from step 3000 to about 14000. On 16 × 32 over 60000 steps α = 0 rises from 0.32 to about 1.0 and ends just below the matched layer (1.054 against 1.091).
- **The layer rows.** The field on the layer rows of #343's run at α = 0 rises past the run above: 2.57 at step 6000, 10.1 at 26000, 12.3 at 60000, slowing. At α_max = 0.2 it rises from 0.62 to 1.50 over 60000 steps; at α_max = 1 it is flat at 0.70, and an 8-cell layer at α = 0 saturates at about 1.8. On 32 × 64 it reaches 12.6 (α = 0) and 6.0 to 9.9 (α_max = 0.2). The plain current reaches 1100 on that run, the matched layer about 10⁻³.
- **3D plasma.** `open_plasma_3d` on 6 × 14 × 12 cells with y and z PMLs, 5000 steps: the field off the layers ends at 0.075 (α = 0) and 0.041 (α_max = 0.2) against the matched layer's 1.3·10⁻⁴ (303 and 0.23 with the plain current), and the layer and corner field at α_max = 0.2 is still rising (0.64 to 0.81).
- **The reflection cost of α_min.** R with the default α_min against α_min = 0, TE and TM alike, run and theory agreeing to 0.03 of T-540's scale: 8-cell y layer at normal incidence 1.35·10⁻⁶ against 1.20·10⁻⁶ (α_max = 0.2) and 7.45·10⁻⁵ against 4.96·10⁻⁵ (α_max = 1); 16 cells at θ = 0.4, α_max = 1, 2.08·10⁻⁹ against 8.48·10⁻¹⁰. The back edge takes the same factors.
- **Loops on the deepest rows.** A loop across the y layer's outer face (the periodic seam) is bounded over 2²⁰ steps but oscillates: 0.44 to 0.56 at α = 0, 0.60 to 0.72 at α_max = 0.2 (interior 0.31 to 0.33), so between 2¹² and 2¹⁴ steps it moves by 12 to 16 %, more than T-1380's settling bound. With Smilei's default profiles (`sigma_max = 20, order = 2, kappa_max = 80, kappa_order = 4`) it reaches 2× its start there, and on the back edge's outermost column it peaks at 4.58 at 2¹⁵ steps (13.5 times the interior loop) before falling to 0.76 at 2¹⁸. In 3D at α = 0 a loop in the y–z plane at node (2, 3, 3) rises 28 % from 2¹² to 2¹⁴ steps, then levels at 0.27.

## Not shown

- No GPU run: the kernel is elementwise and within §0.4, but this session has no GPU.
- Digests of the PML families change by design (plasma in a layer, α_max > 0); the CUDA digests are not compared here.

## Data

Everything the run wrote is in `reports/wp-105-pml-current/em2d-pml-current-20261201T171640/`: the manifest, the three figures and their sidecars.
