# WP-105: the PML's convolution on the current in its layer, and a frequency shift at its outer face

Every PML (the open y and z axes, the moving window's back edge) now stretches the current along its layer as it stretches the curl, J/s by the same recursive convolution, and grades α from α_min = α_max/10 at the layer's outer face instead of from zero.

- A static current loop inside a layer, which grew as N² with the plain current, stays at the interior loop's energy for 10⁵ steps at α = 0 and α_max = 0.2, on the y layer and on the back edge.
- Where two layers cross, the second layer convolves the current the first stretched (J/(s_y s_z)); added corrections grew a corner loop as N².
- #343's drifting plasma inside the y layer keeps the field off the layer below the matched layer's at every α (it reached 188 with the plain current at α = 0).
- #357's static window with α_max > 0 is bounded with the default α_min; with α_min = 0 it still grows to 4.1 (α_max = 0.2) and 10.3 (α_max = 1).
- Left open: at α = 0 the field on the layer rows of #343's run still rises slowly (0.72 to 2.57 over 6000 steps), not the off-layer field.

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

## Not shown

- The slow rise on the layer rows of #343's run at α = 0 (above). The field off the layer stays small, so it does not reach the interior within the run; its cause is not measured.
- No GPU run: the kernel is elementwise and within §0.4, but this session has no GPU.
- Digests of the PML families change by design (plasma in a layer, α_max > 0); the CUDA digests are not compared here.

## Data

Everything the run wrote is in `reports/wp-105-pml-current/em2d-pml-current-20261201T171640/`: the manifest, the three figures and their sidecars.
