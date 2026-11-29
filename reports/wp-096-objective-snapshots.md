# WP-096: what the Objectives page's snapshot runs support

**Summary.**
- The page's simulation figures come from 16 runs of `scripts/optim/snapshots.jl` (14 and 15 November). Where they repeat a recorded result they repeat it: J at WP-045's 49 scan points and 13 optimizer points to 2.5·10⁻¹⁶ (52 of 62 bit for bit), the slab J at WP-051's optimum to 1.8·10⁻¹², the witness gain at WP-052's optimum bit for bit.
- Of ten durations at λ₀/32 × λ₀/16 that include WP-051's τ = 8.219, that one gives the largest slab J, as the page says.
- The read-out series is not bit for bit the same on the two machines of November, as the page says: 23 of its 180 values differ, by at most 3.2·10⁻¹⁶; its byte pictures are identical. Rerun on one CPU at 1, 2 and 4 threads it keeps all 180 bits.
- The sensitivity run rebuilds WP-052's case with every parameter free and gives its J bit for bit (T-1307 holds that on `main`). Its 12 ForwardDiff derivatives agree with central differences at h = 10⁻³ to 3.6·10⁻⁴ of the largest; for 8 of them the error falls about 100-fold from h = 10⁻², as second order predicts. At the optimum the density and centre derivatives are zero to 4·10⁻⁶ of the largest.
- GPU against CPU (RTX 4090 against AMD EPYC 4565P): J agrees to 8.6·10⁻¹⁶ in Float64 and 2.7·10⁻⁷ in Float32, the gradient to 9.9·10⁻¹² of its largest component in Float64; in Float32 the λ₀/16 gradient differs by 1.9·10⁻³, less than the 0.6 % by which it differs from the Float64 one.
- Rerun on `main` on the CPU box (AMD EPYC 9655), the wake, sensitivity and CPU backend runs repeat the November results to 1.6·10⁻¹⁴ (wake), 3.3·10⁻⁷ (sensitivity, a finite difference of two J of 14) and 3.2·10⁻³ (backend, its λ₀/16 Float32 gradient) of the largest of each array, with another CPU and commit, not bit for bit.

| | |
|---|---|
| Work package | WP-096 (`trace/wp/WP-096-study-reviews-deposition-snapshots.md`); goals A0, A2, A4, A8; the objectives of WP-045, WP-051, WP-052 |
| Commits | the page's runs: `273d30f`, `dc36bb6`, `c76d5ed` and `0a464cf` on `claude/project-thread-qz6f0q` (each run's `manifest.toml`), kept by the run branch; the reruns: `8adb434`, the CPU box's request commit on this PR's branch at `692613a` (`main` at `218e633` with the driver), and `5fbe850` on this PR's branch for the read-out at 1, 2 and 4 threads |
| Runs | 16 directories `optim-snapshots-*` on `runs/optim-snapshots-1115`, records under `wp-096-objective-snapshots/runs-1115/`; the reruns `optim-snapshots-wake-main`, `optim-snapshots-sens-main` and `optim-snapshots-backend-cpu-main` on `runs/wp096-snapshots-main` and `optim-snapshots-readout-t1`, `-t2`, `-t4` on `runs/wp096-readout-threads`, records under `runs-1128/` |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` (`runs-1115/<run>/`, `runs-1128/<run>/`) |
| Environment | Julia 1.13.4 (1.13.3 for the CPU box's reruns); KernelAbstractions CPU on AMD EPYC 4565P (4 to 32 threads), AMD EPYC 9575F (8 threads), an Intel Xeon at 2.10 GHz (2 threads, a cloud VM), AMD EPYC 9655 (16 threads, the reruns) and an Intel Xeon at 2.30 GHz (1, 2 and 4 threads, a cloud container, the read-out reruns); KernelAbstractions CUDA on an RTX 4090 (CUDACore 6.5) |
| Figures | none here: the page's figures are on the page; the numbers below are the runs' JSON |
| Status | reviewed once; the findings are applied, with one rerun (the read-out at 1, 2 and 4 threads) |
| Review | numerics-reviewer (`.claude/agents/numerics-reviewer.md`), fresh subagent, claude-opus-5-5, 2026-11-28, on `5fbe850`; findings `wp-096-objective-snapshots/review.md` (four blocking, two minor), each answered there |

## Setup

`snapshots.jl` runs WP-045's wake case (`wake2d_case.jl`, `slab.jl`) and WP-047/052's witness case (`witness2d_case.jl`) in Reference mode and records what the page draws: axis lineouts, 2D maps and byte frames (`wake`, `frames`, `scan`, `grid`, `readout`), the witness gain over centres (`witness`), ForwardDiff sensitivities with central differences (`sensitivity`), and the wake objective timed on a backend (`backend`). It asserts nothing; `snapshots.jl table` compares the runs with the values the reports recorded (`reports/wp-045-wake-optimization/wake2d.json`, `wp-051-converged-optimization/convergence-tau8.22-focus118.0.json`, `wp-052-fixed-energy-optimization/witness2d.json`) and a rerun with the earliest run of its mode, and prints the table below.

## Results

`julia +1.13 --project=scripts scripts/optim/snapshots.jl table scripts/runs/optim-snapshots-*` after fetching the runs (Data). A gradient's difference is relative to its largest component; the GPU rows give the CPU's time over the GPU's, from one timing each. In the sensitivity rows "Against" is the central difference at h = 10⁻³ and, in brackets, how much smaller its error is than at h = 10⁻². A rerun row compares the results both runs hold (`RERUN_RESULTS` in `snapshots.jl`: J, gradients, finite differences, lineouts; inputs and timings left out), counts those with the same bits, and gives the largest difference relative to the largest magnitude of its own array (one lineout, one gradient; a single number against itself); a duration that a rerun repeats is not counted again among the durations. Rows of one commit and one CPU compare thread counts.

| Check | Run | Value | Against | Relative difference |
|---|---|---|---|---|
| WP-045's 7 × 7 scan, J at its 49 points | optim-snapshots-grid | 45 bitwise equal | wake2d.json grid | 2.2e-16 |
| WP-045's two BFGS paths, J at their 13 points | optim-snapshots-grid | 7 bitwise equal | wake2d.json optimizer | 2.54e-16 |
| J read at t = 185.31, WP-045's read-out, at its optimum | optim-snapshots-readout | 0.258646 | WP-045's J, 0.2586461504406337 | 2.15e-16 |
| largest J over the read-out times 150.2 to 215.0, and its time | optim-snapshots-readout | 0.259029 at t = 189.3 | J at t = 185.3 | 0.00148 |
| J read at t = 185.31, WP-045's read-out, at its optimum | optim-snapshots-readout-pod | 0.258646 | WP-045's J, 0.2586461504406337 | 2.15e-16 |
| largest J over the read-out times 150.2 to 215.0, and its time | optim-snapshots-readout-pod | 0.259029 at t = 189.3 | J at t = 185.3 | 0.00148 |
| slab J over 10 durations τ at λ₀/16, Δy = 4Δx: the largest | optim-snapshots-wake-base | 0.340333 at τ = 7.894 | WP-051's optimum τ = 7.894 | 0.0 |
| slab J over 10 durations τ at λ₀/32, Δy = 2Δx: the largest | optim-snapshots-wake-fine-1, optim-snapshots-wake-fine-2, optim-snapshots-wake-fine-3 | 0.3786 at τ = 8.219 | WP-051's optimum τ = 8.219 | 0.0 |
| slab J at WP-051's optimum, λ₀/32 × λ₀/16 | optim-snapshots-wake-fine-1, optim-snapshots-wake-fine-2, optim-snapshots-wake-fine-3 | 0.3786 | WP-051's 0.3786 at (8.2192, 118.0394) | 1.8e-12 |
| witness gain at WP-052's optimum, the frames' run | optim-snapshots-frames-witness | 14.0538 | WP-052's 14.0538 | 0.0 |
| witness gain at τ = 4.9356, n₀ = 0.072, centre 36.5 | optim-snapshots-witness | 14.0519 | WP-052's 14.0538 at its optimum | 0.000133 |
| sensitivity: J of the rebuilt case against the case's own J | optim-snapshots-sensitivity | 14.0538 | 14.0538 | 0.0 |
| sensitivity ∂J/∂z, a0: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 24.1 | 24.1 (98.2) | 2.55e-6 |
| sensitivity ∂J/∂z, duration: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 12.0 | 12.0 (93.6) | 1.34e-7 |
| sensitivity ∂J/∂z, waist: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 11.7 | 11.7 (103.0) | 2.14e-7 |
| sensitivity ∂J/∂z, focus: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 5.62 | 5.62 (12.5) | 4.47e-9 |
| sensitivity ∂J/∂z, delay: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 5.05 | 5.06 (78.6) | 0.000357 |
| sensitivity ∂J/∂z, chirp: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 0.334 | 0.334 (134.0) | 6.01e-11 |
| sensitivity ∂J/∂z, density: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | -3.49e-7 | 2.18e-5 (95.0) | 9.18e-7 |
| sensitivity ∂J/∂z, ramp: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 0.0507 | 0.0507 (5.47) | 1.57e-9 |
| sensitivity ∂J/∂z, vacuum: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 0.955 | 0.955 (38.0) | 5.3e-6 |
| sensitivity ∂J/∂z, u0: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 0.0669 | 0.0669 (102.0) | 9.67e-9 |
| sensitivity ∂J/∂z, center: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | 8.91e-5 | 0.00268 (99.7) | 0.000108 |
| sensitivity ∂J/∂z, length: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²) | optim-snapshots-sensitivity | -4.76 | -4.76 (100.0) | 5.8e-8 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float64, value, Reference: GPU against CPU | optim-snapshots-backend-cuda | 0.258646, 1.84× faster | 0.258646 | 8.58e-16 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float64, value, Fast: GPU against CPU | optim-snapshots-backend-cuda | 0.258646, 2.37× faster | 0.258646 | 8.58e-16 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float64, gradient, Reference: GPU against CPU (gradient: 9.9e-12) | optim-snapshots-backend-cuda | 0.258646, 2.23× faster | 0.258646 | 4.29e-16 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float64, gradient, Fast: GPU against CPU (gradient: 9.9e-12) | optim-snapshots-backend-cuda | 0.258646, 2.22× faster | 0.258646 | 4.29e-16 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float32, value, Reference: GPU against CPU | optim-snapshots-backend-cuda | 0.258647, 3.88× faster | 0.258647 | 2.73e-7 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float32, value, Fast: GPU against CPU | optim-snapshots-backend-cuda | 0.258647, 6.95× faster | 0.258647 | 9.11e-8 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float32, gradient, Reference: GPU against CPU (gradient: 0.00188) | optim-snapshots-backend-cuda | 0.258647, 3.56× faster | 0.258647 | 1.82e-7 |
| WP-045's J at λ₀/16, Δy = 4Δx, Float32, gradient, Fast: GPU against CPU (gradient: 0.00188) | optim-snapshots-backend-cuda | 0.258647, 3.31× faster | 0.258647 | 1.82e-7 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float64, value, Reference: GPU against CPU | optim-snapshots-backend-cuda | 0.260249, 5.02× faster | 0.260249 | 8.53e-16 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float64, value, Fast: GPU against CPU | optim-snapshots-backend-cuda | 0.260249, 3.24× faster | 0.260249 | 0.0 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float64, gradient, Reference: GPU against CPU (gradient: 5.93e-16) | optim-snapshots-backend-cuda | 0.260249, 4.26× faster | 0.260249 | 6.4e-16 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float64, gradient, Fast: GPU against CPU (gradient: 5.93e-16) | optim-snapshots-backend-cuda | 0.260249, 4.28× faster | 0.260249 | 6.4e-16 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float32, value, Reference: GPU against CPU | optim-snapshots-backend-cuda | 0.26025, 11.0× faster | 0.26025 | 9.05e-8 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float32, value, Fast: GPU against CPU | optim-snapshots-backend-cuda | 0.26025, 9.25× faster | 0.26025 | 2.72e-7 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float32, gradient, Reference: GPU against CPU (gradient: 2.75e-6) | optim-snapshots-backend-cuda | 0.26025, 10.3× faster | 0.26025 | 9.05e-8 |
| WP-045's J at λ₀/32, Δy = 2Δx, Float32, gradient, Fast: GPU against CPU (gradient: 2.75e-6) | optim-snapshots-backend-cuda | 0.26025, 10.1× faster | 0.26025 | 9.05e-8 |
| rerun of backend-cpu at 8adb434 on an AMD EPYC 9655 96-Core Processor, against dc36bb6 on an AMD EPYC 4565P 16-Core Processor: results with the same bits | optim-snapshots-backend-cpu-main | 2 of 32 | optim-snapshots-backend-cpu | 0.00322 |
| rerun of readout at 0a464cf on an AMD EPYC 9575F 64-Core Processor, against 0a464cf on an Intel(R) Xeon(R) Processor @ 2.10GHz: results with the same bits | optim-snapshots-readout-pod | 157 of 180 | optim-snapshots-readout | 3.21e-16 |
| rerun of readout at 5fbe850 on an Intel(R) Xeon(R) Processor @ 2.30GHz, against 0a464cf on an Intel(R) Xeon(R) Processor @ 2.10GHz: results with the same bits | optim-snapshots-readout-t1 | 29 of 180 | optim-snapshots-readout | 1.07e-15 |
| rerun of readout at 5fbe850 on an Intel(R) Xeon(R) Processor @ 2.30GHz, against 0a464cf on an Intel(R) Xeon(R) Processor @ 2.10GHz: results with the same bits | optim-snapshots-readout-t2 | 29 of 180 | optim-snapshots-readout | 1.07e-15 |
| rerun of readout at 5fbe850 on an Intel(R) Xeon(R) Processor @ 2.30GHz, against 0a464cf on an Intel(R) Xeon(R) Processor @ 2.10GHz: results with the same bits | optim-snapshots-readout-t4 | 29 of 180 | optim-snapshots-readout | 1.07e-15 |
| readout at 5fbe850 on an Intel(R) Xeon(R) Processor @ 2.30GHz, 2 threads against 1: results with the same bits | optim-snapshots-readout-t2 | 180 of 180 | optim-snapshots-readout-t1 | 0.0 |
| readout at 5fbe850 on an Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads against 1: results with the same bits | optim-snapshots-readout-t4 | 180 of 180 | optim-snapshots-readout-t1 | 0.0 |
| rerun of sensitivity at 8adb434 on an AMD EPYC 9655 96-Core Processor, against dc36bb6 on an AMD EPYC 4565P 16-Core Processor: results with the same bits | optim-snapshots-sens-main | 5 of 62 | optim-snapshots-sensitivity | 3.26e-7 |
| rerun of wake at 8adb434 on an AMD EPYC 9655 96-Core Processor, against 273d30f on an AMD EPYC 4565P 16-Core Processor: results with the same bits | optim-snapshots-wake-main | 5879 of 6050 | optim-snapshots-wake-fine-1 | 1.63e-14 |

## What the runs support, and what not

- **Supported:** every page number that repeats a report (above); that WP-051's τ gives the largest slab J of the ten durations (the "0.0" in that row holds by construction, since the durations include it); the sensitivity bars as derivatives of the case's J (FD agreement); the CPU against GPU agreement of J, and of the Float64 gradient.
- **Corrected on the page:** "the read-out series was repeated on a pod and came out bit for bit the same" becomes "its pictures came out the same and its J to 3·10⁻¹⁶". The two November runs differ in CPU (Intel Xeon at 2 threads, AMD EPYC 9575F at 8 threads). A4 promises the same bits across reruns, thread counts and launch shapes, and on one CPU the series keeps them at 1, 2 and 4 threads (the threads rows), so this is not a defect.
- **Not a finding:** that a `Dual{Float32,2}` run's J on the GPU equals the Float32 Fast run's and not the Reference run's. That holds at λ₀/16; at λ₀/32 the dual run's J equals the Reference run's. The Float32 runs' J takes four values at λ₀/16 (0.25864677 to 0.25864684) and five at λ₀/32 (0.26024963 to 0.26024975), 2.4·10⁻⁸ apart, so two runs agree or not by one such step, and the plain and the dual run are different element types, whose bits A4 does not tie together.
- **Reruns:** the reruns on `main` repeat the November results to roundoff, not bit for bit: 5879 of 6050 (wake; its laser-amplitude and density lineouts keep every bit), 5 of 62 (sensitivity) and 2 of 32 (CPU backend) results keep their bits. They ran at another commit, on another CPU, with another thread count; T-1307 checks the rebuilt witness case bit for bit on `main` itself. The read-out at `5fbe850` keeps the bits of the November run in 29 of its 180 values (another commit and CPU) and differs from it by at most 1.1·10⁻¹⁵.
- **Not shown by these runs:** that the WP-045 optimum moves with the read-out time is WP-051's gradient (recorded); the page's own read-out series shows J changing by 0.15 % between t = 185.3 and its largest value at t = 189.3. The Float32 GPU gradient at λ₀/16 is checked only against the CPU's, to 1.9·10⁻³, within Float32's own error there. The speed-ups are one timing each. The frames and the explorer pictures are 8-bit maps and are checked only by eye.

## Data

Each run directory's `published.toml` names its branch (`runs/optim-snapshots-1115` under `runs-1115/`; `runs/wp096-snapshots-main` and `runs/wp096-readout-threads` under `runs-1128/`) and the SHA-256 of every file; `scripts/rundata/run-data.sh fetch reports/wp-096-objective-snapshots/<runs-1115 or runs-1128>/<run>/published.toml` brings a run back into `scripts/runs/`. The page's own build (frames packed into the HTML) is outside the repository, with the page.

## Review

One independent pass (the Review row); its findings and what changed for each are in `wp-096-objective-snapshots/review.md`.
