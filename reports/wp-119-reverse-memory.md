# WP-119: the 3D reverse pass without a garbage collection for every tape

**Summary.**
- The gradient of the trapped 3D case (985 steps, λ₀/16) takes 188 s on an RTX 5090 with 12 host checkpoints. WP-086 measured 628 s for it (`reports/wp-086-reverse-3d-memory.md`), before the integer deposit (WP-116) and the two changes below.
- Page-locked host checkpoints, in the engine: their copies take 16 s instead of 38 s over 300 steps.
- Freeing each kernel's tape as soon as the reverse kernel has read it: 3 full garbage collections instead of 38, and 13 s less over 300 steps. This change belongs in the KernelAbstractions fork's reverse rule and is not there yet. Here it is an override in the driver.
- The gradient agrees with `Dual{Float32,4}` to 3.4·10⁻⁶ to 6.4·10⁻⁶ relative over the 985 steps.
- With 4 parameters forward mode stays faster: the same 985 steps with duals take about 27 s (27 ms per step).

| | |
|---|---|
| Work package | WP-119 (`trace/wp/WP-119-reverse-without-collections.md`); goals A0, A7 |
| Code | `scripts/enzyme/probes/reverse_memory.jl` at commit `5df0cd43`, `dirty = false`; the duals from `scripts/fast3d/trapped.jl` at `7dd65659` |
| Runs | `wp-119-reverse-memory/wp119-reverse-5090` (`result.toml`, `manifest.toml`), `wp-116-fixed-point-deposit/wp116e-3d-p4-new` |
| Input hashes | SHA-256 of `result.toml` and of the fork's rule in `manifest.toml` |
| Environment | Julia 1.13.5; Enzyme 0.13.221, KernelAbstractions 0.10.8 (the fork); one rented NVIDIA GeForce RTX 5090, AMD EPYC 7V13 host, two Julia threads, CPU tests running on other cores |
| Status | measured, one run per row, no independent review |

## Results

One process, 12 checkpoints in host memory. "pin" is page-locked checkpoints, "free" the early release of the tape.

| steps | variant | seconds | in collections | full collections | saves | loads | peak |
|---|---|---|---|---|---|---|---|
| 300 | pin | 76.1 | 21.8 | 38 | 6.1 | 9.4 | 25.57 GiB |
| 300 | free | 84.1 | 5.5 | 3 | 14.5 | 23.7 | 20.91 GiB |
| 300 | free-pin | 62.8 | 5.7 | 3 | 6.3 | 9.7 | 22.26 GiB |
| 985 | free-pin | 188.3 | 14.8 | 3 | 15.4 | 30.5 | 21.26 GiB |

A plain step took 6.8 ms in the same process.

The gradient of the trapped energy with respect to the four free parameters, after 985 steps:

| parameter | reverse | `Dual{Float32,4}` | relative difference |
|---|---|---|---|
| duration | -4.2867894e-4 | -4.2868170e-4 | 6.4e-6 |
| waist | -9.2686385e-4 | -9.2686899e-4 | 5.5e-6 |
| focus | 8.5804608e-4 | 8.5804315e-4 | 3.4e-6 |
| density | 0.63643536 | 0.63643259 | 4.4e-6 |

## Not shown

- The variant with neither change (`base`). It ran first, and its 721 s hold the compilation of the reverse pass. Its copies took 41.9 s.
- After 300 steps nothing is trapped yet, so the gradient of those runs is zero. They compare times only.
- The engine's deposit at this commit had the check that made it slower by about 1.3 ms per launch (fixed at `2821b55a`), so the times are upper bounds for the current engine.
- 28 plain steps per reverse step remain. Where that time goes was not profiled again.
