# WP-096: what the deposition deep dive's runs support

**Summary.**
- The deep dive's unreviewed findings are ratios of benchmark rows; `scripts/deposition/summary.jl` prints them from its 17 November runs and from reruns on `main` on 28 November (RTX 4080 SUPER, and the 4-thread Intel Xeon cloud VM).
- Supported: sorting the keys with `sort!` is never slower than `sortperm!` (1.08 to 2.6 times faster on every device); radix against merge is a choice by size and card (0.33 at 57 thousand particles, up to 1.64 at 3.6 million); in 3D the register patch by nearest-node bins beats 4-wide atomics in Float32 by 2.5 to 5.2 times and the same patch by cells by 1.6 to 2.9 times; in 3D duals want about two planes per launch on a GPU and floats all planes in one launch.
- Not supported as stated: tiles are the best deposit on the CPU (every case) but not "the worst on a GPU" for duals, where they beat the engine's patch; in 3D Float64 on the two consumer cards atomics beat the patch (0.60 to 0.83); one component per launch does not help the engine's 2D patch (1.11 to 2.3 times slower on both machines measured).
- New on `main`: the engine's 2D Reference deposit with duals on the GPU is 3 times slower than on 17 November and 3 to 5 times slower than the prototype kernel doing the same sums (#607).
- Not shown by these runs: the memory estimate for 256³, the 2D sort from the last order, and Fast mode in 2D.

| | |
|---|---|
| Work package | WP-096 (`trace/wp/WP-096-study-reviews-deposition-snapshots.md`); goals A0, A2, A4, A8; the deep dive's items 1 to 3 are WP-041's and were reviewed there |
| Commits | 17 November: the deep dive's branch at `7741bab`, `138f205`, `c0d45d3`, `db04b92`, `e7e28f1`, `007b20d` (each run's `manifest.toml`); 28 November: `ea37c09` (RTX 4080 SUPER) and `17c6db4` (Intel Xeon), this PR's branch on `main` at `218e633`, both clean |
| Runs | 17 November: `runs-1117/<device>/<run>/` (30 run directories); 28 November: `runs-1128/<run>/` (five run directories) |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` |
| Environment | Julia 1.13.4 (1.13.3 on the RTX 4080 SUPER); KernelAbstractions CUDA on an H100 NVL, an RTX 4090 and an RTX 4080 SUPER (8 threads on the host); KernelAbstractions CPU on an Intel Xeon at 2.30 GHz and at 2.10 GHz (4 vCPUs of cloud VMs) |
| Figures | none; the numbers are the runs' `bench2d.json` and `bench3d.json` |
| Status | REVIEW-STATUS |
| Review | REVIEW-ROW |

## Setup

`bench2d.jl` times, on states of WP-045's case at sizes S (224 × 64 cells, 4 per cell), M (448 × 128, 16 per cell) and L (448 × 512, 16 per cell), the engine's sorts and 2D `deposit_flux!` next to the study's prototypes (`proto.jl`); `bench3d.jl` does the same on a uniform 3D state with 8 particles per cell, with the engine's 3D `deposit_flux!` by cells and by nearest-node bins and per number of planes per launch. Every time is the least of several calls on one state; every variant's current is checked against the engine's before it is timed (`DIFFERENCES ABOVE ROUNDOFF` in a log would say otherwise, and no log has it). `check.jl` (T-1300 to T-1302) checks the same variants against the engine and discrete continuity on the CPU. A claim is the ratio a/b of two rows of one run, so a ratio above 1 means b is faster ("the least of the tiles" is over every tile size and, on the CPU, both launch shapes; T-1304 checks the arithmetic on synthetic runs); the 17 November runs have the prototypes and the engine of that day, the 28 November runs the engine of `main`.

## Results

`julia +1.13 --project=scripts scripts/deposition/summary.jl <every run directory>` after fetching the runs (Data). `--detail` gives each ratio with its run and case, which the text below quotes.

- T2: 2D tiles against the engine's patch (above 1: the patch is faster)
- C2: 2D duals: the engine's patch against one component per launch
- C2b: 2D duals, nearest-node bins: factored stencil, all components, against one component per launch
- C2e: 2D, the engine as it is: one component per launch against all three in one
- A3: 3D prototype: 4-wide atomics on sorted particles against the register patch by nearest-node bins
- A3r: 3D prototype: the same atomics on particles in random order against the same patch
- A3e: 3D engine: Fast() on sorted particles against Reference() by node bins
- A3er: 3D engine: Fast() on particles in random order against Reference() by node bins
- P3: 3D duals: all planes in one launch against two planes per launch (prototype)
- P3t: 3D duals: the least of the tiles against two planes per launch (prototype)
- P3f: 3D floats: two planes per launch against all planes in one (prototype)
- P3e: 3D engine by node bins: one plane per launch against the default
- P3e2: 3D engine by node bins: two planes per launch against the default
- B3e: 3D engine: Reference() by cells against by node bins
- R: the keys' merge sort against their radix sort (above 1: radix is faster)
- K: sortperm! of the keys against the faster sort! of them

| Claim | Date | Device | Kind | Ratio a/b | Cases | Runs |
|---|---|---|---|---|---|---|
| T2 | 2026-11-17 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 0.74 to 0.84 | size S, size M; Float32, Float64 | 2 |
| T2 | 2026-11-17 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.28 to 0.38 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 2 |
| T2 | 2026-11-17 | NVIDIA H100 NVL | floats | 1.43 to 3.67 | size L; Float32, Float64 | 2 |
| T2 | 2026-11-17 | NVIDIA H100 NVL | duals | 0.65 to 1.16 | size L; Dual{Float32,2}, Dual{Float64,2} | 2 |
| T2 | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 0.98 to 6.53 | size S, size M, size L; Float32, Float64 | 1 |
| T2 | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 0.39 to 1.98 | size S, size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| T2 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 0.53 to 0.76 | size S, size M; Float32, Float64 | 1 |
| T2 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.32 to 0.52 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| T2 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.76 to 10.2 | size M, size L; Float32, Float64 | 1 |
| T2 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 0.13 to 0.34 | size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2 | 2026-11-17 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.87 to 1.15 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 2 |
| C2 | 2026-11-17 | NVIDIA H100 NVL | duals | 2.06 to 3.13 | size L; Dual{Float32,2}, Dual{Float64,2} | 2 |
| C2 | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 1.56 to 5.3 | size S, size M, size L; Dual{Float32,2}, Dual{Float64,2} | 2 |
| C2 | 2026-11-17 | Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads | duals | 0.79 to 0.92 | size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.61 to 0.75 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 6.82 to 16.2 | size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2b | 2026-11-17 | NVIDIA H100 NVL | duals | 1.2 to 2.6 | size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2b | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 0.87 to 2.01 | size S, size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2b | 2026-11-17 | Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads | duals | 0.72 to 0.76 | size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2b | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.65 to 0.87 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2b | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 0.98 to 1.67 | size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 1.47 to 2.3 | size S, size M; Float32, Float64 | 1 |
| C2e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 1.17 to 1.84 | size S, size M; Dual{Float32,2}, Dual{Float64,2} | 1 |
| C2e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.35 to 2.16 | size M, size L; Float32, Float64 | 1 |
| C2e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.11 to 1.29 | size M, size L; Dual{Float32,2}, Dual{Float64,2} | 1 |
| A3 | 2026-11-17 | NVIDIA H100 NVL | floats | 3.25 to 5.2 | 128×128×128, 8 per cell, 256×256×256, 8 per cell; Float32, Float64 | 2 |
| A3 | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 0.7 to 2.92 | 64×64×64, 8 per cell, 128×128×128, 8 per cell; Float32, Float64 | 2 |
| A3 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 2.08 to 3.59 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| A3 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 0.6 to 3.28 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| A3r | 2026-11-17 | NVIDIA H100 NVL | floats | 4.64 to 12.2 | 128×128×128, 8 per cell, 256×256×256, 8 per cell; Float32, Float64 | 2 |
| A3r | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 0.78 to 3.33 | 64×64×64, 8 per cell, 128×128×128, 8 per cell; Float32, Float64 | 2 |
| A3r | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 4.89 to 8.15 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| A3r | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 0.58 to 3.52 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| A3e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 3.41 to 3.92 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| A3e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 0.71 to 3.51 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| A3er | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 10.5 to 12.7 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| A3er | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 0.77 to 6.44 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| P3 | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 2.91 to 3.03 | 64×64×64, 8 per cell, 96×96×96, 8 per cell; Dual{Float32,3} | 2 |
| P3 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.77 | 48×48×48, 8 per cell; Dual{Float32,3} | 1 |
| P3 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.86 | 64×64×64, 8 per cell; Dual{Float32,3} | 1 |
| P3t | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 3.13 to 5.06 | 64×64×64, 8 per cell, 96×96×96, 8 per cell; Dual{Float32,3} | 2 |
| P3t | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.23 | 48×48×48, 8 per cell; Dual{Float32,3} | 1 |
| P3t | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 2.59 | 64×64×64, 8 per cell; Dual{Float32,3} | 1 |
| P3f | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 1.47 to 1.81 | 64×64×64, 8 per cell, 128×128×128, 8 per cell; Float32, Float64 | 2 |
| P3f | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 1.61 to 1.87 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| P3f | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.55 to 2.2 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| P3e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 2.29 to 2.7 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| P3e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 1.38 | 48×48×48, 8 per cell; Dual{Float32,3} | 1 |
| P3e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 2.58 to 3.51 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| P3e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.2 | 64×64×64, 8 per cell; Dual{Float32,3} | 1 |
| P3e2 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 1.44 to 1.81 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| P3e2 | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 0.99 | 48×48×48, 8 per cell; Dual{Float32,3} | 1 |
| P3e2 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.62 to 2.06 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| P3e2 | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 0.97 | 64×64×64, 8 per cell; Dual{Float32,3} | 1 |
| B3e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 1.59 to 2.88 | 48×48×48, 8 per cell; Float32, Float64 | 1 |
| B3e | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 2.51 | 48×48×48, 8 per cell; Dual{Float32,3} | 1 |
| B3e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.55 to 2.25 | 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 2 |
| B3e | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.93 | 64×64×64, 8 per cell; Dual{Float32,3} | 1 |
| R | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 0.33 to 1.46 | size S, size M, size L, 64×64×64, 8 per cell, 128×128×128, 8 per cell, 192×192×192, 8 per cell; Float32, Float64 | 4 |
| R | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 0.95 to 1.31 | 64×64×64, 8 per cell, 96×96×96, 8 per cell; Dual{Float32,3} | 2 |
| R | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.1 to 1.63 | size M, size L, 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 3 |
| R | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.1 to 1.64 | size M, size L, 64×64×64, 8 per cell; Dual{Float32,2}, Dual{Float64,2}, Dual{Float32,3} | 2 |
| K | 2026-11-17 | NVIDIA GeForce RTX 4090 | floats | 1.08 to 2.6 | size S, size M, size L, 64×64×64, 8 per cell, 128×128×128, 8 per cell, 192×192×192, 8 per cell; Float32, Float64 | 4 |
| K | 2026-11-17 | NVIDIA GeForce RTX 4090 | duals | 1.12 to 2.03 | 64×64×64, 8 per cell, 96×96×96, 8 per cell; Dual{Float32,3} | 2 |
| K | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | floats | 1.18 to 1.92 | size S, size M, 48×48×48, 8 per cell; Float32, Float64 | 2 |
| K | 2026-11-28 | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads | duals | 1.3 to 1.95 | size S, size M, 48×48×48, 8 per cell; Dual{Float32,2}, Dual{Float64,2}, Dual{Float32,3} | 2 |
| K | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | floats | 1.14 to 2.32 | size M, size L, 128×128×128, 8 per cell, 64×64×64, 8 per cell; Float32, Float64 | 3 |
| K | 2026-11-28 | NVIDIA GeForce RTX 4080 SUPER | duals | 1.13 to 2.34 | size M, size L, 64×64×64, 8 per cell; Dual{Float32,2}, Dual{Float64,2}, Dual{Float32,3} | 2 |

## What the runs support, and what not

- **The sort (R, K).** `sort!` of the keys against `sortperm!` (K) is 1.08 to 2.6 on every device and case, and from 3.6 million particles 1.9 to 2.6 on the GPUs. Radix against merge (R) is 0.33 at size S, 0.84 at size M and 0.95 at 64³ on the RTX 4090, and 1.10 at size M and 1.23 at 64³ on the RTX 4080 SUPER, so where radix starts to win differs by card; the engine's switch at 2^20 slots (`key_sort_alg`) puts 64³ on radix, which costs the RTX 4090 3 to 5 % there. Supported as "a setting per size"; the size is per card.
- **3D register patch against atomics (A3, A3e).** Float32: 4.8 to 5.2 on the H100 NVL, 2.6 to 2.9 on the RTX 4090, 2.5 to 3.3 on the RTX 4080 SUPER (the engine: 3.3 to 3.5), 3.6 on the CPU. Float64: 3.3 to 3.7 on the H100 NVL, but 0.70 to 0.83 on the RTX 4090 and 0.60 on the RTX 4080 SUPER (the engine: 0.71), where atomics are faster. "3 to 5 times faster in Float32" is supported; it does not extend to Float64 on consumer cards. Particles in random order (A3r) make the atomics 0.97 to 2.4 times as dear as sorted ones, the most on the H100 NVL at 256³ and on the CPU.
- **Nearest-node bins in 3D (B3e).** The engine's patch by cells is 1.55 to 2.9 times slower than by node bins, floats and duals, on both machines. Supported.
- **Planes per launch in 3D (P3, P3t, P3f, P3e, P3e2).** On a GPU, duals in one launch are 2.9 to 3.0 (RTX 4090) and 1.9 (RTX 4080 SUPER) times slower than two planes per launch, and the best tiles 3.1 to 5.1 and 2.6 times slower; floats in two planes are 1.5 to 2.2 times slower than in one. The engine's default matches: two planes cost duals 0.97 to 0.99 of the default and floats 1.4 to 2.1 times. The deep dive's "3.8 times faster than one launch" is against its first kernel (one launch per component, 37.7 against 9.9 ms at 64³ on the RTX 4090), not against the straight-line kernel in one launch. On the CPU the order reverses: one launch is faster for duals (0.77) and tiles 4 times faster (0.23).
- **Tiles (T2).** On the CPU the tiles beat the engine's patch in every case, 0.28 to 0.84. On the GPUs they lose in floats (1.4 to 10.2, except 0.98 for Float64 at size S on the RTX 4090); in duals they beat the engine's patch on 28 November (0.13 to 0.34 on the RTX 4080 SUPER) and on 17 November did in `Dual{Float64,2}` (0.39 to 0.65) but not always in `Dual{Float32,2}` (0.93 to 1.98); against the prototype's best patch they lose (at size L on the RTX 4080 SUPER, `Dual{Float32,2}`: 18.0 ms for the best tiles, 3.5 ms for the patch). "The worst on a GPU" holds against the best patch, not against the engine's.
- **Components per launch in 2D (C2, C2b, C2e).** The engine's `components` option makes its patch slower everywhere measured: one per launch 1.35 to 2.3 times in floats and 1.11 to 1.84 in duals (C2e), which agrees with `flux_components_2d`'s docstring (an RTX 5090 run) and not with the deep dive's "duals want 2 and 3". Among the prototypes, one component per launch against the factored stencil with nearest-node bins (C2b) is 1.59 to 2.6 on the GPUs for `Dual{Float64,2}` at sizes M and L (the split faster), 0.94 to 1.2 for `Dual{Float32,2}` (about level), and 0.65 to 0.87 on the CPU (the split slower). C2 on 28 November (6.8 to 16.2 on the RTX 4080 SUPER) measures #607, not the split.
- **#607.** At size L on the RTX 4080 SUPER the engine's 2D Reference deposit takes 60.3 ms in `Dual{Float32,2}` and 215 ms in `Dual{Float64,2}`, against 19.8 and 97.5 ms on 17 November on the same card (`runs/deposition-deep-dive-1117`, `deposition-rtx4080super`, not in the table: its directory name carries no date) and 12.4 and 72.2 ms for the prototype with the same bins today. Floats and the CPU are not affected. Not bisected.
- **Not shown by these runs.** The memory needed at 256³ is an estimate from array sizes, not a measured footprint; on the RTX 4080 SUPER (16 GB) the benchmark at 128³ with 8 per cell ran only in Float32 (out of memory in Float64 and `Dual{Float32,3}`), which measures the benchmark's buffers, not the engine's. The 2D sort from the last order and Fast mode in 2D are WP-041's and were reviewed there. Every number is one run per case; the CPU rows are from shared cloud VMs.

## Data

Each run directory's `published.toml` names its run branch and the SHA-256 of every file: `runs/deposition-deep-dive-1117` for 17 November (one `published.toml` per device under `runs-1117/`), `runs/wp096-gpu-4080super` and `runs/wp096-cpu-xeon-main` for 28 November. `scripts/rundata/run-data.sh fetch reports/wp-096-deposition-study/runs-<day>/<path>/published.toml` brings a run back into `scripts/runs/`. The deep dive itself is a Claude Doc outside the repository and cites this report.

REVIEW-SECTION
