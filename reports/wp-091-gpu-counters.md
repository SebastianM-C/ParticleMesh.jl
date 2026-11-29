# WP-091: what limits the step's kernels on an RTX 5090, from hardware counters

**Summary.**
- In the gradient runs (`Dual{Float32,4}`), register spilling holds most of the step. The kernels that spill are the 3D push (86 ms of a 209 ms kernel step), the 3D flux patch (77 ms) and the 2D flux patch (18 ms of 21 ms). Each one runs at the 255-register cap, with 15 % or less occupancy. In them, 33 %, 14 % and 70 % of the executed instructions are local-memory loads and stores. The 3D dual push moves 13.6 kB of DRAM traffic per particle; the Float32 push moves 104 B. It takes 115 times as long as the Float32 push, for a value 5 times as wide.
- In 3D Float32 the step is deposition: the flux patch (46 % of kernel time, 77 % of DRAM peak) and its reduction (24 %, 92 % of DRAM peak). Both are memory-bound and do not spill, so only less traffic would make them faster. The reduction is already at the bandwidth roofline.
- In 2D Float32, kernels fill only 24.5 % of the unprofiled step: 1.21 ms of 4.93 ms, over 200 dispatches. The rest is time between kernels. Of the kernel time, 38 % goes to the merge sort (48 latency-bound merge passes per step), because 2D keys stay below the 2²⁰ slots where the workspace switches to radix sort.
- The ranking of targets is below. Spill fixes in the dual push and both flux patches come first, then less deposition traffic in 3D, then the 2D Float32 launch gaps and sort.
- GPUDiagnostics' known-count check passed on the card: 131072 DFMA thread instructions per launch, as expected.

| | |
|---|---|
| Work package | WP-091 (`trace/wp/WP-091-gpu-hardware-counters.md`); goals A0, A6, A8 |
| Commit | `a0911a7` on `claude/project-thread-srxwpl` (the run's `manifest.toml`) |
| Run | `counters-5090` on `runs/counters-5090` at `cf831a8`; record `wp-091-gpu-counters/run/` (`manifest.toml`, `published.toml`, `known.toml`) |
| Input hashes | SHA-256 of every input in `wp-091-gpu-counters/run/manifest.toml` |
| Environment | Julia 1.13.4, KernelAbstractions CUDA on an RTX 5090 (driver 615.71.09, max clocks 3210 MHz SM, 14001 MHz memory; host AMD Ryzen 9 9950X), Nsight Compute 2026.3.1 through GPUDiagnostics 0.6.0 |
| Figures | `wp-091-gpu-counters/shares.png`, `sol.png`, `stalls.png`, `occupancy.png`, each with its JSON sidecar; per-cell tables `tables.md`; ranking `targets.md` |
| Status | not reviewed |

## Setup

`scripts/counters/study.jl collect` runs four cells of `scripts/counters/workload.jl`. Two use WP-068's 2D trapped-beam case (448 × 256 cells, 0.55 M particles, window at step 1099 of 1799). Two use WP-084's 3D case (224 × 128 × 128 cells, 7.4 M particles, window at step 596 or 601 of 985). Each case runs in Float32 and in `Dual{Float32,4}`, the element type of the optimization's gradient runs. A cell runs unprofiled to its window, times 20 steps (2D), 10 steps (3D Float32) or 5 steps (3D dual), then profiles 2 steps (2D) or 1 step (3D) inside GPUDiagnostics' `hw_counter_window`.

ncu runs the cell twice. The `time` pass collects only `gpu__time_duration.sum`, with no cache flush. The `detail` pass collects the `detailed` set plus warp-state and scheduler statistics, replayed per kernel with the caches flushed. Both passes run at the card's own clocks. `study.jl reduce` writes one row per kernel group (`kernel_name_stem`) into `kernels.json`. `scripts/counters/report.jl` makes the figures and tables from those files. Before the cells, the same job ran the known-count check (`probe_kernel.jl`, GPUDiagnostics' `counter_probe`).

## Results

`julia +1.13 --project=scripts scripts/counters/report.jl reports/wp-091-gpu-counters 5090=scripts/runs/counters-5090` writes `targets.md`, pasted unchanged below. The table lists every kernel group above 5 % of its cell's kernel time, ordered by its time per step. Time and share come from the `time` pass; the other columns come from the `detail` pass. "DRAM bytes per particle" is one dispatch's DRAM reads plus writes, divided by the particles alive in all species. "Local-memory instructions" are local loads and stores as a share of executed instructions: register spills, plus any stack arrays.

| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per dispatch | local-memory instructions % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.41 | 41.3 | 2.0 | 74.0 | 13563 | 33.1 | 255 | 15.2 | memory_bound |
| 5090 3d-dual4 | flux_patch_3d_kernel | 77.42 | 37.0 | 20.0 | 75.0 | 861 | 13.8 | 255 | 13.2 | memory_bound |
| 5090 3d-dual4 | flux_reduce_3d_kernel | 27.24 | 13.0 | 6.0 | 95.2 | 1025 | 0.0 | 40 | 72.0 | memory_bound |
| 5090 2d-dual4 | flux_patch_2d_kernel | 18.03 | 87.4 | 2.0 | 27.7 | 8567 | 70.3 | 255 | 9.4 | occupancy_limited |
| 5090 3d-f32 | flux_patch_3d_kernel | 11.17 | 45.9 | 6.0 | 77.0 | 345 | 7.2 | 163 | 19.5 | memory_bound |
| 5090 3d-f32 | flux_reduce_3d_kernel | 5.75 | 23.6 | 6.0 | 92.4 | 205 | 0.0 | 40 | 73.2 | memory_bound |
| 5090 3d-f32 | gather_all_kernel | 2.06 | 8.5 | 5.0 | 82.4 | 141 | 0.0 | 40 | 82.6 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.3 | 24.0 | 48.6 | 15 | 0.0 | 39 | 95.4 | memory_bound |
| 5090 2d-f32 | flux_patch_2d_kernel | 0.39 | 32.3 | 2.0 | 12.4 | 68 | 4.0 | 162 | 11.3 | occupancy_limited |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 30.1 | 48.0 | 16.9 | 7 | 0.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.1 | 7 | 0.0 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.3 | 5.0 | 78.2 | 46 | 0.0 | 40 | 76.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.1 | 42.0 | 0.6 | 0 | 0.0 | 22 | 38.0 | latency_bound |

| cell | unprofiled ms per step | kernel ms per step | kernel time % of the step | dispatches per step |
|---|---|---|---|---|
| 5090 2d-dual4 | 17.93 | 20.64 | 115.1 | 203.0 |
| 5090 2d-f32 | 4.93 | 1.21 | 24.5 | 200.0 |
| 5090 3d-dual4 | 215.75 | 209.35 | 97.0 | 364.0 |
| 5090 3d-f32 | 26.66 | 24.32 | 91.2 | 347.0 |

**Optimization targets, ranked by the step time they hold in the runs the optimization makes:**

1. **The 3D dual push spills (86 ms of the 3D gradient step).** It needs more than 255 registers per thread, and its spill traffic makes it "memory-bound": 13.6 kB of DRAM traffic per particle against 104 B in Float32. Moving about five times the Float32 bytes would take a few milliseconds at the same bandwidth. That figure is an estimate, not a measurement. Holding fewer dual values live at once, for example by splitting the partials across passes, is a design question for a follow-up.
2. **The 3D dual flux patch (77 ms, 20 dispatches per step from the plane split).** It also runs at 255 registers, with 13.8 % local-memory instructions and `lg_throttle` as its top stall.
3. **The 2D dual flux patch (18 ms of the 2D gradient step's 21 ms).** 70 % of its executed instructions are local-memory accesses. Its DRAM throughput is low (27.7 %) because it waits on those accesses (`long_scoreboard`, `lg_throttle`), not on bandwidth.
4. **3D deposition traffic, in both element types.** The flux reduction runs at 92 to 95 % of DRAM peak and the Float32 patch at 77 %. Only fewer bytes would help: a patch layout with fewer values per bin, or a patch and reduction that share their data, and both are untested here.
5. **The 2D Float32 step's gaps between kernels and its sort.** Kernels fill only a quarter of that step, so about 18 µs per dispatch go elsewhere. These counters cannot say where: launch latency, host work or synchronizations; a timeline trace would. The merge sort, 0.46 ms per step, is latency-bound. `key_sort_alg` picks radix sort only from 2²⁰ slots, and radix sort at the 2D case's size was not tried here.

The per-cell tables in `tables.md` give each group's L1 and L2 hit rates, theoretical occupancy and top three stalls. The figures show the time by phase (`shares.png`), SM against memory throughput (`sol.png`), stall reasons (`stalls.png`) and occupancy with registers (`occupancy.png`).

## Verification

- GPUDiagnostics' known count: launches 2 and 3 of `counter_probe` counted 131072 DFMA thread instructions each, as expected (`run/known.toml`).
- Each cell's `time` pass and `detail` pass found the same kernel groups (`groups_only_in_time` is empty) with the same dispatch counts.
- The collection path was run on the CPU first, with a stand-in for ncu, before it went back on the card. All three cells it covered ran both passes. The card's first attempt (2026-11-28) stopped at an unbound keyword default in `collect_cell`, fixed in `a0911a7`.

## Not shown, and open points

- In the 2D dual cell, the profiled kernel time (20.6 ms per step) exceeds the unprofiled step (17.9 ms) by 15 %, which these data do not explain. The other cells stay below their step time. The ranking does not depend on this gap, but the cell's seconds should not be compared with a timed run.
- Times come from 1 or 2 profiled steps at one point of each run. Shares at other points of a run, where more particles are trapped or born, can differ.
- The RTX 4080 SUPER was not profiled. Its driver restricts counters to administrators, and the owner set it aside for now.
- "memory_bound" in the limiter column is GPUDiagnostics' label from SM and memory throughput alone. For the spilling kernels, most of that traffic is spills, which the local-memory column shows.

## Data

`scripts/rundata/run-data.sh fetch reports/wp-091-gpu-counters/run/published.toml` brings back `scripts/runs/counters-5090/`: each cell's `kernels.json` (one row per group, with the duration-weighted mean of every counter of the detail export), the workload records, the logs and the manifest. The raw ncu exports (`*_ncu.csv`, `*.ncu-repz`) stayed on the profiling machine, since they can carry machine details.
