# WP-091: what limits the step's kernels on an RTX 5090, from hardware counters

**Summary.**
- In the gradient runs (`Dual{Float32,4}`), local memory holds most of the step. The kernels that use it are the 3D push (86 ms of 209 ms of kernel time per step), the 3D flux patch (77 ms) and the 2D flux patch (18 ms of 21 ms). Each one runs at the 255-register cap, with 15 % or less occupancy. Local loads and stores are 33 %, 14 % and 70 % of their executed instructions, and only 8 %, 6 % and 2 % are register spills. The rest is local memory the compiler placed there for another reason, most likely arrays or structs indexed at run time (inferred, not measured).
- The 3D dual push moves 15.3 kB of DRAM traffic per particle per step, against 109 B for the Float32 push, and takes 119 times as long, for a value 5 times as wide.
- In 3D Float32 the step is deposition: the flux patch (46 % of kernel time, 77 % of DRAM peak) and its reduction (24 %, 92 % of DRAM peak). The reduction is at the bandwidth roofline, so only fewer bytes would make it faster. The patch also runs at 19.5 % occupancy with 77 % of its lanes active.
- In 2D Float32 the step takes 1.75 ms without the profiler, and kernels fill 1.21 ms of it in 200 dispatches; 38 % of that kernel time is the merge sort.
- No kernel uses global atomics; shared atomics appear only in the 3D radix sort.
- GPUDiagnostics' known-count check passed on the card.

| | |
|---|---|
| Work package | WP-091 (`trace/wp/WP-091-gpu-hardware-counters.md`); goals A0, A6, A8 |
| Commit | data from `a0911a7` (the run's `manifest.toml`); figures and tables from `scripts/counters/report.jl` at this report's commit |
| Run | `counters-5090` on `runs/counters-5090` at `cf831a8`; record `wp-091-gpu-counters/run/` (`manifest.toml`, `published.toml`, `known.toml`); step timings without ncu in `wp-091-gpu-counters/plain/` (the same workload at `a0911a7`, two runs per cell) |
| Input hashes | SHA-256 of the engine sources, both manifests, the study scripts and the case files in `wp-091-gpu-counters/run/manifest.toml`; `lib/Wakefields`, which the cases load, is hashed only from the next run on |
| Environment | Julia 1.13.4, KernelAbstractions CUDA on an RTX 5090 (driver 615.71.09, max clocks 3210 MHz SM, 14001 MHz memory; host AMD Ryzen 9 9950X), Nsight Compute 2026.3.1 through GPUDiagnostics 0.6.0 |
| Figures | `wp-091-gpu-counters/shares.png`, `sol.png`, `stalls.png`, `occupancy.png`, each with its JSON sidecar; per-cell tables `tables.md`; ranking `targets.md` |
| Status | not reviewed |

## Setup

`scripts/counters/study.jl collect` first runs GPUDiagnostics' known-count check (`probe_kernel.jl`, `counter_probe`) and stops if it fails. It then runs four cells of `scripts/counters/workload.jl`. Two use WP-068's 2D trapped-beam case (448 × 256 cells, 0.55 M particles, window at step 1099 of 1799). Two use WP-084's 3D case (224 × 128 × 128 cells, 7.4 M particles, window at step 596 or 601 of 985). Each case runs in Float32 and in `Dual{Float32,4}`, the element type of the optimization's gradient runs. A cell runs to its window, times 20 steps (2D), 10 steps (3D Float32) or 5 steps (3D dual), then profiles 2 steps (2D) or 1 step (3D) inside GPUDiagnostics' `hw_counter_window`.

Each cell also ran twice without ncu, for its step time alone. ncu runs each cell twice. The `time` pass collects only `gpu__time_duration.sum`, with no cache flush. The `detail` pass collects the `detailed` set plus warp-state and scheduler statistics, replayed per kernel with the caches flushed. Both passes run at the card's own clocks. `study.jl reduce` writes one row per kernel group (`kernel_name_stem`) into `kernels.json`, and `scripts/counters/report.jl` makes the figures and tables from those files. The measures are defined in `report.jl`'s docstrings. The main ones are:
- Local-memory instructions: local loads and stores (`smsp__sass_inst_executed_op_local_{ld,st}`) as a share of executed instructions.
- Spills: `sass__inst_executed_register_spilling` as a share of executed instructions, which is a part of the local-memory share.
- Active lanes: threads per executed warp instruction, over 32.
- DRAM bytes per particle per step: the detail pass's DRAM throughput times kernel time, over the window's steps and the particles alive in all species.
- Registers: the largest count among a group's specializations.

## Results

`julia +1.13 --project=scripts scripts/counters/report.jl reports/wp-091-gpu-counters 5090=scripts/runs/counters-5090` writes `targets.md`, pasted unchanged below. It lists every kernel group above 5 % of its cell's kernel time, ordered by time per step. Time and share come from the `time` pass, the other columns from the `detail` pass.

| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per step | local-memory instructions % | of which spills % | active lanes % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.41 | 41.3 | 2.0 | 74.0 | 15274 | 33.1 | 8.1 | 99.8 | 255 | 15.2 | memory_bound |
| 5090 3d-dual4 | flux_patch_3d_kernel | 77.42 | 37.0 | 20.0 | 75.0 | 13869 | 13.8 | 6.2 | 71.6 | 255 | 13.2 | memory_bound |
| 5090 3d-dual4 | flux_reduce_3d_kernel | 27.24 | 13.0 | 6.0 | 95.2 | 6147 | 0.0 | 0.0 | 88.8 | 40 | 72.0 | memory_bound |
| 5090 2d-dual4 | flux_patch_2d_kernel | 18.03 | 87.4 | 2.0 | 27.7 | 15755 | 70.3 | 2.4 | 58.6 | 255 | 9.4 | occupancy_limited |
| 5090 3d-f32 | flux_patch_3d_kernel | 11.17 | 45.9 | 6.0 | 77.0 | 2032 | 7.2 | 0.0 | 76.9 | 163 | 19.5 | memory_bound |
| 5090 3d-f32 | flux_reduce_3d_kernel | 5.75 | 23.6 | 6.0 | 92.4 | 1233 | 0.0 | 0.0 | 90.5 | 40 | 73.2 | memory_bound |
| 5090 3d-f32 | gather_all_kernel | 2.06 | 8.5 | 5.0 | 82.4 | 394 | 0.0 | 0.0 | 100.0 | 40 | 82.6 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.3 | 24.0 | 48.6 | 242 | 0.0 | 0.0 | 100.0 | 39 | 95.4 | memory_bound |
| 5090 2d-f32 | flux_patch_2d_kernel | 0.39 | 32.3 | 2.0 | 12.4 | 151 | 4.0 | 0.0 | 60.4 | 162 | 11.3 | occupancy_limited |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 30.1 | 48.0 | 16.9 | 312 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.1 | 30 | 0.0 | 0.0 | 99.9 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.3 | 5.0 | 78.2 | 190 | 0.0 | 0.0 | 100.0 | 40 | 76.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.1 | 42.0 | 0.6 | 2 | 0.0 | 0.0 | 90.3 | 22 | 38.0 | latency_bound |

![Kernel time per step by phase, for each cell](wp-091-gpu-counters/shares.png)

**Optimization targets, ranked by the step time they hold in the runs the optimization makes:**

1. **The 3D dual push (86 ms of the 3D gradient step's kernel time).** It runs at the 255-register cap, and a third of its instructions touch local memory, a quarter of those as spills. That traffic makes it "memory-bound" at 15.3 kB per particle per step, against 109 B in Float32. Moving five times the Float32 bytes would take a few milliseconds at the same bandwidth; that figure is an estimate, not a measurement. The next step is to find which source lines the non-spill local memory comes from, and then to hold fewer dual values live at once.
2. **The 3D dual flux patch (77 ms, 20 dispatches per step from the plane split).** It also runs at 255 registers, with 13.8 % local-memory instructions and `lg_throttle` as its top stall.
3. **The 2D dual flux patch (18 ms of the 2D gradient step's 21 ms of kernel time).** 70 % of its executed instructions are local loads and stores, almost none of them spills. Its DRAM throughput is low (27.7 %) because it waits on those accesses (`long_scoreboard`, `lg_throttle`), not on bandwidth.
4. **3D deposition traffic, in both element types.** The flux reduction runs at 92 to 95 % of DRAM peak, so it needs fewer bytes: a patch layout with fewer values per bin, or a patch and reduction that share their data. Neither is tested here. The Float32 patch is at 77 % of DRAM peak but also at 19.5 % occupancy with 77 % active lanes, so more parallel work per bin may help it too.
5. **The 2D Float32 step's sort, and its time outside kernels.** The merge sort takes 0.46 ms of the 1.75 ms step in 48 latency-bound merge passes, because `key_sort_alg` picks radix sort only from 2²⁰ slots and the 2D case has about 574 k. Radix sort at this size was not tried here. The 0.54 ms outside kernels is about 2.7 µs per dispatch, the order of a kernel launch's overhead (not measured here); a timeline trace would show where it goes.

The per-cell tables in `tables.md` start with the step timings, with and without ncu, and give each group's L1 and L2 hit rates, theoretical occupancy, DRAM traffic per step, atomics and top three stalls. The other figures show SM against memory throughput (`sol.png`), stall reasons (`stalls.png`) and occupancy with registers (`occupancy.png`).

![SM against memory throughput per kernel group](wp-091-gpu-counters/sol.png)

## Verification

- GPUDiagnostics' known count: launches 2 and 3 of `counter_probe` counted 131072 DFMA thread instructions each, as expected (`run/known.toml`).
- Each cell's `time` pass and `detail` pass found the same kernel groups (`groups_only_in_time` is empty) with the same dispatch counts.
- The collection path ran on the CPU first, with a stand-in for ncu, before it ran on the card.

## Not shown, and open points

- Without ncu the steps take 1.75, 17.88, 25.86 and 215.2 ms (2D Float32, 2D dual, 3D Float32, 3D dual). With ncu attached, outside the profiled window, they took 4.93, 17.93, 26.66 and 215.75 ms: ncu nearly triples the short 2D Float32 step and barely changes the others.
- In the 2D dual cell, the `time` pass's kernel time (20.6 ms per step) is 15 % more than the step without ncu (17.9 ms), which these data do not explain (#646). The other cells stay below their step time. The seconds in the table are ncu's kernel durations; the ranking does not depend on this gap.
- The 2D cells use WP-068's case at 448 × 256 cells. The optimization's capped 2D runs extend the window to 544 × 256, so their grid kernels have about a fifth more cells than here (#645).
- Times come from 1 or 2 profiled steps at one point of each run. Shares at other points of a run, where more particles are trapped or born, can differ.
- Where the non-spill local memory comes from is inferred from the counters, not traced to source lines.
- "memory_bound" in the limiter column is GPUDiagnostics' label from SM and memory throughput alone. For the dual kernels, much of that traffic is local memory, which the local-memory column shows.
- Only the RTX 5090 was profiled; the RTX 4080 SUPER's driver restricts counters to administrators.

## Data

`scripts/rundata/run-data.sh fetch reports/wp-091-gpu-counters/run/published.toml` brings back `scripts/runs/counters-5090/`: each cell's `kernels.json` (one row per group, with the duration-weighted mean of every counter of the detail export), the workload records, the logs and the manifest. The raw ncu exports (`*_ncu.csv`, `*.ncu-repz`) stayed on the profiling machine, since they can carry machine details.
