# WP-091: what limits the step's kernels on an RTX 5090, and where their local memory comes from

**Summary.**
- The step's cost depends on when in the run it is measured. In 2D, the kernels take 0.47 ms per step (Float32) and 3.0 ms (`Dual{Float32,4}`) before the moving window starts, and 1.3 to 1.4 ms and 6.1 to 6.6 ms once born electrons fill the box. The flux patch's share of 2D Float32 kernel time goes from 17 % to 50 % (`timeline.png`). In 3D, kernel time grows from the first window to its peak by 20 % in Float32, 11 % in dual and 27 % in the reverse; in 3D dual the flux patch overtakes the push at steps 744 and 842 (41.5 against 39.0 %).
- The 3D gradient step (210 ms of kernels) is the push (86.5 ms) and the flux patch (78 ms), both at the 255-register cap. A third (33.1 %) of the push's executed instructions access local memory. 59 % of those accesses happen inside device functions that ptxas did not inline: closures in `shape_weights`, `advance` and `moved`, and Base's `afoldl` from the 27-term `foldl` in `gather_at` and the `prod` in `tensor_weight`. 26 % are register spills.
- In the 3D dual flux patch, 12.9 % of executed instructions access local memory: 5.0 % are spills and 7.9 % are arrays the optimizer kept because they are indexed at run time (60 to 800 B), among them the per-bin accumulator.
- Forcing those callees inline and unrolling the folds (commit `509fe59`) takes the 3D dual push from 85.8 to 2.8 ms per step, averaged over the run, and its local accesses from 33.1 % to 0.2 % of executed instructions. The 3D dual step's kernels go from 210 to 123 ms per step (−41 %) and the 2D dual step's from 4.5 to 3.7 ms; the kernel time of the Float32 and reverse cells moves by less than 0.3 %. The 3D dual flux patch (81 ms) is now two thirds of that step.
- The 2D dual step's kernels now take 5.3 ms per step in ncu's `time` pass, against 20.6 ms in this report's first run (`runs/counters-5090`, commit `a0911a7`). Its flux patch went from 18 to 2.7 ms; #628 came between the two runs.
- In Enzyme's reverse step, kernels take 4.1 ms (2D) and 104 ms (3D) per step in ncu's `time` pass. In 3D the largest reverse kernel (19 ms) runs at 255 registers, and every local load in its machine code is a spill. Without a profiler the whole reverse step takes 9.99 ms (2D) and 158.7 ms (3D), 9.1 and 6.4 times the plain step timed in the same run (1.10 and 24.8 ms), so about 6 and 55 ms of it run outside the kernels. With the inlined push (`509fe59`) the medians are 2 % lower, 9.79 and 154.9 ms, but the passes of the two commits overlap, so five passes do not resolve the difference.

| | |
|---|---|
| Work package | WP-091 (`trace/wp/WP-091-gpu-hardware-counters.md`); goals A0, A6, A8 |
| Commit | data from `693a3ca` (forward cells) and `582e364` (reverse cells, time scan), the same engine sources, and from `509fe59` (the inlined push); figures and tables from `scripts/counters/report.jl` at this report's commit |
| Runs | `counters-5090-v2` (forward: time, detail, traffic, memory view), `counters-5090-v2rev` (reverse, the same passes), `counters-5090-timeline` (kernel times without a profiler at ten points of each run); `counters-5090-revplain` (the reverse step's wall time without a profiler, at `693a3ca` and `509fe59`); at `509fe59`, `counters-5090-inline` (traffic and memory view of the dual and reverse cells) and `counters-5090-inline-tl` (the time scan again); records in `wp-091-gpu-counters/<run>/` (`manifest.toml`, `published.toml`, and `known.toml` for the profiled runs) |
| Input hashes | SHA-256 of the engine sources, both manifests, the study scripts and the case files in each run's `manifest.toml` |
| Environment | Julia 1.13.4, KernelAbstractions CUDA on an RTX 5090 (driver 615.71.09, max clocks 3210 MHz SM, 14001 MHz memory; host AMD Ryzen 9 9950X), Nsight Compute 2026.3.1 through GPUDiagnostics 0.9.0; Enzyme 0.13.221 |
| Figures | `wp-091-gpu-counters/timeline.png`, `shares.png`, `sol.png`, `stalls.png`, `occupancy.png`, each with its JSON sidecar; per-cell tables `tables.md`; ranking `targets.md`; memory view `memory.md`; time scan `timeline.md`; the two time scans side by side `compare.md` |
| Review | A fresh numerics-reviewer subagent, 2026-12-01, recomputed the numbers from the run data; findings and answers in `wp-091-gpu-counters/review.md` |

## Setup

Six cells of `scripts/counters/workload.jl` and `scripts/counters/reverse.jl`. Two cases: WP-068's 2D trapped-beam case (448 × 256 cells, 1799 steps, 0.55 M particles at the window) and WP-084's 3D case (224 × 128 × 128 cells, 985 steps, 7.4 M). Each runs in Float32, in `Dual{Float32,4}` (the element type of the optimization's gradient runs), and as Enzyme's reverse of one Float32 step (`reverse.jl`, the push and flux pullbacks of WP-086). A cell runs to 60 % of the run (2D step 1099; 3D step 596 or 601; reverse cells 1079 and 591), times the steps before its window, then profiles a window of 2 steps (2D forward) or 1 step.

`scripts/counters/study.jl collect` first runs GPUDiagnostics' known-count check and stops if it fails. Then each cell runs four times:
- `time`: ncu collects only `gpu__time_duration.sum`, with no cache flush.
- `detail`: ncu collects the `detailed` set with warp-state and scheduler statistics, replayed per kernel with the caches flushed.
- `traffic`: ncu collects GPUDiagnostics' `(:traffic, :caches)` sets, its per-instruction source page and the L1 and L2 sector counts.
- `analyse`: a process without ncu compiles the same window under `compiled_kernels(…; launches = true)` and writes `memory.json` (`scripts/counters/memory_view.jl`). For each kernel it records `kernel_resources`, the machine code's local accesses per source line (`kernel_instruction_mix`, `memory_sites`), the allocas the optimizer kept, the traffic collection joined onto that listing (`memory_traffic`, `cache_traffic`), and each kernel's time from CUPTI launch records (`kernel_times`).

The reverse step's wall time comes from `reverse.jl` alone, without ncu (`counters-5090-revplain`, `reps=5`, which each `reverse.toml` records under `[keys]`; the manifests list only `steps=1`): at the window's step it times three plain steps and, after one compiling reverse pass, five reverse passes, each from a copy of the state, and keeps the medians.

`study.jl timeline` runs each cell without ncu and takes ten windows evenly spread over the run (at (j − ½)/10 of its steps). At each window it times 5 steps and records the kernel times of the next 3 steps (`kernel_times`). The reverse cells record their kernel times over one reverse step per window. `report.jl` makes the figures and tables; its docstrings define the measures. The memory view splits a kernel's local accesses three ways:
- tagged spills, which ptxas marks;
- generic loads and stores that resolved to local memory, which happen inside device functions that were not inlined;
- the rest: allocas the optimizer kept, mostly arrays or tuples indexed at run time.

## Results

`julia +1.13 --project=scripts scripts/counters/report.jl reports/wp-091-gpu-counters 5090=scripts/runs/counters-5090-v2 5090=scripts/runs/counters-5090-v2rev inlined=scripts/runs/counters-5090-inline revplain=scripts/runs/counters-5090-revplain/before timeline=scripts/runs/counters-5090-timeline compare=scripts/runs/counters-5090-inline-tl` writes the figures and tables. Its `targets.md`, pasted unchanged below, lists every kernel group above 5 % of its cell's kernel time in the profiled window, ordered by time per step, before the inlining of the last section. Time and share come from the `time` pass, the other columns from the `detail` pass.

| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per step | local-memory instructions % | of which spills % | active lanes % | registers | occupancy % | limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5090 3d-dual4 | push_kernel | 86.44 | 41.2 | 2.0 | 73.8 | 15226 | 33.1 | 8.1 | 99.8 | 255 | 15.1 | memory_bound |
| 5090 3d-dual4 | flux_patch_kernel | 77.68 | 37.1 | 20.0 | 74.9 | 13879 | 13.8 | 6.2 | 71.7 | 255 | 13.3 | memory_bound |
| 5090 3d-rev | rev_active | 52.09 | 50.1 | 169.0 | 15.5 | 1934 | 12.9 | 12.9 | 93.4 | 255 | 44.1 | latency_bound |
| 5090 3d-dual4 | flux_reduce_kernel | 27.2 | 13.0 | 6.0 | 95.4 | 6168 | 0.0 | 0.0 | 94.5 | 40 | 79.8 | memory_bound |
| 5090 3d-rev | aug_fwd | 24.93 | 24.0 | 169.0 | 29.9 | 1797 | 0.4 | 0.4 | 87.5 | 255 | 21.9 | memory_bound |
| 5090 3d-f32 | flux_patch_kernel | 11.24 | 45.5 | 6.0 | 76.9 | 2057 | 7.1 | 0.0 | 77.1 | 163 | 19.7 | memory_bound |
| 5090 3d-rev | flux_patch_kernel | 11.19 | 10.8 | 6.0 | 77.2 | 2064 | 7.2 | 0.0 | 78.9 | 163 | 19.6 | memory_bound |
| 5090 3d-f32 | flux_reduce_kernel | 6.11 | 24.7 | 6.0 | 86.0 | 1229 | 0.0 | 0.0 | 93.9 | 40 | 82.6 | memory_bound |
| 5090 3d-rev | flux_reduce_kernel | 6.11 | 5.9 | 6.0 | 86.2 | 1244 | 0.0 | 0.0 | 93.9 | 40 | 82.9 | memory_bound |
| 5090 2d-dual4 | flux_patch_kernel | 2.74 | 51.6 | 2.0 | 32.1 | 2779 | 19.3 | 15.8 | 58.9 | 255 | 11.0 | occupancy_limited |
| 5090 3d-f32 | gather_all_kernel | 2.04 | 8.3 | 5.0 | 83.0 | 386 | 0.0 | 0.0 | 100.0 | 40 | 80.3 | memory_bound |
| 5090 3d-f32 | radix_scatter_chunked_kernel | 2.03 | 8.2 | 24.0 | 46.6 | 232 | 0.0 | 0.0 | 100.0 | 39 | 95.0 | memory_bound |
| 5090 2d-rev | rev_active | 1.42 | 34.7 | 117.0 | 12.5 | 724 | 0.0 | 0.0 | 89.1 | 199 | 27.6 | latency_bound |
| 5090 2d-rev | aug_fwd | 1.4 | 34.3 | 117.0 | 16.1 | 753 | 0.0 | 0.0 | 86.1 | 130 | 32.7 | mixed |
| 5090 2d-dual4 | push_kernel | 0.95 | 17.9 | 2.0 | 73.6 | 2226 | 19.9 | 10.4 | 99.8 | 255 | 14.9 | memory_bound |
| 5090 2d-dual4 | gather_all_kernel | 0.44 | 8.3 | 5.0 | 73.8 | 980 | 0.0 | 0.0 | 100.0 | 40 | 86.8 | memory_bound |
| 5090 2d-f32 | flux_patch_kernel | 0.39 | 32.3 | 2.0 | 13.9 | 174 | 4.0 | 0.0 | 60.6 | 127 | 16.4 | occupancy_limited |
| 5090 2d-rev | merge_pass_kernel | 0.39 | 9.5 | 48.0 | 16.6 | 323 | 0.0 | 0.0 | 100.0 | 30 | 76.6 | latency_bound |
| 5090 2d-dual4 | merge_pass_kernel | 0.36 | 6.8 | 48.0 | 16.9 | 312 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-f32 | merge_pass_kernel | 0.36 | 29.9 | 48.0 | 16.7 | 310 | 0.0 | 0.0 | 100.0 | 30 | 76.7 | latency_bound |
| 5090 2d-rev | flux_patch_kernel | 0.26 | 6.4 | 2.0 | 23.7 | 200 | 3.9 | 0.0 | 68.2 | 127 | 21.2 | occupancy_limited |
| 5090 2d-f32 | merge_tile_kernel | 0.1 | 8.0 | 5.0 | 9.3 | 30 | 0.0 | 0.0 | 99.9 | 40 | 64.0 | mixed |
| 5090 2d-f32 | gather_all_kernel | 0.06 | 5.2 | 5.0 | 78.6 | 195 | 0.0 | 0.0 | 100.0 | 40 | 75.9 | memory_bound |
| 5090 2d-f32 | fill_guards_axis_kernel | 0.06 | 5.0 | 42.0 | 0.6 | 2 | 0.0 | 0.0 | 90.3 | 22 | 37.2 | latency_bound |

![Kernel time per step over the run, without a profiler](wp-091-gpu-counters/timeline.png)

**When the window falls.** The scan (`timeline.md`) shows two rises in each run. The first comes when the moving window starts: between steps 635 and 815 in 2D, and between 350 and 448 in 3D. The second comes when ionization starts to add born electrons. 2D Float32 kernel time goes 0.47 → 0.87–0.94 → 1.28–1.41 ms per step, and the flux patch's share goes 17 → 50 %. In 2D dual it goes 2.95 → 3.9–4.2 → 6.1–6.55 ms. In 3D Float32 it goes 21.3 → 23.5–24.4 → 23.9–25.6 ms, in 3D dual 201 → 206–208 → 214–224 ms, and in the 3D reverse 84 → 102–103 → 105–106 ms. The profiled 2D window (step 1099) sits between the scan's points at 994 and 1174, inside the second rise. The table above therefore describes the 2D step at that point, not its late-run cost. The steps table in `tables.md` gives, next to each forward cell, the step time without ncu from the scan's window nearest the profiled one.

**Where the dual kernels' local memory comes from** (`memory.md`):
1. *3D dual push (86.5 ms, 255 registers, 10 800 B stack frame).* 33.1 % of its executed instructions access local memory: 19.5 % are generic accesses that resolve to local memory, 8.5 % are tagged spills, 5.1 % are the rest. ptxas kept six functions out of line, besides the exception helpers: `_advance__0`, `_moved__0`, two `_shape_weights__0` and two `afoldl`. With `Dual{Float32,4}`, their arguments and results pass through the stack. The top line, `./operators.jl:605` (`afoldl`), executed 974 M local accesses, 18 % of the kernel's executed instructions. These shares come from the traffic pass joined onto the listing, as sums over the kernel's instructions; the table's local-memory columns come from the `detail` pass, weighted by duration, hence 8.1 against 8.5 % spills here and 13.8 against 12.9 % local in the flux patch. L1 served 62 % of the local-load sectors; local stores sent 109 GB per step to L2.
2. *3D dual flux patch (78 ms, 255 registers).* 12.9 % local, 5.0 % spills, no generic accesses. Its kept allocas (60 to 800 B) all have the reason `dynamic_index`. The largest local lines are the write loop over the per-bin accumulator (`flux_reference.jl:112`, 2.7 % of executed instructions), the shape weights (`shapes.jl:57`, 2.4 %) and the stencil values (`flux.jl:375`, 2.0 %, all spills).
3. *2D dual flux patch (2.7 ms).* 19.2 % local, 15.7 % spills. The top line, `flux.jl:375`, is 10.1 % of executed instructions, all spills.

**Enzyme reverse** (`memory.md`, `tables.md`). Enzyme names every kernel it makes `rev_active` or `aug_fwd`, so these groups mix the adjoints of several forward kernels. In 3D the reverse step's kernels take 104 ms: `rev_active` 52 ms and `aug_fwd` 25 ms. The `aug_fwd` kernels make almost no local accesses (0.2 %). The largest `rev_active` kernel (19.2 ms, 255 registers, 696 B frame) has 272 local loads in its machine code, and all of them are spills. Its executed count is not known, because GPUDiagnostics could not join it to the traffic collection (see below). The 2D reverse kernels are at 130 to 199 registers and make almost no local accesses. Without a profiler (`counters-5090-revplain`) the reverse step takes 9.99 ms in 2D and 158.7 ms in 3D, the median of five passes at the window's step. Against the kernel time of ncu's `time` pass, that leaves about 6 of the 10 ms in 2D and 55 of the 159 ms in 3D outside the kernels. The passes range from 9.85 to 11.12 ms and from 149.0 to 174.2 ms, the first timed pass the slowest. At `509fe59` the medians are 9.79 and 154.9 ms (−2.1 % and −2.4 %), with passes from 9.59 to 11.79 ms and from 146.1 to 172.4 ms; the two commits' passes overlap, so five passes do not resolve the difference.

**Forced inlining in the push** (`compare.md`, the `inlined` sections of `memory.md`). Commit `509fe59` marks the per-axis closures of `shape_weights`, `advance`, the pullbacks and the push's velocity map `@inline`, and replaces Base's `foldl` and `prod` over tuples, which go through `afoldl`, by a fold unrolled at compile time (`unrolled_foldl` and `unrolled_prod` in `shapes.jl`). `counters-5090-inline` repeats the traffic and analyse passes of the two dual cells and the 2D reverse cell at that commit, and `counters-5090-inline-tl` the whole time scan. Averaged over the scan's ten windows, without a profiler, the 3D dual cell's kernels take 209.7 → 123.1 ms per step (0.587), its push 85.8 → 2.84 ms and `ionize_kernel` 3.09 → 0.66 ms. The 2D dual cell's take 4.53 → 3.67 ms (0.812), its push 0.88 → 0.10 ms. In the Float32 and reverse cells, kernel time after / before is 0.998 to 1.002.

- In the 3D dual push, ptxas now keeps nothing out of line but the exception helpers (`throw_boundserror` among them). The stack frame goes from 10 800 to 80 B, and local accesses from 33.1 % to 0.2 % of executed instructions, all of them tagged spills. The kernel stays at 255 registers. `ionize_kernel`, which gathers through the same code, loses its `shape_weights` and `afoldl` calls and goes from 11 024 to 3 056 B of stack and from 33.7 % to 14.0 % local; three of its own closures stay out of line.
- The 3D dual flux patch is unchanged (12.9 % local before and after, 81 ms per step averaged over the scan) and is now 66 % of that cell's kernel time. Its local memory is spills and indexed arrays, which inlining does not reach.
- The Float32 push made no local accesses before the change, and its time does not move. The reverse cells, which differentiate the Float32 step, do not move either.
- Bits. The Reference digests of the electromagnetic suite's cases (76 lines: Float32, Float64 and `Dual{Float32,3}`; `wp-091-gpu-counters/digests/`) are identical before and after on the CPU. On CUDA, the Float32 and Float64 digests are identical, and 18 of the 25 `Dual{Float32,3}` digests differ: `em2d_step`, `open_step`, `pml_step`, `window` and `ion` in 2D, all eleven lines of the five 3D cases, the 2D filter case and `witness_E`. The 1D cases, the 1D filter case, the 3D laser's table, the M4 2D run and `witness_window` are identical. In the time scan, the particle counts at each cell's last window are identical except in 3D dual, which has one particle fewer alive at step 941 (7 242 229 before, 7 242 228 after). Which instructions changed the dual bits was not checked.

## Verification

- GPUDiagnostics' known count: launches 2 and 3 of `counter_probe` counted 131072 DFMA thread instructions each, as expected, before the forward and the reverse runs (`<run>/known.toml`).
- Each cell's `time` and `detail` passes found the same kernel groups with the same dispatch counts.
- The join of the traffic collection onto the analysing process's listings matched 93.8 % of the kernel time in 2D Float32 (4 of 38 kernels unjoined), 99.4 to 100 % in the other forward cells and the 2D reverse, and 71.9 % in the 3D reverse (`memory.md`'s line per cell).
- The kernel time per step from CUPTI in the analysing process agrees with ncu's `time` pass to 0.2 % in 3D dual (210.0 against 209.6 ms) and 0.9 % in 3D Float32 (24.5 against 24.7 ms). In 2D, ncu's figures are higher: by 3.5 % in dual (5.31 against 5.13 ms), 11 % in Float32 (1.21 against 1.09 ms) and 9 % in the reverse (4.1 against 3.74 ms). Both passes ran the same steps (the cells' `workload-analyse.toml` and `workload-time.toml`), so the difference comes from the measurement; its cause was not looked into.
- The collection and analysis paths ran on the CPU first, with a stand-in for ncu, before they ran on the card.
- The inline run passed the same known count (`counters-5090-inline/known.toml`). Its join matched 99.8 and 100 % of the dual cells' kernel time, and 74.8 % of the 2D reverse's (99.4 % before). Of its 12 unjoined kernels, 9 have the same code as another one, which the join cannot tell apart, and for three `rev_active` kernels it found no counterpart.
- After `509fe59`, ParticleMeshCore's CPU test groups 1 and 4 passed. The digests in `wp-091-gpu-counters/digests/` come from a driver that calls the electromagnetic suite's twelve digest functions and four more Reference runs on one backend: on the CPU in a cloud container, on CUDA on the RTX 5090 (before: `693a3ca`, after: `509fe59`).

## Not shown, and open points

- In the 3D reverse, GPUDiagnostics could not join 11 of 91 kernels, which hold 28 % of the kernel time, the largest `rev_active` among them. Three had no counterpart in the collection. For two of them, the largest included, the first difference the join reports is a constant-bank offset (`c[0x4][0x28]` in the listing, `c[0x4][0x8]` in the profile); the third differs in an instruction. The other eight are specializations with identical code, which the join cannot tell apart.
- ncu left the `:caches` set's DRAM metrics (`dram__bytes_read.sum`, `dram__bytes_write.sum`) out of the traffic export, without a warning, so `memory.md` has no DRAM column. On this card the `detail` pass exported them as `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum`; its DRAM traffic is in `tables.md`.
- The cause given for the generic local accesses (arguments of functions that were not inlined) comes from the source lines and from ptxas' list of out-of-line functions, not from a counter.
- What fills the reverse step outside its kernels, about 6 of 10 ms in 2D and 55 of 159 ms in 3D, is not traced here.
- The 2D cells use WP-068's case at 448 × 256 cells; the optimization's capped 2D runs use 544 × 256 (#645).
- Only the RTX 5090 was profiled; the RTX 4080 SUPER's driver restricts counters to administrators.

## Data

`scripts/rundata/run-data.sh fetch reports/wp-091-gpu-counters/<run>/published.toml` brings back `scripts/runs/<run>/`. The forward and reverse runs hold each cell's `kernels.json` (one row per group, with the duration-weighted mean of every counter of the detail export), its `memory.json` (the memory view above, per kernel), the workload records, the logs and the manifest. The time scan holds each cell's `timeline.json`. `counters-5090-revplain` holds the four `reverse.toml` records and their logs, under `before/` (`693a3ca`) and `after/` (`509fe59`), each with its manifest. The raw ncu exports (`*_ncu.csv`, `*.ncu-repz`, the traffic source page) and the analysis logs stayed on the profiling machine, since they can carry machine details.
