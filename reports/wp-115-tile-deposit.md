# WP-115: Reference()'s 3D flux deposit summed per tile in shared memory

**Summary.**
- A prototype (`scripts/fast3d/tiles.jl`) runs the engine's `Reference()` per-bin flux patches for one workgroup per tile of 4³ bins into shared memory. It sums them there per node of the tile's footprint, in a fixed order, and then sums per node over the tiles. The per-bin patches no longer go through DRAM.
- It is bitwise the same on rerun. It differs from the engine's `Reference()` by roundoff: at most 2.4·10⁻⁷ in Float32 and 7.4·10⁻¹⁶ in Float64, relative to the largest value of the component.
- On an RTX 5090 at 128³ cells, the tile deposit with the bin-major second phase took 3.51 ms in Float32 at one particle per cell, against `Reference()`'s 5.08 ms (0.69 of its time). At eight particles per cell it took 7.57 ms against 7.56 ms.
- In Float64 it is slower than `Reference()`: 19.5 against 12.2 ms at one particle per cell, and 55.5 against 37.3 ms at eight. Its shared memory, one bin's stencil values per work item plus the tile's partials, doubles to 56 KB per 64-bin tile. At CUDA's 100 KB of shared memory per SM for this GPU's compute capability (12.0), that is one workgroup per SM where Float32's 28 KB fits three, the limit the Float32 profile shows (Profile). Float64 was not profiled.
- The second phase decides the time. Summing per footprint node, with each node searching the tile's bins that hold it, took 5.90 ms in Float32 at one particle per cell. Adding the bins one at a time, with a barrier between bins, took 3.51 ms for the same sums in the same order.
- `Fast()`'s atomics on sorted particles stay far ahead at one particle per cell: 0.71 ms in Float32 and 1.34 ms in Float64.
- Not adopted (the owner's decision, 2 December 2026): the engine keeps its per-bin path for every type.

| | |
|---|---|
| Work package | WP-115 (`trace/wp/WP-115-deterministic-tile-deposit.md`); goals A2, A4 |
| Code | `scripts/fast3d/tiles.jl` (`check`, `time`, `profile`; it includes `scripts/fast3d/fast3d.jl` for the case): the runs at commit `b412fd4b`, `dirty = false`; `table` and `ncutable` at this pull request's head |
| Code on `main` | `tiles.jl` compared itself with the per-bin patches that WP-116 replaced, and left with them; it is in the tree of commit `2662c478` |
| Runs | `wp115-tiles-f32-p1`, `wp115-tiles-f32-p8`, `wp115-tiles-f64-p1`, `wp115-tiles-f64-p8` (`time`), `wp115-tiles-ncu-p1`, `wp115-tiles-ncu-p8` (`profile` under Nsight Compute); records `wp-115-tile-deposit/<run>/`, data on the run branch `runs/wp115-tiles-5090` |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml`; of every file in each `published.toml` |
| Environment | Julia 1.13 (`julia +1.13`; the minor version is not recorded), the `scripts/` manifest at `b412fd4b` (KernelAbstractions 0.10.8), KernelAbstractions CUDA on an NVIDIA GeForce RTX 5090; Nsight Compute 2026.3.1, clocks not locked; the CPU check on the POCL CPU backend of a 4-core cloud container |
| Status | measured; not independently reviewed |

## Setup

The case is `fast3d.jl`'s uniform 3D plasma at 128³ cells with 1×1×1 or 2×2×2 particles per cell (2,097,152 and 16,777,216 particles), quadratic shape and nearest-node bins. The module's `Reference()` step runs 20 steps, so the species is sorted and has moved. Then, on that state, `time` deposits J with the engine's `Reference()`, the engine's `Fast()` and the tile deposit. Each takes the least of 10 calls. `time` also records each tile deposit's largest difference from `Reference()` and whether a second call gives the same bits. `Fast()` adds in the particle's frame and `Reference()` in the bin's, so `Fast()` is compared after the guards are folded.

The tile deposit has two second phases with the same sums in the same order. "Per node" has each work item sum, for its footprint nodes, the patches of the tile's bins that hold the node, in column-major bin order. Its shared patch is CellMajor; StencilMajor took the same time in a first run. "By bin" adds the tile's bins one at a time to partials held in shared memory, with the work items taking the bin's stencil entries. Its patch is StencilMajor with the leading dimension padded to an odd count. `check` (CPU) holds the two to the same bits, and every variant within 1.7 eps of the engine's `Reference()` and bitwise on rerun, for Float64 at 12³ cells with 2×2×2 particles per cell, and Float32 at 12×10×9 (1 per cell, 4³ tiles) and 8³ (2×2×2, 2³ tiles).

## Results

`julia +1.13 --project=scripts scripts/fast3d/tiles.jl table <the four time runs>`, after fetching them (Data):

| float | particles per cell | particles | Reference ms | Fast (sorted) ms | tiles, per node ms | tiles, by bin ms | tiles vs Reference, max rel. diff | tiles rerun bitwise |
|---|---|---|---|---|---|---|---|---|
| Float32 | 1 | 2097152 | 5.08 | 0.71 | 5.9 | 3.51 | 1.9e-7 | true |
| Float32 | 8 | 16777216 | 7.56 | 7.85 | 9.87 | 7.57 | 2.4e-7 | true |
| Float64 | 1 | 2097152 | 12.23 | 1.34 | 25.36 | 19.51 | 4.4e-16 | true |
| Float64 | 8 | 16777216 | 37.34 | 11.71 | 62.02 | 55.49 | 7.4e-16 | true |

Each time is a whole deposit of the three components, one component per pass, as the engine runs `Reference()` at N = 3; "max rel. diff" is the larger of the two second phases', which are equal. The tile scratch (one partial per footprint node and tile) is 67 MB in Float32 and 134 MB in Float64. The engine's per-bin patch at this size holds 100 values per bin for 2,097,152 bins: 839 MB in Float32.

## Profile

`julia +1.13 --project=scripts scripts/fast3d/tiles.jl ncutable <the two profile runs>` prints one row per kernel launch from ncu's details page: `wp-115-tile-deposit/ncu.md`. The profile is one engine `Reference()` deposit and one tile deposit (by bin) in Float32. The figures below are from that table, per component launch.

- The engine's patch kernel (`flux_patch`) writes every bin's patch to DRAM. It took 0.92 to 1.14 ms at one particle per cell at 71 to 72% of DRAM throughput, and 1.87 to 1.91 ms at eight. Its per-node sum (`flux_reduce`) took 0.59 to 0.61 ms at about 83%.
- The tile kernel (`tile_partial_bins`) took 1.07 to 1.11 ms at one particle per cell and 2.42 to 2.47 ms at eight, at 11 to 24% of DRAM throughput. Its sum over tiles (`tile_reduce`) took 0.07 to 0.08 ms.
- The tile kernel's 27.9 KB of shared memory allows three 64-item workgroups per SM, against four by its registers (179 to 185 per item). That is 12.5% theoretical occupancy, against 17 to 25% for `flux_patch`, whose registers allow one workgroup of 256 or 384 items.
- From one to eight particles per cell, the tile kernel's time grows by 1.35 to 1.36 ms per launch, against 0.73 to 0.99 ms for `flux_patch`. At eight particles per cell its achieved occupancy is 12.4%, against 14 to 20% for `flux_patch`. With low DRAM throughput and 0.23 to 0.28 eligible warps per scheduler, it waits on latency with too few warps to hide it.
- So the tile deposit removes the patch's DRAM round trip, and replaces the engine's per-node sum (0.59 to 0.61 ms per launch) with its own (0.07 to 0.08 ms). It loses time in the particle loop at its lower occupancy. At eight particles per cell in Float32 the two cancel.

## Not shown

- `Dual{Float32,3}` was not run. Its patch, 16 B per value, would need 103 KB of shared memory per 64-bin tile, more than a workgroup can have on this GPU.
- Tile shapes other than 4³ in the final runs. 2³ tiles took 8.77 and 14.57 ms in a first run with the per-node phase, against 5.86 and 9.85 ms for 4³ (commit `519b85ea`, run not published).
- The CPU backend's timing.
- Charge conservation was not checked separately. The tile deposit sums the engine's patch values, whose continuity the engine's tests hold, and it agrees with them to roundoff.

## Data

`scripts/rundata/run-data.sh fetch reports/wp-115-tile-deposit/<run>/published.toml` puts each run back into `scripts/runs/` with its hashes checked. The Nsight Compute reports themselves are not published, because their session page names the machine (A6). Each `profile_details.csv` is ncu's details page without its host column.
