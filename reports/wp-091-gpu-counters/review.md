# Review of `reports/wp-091-gpu-counters.md`

One independent pass on 2026-12-01 by a fresh numerics-reviewer subagent (`.claude/agents/numerics-reviewer.md`), given the files and no conclusions, on `5fea1d1`. It fetched the five runs' data from their run branches (110 files, SHA-256 as in `published.toml`) and recomputed the report's numbers from it. It ran ParticleMeshCore's CPU groups 1 and 4 and the electromagnetic groups 2 and 6, which passed. It edited nothing. The reverse step's wall time, added later, had a second pass of its own (last section).

Verdict: not ready. Most numbers traced and recomputed. One table named the wrong source, one claim about the run was false, and three sentences said more than the data.

## Findings and answers

1. The inlining comparison was labelled "the scan's last window", but `compare.md` holds means over the ten windows (kernel time) and over windows 2 to 10 (timed step). At the last window the 3D dual cell is 213.8 → 126.3 ms and the 2D dual cell 6.09 → 5.15 ms (0.846). Answer: the text now says the numbers are averages over the scan, and the summary says the same of the push.
2. "The kernel ranking stays the same" in 3D was false: in 3D dual the flux patch overtakes the push at steps 744 and 842 (41.5 and 41.8 % against 39.0 and 38.8 %). "Grows by 11 to 20 %" was first window to peak; at the last window, the forward growth is 6.3 and 12.2 %. Answer: the sentence now names the overtaking and the peaks it measures.
3. "99.4 to 100 %" for the join was wrong for 2D Float32, which joined 93.8 % (4 of 38 kernels). Answer: corrected.
4. The 2D gap between CUPTI and ncu's `time` pass was put down to the 2D rise, but both passes measured the same steps (window 1099, 553 901 particles alive in both workload records). In 3D the gap is 0.2 and 0.9 %, not "within 4 %". The 2D reverse differs by 9 % too, and the summary quoted ncu's 4.1 ms without saying so. Answer: the explanation is removed, the gaps are given per cell, and the summary names ncu's `time` pass.
5. "64-term `foldl`" was wrong: the 3D case uses quadratic shapes, so the fold has 27 terms. The second `afoldl` comes from `tensor_weight`'s `prod`. Answer: corrected.
6. Nothing recorded identifies the largest 3D reverse kernel as the push's adjoint. Its entry in `counters-5090-v2rev/3d-rev/memory.json` matches the numbers but has no line info and no join. Answer: the summary now says only "the largest reverse kernel".
7. The cause of the 3D dual cell's one particle fewer ("compiled differently … flips one threshold event") was stated as fact without a record. The CPU digest claim had no record in the report's directory. Answer: the cause is removed. The CPU and CUDA digests before and after `509fe59` are committed in `digests/`, and the text gives what changed on CUDA (18 of the 25 `Dual{Float32,3}` lines; Float32 and Float64 identical).
8. The pasted table and the text give different local-memory shares for the same kernels: 33.1 / 8.1 against 33.1 / 8.5 % in the push, 13.8 / 6.2 against 12.9 / 5.0 % in the flux patch. Answer: the text now says the two sources differ, the `detail` pass weighted by duration against the traffic pass summed over instructions.
9. The first run's 20.6 and 18 ms trace only to `main`'s tables, which this pull request deletes. Answer: the summary names `runs/counters-5090` at `a0911a7`.
10. The pull request's "less than 0.3 %" holds for kernel time only: the 3D reverse cell's plain timed step moved by +2.0 % (24.61 → 25.10 ms), on Float32 code that the 3D Float32 cell shows unchanged. No repeat of the scan measured that spread. Answer: the report and the pull request say "kernel time".

Also noted: `reports/README.md` asks for one table of results, and the report had two. Answer: the inlining comparison is now a sentence.

## Checked and found correct

- The run files against `published.toml`. The engine source hashes are identical across the v2, v2rev and timeline runs, and the inline runs differ only in the four files `509fe59` changes.
- These derived numbers: 59 % (19.53 / 33.13), 26 % (8.52 / 33.13), −41 %, 66 % (80.82 / 123.11), 974 M and 18 %, 109 GB, 62 %.
- The stack frames, 10 800 → 80 B and 11 024 → 3 056 B. The ionize kernel's local share, 33.7 → 14.0 %.
- The six out-of-line functions and ionize's three closures, against ptxas' function lists.
- The 3D reverse's unjoined kernels: 11 of 91, 28.1 % of the time, with the constant-bank offsets as stated. The inline 2D reverse's 12 = 9 + 3.
- In all six cells, the time and detail passes found identical groups with identical dispatch counts. The known counts, Enzyme 0.13.221, and the ranges of the time scan.
- The attribution of local accesses to functions that were not inlined: the generic accesses go from 19.5 % to 0 in the inline run, and the call stacks in the listings agree.
- No hostnames, user names or private names appear. Hardware is named by model, and bulk data is on the run branches.

## Second pass: the reverse step without a profiler

A fresh numerics-reviewer subagent checked only what `ae8ca96` added (`counters-5090-revplain`, the `revplain=` reader, the text and table rows that use them). It fetched the run's ten files (SHA-256 as in `published.toml`, on the run branch at `d509763`) and reran `report.jl`, whose outputs came out byte-identical to the committed ones.

1. The report said the `509fe59` medians, 9.79 and 154.9 ms, lie inside the earlier passes' ranges. In 2D 9.79 ms is below the earlier minimum of 9.85 ms. Answer: the text gives both commits' ranges (9.59 to 11.79 and 146.1 to 172.4 ms after) and says that they overlap, so five passes do not resolve a 2 % difference; in each run the first timed pass is the slowest.
2. "9.1 and 6.4 times the plain step" divides by the plain step timed in the same run, which the report did not give. Answer: the summary gives it, 1.10 and 24.8 ms.
3. The regeneration command lacked `revplain=`, so it reproduced the previous `tables.md`. Answer: added.
4. The manifests list the cell keys `steps=1` but not `reps=5`, which only `reverse.toml` records. Answer: the setup paragraph says so.
5. `plain_from_reverse` keys by case alone and did not check the timed step against the profiled window. Answer: a record timed at another step is now left out with a warning (checked with a mismatched cell); the keying by cell name, which `plain=` and the scan share, is stated in its docstring.

Checked and found correct: the medians, ranges and ratios (9.07, 6.40); the kernel time of 4.10 and 103.99 ms at the same steps, leaving 5.9 and 54.7 ms; that ncu did not inflate those kernel times (the time scan's neighbouring windows give 3.71 to 4.08 and 103.4 to 105.6 ms without a profiler); the setup paragraph against `reverse.jl`; no host or user names in the run data. Not checked: whether the card was otherwise idle during the timed passes.
