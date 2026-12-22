# Deposition study: its table

`summary.jl` prints the table of `reports/wp-096-deposition-study.md`: the study's claims as ratios of
rows, from the run directories of its benchmarks; `test/runtests.jl` checks its arithmetic (T-1304).

```
julia +1.13 --project=scripts scripts/deposition/summary.jl <run directory>...
julia +1.13 --project=scripts scripts/deposition/test/runtests.jl
```

The prototypes that the study timed (`proto.jl`, `bench2d.jl`, `bench3d.jl` and their checks) were
alternatives to the per-bin patches of `Reference()`, which WP-116 replaced; they are in the tree of
commit `2662c478`. The time of a step by phase is `scripts/fast3d/`'s.
