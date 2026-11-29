# Deposition study: prototypes and their measurements

Prototype kernels for a study of the sort and the flux deposition (what could replace or
complement the engine's mechanisms in 2D, and what a 3D deposition could be), with the checks and
the benchmarks behind the study's numbers, and the engine's own sorts and deposits timed next to
them. None of this is engine code: nothing in `lib/` uses it. The study's conclusions and what
they rest on are in `reports/wp-096-deposition-study.md`.

| File | What it is |
|---|---|
| `proto.jl` | The kernels, generic in the element type: the incremental (neighbour-bounded) sort in a gather form, a scatter form and a form that builds only the permutation and moves the arrays through the engine's gather; the flux of one particle in the engine's 6-wide cell frame or in its own 4-wide frame, in 2D and 3D; atomics per particle; per-tile buffers with a per-node reduction; coloured tiles; three variants of the engine's per-cell patch; and a 3D per-cell patch, one component per launch; the same 3D patch a few planes of its frame per launch, for wide element types; the engine's permutation from a plain `sort!` of its keys |
| `common.jl` | Synthetic states on N axes, host-side references (ρ, fold, continuity residual), the timer |
| `check.jl` | Every variant against the engine and against discrete continuity, in Float32, Float64 and `Dual{Float32,3}` on the CPU backend: at N = 2 against the 2D `deposit_flux!` (to roundoff; the incremental sorts bitwise), at N = 3 against the 3D `deposit_flux!` by cells and by nearest-node bins and against each other |
| `test/runtests.jl` | `check.jl`'s checks as tests, one testset per element type (T-1300 to T-1302) |
| `bench2d.jl` | The engine and the variants on states of the WP-045 case at three sizes, on the CPU or CUDA |
| `bench3d.jl` | The engine's 3D deposit, the sorts and the 3D variants on a synthetic 3D state, on the CPU or CUDA |
| `summary.jl` | The report's table: the study's claims as ratios of rows, from the run directories |

```
julia +1.13 -t 4 --project=scripts scripts/deposition/check.jl
julia +1.13 --project=scripts scripts/deposition/test/runtests.jl
julia +1.13 -t 4 --project=scripts scripts/deposition/bench2d.jl cpu S,M f32,f64,d32,d64
julia +1.13 -t 4 --project=scripts scripts/deposition/bench3d.jl cpu 48x48x48 8 f32,f64,d32
julia +1.13 --project=scripts scripts/deposition/summary.jl <run directory>...
```

Each benchmark writes its numbers (`bench2d.json` or `bench3d.json`), a table (`tables.md`) and a
manifest into `scripts/runs/deposition-<name>-<time>/`. The per-phase split of a whole step is
`scripts/optim/step_timing.jl`'s.
