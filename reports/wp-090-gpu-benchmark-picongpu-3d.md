# ParticleMesh against PIConGPU in 3D on one RTX 5090

**Summary.**
- One RTX 5090, one rank, the same algorithms in both codes (Yee, Esirkepov, quadratic shape, Boris, no current filter), the same box, load and precision, start-up and compilation timed apart from the steady step.
- Uniform warm plasma, Float32: PIConGPU 0.8.0's step is 1.8× (128³, 1 particle per cell) to 4.9× (256³, 1 per cell) shorter than ParticleMesh's in Reference mode, 0.22 against 0.74 ns per particle-step at 27 per cell. Both codes end with the same plasma: kinetic energies within 0.63 % (the gap of their two thermal loads, already there at step 0), field energies within 1 %.
- ParticleMesh's Fast mode (atomic deposition) is slower than its Reference mode on every uniform plasma, 5.3× at 8 per cell, and drifts slower over the run; PIConGPU is 2.1× (1 per cell) to 16× (27 per cell) faster than it there.
- In Float64 (128³, 8 per cell) the gap closes to 1.9× against Reference.
- WP-082's LWFA case in Float64: ParticleMesh's Fast mode takes 31 ms per step with the dopant and 21 ms without, PIConGPU 55 and 47 ms, but PIConGPU computes 2.5× the cells (its hidden window domain) and twice the electrons; per particle-step the two are within 15 %. Reference mode takes 109 and 60 ms.
- The same case in Float32: PIConGPU takes 10.1 ms per step with the dopant and 8.7 ms without, ParticleMesh's Fast mode 17.4 and 10.0 ms, Reference 50.1 and 26.3 ms; per particle-step PIConGPU is 3.4× and 2.4× faster than Fast. PIConGPU's step is 5.4× shorter in Float32 than in Float64, ParticleMesh's Fast step 1.8× and 2.1×.
- PIConGPU's Float32 run of the case needs a weighting floor: its PML damps the weighting of the plasma in it every step down to `MIN_WEIGHTING`, and at the deck's floor of 10⁻²⁰ the electrons' energy overflows in Float32 by step 22. With a floor of 10⁻⁶ (below every weighting the deck creates) its Float32 run ends with the field energies of its Float64 run to 2 × 10⁻⁶.
- Start-up: ParticleMesh builds and initializes in 13 to 20 s (compilation included) and takes 0.8 to 3.9 s for its first step; PIConGPU initializes in 3.2 to 5.8 s after a 68 to 84 s compile per binary.
- These are times on one GPU model at a few sizes, not a scaling study.

| | |
|---|---|
| Work package | WP-090 (`trace/wp/WP-090-gpu-benchmark-picongpu-3d.md`); goals A5, A7 |
| Cases | `scripts/bench3d/cases/gpu-3d.toml` (uniform plasmas, LWFA in Float32), `gpu-3d-lwfa64.toml` (LWFA in Float64), `gpu-3d-lwfa32-floor.toml` (PIConGPU's LWFA in Float32 with the weighting floor), `gpu-3d-lwfa32-diag.toml` (where Float32 fails); driver `scripts/bench3d/bench3d.jl`, tests T-1200 to T-1204 |
| Code and runs | Batch 1 at `63ce52d` in runs/bench3d-5090; the two-rank control, the Float64 LWFA case and the Float32 diagnostic at `dbf9e14` in runs/bench3d-5090-r2, runs/bench3d-5090-lwfa64 and runs/bench3d-5090-diag32; the 25-step Float32 run with dumps in runs/bench3d-5090-nan25; the plasma-edge diagnostics at `b134ac9` in runs/bench3d-5090-edge32 and runs/bench3d-5090-nowin-dump; PIConGPU's Float32 LWFA runs with the floor at `1bba834` in runs/bench3d-5090-floor32. Each root's `published.toml` is in `wp-090-gpu-benchmark-picongpu-3d/runs/<root>/`, each run's manifest on its branch |
| Environment | RTX 5090 (driver 615.71.09), AMD Ryzen 9 9950X host. ParticleMesh: Julia 1.13.4, CUDA backend. PIConGPU 0.8.0 (6bb3470), CUDA 12.9, sm_120, in its container |
| Data | `wp-090-gpu-benchmark-picongpu-3d/compare/`: `comparison.json`, `steps.png` with its sidecar, and the manifest with the hashes of every timing.json compared |
| Review | none yet |

## Results

Printed by `bench3d.jl table compare/comparison.json`. "Steady" is the time per step from the first timing point at or after step 400 (uniform) or 765 (LWFA) to the last; "PIConGPU / this" is PIConGPU's steady time over the row's.

| uniform | precision | particles | code | ms per step | ns per particle-step | ns per cell-step | PIConGPU / this |
|---|---|---|---|---|---|---|---|
| c128-p1 | Float32 | 2097152 | ParticleMesh, Reference | 6.1 | 2.91 | 2.91 | 0.569 |
| c128-p1 | Float32 | 2097152 | ParticleMesh, Fast | 7.21 | 3.44 | 3.44 | 0.481 |
| c128-p1 | Float32 | 2097152 | PIConGPU 0.8.0 | 3.47 | 1.65 | 1.65 |  |
| c128-p8 | Float32 | 16777216 | ParticleMesh, Reference | 13.2 | 0.789 | 6.31 | 0.431 |
| c128-p8 | Float32 | 16777216 | ParticleMesh, Fast | 70.6 | 4.21 | 33.7 | 0.0807 |
| c128-p8 | Float32 | 16777216 | PIConGPU 0.8.0 | 5.7 | 0.34 | 2.72 |  |
| c128-p8-r2 | Float32 | 16777216 | PIConGPU 0.8.0 | 17.5 | 1.05 | 8.36 |  |
| c256-p1 | Float32 | 16777216 | ParticleMesh, Reference | 48.4 | 2.88 | 2.88 | 0.205 |
| c256-p1 | Float32 | 16777216 | ParticleMesh, Fast | 78.2 | 4.66 | 4.66 | 0.127 |
| c256-p1 | Float32 | 16777216 | PIConGPU 0.8.0 | 9.91 | 0.591 | 0.591 |  |
| c128-p27 | Float32 | 56623104 | ParticleMesh, Reference | 42.1 | 0.744 | 20.1 | 0.289 |
| c128-p27 | Float32 | 56623104 | ParticleMesh, Fast | 200.0 | 3.53 | 95.3 | 0.0608 |
| c128-p27 | Float32 | 56623104 | PIConGPU 0.8.0 | 12.2 | 0.215 | 5.79 |  |
| c256-p4 | Float32 | 67108864 | ParticleMesh, Reference | 75.4 | 1.12 | 4.5 | 0.21 |
| c256-p4 | Float32 | 67108864 | ParticleMesh, Fast | 260.0 | 3.87 | 15.5 | 0.061 |
| c256-p4 | Float32 | 67108864 | PIConGPU 0.8.0 | 15.8 | 0.236 | 0.944 |  |
| c128-p8-f64 | Float64 | 16777216 | ParticleMesh, Reference | 55.2 | 3.29 | 26.3 | 0.536 |
| c128-p8-f64 | Float64 | 16777216 | ParticleMesh, Fast | 80.9 | 4.82 | 38.6 | 0.366 |
| c128-p8-f64 | Float64 | 16777216 | PIConGPU 0.8.0 | 29.6 | 1.76 | 14.1 |  |
| LWFA | precision | code | cells computed | electrons (steady mean) | ms per step (steady) | loop after step 1 (s) | ns per cell-step | ns per particle-step | PIConGPU / this |
|---|---|---|---|---|---|---|---|---|---|
| plasma | Float32 | ParticleMesh, Reference | 448 × 128 × 128 | 7.61e6 | 50.1 | 81.0 | 6.82 | 6.58 | 0.202 |
| plasma | Float32 | ParticleMesh, Fast | 448 × 128 × 128 | 7.66e6 | 17.4 | 32.0 | 2.37 | 2.27 | 0.583 |
| plasma | Float32 | PIConGPU 0.8.0 (MIN_WEIGHTING 1.0e-6) | 1104 × 128 × 128 | 1.54e7 | 10.1 | 16.7 | 0.56 | 0.66 |  |
| plasma-nodopant | Float32 | ParticleMesh, Reference | 448 × 128 × 128 | 7.3e6 | 26.3 | 43.4 | 3.58 | 3.61 | 0.33 |
| plasma-nodopant | Float32 | ParticleMesh, Fast | 448 × 128 × 128 | 7.3e6 | 10.0 | 23.9 | 1.37 | 1.37 | 0.868 |
| plasma-nodopant | Float32 | PIConGPU 0.8.0 (MIN_WEIGHTING 1.0e-6) | 1104 × 128 × 128 | 1.53e7 | 8.69 | 14.2 | 0.481 | 0.566 |  |
| plasma | Float64 | ParticleMesh, Reference | 448 × 128 × 128 | 7.61e6 | 109.0 | 177.0 | 14.9 | 14.3 | 0.503 |
| plasma | Float64 | ParticleMesh, Fast | 448 × 128 × 128 | 7.66e6 | 31.1 | 52.8 | 4.24 | 4.06 | 1.76 |
| plasma | Float64 | PIConGPU 0.8.0 | 1104 × 128 × 128 | 1.54e7 | 54.9 | 89.0 | 3.03 | 3.57 |  |
| plasma-nodopant | Float64 | ParticleMesh, Reference | 448 × 128 × 128 | 7.3e6 | 60.0 | 99.9 | 8.17 | 8.22 | 0.786 |
| plasma-nodopant | Float64 | ParticleMesh, Fast | 448 × 128 × 128 | 7.3e6 | 20.9 | 40.7 | 2.84 | 2.86 | 2.26 |
| plasma-nodopant | Float64 | PIConGPU 0.8.0 | 1104 × 128 × 128 | 1.53e7 | 47.1 | 75.7 | 2.61 | 3.07 |  |
Left out: bench3d-5090/picongpu-lwfa-plasma, its fields non-finite by step 1704.
Left out: bench3d-5090/picongpu-lwfa-plasma-nodopant, its fields non-finite by step 1704.

![Steady time per step](wp-090-gpu-benchmark-picongpu-3d/compare/steps.png)

In Float64 the two codes' LWFA runs end with the magnetic field energy within 0.15 % of each other and PIConGPU's electric field energy 9.6 % above ParticleMesh's (PIConGPU's sum includes its hidden domain and absorber); both runs of ParticleMesh give WP-082's born weight, 2.70 × 10⁻³. In Float32 each code ends with its Float64 field energies: PIConGPU's within 2 × 10⁻⁶ (with the floor), ParticleMesh's within 10⁻⁶. The rows of PIConGPU's first Float32 runs, at the deck's floor of 10⁻²⁰, are left out ("Left out" above).

c128-p8-r2 is PIConGPU alone as two ranks on the one GPU (`-d 1 2 1 -r 2`), the layout its moving window needs: 3.1× its one-rank time on the same plasma. Its LWFA runs pay this, ParticleMesh's do not.

## Why PIConGPU's Float32 LWFA runs need a weighting floor

- PIConGPU's absorbing particle boundary, the default on an open side, multiplies the weighting of every particle inside the field PML by exp(−∫σ dt) each step and rescales its momentum with it, down to `particles::MIN_WEIGHTING` (`particles/boundary/Absorbing.hpp`, `DampWeightsInPml`, after Lehe et al. 2022). WP-082's deck sets that floor to 10⁻²⁰ so that the ramp's first cells and the dopant are loaded (PIConGPU's default floor is 10).
- The dumps of a 6-step run show the factor per step graded through the 12 PML cells, from 0.99999 at the inner edge to 0.049 at the wall (runs/bench3d-5090-nowin-dump, the plasma-edge deck with the window held, its weight map read from dumps at steps 0 and 5). At that rate an electron's weighting falls below about 10⁻¹⁵ within 14 to 22 steps, and the electrons' kinetic energy then overflows in Float32 (inf, then nan in the fields two steps later). Float64 holds.
- The plasma lies in the PML in three places: along both transverse sides from the start (non-finite by step 22, runs/bench3d-5090-nan25); along the window's axis at the front when the window is held (by step 14); and at the back after the window's first slide at step 1224, which moves the window by one rank's domain (552 cells) and puts the plasma into the back PML (by step 1236, with the plasma kept out of the transverse PML, `picongpu-edge-diag`). With the window on, PIConGPU switches the front PML off for the whole run. A particle boundary that deletes electrons before the transverse PML changes nothing at step 1236 (`picongpu-edge-pbc`).
- With `MIN_WEIGHTING = 10⁻⁶` every energy stays finite through step 1704 (field and electron energies every step, runs/bench3d-5090-floor32, `picongpu-floor-diag`), and the field energies at the end equal those of the Float64 run to 2 × 10⁻⁶. The plasma's weightings start at 0.57 (the dumps) and the dopant's at about 10⁻² in the first cells of its section (estimated from its profile, not read from a dump), so the floor removes no particle at the load; it stops the damping of a particle in the PML at 10⁻⁶, against the plateau's 3 × 10⁴.

## Not shown

- The per-run marks (every 40 or 85 steps), the energies and the start-up of every run are in each run's `timing.json` and in `comparison.json`; PIConGPU's Float32 LWFA timings at the deck's floor of 10⁻²⁰ are left out of the comparison and listed in it under `excluded`.
- Why ParticleMesh's step is slower: no per-kernel split was measured here (WP-091 and the Fast-mode work, #550, take that up).
- Other GPUs, more ranks or GPUs, and sizes beyond 256³.

## Open issues

- ParticleMesh's Fast mode is slower than Reference in every uniform case and in none of the LWFA ones; the sparse, moving plasma of the LWFA case is where atomics win.
- PIConGPU 0.8.0 hung at exit after writing openPMD output with this deck on the 5090 (as in WP-082) and had to be killed.
