# Subpackages

Present:

- `ParticleMeshCore`: the engine (particles, grids, transfers including the charge-conserving `deposit_flux!`, sort, loading, mesh operators, KernelAbstractions kernels; no physics).
- `ParticleMeshElectromagnetic`: self-consistent electromagnetic PIC in 1D, 2D and 3D, the only physics module (A9), with its problem description kept apart from the numerics (A10); the laser antennas, the moving window, the open boundaries, the witness bunch and the field ionization are part of it, and the electrostatic cases run as its edge cases.
- `RunManifests`: the provenance of a run (F3), the `manifest.toml` next to its outputs with the commit, the hashes of its inputs and whatever the run adds.
- `LinearModes`: the linear theory of the cross-code cases (A5) and the fits that measure it, with no simulation code and no output format: the dispersion roots and the exact linear solutions (`Theory`), the rate fits and mode coefficients (`Observables`), the seed ensemble with its jackknife (`Ensemble`). The electromagnetic module's tests use it.
- `CrossCode`: the other codes of the comparisons, Smilei and PIConGPU: the generators of their input from a case file and the readers of their output (WP-113), and in `CrossCode.LWFA` the same for Wakefields' LWFA and ionization cases, whose methods load with Wakefields as the extension `CrossCodeWakefieldsExt`. Without Wakefields it loads no simulation code; the cases and the container recipes stay in `scripts/crosscode/` and `scripts/lwfa/`.
- `CaseOptimization`: the optimization of an expensive case over a box of parameters with Optimization.jl (WP-117), which knows nothing of the case: the scaled problem, the store of points that lets a stopped optimization continue, L-BFGS-B from several starts on it, and a Bayesian optimizer.
- `Wakefields`: the laser-wakefield user layer on top of `ParticleMeshElectromagnetic` (WP-092): the SI conversion of A1 for the field ionization's levels, the case type `LWFACase` read from TOML files (`read_case`) and built by `EMProblem(case)` and `EMNumerics(case)`, and the 2D optimization cases of WP-064 and WP-065 as such files (`cases/`) with their builders, the fixed-energy coupling, the objectives and their tables. The other LWFA cases and their read-outs follow.

Planned, in the order they are expected to appear: `ParticleMeshMTK` (symbolic front-end), `ParticleMeshReactant` (Reactant path and the stress-test suite).
