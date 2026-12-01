"""
    LinearModes

The linear modes of the cross-code benchmark cases (A5): what linear theory says they do, and
how a run's output measures it. Three modules, each usable on its own:

- `Theory`: the dispersion relations and their roots (Landau damping, the cold two-stream and
  Weibel instabilities in 1D and 2D, Landau damping with a relativistic push), and the exact
  linear solution of a cold case's initial state (`cold_ivp`).
- `Observables`: rate fits on time series (`damping_from_peaks`, `growth_from_window`,
  `checked_fit`), mode amplitudes and complex mode coefficients on periodic grids, and the
  filtered Gauss check.
- `Ensemble`: the observable of a seed ensemble, fitted on the seed mean of the complex mode
  coefficient, with the jackknife over seeds (`ensemble_damping`, `aggregate_seeds`,
  `seed_scatter`).

The package reads no output format and loads no simulation code: the readers and the other
codes' input generators are `CrossCode`'s, the simulation is ParticleMesh's.
"""
module LinearModes

include("theory.jl")
include("observables.jl")
include("ensemble.jl")

end
