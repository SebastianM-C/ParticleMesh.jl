"""
    CaseOptimization

The optimization of an expensive simulation case over a box of physical parameters, on top of
Optimization.jl. It knows nothing of the case: a case is a function of its parameters, or one that
returns a record with the objective and its gradient.

- [`case_problem`](@ref) makes a case an `OptimizationProblem` in scaled coordinates, which any
  solver of Optimization.jl that takes bounds solves; [`Record`](@ref) is the callback that keeps
  every point, [`value_gradient`](@ref) the objective and its gradient from one run, and
  `runs(timer, kind)` the count and the time of the case's runs, `is_interior_max` whether slices
  through a point show a maximum there.
- [`PointStore`](@ref) keeps every point's record in a file of its own, so that an optimization
  that was stopped continues from its records, on the same path. [`optimize_starts`](@ref) runs
  L-BFGS-B on a store from several starts.
- The solver's coordinates are any type with the bounds `lo` and `hi` and the methods
  [`free_of`](@ref) and [`z_of`](@ref); [`BoxCoords`](@ref) is a scaled box.
- [`BayesianEI`](@ref) is a Bayesian optimizer as one more solver of Optimization.jl.
"""
module CaseOptimization

using DifferentiationInterface: DifferentiationInterface
using ForwardDiff: ForwardDiff
using JSON: JSON
using LinearAlgebra: LinearAlgebra, I, Symmetric, cholesky, diag, dot, norm
using Optimization: OptimizationFunction, OptimizationProblem, AutoForwardDiff, MaxSense, ReturnCode, solve
using OptimizationBase: OptimizationBase, OptimizationCache, OptimizationState, OptimizationStats
using OptimizationLBFGSB: LBFGSB
using SciMLBase: SciMLBase
using SpecialFunctions: erfc, erfcx, erfinv
using TimerOutputs: TimerOutputs, TimerOutput, @timeit

export case_problem, value_gradient, Record
export BoxCoords, free_of, z_of, grad_z
export PointStore, record!, point_key, stored_objective, projected_gradient, optimize_start, optimize_starts
export BayesianEI
public is_interior_max, runs, path, run_kind, bayesopt, latin_hypercube, reach, splitmix64

include("problem.jl")
include("store.jl")
include("bayes.jl")

end
