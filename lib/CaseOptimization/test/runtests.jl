# Tests of CaseOptimization: julia +1.13 --project=lib/CaseOptimization -e 'using Pkg; Pkg.test()'
using Test
using CaseOptimization
using Aqua: Aqua
using ForwardDiff: ForwardDiff
using JSON: JSON
using LinearAlgebra: Symmetric, cholesky, norm
using MadNLP: MadNLP
using Optimization: OptimizationFunction, OptimizationProblem, AutoForwardDiff, MaxSense, ReturnCode, solve
using OptimizationBase: OptimizationBase
using OptimizationLBFGSB: LBFGSB
using OptimizationMadNLP: MadNLPOptimizer
using TimerOutputs: TimerOutput, @timeit

include("problem.jl")
include("store.jl")
include("bayes.jl")

@testset "T-1512 CaseOptimization patches nothing: no piracy, no stale dependencies or missing compat [A6, WP-117]" begin
    Aqua.test_all(CaseOptimization)
end
