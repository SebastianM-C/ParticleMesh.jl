+++
id = "WP-117"
status = "done"
goals = ["A3", "A6", "A9"]
depends_on = ["WP-058", "WP-068", "WP-087", "WP-092"]
adds_dependencies = ["MadNLP", "Optimization", "OptimizationBase", "OptimizationLBFGSB", "OptimizationMadNLP", "SciMLBase"]
+++
# WP-117: the optimization layer of `scripts/optim/` as the package `CaseOptimization`

Move the scaled Optimization.jl problem, the store of points, the L-BFGS-B driver over several starts and the Bayesian optimizer into `lib/CaseOptimization`, which names no case and no physics, so that the 2D and 3D optimizations share one driver. It works when an optimization replayed from the records of a run made before the move takes the same path to the same optimum, bit for bit.

Outcome: T-760 to T-762, T-972, T-620 to T-623 and T-1510 to T-1512 and T-1514 in `lib/CaseOptimization/test/`.
