+++
id = "WP-099"
status = "done"
goals = ["A0", "A3", "A7", "A8"]
depends_on = ["WP-087"]
adds_dependencies = ["Sobol"]
+++
# WP-099: which pulse-shape knobs move the 2D objective, and whether its optimum survives the carrier phase

Screen WP-087's 2D pulse-shape box for the directions that move J: the active subspace (the eigenvalues and eigenvectors of the mean of ∇J∇Jᵀ over the box) from the pilot's optimizer points and from a Sobol design over the box, with bootstrap intervals, and test the pilot's reading that P₄ mostly acts as focus against the vacuum shift of the beam's peak; then run J and its gradient at the unaberrated pulse and at each optimum over eight carrier-envelope phases, to see whether the gain over the unaberrated pulse survives a phase that is not controlled. It is understood when the estimator reproduces closed forms (a ridge function's rank-one matrix, the defocus mode's exact focus shift), the phase's dual derivative matches central differences, J at the unaberrated pulse repeats with period π in the phase as the mirror symmetry demands, and the results are in a report.

Outcome: T-1340 to T-1344 in `scripts/optim/test/pulse2d_screen.jl` and `reports/wp-099-pulse-shape-screening.md`; ln J over the box is a function of one direction within 9° of the vacuum focus's shift, and P₄ acts as focus where J is small but not near the optima, where J's directions are not resolved; the optima keep 6.8 to 7.1 times the phase-averaged unaberrated J; and near the optima the Float32 duals depend on roundoff (#640).
