+++
id = "WP-099"
status = "active"
goals = ["A0", "A3", "A7", "A8"]
depends_on = ["WP-087"]
adds_dependencies = ["Sobol"]
+++
# WP-099: which pulse-shape knobs move the 2D objective, and whether its optimum survives the carrier phase

Screen WP-087's 2D pulse-shape box for the directions that move J: the active subspace (the eigenvalues and eigenvectors of the mean of ∇J∇Jᵀ over the box) from the pilot's optimizer points and from a Sobol design over the box, with bootstrap intervals, and test the pilot's reading that P₄ mostly acts as focus against the vacuum shift of the beam's peak; then run J and its gradient at the unaberrated pulse and at each optimum over eight carrier-envelope phases, to see whether the gain over the unaberrated pulse survives a phase that is not controlled. It is understood when the estimator reproduces closed forms (a ridge function's rank-one matrix, the defocus mode's exact focus shift), the phase's dual derivative matches central differences, J at the unaberrated pulse repeats with period π in the phase as the mirror symmetry demands, and the results are in a report.

Left: this pull request.
