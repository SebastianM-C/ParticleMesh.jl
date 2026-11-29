+++
id = "WP-103"
status = "proposed"
goals = ["A0", "A3", "A7"]
depends_on = ["WP-087"]
+++
# WP-103: a Bayesian-optimization baseline for the 2D pulse-shape optimum

Search WP-087's 2D pulse-shape box with Bayesian optimization on a surrogate that is fitted to J and to its gradient at each run, with a noise term for J's small-scale bumps, in the full box and in WP-099's active subspace, to see whether a global search finds a better pulse than the five L-BFGS-B starts and what the gradients buy per PIC run. It is understood when the surrogate reproduces a closed-form test function's known optimum, the gradient-enhanced fit needs fewer evaluations there than the value-only one, and the best J against the number of PIC runs is compared with WP-087's starts in a report.
