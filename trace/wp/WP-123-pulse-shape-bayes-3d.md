+++
id = "WP-123"
status = "done"
goals = ["A0", "A3", "A7"]
depends_on = ["WP-048", "WP-087"]
adds_dependencies = []
+++
# WP-123: Bayesian optimization against gradients on the 3D pulse shape

Search WP-087's 3D pulse-shape box for the same trapped-electron objective with Bayesian optimization of plain runs and with L-BFGS-B on gradients, from the same starts, on the same card and for the same GPU time, over all fourteen parameters and over the four that WP-087 found to matter, to see whether the gradients pay for themselves. It is understood when the Bayesian optimizer finds the known optimum of a closed-form function of fourteen parameters, and the best value of either method against GPU time is in a report.

Outcome: the gradients do not pay for themselves on this case (reports/wp-123-gradients-bayes-3d.md): both searches find the same best value, and the Bayesian one passes 90 % of it in 1.5 against 2.3 GPU minutes for four parameters and 9.1 against 18.4 for fourteen, in the median over five starts. Neither finds the better optimum from every start: with fourteen parameters one gradient search stopped at its start and two Bayesian ones ended in a second optimum.
