+++
id = "WP-123"
status = "active"
goals = ["A0", "A3", "A7"]
depends_on = ["WP-048", "WP-087"]
adds_dependencies = []
+++
# WP-123: Bayesian optimization against gradients on the 3D pulse shape

Search WP-087's 3D pulse-shape box for the same trapped-electron objective with Bayesian optimization of plain runs and with L-BFGS-B on gradients, from the same starts, on the same card and for the same GPU time, over all fourteen parameters and over the four that WP-087 found to matter, to see whether the gradients pay for themselves. It is understood when the Bayesian optimizer finds the known optimum of a closed-form function of fourteen parameters, and the best value of either method against GPU time is in a report.

Left: the runs on the GPU and the report.
