+++
id = "WP-104"
status = "proposed"
goals = ["A0", "A7"]
depends_on = ["WP-043", "WP-065", "WP-087"]
+++
# WP-104: whether a long-horizon gradient follows J's trend, and a gradient for the optimizer when it does not

Find what makes J rough below the optimizer's step over long horizons, in WP-065's trapped-beam case (the delay and the high density of #495, WP-087's 2D optimum) and in WP-043's wake case past 900 steps (#370): along each direction, follow in time the dual tangent of the trapped electrons and J's dual against secant slopes of plain runs over a ladder of steps, at two particle counts and two shape orders, to tell exponential (chaotic) growth from piecewise smoothness; then hand L-BFGS-B, at equal cost, either the dual at the point or the mean of duals over a small Gaussian cloud of parameter points, which is the derivative of J smoothed at the cloud's width. It is understood when the cloud mean reproduces the derivative of a closed-form rough function's smoothed version, matches the secant slope over the cloud's width within its standard error at WP-087's optimum and in WP-065's delay, and a report gives, per case and horizon, the parameter scale below which the dual stops following J's trend and what the smoothed gradient does to the optimizer's paths.
