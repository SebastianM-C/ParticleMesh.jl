+++
id = "WP-104"
status = "active"
goals = ["A0", "A7"]
depends_on = ["WP-043", "WP-065", "WP-087"]
+++
# WP-104: whether a long-horizon gradient follows J's trend, and a gradient for the optimizer when it does not

Find what makes J rough below the optimizer's step over long horizons, in WP-065's trapped-beam case (the delay and the high density of #495, WP-087's 2D optimum) and in WP-043's wake case past 900 steps (#370): along each direction, follow in time J's dual against secant slopes of plain runs over a ladder of steps, at two particle counts and two shape orders, and split a direction into the parts of the pulse it moves; then hand L-BFGS-B, at equal cost, either the dual at the point or a slope from J's values over a step wider than the roughness, for the directions where the dual fails. It is understood when a report gives, per case and horizon, the parameter scale below which the dual stops following J's trend and why, and what the value-based slope does to the optimizer's paths.

Left: WP-087's 2D search below 2⁻¹³ and at points other than its optimum and reference, WP-043's wake case (#370) and the optimizer's paths with a value-based slope (`reports/wp-104-long-horizon-gradients.md`, "Not shown").
