+++
id = "WP-128"
status = "done"
goals = ["A0", "A3", "A7"]
depends_on = ["WP-063", "WP-087", "WP-101", "WP-118"]
adds_dependencies = []
+++
# WP-128: the best pulse shape under the barrier-suppressed ionization rate

Score WP-087's and WP-118's 3D pulse shapes with Tong and Lin's barrier-suppressed rate in place of ADK's, each shape in the same box and at the same carrier phases under both, and optimize the shape again with that rate from the best of them. It is understood when each law's optimum is scored under both laws, so that a report says what using ADK's best shape costs under the other rate, and the gradient under that rate matches central differences at the optimum as closely as it does under ADK's.

Outcome: the best shape does not move: ADK's best costs 0.2 % of J at most under Tong and Lin's rate (`reports/wp-128-barrier-suppressed-pulse-shapes.md`, T-1620 to T-1624). J's gradient matches central differences about as well under both rates; the beam metric's does not match its own values, in half the box or the whole one, so that metric was searched by values.
