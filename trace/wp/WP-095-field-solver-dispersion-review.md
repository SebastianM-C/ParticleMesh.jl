+++
id = "WP-095"
status = "active"
goals = ["A2", "A7"]
depends_on = ["WP-065", "WP-079", "WP-081"]
adds_dependencies = []
+++
# WP-095: the field solver dispersion study, reviewed

The Smilei study of Yee, M4 and Lehe on WP-065's ionization-injection case (whether a low-dispersion solver changes J, the wake and the laser at λ₀/16 to λ₀/96, and where Yee's dispersion matters at low density) as a driver in `scripts/lowdisp/` that regenerates its namelists and recomputes every number from the run branch, and a report of it. It holds when the stencils' dispersion relations meet their closed forms (Yee's Courant limit and second-order error, M4's and Lehe's exactness along x at c Δt = Δx), the measured vacuum velocities follow those relations, and an independent numerics review's findings are answered in the report.
