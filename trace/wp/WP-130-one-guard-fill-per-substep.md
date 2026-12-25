+++
id = "WP-130"
status = "done"
goals = ["A2", "A4"]
depends_on = ["WP-057", "WP-034", "WP-072"]
adds_dependencies = []
+++
# WP-130: one guard fill per sub-step of the mesh solve

Fill the guard cells of a field once per sub-step of the mesh solve, behind the absorbing layers' corrections, instead of after the update and again after every correction, which overwrites guards nobody has read. It works when every run keeps its bits, on the CPU backend and on CUDA, and the 3D trapped case's step is timed on a GPU against main, plain and with duals.

Outcome: T-1640 to T-1642; on an RTX PRO 6000 a step of the trapped 3D case takes 1.7 % less time, 1.4 % less with 4 partials, and a 2D step 2.8 % less, with `main`'s bits (`reports/wp-130-field-update.md`).
