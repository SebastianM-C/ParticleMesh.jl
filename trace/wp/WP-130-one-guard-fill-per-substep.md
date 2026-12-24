+++
id = "WP-130"
status = "active"
goals = ["A2", "A4"]
depends_on = ["WP-057", "WP-034", "WP-072"]
adds_dependencies = []
+++
# WP-130: one guard fill per sub-step of the mesh solve

Fill the guard cells of a field once per sub-step of the mesh solve, behind the absorbing layers' corrections, instead of after the update and again after every correction, which overwrites guards nobody has read. It works when every run keeps its bits, on the CPU backend and on CUDA, and the 3D trapped case's step is timed on a GPU against main, plain and with duals.

Left: the timings and the CUDA digests on a GPU.
