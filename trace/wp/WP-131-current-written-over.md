+++
id = "WP-131"
status = "active"
goals = ["A2", "A4"]
depends_on = ["WP-116", "WP-129"]
adds_dependencies = []
+++
# WP-131: the step's current is written over its fields

Write the step's current from the integer sums over whatever its three fields held, instead of filling them with zeros and adding, which costs a write and a read of every node. It works when every run keeps its bits, the reverse pass included, on the CPU backend and on CUDA, and the 3D trapped case's step is timed on a GPU against main, plain and with duals.

Left: the timings and the CUDA digests on a GPU.
