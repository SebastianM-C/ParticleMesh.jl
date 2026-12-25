+++
id = "WP-131"
status = "done"
goals = ["A2", "A4"]
depends_on = ["WP-116", "WP-129"]
adds_dependencies = []
+++
# WP-131: the step's current is written over its fields

Write the step's current from the integer sums over whatever its three fields held, instead of filling them with zeros and adding, which costs a write and a read of every node. It works when every run keeps its bits, the reverse pass included, on the CPU backend and on CUDA, and the 3D trapped case's step is timed on a GPU against main, plain and with duals.

Outcome: T-1650 and T-1651; on an RTX PRO 6000 a step of the trapped 3D case takes 1.1 % less time, 1.7 % less with 4 partials, and a 2D step 0.2 % less, with the same bits (`reports/wp-131-current-written-over.md`).
