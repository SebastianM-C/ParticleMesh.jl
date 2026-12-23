+++
id = "WP-121"
status = "done"
goals = ["A2", "A7"]
depends_on = ["WP-087", "WP-120"]
adds_dependencies = []
+++
# WP-121: the 3D pulse-shape case without idle time and empty window

The pulse, the window and the end of the 3D pulse-shape case come 30 earlier and its window is two laser wavelengths shorter at the front, and a pulse whose envelope is not small where the shorter run would cut it is refused. It works when the trims leave the objective where it was in the 2D case and in the 3D one, at the base pulse and at the corner of the optimizer's chirp box with the longest front, and when a window so short that it cuts the pulse does not.

Outcome: with WP-120 a run is 1.46 to 1.54 times faster than before on an RTX 5090, J moves by at most 0.40 % over five pulses and the base pulse's partials by 2 to 4 %, most of it because 30 is not a whole number of time steps (`reports/wp-121-trims-3d.md`).
