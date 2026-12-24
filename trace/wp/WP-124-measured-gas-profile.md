+++
id = "WP-124"
status = "active"
goals = ["A0", "A2", "A3", "A8"]
depends_on = ["WP-074", "WP-084", "WP-092", "WP-120"]
adds_dependencies = []
+++
# WP-124: a measured gas density, and the Palaiseau hydrogen experiment

Let a moving window's plasma follow a density table through measured points, differentiable in its values and its place, and set up the 2.7 mJ hydrogen experiment of Monzac et al. (arXiv:2406.17426) with the gas profile and the laser of its own simulations. It works when the table's factor is its closed form and Gauss's law and the gradients hold through a laser-driven run with it, and when full 3D runs give the measured beam's charge and energy (about 2 pC, a peak at 7 MeV) or say what separates them from it.

Left: the full 3D runs, which need a GPU with 32 GB; `scripts/palaiseau/palaiseau.jl` runs them.
