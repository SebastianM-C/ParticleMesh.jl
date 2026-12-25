+++
id = "WP-124"
status = "active"
goals = ["A0", "A2", "A3", "A8"]
depends_on = ["WP-074", "WP-084", "WP-092", "WP-120"]
adds_dependencies = []
+++
# WP-124: a measured gas density, and the Palaiseau hydrogen experiment

Let a moving window's plasma follow a density table through measured points, differentiable in its values and its place, and set up the 2.7 mJ hydrogen experiment of Monzac et al. (arXiv:2406.17426) with the gas profile and the laser of its own simulations. It works when the table's factor is its closed form and Gauss's law and the gradients hold through a laser-driven run with it, and when full 3D runs give the charge and energy of the paper's simulation at its density (10 pC, a peak at 8 MeV) and of the measured beam at its lower one (about 2 pC, 7 MeV), or say what separates them.

Left: what separates the paper's simulation from the runs, which give neither its beam nor the measured ones; the runs and the open differences of the set-up are in `reports/wp-124-palaiseau.md`.
