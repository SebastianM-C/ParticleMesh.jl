+++
id = "WP-105"
status = "done"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-034"]
adds_dependencies = []
+++
# WP-105: the PML's convolution on the current in its layer, and a frequency shift that does not vanish inside it

Apply each PML's own recursive convolution to the current components tangential to its layer (J/s, the stretched-coordinate form of Ampère's law, so that a steady current in the layer has a steady field; #343), and grade α so that it is not zero on the layer's deepest node, where σ > 0 makes the static stretch infinite (#357's growing uniform Bz). It works when a static current loop inside each layer stays bounded over 10⁵ steps at α = 0 and α > 0, #343's plasma run and #357's static window stay bounded, a step without current in the layer keeps its bits, Gauss's law off the layer holds to roundoff, and the reflection still matches the discrete theory of the PML.

Outcome: tests T-1380 to T-1386 and `reports/wp-105-pml-current.md`; where layers cross, the stretched current is a product (J/(s_y s_z)), so each layer writes its stretched current back into J for the next (added corrections grew a corner loop as N²), and at α = 0 the field on the layer rows of #343's run still rises slowly (0.72 to 2.57 over 6000 steps) while the field off the layer stays below the matched layer's.
