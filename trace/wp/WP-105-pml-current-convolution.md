+++
id = "WP-105"
status = "done"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-034"]
adds_dependencies = []
+++
# WP-105: the PML's convolution on the current in its layer, and a frequency shift that does not vanish inside it

Apply each PML's own recursive convolution to the current components tangential to its layer (J/s, the stretched-coordinate form of Ampère's law, so that a steady current in the layer has a steady field; #343), and grade α so that it is not zero on the layer's deepest node, where σ > 0 makes the static stretch infinite (#357's growing uniform Bz). It works when a static current loop inside each layer stays bounded over 10⁵ steps at α = 0 and α > 0, #343's plasma run and #357's static window stay bounded, a step without current in the layer keeps its bits, Gauss's law off the layer holds to roundoff, and the reflection still matches the discrete theory of the PML.

Outcome: tests T-1380 to T-1386 and `reports/wp-105-pml-current.md`; where layers cross, the stretched current is a product (J/(s_y s_z)), so each layer writes its stretched current back into J for the next (added corrections grew a corner loop as N²), and the default α_min = α_max/10 costs 1.1 to 2.5 times the reflection. Not reached: the field on the layer rows of #343's run keeps rising at α = 0 and α_max = 0.2, at 32 × 64 cells the field off the layer exceeds the matched layer's by 1.17 at α = 0 on one seed, and the 3D plasma's field off the layers stays 300 to 570 times the matched layer's (the report's "Limits").
