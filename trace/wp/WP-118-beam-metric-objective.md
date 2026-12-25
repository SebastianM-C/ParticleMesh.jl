+++
id = "WP-118"
status = "active"
goals = ["A0", "A3", "A7"]
depends_on = ["WP-065", "WP-087"]
adds_dependencies = []
+++
# WP-118: the experiment's beam metric √Q·E/ΔE as an objective

Give the trapped electrons' spectrum the merit that Backhouse et al. (Phys. Rev. Accel. Beams 28, 121301 (2025)) optimized, √Q·E/ΔE, in a form that is smooth in every electron, and maximize it over WP-087's pulse shapes, which J leaves free to widen the spectrum. It is shown to work when the form equals closed forms on known spectra, its gradient through a run matches central differences at steps below the run's own roughness, and it ranks the spectra of WP-087's runs as the published reading of them does.

Left: an optimization of S of all electrons with the focus past 110, where the plasma injects itself, in a box of at least 160 cells across, and of S on a transverse grid of λ₀/16 or finer, where the scores and the dark charge of the coarser grid change (`reports/wp-118-beam-metric-3d/review.md`). It needs a gradient that holds there or a search without one.
