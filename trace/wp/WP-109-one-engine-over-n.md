+++
id = "WP-109"
status = "active"
goals = ["A0", "A4", "A8"]
depends_on = ["WP-018", "WP-057", "WP-108"]
adds_dependencies = []
+++
# WP-109: N = 1 through the N-axis engine and step

Run N = 1 through the code of every N: the engine's gather, depositions, guards, sort and loads at N = 1 are its N-axis kernels behind one-line methods, and the module's step at N = 1 keeps no gather, move or kinetic-energy method of its own, so a transfer is fixed in one place. It works when the N = 1 engine digests recorded before the 2D port still hold, the module's 1D runs keep their bits on the CPU and on CUDA but for the kinetic energy, which becomes the chunk sums of N ≥ 2, and no frozen kernel of before is needed to say so. Left: the CUDA digests against main, the breakers.
