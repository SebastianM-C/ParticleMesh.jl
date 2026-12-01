+++
id = "WP-109"
status = "done"
goals = ["A0", "A4", "A8"]
depends_on = ["WP-018", "WP-057", "WP-108"]
adds_dependencies = []
+++
# WP-109: N = 1 through the N-axis engine and step

Run N = 1 through the code of every N: the engine's gather, depositions, guards, sort and loads at N = 1 are its N-axis kernels behind one-line methods, and the module's step at N = 1 keeps no gather, move or kinetic-energy method of its own, so a transfer is fixed in one place. It works when the N = 1 engine digests recorded before the 2D port still hold, the module's 1D runs keep their bits on the CPU and on CUDA but for the kinetic energy, which becomes the chunk sums of N ≥ 2, and no frozen kernel of before is needed to say so. Outcome: T-1420, T-1421 and the rewritten T-748, T-755, T-756 and T-1257 hold it; on CUDA the 1D `Dual{Float32,3}` runs move at roundoff (up to 2e-6 relative), since the move of every N rounds differently from the old 1D one, and a 1D step without current, or a Fast snapshot restored into Reference, no longer sorts the particles, so their slots differ from before while the physics does not.
