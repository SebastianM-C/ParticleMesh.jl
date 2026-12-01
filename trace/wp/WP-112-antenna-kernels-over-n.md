+++
id = "WP-112"
status = "done"
goals = ["A4", "A8"]
depends_on = ["WP-026", "WP-066", "WP-073", "WP-085"]
adds_dependencies = []
+++
# WP-112: one pair of Yee antenna kernels over N for every laser

The Yee antenna has one B kernel and one E kernel over `N`, which the GaussianLaser, the 2D ShapedLaser and the tabulated 3D ShapedLaser all launch, in place of a pair per dimension and a copy for the shaped laser. It holds when every antenna digest (Gaussian, shaped and Zernike lasers, Yee and M4, 2D and 3D, two launch shapes) keeps its bits on the CPU and on CUDA, and a test checks the one pair's indexing on every row and layer for each laser.
Outcome: T-1450; the 58 antenna digests (CPU, and CUDA on an RTX 5090) are the same bits before and after, and the three kernel pairs became one.
