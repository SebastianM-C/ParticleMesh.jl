+++
id = "WP-122"
status = "active"
goals = ["A2", "A4", "A8"]
depends_on = ["WP-115", "WP-116"]
adds_dependencies = []
+++
# WP-122: the integer flux deposit tile by tile, as a setting

Let the user choose that the particles of a tile of cells add their integers in a workgroup's shared memory before the grid (`EMNumerics(; tile)`), beside the default in which every particle adds to the grid, since which one is faster depends on the plasma, the element type and the card. It works when the current and whole runs with a moving window and ionization keep the bits of the default on the CPU backend and agree with it to roundoff on a GPU, for Float32, Float64 and duals and in reverse mode, and whole 2D and 3D steps with it, the sort included, are timed on an RTX 5090 against the default.
Left: the timings on an RTX 5090 and the tests on CUDA (this package's pull request).
