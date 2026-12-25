+++
id = "WP-132"
status = "active"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-042", "WP-070"]
adds_dependencies = []
+++
# WP-132: the field gather summed axis by axis

Let `gather_at` sum the field over a particle's stencil along one axis at a time, so that a gather at N = 3 with three weights per axis takes 39 products and not 81, for plain numbers and duals. It works when it agrees with the tensor product's sum to roundoff for every element type, N = 1, 2 and 3, mixed orders and staggers, when 1D results keep their bits (but for the sign of a zero), when Enzyme's reverse pass through the 3D step gives the same gradient to roundoff without more memory, and when whole 2D and 3D steps on a GPU are not slower than before.

Left: the digests, the 2D step's time and the 3D reverse pass on a GPU, in this package's pull request.
