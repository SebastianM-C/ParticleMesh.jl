+++
id = "WP-132"
status = "done"
goals = ["A2", "A4", "A7", "A8"]
depends_on = ["WP-042", "WP-070"]
adds_dependencies = []
+++
# WP-132: the field gather summed axis by axis

Let `gather_at` sum the field over a particle's stencil along one axis at a time, so that a gather at N = 3 with three weights per axis takes 39 products and not 81, for plain numbers and duals. It works when it agrees with the tensor product's sum to roundoff for every element type, N = 1, 2 and 3, mixed orders and staggers, when 1D results keep their bits, on the CPU and on CUDA, when Enzyme's reverse pass through the 3D step gives the same gradient to roundoff without more memory, and when whole 2D and 3D steps on a GPU are not slower than before.

Outcome: T-1660 to T-1662; on an RTX PRO 6000 a step of the trapped 3D case takes 2 % less time with 4 partials and 3 % less without, a 2D step the same as before, and the reverse pass has the same gradient to 3e-6 and keeps as much per particle. On CUDA the 1D bits hold only because the last axis' sum starts from zero: from the first product on, the compiler fuses another multiply-add (`sum_by_axes`).
