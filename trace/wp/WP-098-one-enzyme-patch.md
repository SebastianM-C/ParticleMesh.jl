+++
id = "WP-098"
status = "active"
goals = ["A0", "A3", "A6", "A7"]
depends_on = ["WP-078", "WP-086"]
+++
# WP-098: one guarded Enzyme patch instead of a folder of them

Delete `scripts/enzyme/spike/` and leave one patch of KernelAbstractions' reverse rule that the drivers include by name, that refuses versions it was not checked against, and whose switches are in the run manifest. It works when no file is chosen through `PM_ENZYME_PATCH`, a GPU test reproduces #546's expected adjoints and a dual-number comparison of one engine step through the patch, and the trapped-beam gradients of WP-078 and WP-086 are unchanged.
