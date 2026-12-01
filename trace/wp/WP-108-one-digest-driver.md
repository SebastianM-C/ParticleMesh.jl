+++
id = "WP-108"
status = "done"
goals = ["A4"]
depends_on = ["WP-014", "WP-042"]
adds_dependencies = []
+++
# WP-108: one state digest, one digest driver for both suites, and the suites at the runner's thread count

Hash a module state one way, list each suite's Reference digest families in its `test/cases.jl`, and print them all on a chosen backend from one in-repo driver, so that a change that must keep the bits compares two trees with one command; run CI at four threads and drop the thread-count subprocesses and the one-thread-only checks. It works when the digest sees one flipped bit of any evolved array, extra, `K` or history, every family of the cases files is listed, and the driver prints a family with the test process' bits. Outcome: `state_digest` and `DigestDriver` in T-1410 to T-1413, `scripts/digest/digest.jl`; the Reference allocation checks a sort reaches are broken at more than one thread (#82, `sort_allocates`).
