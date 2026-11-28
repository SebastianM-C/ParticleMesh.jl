+++
id = "WP-096"
status = "active"
goals = ["A0", "A2", "A4", "A8"]
depends_on = ["WP-041", "WP-045", "WP-052", "WP-076"]
+++
# WP-096: the deposition study and the objective snapshots, reviewed and on main

Bring the drivers of the deposition deep dive (`scripts/deposition/`) and of the Objectives page's snapshots (`scripts/optim/snapshots.jl`) onto `main` with tests, publish their runs, and write a short report on each that says which of their conclusions the runs support. It works when the drivers' checks pass on `main` against the engine's own sorts and deposits, the reports' tables are printed from the published runs, and an independent numerics review's findings are answered in the reports.
