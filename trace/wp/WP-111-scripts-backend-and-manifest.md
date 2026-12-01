+++
id = "WP-111"
status = "done"
goals = ["A6", "A9"]
depends_on = ["WP-092"]
+++
# WP-111: scripts load their backend at the top level and leave the manifest to RunManifests

Scripts load CUDACore at their top level and take the backend a command line names from `RunManifests`, which also records that backend's hardware and hashes only the inputs the commit does not fix (with every tracked file that changed), so that no script needs `Base.invokelatest` or a hand-kept list of its source files. It works when the repository has no `Base.invokelatest`, the scripts' suites pass, the touched CPU drivers run on `main`, and a manifest written in a temporary git checkout hashes exactly the untracked and changed files.

Outcome: T-1440, T-1441 and T-1443 in `lib/RunManifests/test/`, T-1444 in `scripts/optim/test/`, and T-1442 in `scripts/rundata/test/`, which fails on any `invokelatest` call in the repository's Julia files; the CPU runs of the touched drivers are listed in the pull request. Loading CUDACore on a machine without a GPU adds about a second to each script start, measured in the pull request.
