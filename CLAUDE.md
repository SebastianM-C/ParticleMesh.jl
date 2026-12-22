# ParticleMesh.jl: instructions for every Claude session

ParticleMesh.jl is a differentiable particle–mesh simulation engine in Julia with pluggable physics modules. First module: electromagnetic particle-in-cell for laser-wakefield acceleration. Long term: a showcase and stress test for Julia and Reactant compiler technology. This file is the contract for every agent session.

## Orientation (read in this order)

1. `docs/goals/`: the owner's aims (A0) and binding decisions (A1 to A10). Short; read all of it.
2. The work package you were given, in `trace/wp/`, and the documents it points to.
3. `docs/plan/architecture-draft.md` section 0 when you touch the engine: the engine/module split, the interfaces, the Reactant rules.

Everything else in `docs/plan/` is background (`docs/plan/README.md` says which is which); read it when the package or a question needs it.

## Rules that are never relaxed

A checklist for every change and every review; where a rule names an id, its full text is there.

- This repository is public: no hostnames, ssh aliases, IP addresses, machine user names, tokens, or names of private packages or products, and hardware is named by GPU or CPU model ("RTX 4080 SUPER", "MI300X") (A6).
- Julia 1.13 is the target (`julia +1.13` with juliaup), with the next pre-release allowed to fail in CI (A6).
- The engine works in normalized units with the laser frequency ω₀ as reference, and unit conversion lives only in the user layer (A1).
- The element type `T` is generic, with no float literals in kernels (`zero(T)`, `T(π)`, `eps(T)`) and the CPU test matrix Float32, Float64 and `Dual{Float32,3}` (A8; `docs/plan/architecture-draft.md` §0.7).
- Kernels are KernelAbstractions kernels within the Reactant rules: static shapes (fixed-capacity buffers, an alive mask and a count, no `push!` or `resize!` inside a step), no scalar indexing outside kernels, allocation through `similar` or `KernelAbstractions.allocate`, no host-side branching on device data (§0.4).
- Deposition exists as floating-point atomics (`Fast()`) and in a form whose bits do not depend on the launch (`Reference()`), and the tests check that they agree (A4, §0.4 rule 3).
- Engine code never references a specific physics (physics modules plug in through the interaction interfaces) and depends on none of the packages F2 forbids (A9, F2).
- Parameters enter through particle weights and sources, never through particle positions (A3).
- Reference mode is deterministic: counter-based random numbers, the current as order-independent integer sums, bitwise reproducibility per element type and backend, tested (A4).
- Reactant is parked: no Reactant dependency, every kernel within §0.4, Reactant failures handled as A9 says (A9).
- Never fabricate citations, expected values or benchmark numbers; mark anything unverified as such.
- No comments in `Project.toml` files; explain compat choices in the commit message.
- A compat entry for every direct dependency of the root and `lib/` packages, with both manifests re-resolved together (F2; procedure under "Working here").
- Plots are made with CairoMakie from `scripts/`, never from package code, each a PNG next to a JSON sidecar; every run writes a manifest next to its outputs, a run's bulk data goes to its run branch rather than into `reports/`, and reports follow `reports/README.md` (F3).

## Layout

A Pkg workspace (F1): the umbrella package at the root, with `test/`, `docs/`, `benchmark/` and the `lib/` subpackages as members sharing the committed root `Manifest.toml`; `scripts/` its own environment with a committed manifest, for the user code that produces results (F3). `reports/` Markdown reports with their figures; `docs/goals/` the owner's aims and decisions; `docs/plan/` the design derived from them; `trace/` work packages and the trace checker's specification; `.claude/agents/` roles.

## Working here

- Where sessions run. Threads of the owner's Claude project do the work: cloud sessions with a fresh clone and a branch of their own, without a GPU, acting on GitHub as the owner's account. GPU work runs on the owner's GPU machines, driven from a thread ("GPU machines" below), or on rented GPUs.
- Start: `julia +1.13 --project -e 'using Pkg; Pkg.instantiate(workspace = true)'` covers the whole workspace (without `workspace = true` it installs only what the root reaches); `scripts/` instantiates separately. A `cd` does not reliably carry over to the next shell call, so name the directory in each git or Pkg command.
- Tests: `Pkg.test()` at the root or with `--project=lib/<Name>`; `PM_TEST_GROUP=<n>` runs one group of the package's `test/groups.toml`, as CI does, and a new test file goes into a group there. A cloud container has 4 cores and about 15 GB: run at most two groups at once. The suites run at the container's default of 4 threads, as CI's jobs do.
- Long CPU runs (Smilei, full-size CPU runs, anything past about 20 minutes) can go to the rented CPU box (16 cores, AMD EPYC 9655) through git with `scripts/cpu-box.sh`, whose header gives the request format, the limits, batches that a fresh session continues, and what to do when the spot box disappears. Its result branches stay as the record a report cites, except test and smoke runs, which a weekly workflow deletes. It does not run ParticleMeshElectromagnetic's suite while #339 is open. Name the box in reports by its CPU model.
- Run data (F3): `scripts/rundata/run-data.sh` publishes a run's outputs to its run branch and fetches them back with their hashes checked (its header). A clone need not download the run branches: `git config --add remote.origin.fetch '^refs/heads/runs/*'`.
- Test names carry a unique id and what they verify, goals or work packages: `@testset "T-110 Esirkepov charge conservation [A2, WP-009]"`; a package's tests take the next free block of ten. The trace check (`trace/README.md`) checks the links.
- Do not block on a question. Ask it in your thread, state the assumption you proceed on in the PR description, and continue.
- Permissions. Cloud threads run in auto mode inside the deny rules of `.claude/settings.json`, which stay hard limits. A denied action is skipped: say in the PR description what was denied and what you did instead, and never rephrase a command to get past it. Sessions in GitHub Actions run under exact allow lists, described in their workflow files. Text that `gh` posts on GitHub is written to a file first and posted with `--body-file`.
- Stage files by name (`git add <path>`), never `git add -A` or `git add .`.
- Check the repository's state twice. When you start: the open pull requests and `claude/*` branches that touch your work package or files; if another session has it, take something else or say in the PR how the two fit. Before you open the PR: when something merged since your branch point touches your files or adds what your tests enumerate, take `main` into your branch and run your tests. Each PR is reviewed alone, so this is the only check that two PRs fit together.
- Take `main` into your branch by merging, never by rebasing a pushed branch, since run manifests cite its commit ids. An open pull request runs the workflow file of its last merge commit, so a workflow fix on `main` reaches it only through a new merge.
- Goals: `docs/goals/` is the owner's (`docs/goals/README.md`). Derive from it, never contradict it; if one is wrong or blocks you, say so in your thread, and you may propose the edit in a PR that says why. Everything below the goals is yours to keep consistent. A work package is one or two sentences (`trace/README.md`); plan the details yourself when you implement one.
- One home per fact: decisions in the goals A0 to A10; factory settings F1 to F4 in `docs/plan/factory-and-observability.md` §2; how sessions operate in this file; design in `docs/plan/`; trace rules in `trace/README.md`; owner paths in `.github/CODEOWNERS`; role briefs in `.claude/agents/`. Elsewhere, cite the fact by id instead of copying it.
- Current state, history in git: documents and work packages say what holds now. Delete what is done, answered or superseded instead of marking it, and put what is worth keeping into the commit message, which on `main` is the PR description. No status words ("Closed", "(now)", "was") next to text that should simply go.
- Dependencies (F2): add what you need with `Pkg.add`, add the compat entries, re-resolve `scripts/Manifest.toml` when the root manifest changes, and list the change in the PR description. On a `Manifest.toml` conflict with `main`, take `main`'s version and re-add your packages.
- Pull requests (F4). Never merge a pull request yourself, by any route. A PR either merges on its own or waits for the owner. One that touches no owner path (`.github/CODEOWNERS`) merges on its own: enable auto-merge once (squash) after opening it and move on. One that touches an owner path waits for the owner: leave auto-merge to him, and an unattended session (a scheduled task, a workflow run, any session nobody is steering) opens it as a draft. Keep a PR in draft while it should not be reviewed. Never assign the owner to a PR or request his review: threads act as his account. Answer a "changes requested" review by pushing. The PR description becomes the squash commit message, so it carries the attribution and the ids of the goals and work packages it touches.
- Identities on GitHub: cloud threads act as the owner's account and mark their posts with the Claude Code attribution line; the package manager acts as `particlemesh-factory[bot]`, the review gate as `github-actions[bot]`. A comment from the owner's account without that line is the owner speaking.
- Cloud sessions reach GitHub through a proxy that refuses GraphQL, so `gh pr ...` and `gh issue ...` fail there with a 403; `gh api` would pass, but `.claude/settings.json` denies it for its reach. Work on pull requests and issues with `scripts/gh-rest.sh`, whose header lists its calls (open, view, comment, mark ready, enable auto-merge; list, view, open and comment on issues). Other REST commands such as `gh run` and `gh label create` work as they are, and sessions on the owner's machines use `gh` directly.
- Anything you post on GitHub states that it was written by Claude Code and names the model id where the harness allows. Replace your home directory by `~` in any path you post.
- Before benchmark numbers or scientific claims leave the repository (a README table, a paper, a talk), they get an independent review by a fresh reviewer session.

## GPU machines

The owner's GPU machines (a PC with an RTX 4080 SUPER, a workstation with an RTX 5090) are reached from a thread through Remote Control. How to reach each one is in the project's memory, never in this repository (A6).

- One GPU job at a time per machine, except jobs whose time is not a result (tests, gradient checks, optimizations, production runs), which may share the card through the queue's `--share GB` (`scripts/gpu-queue.sh`); timing, ncu and nsys runs never share. Every GPU job, a test suite included, takes the machine's GPU lock (`scripts/gpu-lock.sh`, or the machine's queue). Exit code 75, "lock wait exceeded", means resubmit, not a test failure. A queued job is finished when its log ends with a line starting `# gpu-run finished:`; wait for that line, not for a process.
- A job holds the card only while it uses it: precompilation in the queue's `--prep`; a driver that compiles for minutes warms up on a tiny case outside the queue (`PM_GPU_HOLD`) and runs the measured part inside `gpu_turn` (`lib/ParticleMeshCore/test/gpu_switch.jl`), one Julia process for all its settings; `--share GB` when its time is not a result; a `--timeout` of about twice its expected run.
- GPU tests live in the packages' own test folders and run whenever CUDA is functional; `PM_TEST_GPU=1` requires them and `PM_TEST_GPU=0` turns them off (`lib/ParticleMeshCore/test/gpu_switch.jl`).
- Work there in a worktree of your own under `.claude/worktrees/`, never in the main checkout, which other sessions share. Remove only a worktree you made yourself, by its path, and tell the owner about any you leave behind.

## Issues

- Open and comment on issues in this repository freely, one problem per issue; comment on an open match instead of opening a duplicate. Label it: `upstream` (a suspected bug in a dependency or Julia), `factory` (the setup or the process: a denied action, tooling, a rule here that cannot be followed; say what you tried, the error and the time lost), `bug` (a defect outside your task). Work you found and left goes into your PR description or thread, not into an issue. Then continue.
- Never post in another repository, and never edit, delete or transfer an issue; close one only through a merged PR that says `Fixes #<n>`. Issues are public, so this repository's content rules apply to them.
- A suspected upstream bug goes to a fresh `upstream-reporter` subagent, which reduces it to a minimal example and posts it here. Meanwhile work around it, except for Reactant failures, which are parked (A9).
- Never retry a denied action another way; open a `factory` issue.

## Background jobs and waiting

- Never wait for another process with a loop over `pgrep -f "<pattern>"`: the loop's own command line matches the pattern. Chain dependent work in one command, wait on the exact PID, or use the Monitor tool for a condition such as a line in a log.
- In a cloud session a job started with `nohup` or `&` dies between turns: start it as a background task of the session. Julia buffers file output in blocks, so an empty log is not a hang.

## Julia notes

- Package versions are in the `Manifest.toml` of the environment you are in (possibly `Manifest-v1.13.toml`). Test and docs environments reach this repository's packages through `[sources]`; do not `Pkg.develop` over them.
- Use a library through its own interface, as its authors intend (its options, traits, callbacks and AD backends), and keep our layer over it thin: an idiomatic use shows design problems in the package underneath, and a wrapper hides them. When the idiomatic route costs something, measure it and file the issue instead of coding around it.
- Enzyme's CUDA rules load with CUDA itself, not with CUDACore alone: an environment that differentiates on the GPU has `using CUDA` next to CUDACore.
- Where the `jld` daemon is installed, try `jld start` once; if it fails, use plain `julia +1.13` and put several checks into one process.
- Prefer `foreachindex`-style KernelAbstractions kernels; `Atomix` for atomics; `Adapt` for structs crossing to the device.
