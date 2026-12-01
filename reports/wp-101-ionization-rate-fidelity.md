# WP-101: the K-shell rate law and the gather of the trapped-beam case, and what they do to J and its gradient

**Summary.**
- Against the MCTDHF static-field rates of N⁵⁺ (Lötstedt, Ciappina and Yamanouchi), Tong and Lin's barrier-suppressed rate with the conventions its α were fitted with (α = 6.38, two K electrons, l* = 0) releases N⁵⁺ → N⁶⁺ on the axis of a vacuum pulse of the case's form within 5.2 % of the reference at a₀ = 1.7 to 2.2; ADK with FBPIC's conventions (one electron, l* from the neutral atom) is up to 14.4 % low there, 5.8 % at the case's a₀ = 1.9, and the fit's tunnelling rate without the factor is 1.36 to 1.65 times the reference. The trapped case now takes Tong and Lin's law (`law = "tong-lin"` in `trapped-2d.toml`); the born case keeps ADK.
- The ranking does not depend on how the reference is interpolated between its five fields: with a smooth interpolant the worst deviations are 5.3 %, 14.4 % and 62.7 %. At a₀ = 1.9 Tong and Lin's release is 1.9 % low with the piecewise reference and 4.1 % low with the smooth one.
- Below the tested range the agreement degrades: at a₀ = 1.3 to 1.6, where the optimizer's box reaches, Tong and Lin's release is 6 to 12 % low (piecewise; 5 to 7 % with the smooth reference) and ADK's 18 to 30 % low; the reference releases at most 3.1 % there.
- In the trapped-beam case (WP-065's base point, Float64, Reference mode), Tong and Lin's law raises J over ADK by 11.8 % at λ₀/64 with the compensated gather and 11.9 % with the plain one (up to 14.4 % at coarser grids), the factor by which it raises the born weight (1.119); the fit's rate without the factor raises J 1.89-fold. The elasticities d ln J/d ln z change by at most 0.20 (the duration's, −1.39 to −1.19 with the compensated gather; the density's by 0.01).
- The compensated gather, now the default of every Wakefields case, raises J by 2.6 to 2.7 % at λ₀/64 for each law and by 56 to 58 % at λ₀/16; it changes the elasticities by at most 0.14. The box's compensated ADK runs repeat WP-094's GPU runs (`cg-grid`) to 4.4·10⁻¹⁵.
- N⁶⁺ → N⁷⁺ has no reference (the table holds no hydrogen-like ion); Tong and Lin's level with hydrogen's α = 6 releases 0.56 to 0.69 of ADK's over a₀ = 1.3 to 2.2.

| | |
|---|---|
| Work package | WP-101 (`trace/wp/WP-101-ionization-rate-fidelity.md`); goals A1, A2, A3, A5, A7 |
| Code | `lib/Wakefields/src/case.jl` (`case_levels`, `case_gather`), `lib/Wakefields/test/release.jl` (the release integral and the reference), `scripts/resolution/gridppc.jl` (campaign `laws`), `scripts/resolution/laws.jl` and `laws_figures.jl` at this pull request's head; tests T-1360 and T-1361 (`lib/Wakefields/test/rate_fidelity.jl`), T-1362 (`scripts/resolution/test/resolution.jl`) |
| Commits | the compensated runs: `dd6d98b` (the CPU box's request commit on this branch, `dirty = false`); the plain runs: WP-094's `numerics` and `grid` campaigns on `runs/gridppc-gpu` (their manifests in its `results.tar.gz`) |
| Runs | `wp101-laws` (24 runs, CPU box, record `wp-101-ionization-rate-fidelity/box-wp101-laws/`); the 12 plain runs at λ₀/16 to /64 of `gridppc-gpu` (record `wp-094-grid-particle-pusher/gridppc-gpu/published.toml`) |
| Input hashes | the SHA-256 of every input in `box-wp101-laws/manifest.toml` and of every output in its `published.toml`; the plain runs' in WP-094's records |
| Environment | Julia 1.13.3, KernelAbstractions CPU on AMD EPYC 9655, 16 threads (compensated); Julia 1.13.4, KernelAbstractions CUDA on an NVIDIA GeForce RTX 5090 (plain); Float64, Reference mode, Yee, quadratic shape, Boris |
| Data | `wp-101-ionization-rate-fidelity/summary.json` (every run's J, born weight and elasticities, and the release ratios, from `laws.jl summary`); `laws.png` with its sidecar `laws.json` |
| Status | measured; not independently reviewed |

## Results

`julia +1.13 --project=scripts scripts/resolution/laws.jl table reports/wp-101-ionization-rate-fidelity/summary.json` (T-1362 holds this text to the summary). J of WP-065's case at its base point on the diagonal grids (Δy = 2Δx), and the elasticities from the runs with duals in the four free parameters (the delay fixed). "Grid's fields" is the plain gather of WP-065 and WP-094; "compensated" is `CompensatedGather(k = 1)`, the new default.

| law | gather | J at λ₀/16 | λ₀/32 | λ₀/48 | λ₀/64 | over ADK at λ₀/64 | d ln J/d ln z at λ₀/64: duration, waist, focus, density |
|---|---|---|---|---|---|---|---|
| ADK, FBPIC's conventions | grid's fields | 0.0148 | 0.0234 | 0.0252 | 0.0258 | 1.000 | -1.36, 0.21, 6.19, 4.61 |
| Tong–Lin, the fit's conventions | grid's fields | 0.0170 | 0.0262 | 0.0282 | 0.0289 | 1.119 | -1.17, 0.29, 6.04, 4.62 |
| the fit's tunnelling rate without the factor | grid's fields | 0.0282 | 0.0442 | 0.0475 | 0.0487 | 1.889 | -1.27, 0.27, 6.10, 4.58 |
| ADK, FBPIC's conventions | compensated | 0.0234 | 0.0260 | 0.0264 | 0.0265 | 1.000 | -1.39, 0.16, 6.13, 4.75 |
| Tong–Lin, the fit's conventions | compensated | 0.0264 | 0.0291 | 0.0295 | 0.0296 | 1.118 | -1.19, 0.25, 5.98, 4.75 |
| the fit's tunnelling rate without the factor | compensated | 0.0442 | 0.0491 | 0.0498 | 0.0500 | 1.888 | -1.28, 0.23, 6.06, 4.68 |

![N⁵⁺ release over the reference's against a₀, and J against the grid by law and gather](wp-101-ionization-rate-fidelity/laws.png)

The release ratios against a₀ = 1.3 to 2.2 (left; the shaded range is T-1361's) are `release` in `summary.json`: the release P = 1 − exp(−∫W dt) on the axis of E(t) = a₀·exp(−t²/36)·cos t at 0.8 µm (`axis_release`), every rate taken as zero below the reference's first field, 0.5 E_bs (E_bs = 2.197 in a₀), which changes no law's release by more than 10⁻³ of itself in T-1361's range. The reference is interpolated linearly in ln W against 1/E (`Wref`, solid) and by the polynomial through its five points in the same variables (`Wsmooth`, dashed).

## Not shown

- The release under other pulses and integration settings, from the PR's breaker session (not committed): τ = 4, 8 and 9, a carrier phase of π/2 or averaged over 16 phases, the cycle-averaged rate, Float32, the case's time step and an extrapolated reference below 0.5 E_bs keep Tong and Lin's worst deviation between 4.9 and 6.0 % and ADK's between 13.6 and 17.4 % over a₀ = 1.7 to 2.2 (the largest with the carrier phase at π/2). Interpolating ln W linearly in E or in ln E (they miss a known law's release by 19 % and 10 %) reverses the ranking or ties it; T-1361 uses the two interpolants that miss it by less than 2 %.
- The rate law in 3D, the born case (which keeps ADK) and the runs of earlier reports, whose drivers are pinned to the law and gather they ran with (`law = "adk"`, `gather = nothing`).
- The energy the field gives to ionization (WP-102, proposed).

## Data

`scripts/rundata/run-data.sh fetch reports/wp-101-ionization-rate-fidelity/box-wp101-laws/published.toml` brings back the compensated runs (`scripts/runs/wp101-laws/`), and `fetch reports/wp-094-grid-particle-pusher/gridppc-gpu/published.toml` the plain ones (`grid/` and `numerics/` in `results.tar.gz`); `laws.jl summary <runs dir> <summary.json>` rebuilds the summary from `<runs dir>/gridppc-gpu/results.tar.gz` and `<runs dir>/box-wp101-laws/wp101-laws/`.
