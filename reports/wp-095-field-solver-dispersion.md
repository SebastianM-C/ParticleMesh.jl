# Field solver dispersion on the ionization-injection case

**Summary.**
- WP-065's 2D case in Smilei v5.1 with its Yee, M4 and Lehe solvers at λ₀/16 to λ₀/96 (44 runs, and 66 more made for the review), and in ParticleMesh with its own Yee and M4.
- In vacuum each stencil's laser moves as its dispersion relation says, once the relation is averaged over the pulse's spectrum: each of the study's 17 runs lies within 1.5 times the spread of its velocity over the two halves of its fit window (T-1294), and so do 32 of 34 checks on other grids, time steps and cell shapes (the other two at 2.05 and 3.55 spreads). M4's measured lag exceeds its relation in all 12 M4 runs, by 0.04 to 0.9·10⁻⁴: a floor of about 0.5·10⁻⁴, larger than M4's whole error at λ₀/32, so the vacuum runs test M4 at λ₀/16 only. The relation at k = ω₀ alone falls about 6 % short of the spectral one for Yee and 5 to 6 % for Lehe.
- Smilei: the solver is worth 2.5 % of J at λ₀/32 (M4 0.972, Yee 0.947 of the converged J over five seeds each; one run's seed spread 1.4 %) and 12 % at λ₀/16. Halving Δt at λ₀/32 nearly triples Yee's laser error and leaves its J at 0.957, while M4's falls to 0.941 (one seed each), so the 2.5 % is not shown to come from the laser's group velocity.
- ParticleMesh with the compensated gather: Yee is at 0.984 of its λ₀/128 J at λ₀/32. M4 overshoots to 1.046 there, and the overshoot falls only slowly with resolution (1.155, 1.046, 1.025, 1.017 at λ₀/16, 32, 48, 64). With the plain gather M4 helps (0.883 to 0.940 at λ₀/32). Float32 gives the same J to 1.0·10⁻⁶ relative. So M4 is not needed for this case at λ₀/32, and with the compensated gather as it stands it moves J away from the converged value.
- At 1.8 to 3·10⁻³ n_c, Yee's laser group-velocity error at λ₀/32 (1.35·10⁻³ in 2D with Δy = 2Δx, 1.93·10⁻³ in 3D) is as large as the wake's physical phase-velocity deficit (0.9 to 1.5·10⁻³). That comes from the relations, checked here in vacuum only; no low-density run was made.
- Smilei's Lehe diverges 3 to 8 % above Yee's Courant limit on every cell shape tried (square, 1.5:1 and 2:1 cells; on 2:1 cells from 0.93 Δx at λ₀/32 and λ₀/64 and from 0.95 Δx at λ₀/16), far below its own interior limit (1.0, 1.30 and 1.54 Δx). The growth starts on the first x column, where Smilei's Lehe falls back to Yee's difference, and PML on x, on y or on both, or periodic y edges, leave it in place at 0.95 Δx. In practice Smilei's Lehe is held to a few percent above Yee's limit.
- Smilei's J is 2.36 times ParticleMesh's plain-gather J at λ₀/32 (2.12 times its compensated-gather J). WP-081 measured 2.28 between them, with ParticleMesh's envelope timed on the axis as here and Smilei's along the wavefront; the other 3.7 % is mostly this study's Smilei grid and calibration (J 5.52·10⁻² here, 5.37·10⁻² in WP-081).

| | |
|---|---|
| Work package | WP-095 (`trace/wp/WP-095-field-solver-dispersion-review.md`); goals A2, A7 |
| Driver | `scripts/lowdisp/lowdisp.jl` (namelists, measures, dispersion relations; header), `figures.jl`, `pm_solver.jl`; tests T-1290 to T-1298 in `scripts/crosscode/test/lowdisp.jl` |
| Code and runs | Smilei v5.1 (commit 438d43d) built natively, 4 OpenMP threads: runs/lowdisp-smilei-1 (44 runs; namelists from the Python generator at 501cb04, which `lowdisp.jl` reproduces byte for byte) and runs/lowdisp-wp095-reruns: Lehe at five time steps, and the review's checks (`*-check` in vacuum on 2 threads, four more plasma seeds and two plasma runs at Δt = 0.5Δx, from `lowdisp.jl namelist` at 4e94c28, edits of the namelist named in each manifest, packed by `lowdisp.jl pack`). ParticleMesh, Reference mode, on the CPU: runs/lowdisp-wp095-reruns (Yee and M4, λ₀/16 to λ₀/64, Float64 and five in Float32); its grid campaign on an RTX 5090: runs/gridppc-gpu (`results.tar.gz`, `results-cg.tar.gz`). Each run's manifest and `published.toml` are in `wp-095-field-solver-dispersion/runs/<run>/` |
| Environment | Intel Xeon at 2.1 GHz, 4 cores (cloud container); Julia 1.13.4 |
| Data | `wp-095-field-solver-dispersion/results.json` (every number on this page, from `lowdisp.jl collect`), four figures with sidecars in `figures/` |
| Review | numerics-reviewer, claude-opus-5-5, 2026-11-28, and a mutation and a physics breaker, `wp-095-field-solver-dispersion/review.md`: the review's four blocking findings and the breakers' results, each answered there and on this page |

## Results

Printed by `lowdisp.jl table wp-095-field-solver-dispersion/results.json`. J is WP-065's trapped-energy objective (`trapped_energy`); "converged" is the mean of Smilei's λ₀/96 Yee and M4 runs, 5.833·10⁻². Δy is π/4 over the grid's row factor (2Δx at every grid but λ₀/96, where it is 3Δx); Δt is 0.95 of Yee's Courant limit unless the row says otherwise. The ParticleMesh rows are over its own λ₀/128 plain-gather run, which is about 0.8 % below a Richardson extrapolation of its λ₀/96 and λ₀/128 runs. The vacuum and stability checks after the Lehe reruns are the review's runs; the velocity table holds those with Silver–Müller edges whose fields did not grow, against the same λ₀/64 M4 reference (its own rerun among them).

| solver | grid | Δt/Δx | runs | J (10⁻²) | J / converged | seed spread of J (%) | trapped weight (10⁻³) | mean γ − 1 | bucket back at t = 297 |
|---|---|---|---|---|---|---|---|---|---|
| Yee | λ₀/16 | 0.850 | 3 | 4.002 | 0.686 | 0.6 | 2.419 | 16.54 | 26.67 |
| Yee | λ₀/32 | 0.850 | 5 | 5.522 | 0.947 | 1.3 | 3.245 | 17.01 | 27.21 |
| Yee | λ₀/48 | 0.850 | 1 | 5.737 | 0.984 | – | 3.371 | 17.02 | 27.25 |
| Yee | λ₀/64 | 0.850 | 1 | 5.827 | 0.999 | – | 3.406 | 17.11 | 27.24 |
| Yee | λ₀/96 | 0.901 | 1 | 5.844 | 1.002 | – | 3.437 | 17.00 | 27.23 |
| M4 | λ₀/16 | 0.850 | 3 | 4.720 | 0.809 | 1.1 | 2.843 | 16.60 | 27.62 |
| M4 | λ₀/32 | 0.850 | 5 | 5.666 | 0.972 | 1.4 | 3.334 | 17.00 | 27.45 |
| M4 | λ₀/48 | 0.850 | 1 | 5.821 | 0.998 | – | 3.421 | 17.01 | 27.36 |
| M4 | λ₀/64 | 0.850 | 1 | 5.954 | 1.021 | – | 3.500 | 17.01 | 27.30 |
| M4 | λ₀/96 | 0.901 | 1 | 5.822 | 0.998 | – | 3.419 | 17.03 | 27.24 |
| Lehe, Δt as Yee | λ₀/16 | 0.850 | 1 | 3.401 | 0.583 | – | 2.157 | 15.77 | 29.91 |
| Lehe, Δt as Yee | λ₀/32 | 0.850 | 1 | 5.505 | 0.944 | – | 3.267 | 16.85 | 28.02 |
| Lehe, Δt as Yee | λ₀/48 | 0.850 | 1 | 5.749 | 0.986 | – | 3.402 | 16.90 | 27.61 |
| Lehe, Δt as Yee | λ₀/64 | 0.850 | 1 | 5.785 | 0.992 | – | 3.406 | 16.99 | 27.44 |
| Lehe, Δt = 0.92Δx | λ₀/16 | 0.920 | 1 | 4.639 | 0.795 | – | 2.836 | 16.36 | 28.95 |
| Lehe, Δt = 0.92Δx | λ₀/32 | 0.920 | 1 | 5.716 | 0.980 | – | 3.404 | 16.79 | 27.76 |
| Lehe, Δt = 0.92Δx | λ₀/48 | 0.920 | 1 | 5.754 | 0.987 | – | 3.370 | 17.08 | 27.46 |
| Lehe, Δt = 0.92Δx | λ₀/64 | 0.920 | 1 | 5.955 | 1.021 | – | 3.494 | 17.04 | 27.39 |
| Yee, Δt = 0.5Δx | λ₀/32 | 0.500 | 1 | 5.579 | 0.957 | – | 3.252 | 17.16 | 26.67 |
| M4, Δt = 0.5Δx | λ₀/32 | 0.500 | 1 | 5.490 | 0.941 | – | 3.243 | 16.93 | 27.35 |

| vacuum run | grid | Δt/Δx | v_ref − v measured (10⁻⁴) | its spread over the window's halves (10⁻⁴) | theory at k = ω₀ (10⁻⁴) | theory over the pulse's spectrum (10⁻⁴) | slip at t = 280 (c/ω₀) | U(t = 100) / target |
|---|---|---|---|---|---|---|---|---|
| Yee | λ₀/16 | 0.850 | 60.62 | 2.18 | 54.54 | 58.30 | -1.317 | 1.0236 |
| Yee | λ₀/32 | 0.850 | 14.77 | 0.43 | 13.45 | 14.32 | -0.323 | 1.0017 |
| Yee | λ₀/48 | 0.850 | 7.12 | 0.73 | 5.96 | 6.34 | -0.143 | 0.9978 |
| Yee | λ₀/64 | 0.850 | 3.66 | 0.14 | 3.35 | 3.56 | -0.080 | 0.9964 |
| Yee | λ₀/96 | 0.901 | 1.71 | 0.51 | 1.00 | 1.06 | -0.024 | 0.9955 |
| M4 | λ₀/16 | 0.850 | 2.76 | 0.69 | 1.51 | 1.87 | -0.045 | 1.0273 |
| M4 | λ₀/32 | 0.850 | 0.15 | 0.04 | 0.09 | 0.11 | -0.003 | 1.0026 |
| M4 | λ₀/48 | 0.850 | 0.61 | 0.52 | 0.01 | 0.02 | -0.000 | 0.9982 |
| M4 | λ₀/64 | 0.850 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.9966 |
| M4 | λ₀/96 | 0.901 | 0.60 | 0.43 | -0.01 | -0.01 | 0.000 | 0.9955 |
| Lehe, Δt as Yee | λ₀/16 | 0.850 | -129.42 | 3.47 | -121.89 | -127.85 | 2.911 | 1.0358 |
| Lehe, Δt as Yee | λ₀/32 | 0.850 | -33.44 | 0.95 | -31.11 | -32.97 | 0.749 | 1.0047 |
| Lehe, Δt as Yee | λ₀/48 | 0.850 | -14.34 | 0.44 | -13.88 | -14.73 | 0.335 | 0.9991 |
| Lehe, Δt as Yee | λ₀/64 | 0.850 | -8.43 | 0.23 | -7.82 | -8.31 | 0.189 | 0.9971 |
| Lehe, Δt = 0.92Δx | λ₀/16 | 0.920 | -68.46 | 2.70 | -63.28 | -66.73 | 1.516 | 1.0352 |
| Lehe, Δt = 0.92Δx | λ₀/32 | 0.920 | -17.02 | 0.68 | -16.07 | -17.05 | 0.387 | 1.0046 |
| Lehe, Δt = 0.92Δx | λ₀/48 | 0.920 | -7.31 | 0.32 | -7.17 | -7.61 | 0.173 | 0.9990 |
| Lehe, Δt = 0.92Δx | λ₀/64 | 0.920 | -3.91 | 0.41 | -4.04 | -4.29 | 0.097 | 0.9971 |

The reference run (λ₀/64 M4) moves at 1 − v = -22.2·10⁻⁴; its own theory gives 0.006·10⁻⁴.

| ParticleMesh, Yee | grid | Δt/Δx | J (10⁻²) | J / its λ₀/128 run | bucket back at t = 297 |
|---|---|---|---|---|---|
| plain gather | λ₀/16 | 0.850 | 1.483 | 0.561 | 27.21 |
| plain gather | λ₀/32 | 0.850 | 2.335 | 0.883 | 27.59 |
| plain gather | λ₀/48 | 0.850 | 2.516 | 0.952 | 27.61 |
| plain gather | λ₀/64 | 0.850 | 2.580 | 0.976 | 27.61 |
| plain gather | λ₀/96 | 0.901 | 2.627 | 0.994 | 27.58 |
| plain gather | λ₀/128 | 0.922 | 2.644 | 1.000 | 27.57 |
| compensated gather | λ₀/16 | 0.850 | 2.338 | 0.884 | 27.12 |
| compensated gather | λ₀/32 | 0.850 | 2.601 | 0.984 | 27.57 |
| compensated gather | λ₀/48 | 0.850 | 2.637 | 0.998 | 27.60 |
| compensated gather | λ₀/64 | 0.850 | 2.649 | 1.002 | 27.60 |

| ParticleMesh on the CPU | gather | grid | element type | Δt/Δx | J (10⁻²) | J / its λ₀/128 run |
|---|---|---|---|---|---|---|
| Yee | plain | λ₀/32 | Float64 | 0.850 | 2.335 | 0.883 |
| M4 | plain | λ₀/16 | Float64 | 0.850 | 1.978 | 0.748 |
| M4 | plain | λ₀/16 | Float32 | 0.850 | 1.977631 | 0.748 |
| M4 | plain | λ₀/32 | Float64 | 0.850 | 2.486 | 0.940 |
| Yee | compensated | λ₀/16 | Float64 | 0.850 | 2.338 | 0.884 |
| Yee | compensated | λ₀/16 | Float32 | 0.850 | 2.337752 | 0.884 |
| Yee | compensated | λ₀/32 | Float64 | 0.850 | 2.601 | 0.984 |
| Yee | compensated | λ₀/32 | Float32 | 0.850 | 2.600958 | 0.984 |
| Yee | compensated | λ₀/48 | Float64 | 0.850 | 2.637 | 0.998 |
| M4 | compensated | λ₀/16 | Float64 | 0.850 | 3.052 | 1.155 |
| M4 | compensated | λ₀/16 | Float32 | 0.850 | 3.052212 | 1.155 |
| M4 | compensated | λ₀/32 | Float64 | 0.850 | 2.765 | 1.046 |
| M4 | compensated | λ₀/32 | Float32 | 0.850 | 2.765485 | 1.046 |
| M4 | compensated | λ₀/48 | Float64 | 0.850 | 2.708 | 1.025 |
| M4 | compensated | λ₀/64 | Float64 | 0.850 | 2.689 | 1.017 |

| Smilei Lehe in vacuum, λ₀/32 | Δt/Δx | field energy at t = 100 | at the end | largest abs E_y at t = 100 | its x column of 449 |
|---|---|---|---|---|---|
| rerun | 0.900 | 172.2 | 171.4 | 1.74 | 245 |
| rerun | 0.920 | 172.1 | 171.3 | 1.73 | 245 |
| rerun | 0.930 | 1.149e+10 | 2.932e+05 | 6.99e+04 | 0 |
| rerun | 0.950 | 2.053e+66 | 7.702e+66 | 1.74e+33 | 0 |
| rerun | 1.000 | 5.574e+152 | 2.065e+158 | 4.02e+76 | 0 |

| vacuum check | grid | Δy/Δx | Δt/Δx | v_ref − v measured (10⁻⁴) | its spread (10⁻⁴) | theory over the pulse's spectrum (10⁻⁴) | (measured − theory) / spread |
|---|---|---|---|---|---|---|---|
| Lehe | λ₀/32 | 1.00 | 0.650 | -79.76 | 1.25 | -79.76 | -0.00 |
| Lehe | λ₀/32 | 1.00 | 0.700 | -67.87 | 1.81 | -68.12 | 0.14 |
| Lehe | λ₀/32 | 1.00 | 0.710 | -65.79 | 1.40 | -65.76 | -0.02 |
| Lehe | λ₀/32 | 1.00 | 0.720 | -63.76 | 1.19 | -63.39 | -0.31 |
| Lehe | λ₀/32 | 1.00 | 0.730 | -60.69 | 1.13 | -61.07 | 0.33 |
| Lehe | λ₀/24 | 1.50 | 0.790 | -82.70 | 1.74 | -82.31 | -0.22 |
| Lehe | λ₀/24 | 1.50 | 0.800 | -78.80 | 1.84 | -78.47 | -0.18 |
| Lehe | λ₀/24 | 1.50 | 0.830 | -66.34 | 1.47 | -66.20 | -0.10 |
| Lehe | λ₀/24 | 1.50 | 0.850 | -58.16 | 1.63 | -58.00 | -0.10 |
| Lehe | λ₀/24 | 1.50 | 0.870 | -50.66 | 1.39 | -49.96 | -0.50 |
| Lehe | λ₀/16 | 2.00 | 0.920 | -68.46 | 2.70 | -66.73 | -0.64 |
| Lehe | λ₀/16 | 2.00 | 0.930 | -60.05 | 1.90 | -58.24 | -0.95 |
| Lehe | λ₀/32 | 2.00 | 0.500 | -111.90 | 2.41 | -112.59 | 0.29 |
| Lehe | λ₀/32 | 2.00 | 0.925 | -16.13 | 0.62 | -15.96 | -0.28 |
| Lehe | λ₀/64 | 2.00 | 0.920 | -3.91 | 0.41 | -4.29 | 0.93 |
| Lehe | λ₀/80 | 2.00 | 0.850 | -5.09 | 0.44 | -5.33 | 0.53 |
| Lehe | λ₀/80 | 2.00 | 0.920 | -2.33 | 0.46 | -2.75 | 0.93 |
| Lehe | λ₀/40 | 2.50 | 0.882 | -15.94 | 0.13 | -16.41 | 3.55 |
| M4 | λ₀/32 | 1.00 | 0.672 | 0.40 | 0.08 | 0.24 | 2.05 |
| M4 | λ₀/24 | 1.50 | 0.790 | 0.97 | 0.40 | 0.51 | 1.16 |
| M4 | λ₀/16 | 2.00 | 0.500 | 5.88 | 0.87 | 5.67 | 0.25 |
| M4 | λ₀/16 | 2.00 | 0.700 | 4.19 | 0.54 | 3.64 | 1.01 |
| M4 | λ₀/32 | 2.00 | 0.500 | 1.23 | 0.68 | 0.35 | 1.29 |
| M4 | λ₀/32 | 2.00 | 0.890 | 0.68 | 0.54 | 0.08 | 1.13 |
| M4 | λ₀/64 | 2.00 | 0.850 | 0.00 | 0.00 | 0.00 | – |
| M4 | λ₀/80 | 2.00 | 0.850 | 0.31 | 0.57 | -0.00 | 0.54 |
| M4 | λ₀/40 | 2.50 | 0.882 | 0.84 | 0.57 | 0.03 | 1.43 |
| Yee | λ₀/32 | 1.00 | 0.672 | 28.47 | 0.69 | 28.24 | 0.34 |
| Yee | λ₀/32 | 1.00 | 0.700 | 26.89 | 0.86 | 26.26 | 0.74 |
| Yee | λ₀/24 | 1.50 | 0.790 | 35.47 | 1.26 | 34.48 | 0.79 |
| Yee | λ₀/16 | 2.00 | 0.500 | 154.61 | 2.91 | 155.73 | -0.39 |
| Yee | λ₀/32 | 2.00 | 0.500 | 39.11 | 1.08 | 38.54 | 0.53 |
| Yee | λ₀/32 | 2.00 | 0.890 | 11.83 | 0.93 | 10.71 | 1.20 |
| Yee | λ₀/80 | 2.00 | 0.850 | 2.65 | 0.66 | 2.27 | 0.57 |
| Yee | λ₀/40 | 2.50 | 0.882 | 8.39 | 0.77 | 7.30 | 1.42 |

| stability check | grid | Δy/Δx | Δt/Δx | edges | Yee's interior limit | the stencil's | field energy at t = 100 | at the end | largest abs E_y at t = 100 | its x column |
|---|---|---|---|---|---|---|---|---|---|---|
| Lehe | λ₀/32 | 1.00 | 0.650 | Silver–Müller | 0.7071 | 1.0000 | 173.1 | 172.3 | 1.73 | 246 |
| Lehe | λ₀/32 | 1.00 | 0.700 | Silver–Müller | 0.7071 | 1.0000 | 172.9 | 172.1 | 1.73 | 246 |
| Lehe | λ₀/32 | 1.00 | 0.710 | Silver–Müller | 0.7071 | 1.0000 | 172.9 | 172.1 | 1.73 | 245 |
| Lehe | λ₀/32 | 1.00 | 0.720 | Silver–Müller | 0.7071 | 1.0000 | 172.9 | 172.1 | 1.73 | 245 |
| Lehe | λ₀/32 | 1.00 | 0.730 | Silver–Müller | 0.7071 | 1.0000 | 172.8 | 172 | 1.73 | 246 |
| Lehe | λ₀/32 | 1.00 | 0.750 | Silver–Müller | 0.7071 | 1.0000 | 2.679e+53 | 3.073e+46 | 1.94e+26 | 0 |
| Lehe | λ₀/32 | 1.00 | 0.800 | Silver–Müller | 0.7071 | 1.0000 | 9.452e+285 | 1.127e+296 | 8.06e+141 | 0 |
| Lehe | λ₀/32 | 1.00 | 0.850 | Silver–Müller | 0.7071 | 1.0000 | beyond Float64 | beyond Float64 | 1.15e+199 | 0 |
| Lehe | λ₀/32 | 1.00 | 0.920 | Silver–Müller | 0.7071 | 1.0000 | beyond Float64 | beyond Float64 | 8.55e+246 | 0 |
| Lehe | λ₀/32 | 1.00 | 0.950 | Silver–Müller | 0.7071 | 1.0000 | beyond Float64 | beyond Float64 | 3.54e+260 | 0 |
| Lehe | λ₀/32 | 1.00 | 0.990 | Silver–Müller | 0.7071 | 1.0000 | beyond Float64 | beyond Float64 | 3.36e+274 | 0 |
| Lehe | λ₀/32 | 1.00 | 1.010 | Silver–Müller | 0.7071 | 1.0000 | beyond Float64 | beyond Float64 | 4.45e+280 | 0 |
| Lehe | λ₀/24 | 1.50 | 0.800 | Silver–Müller | 0.8320 | 1.3035 | 173.8 | 173 | 1.73 | 184 |
| Lehe | λ₀/24 | 1.50 | 0.830 | Silver–Müller | 0.8320 | 1.3035 | 173.6 | 172.8 | 1.74 | 184 |
| Lehe | λ₀/24 | 1.50 | 0.850 | Silver–Müller | 0.8320 | 1.3035 | 173.4 | 172.7 | 1.74 | 184 |
| Lehe | λ₀/24 | 1.50 | 0.870 | Silver–Müller | 0.8320 | 1.3035 | 173.3 | 172.6 | 1.74 | 184 |
| Lehe | λ₀/24 | 1.50 | 0.900 | Silver–Müller | 0.8320 | 1.3035 | 3.707e+75 | 2.883e+62 | 5.34e+36 | 0 |
| Lehe | λ₀/24 | 1.50 | 0.920 | Silver–Müller | 0.8320 | 1.3035 | 2.974e+112 | 8.799e+99 | 9.2e+54 | 0 |
| Lehe | λ₀/24 | 1.50 | 1.000 | Silver–Müller | 0.8320 | 1.3035 | 1.236e+200 | 1.612e+189 | 2.68e+100 | 0 |
| Lehe | λ₀/24 | 1.50 | 1.250 | Silver–Müller | 0.8320 | 1.3035 | beyond Float64 | 7.569e+284 | 1.82e+155 | 1 |
| Lehe | λ₀/24 | 1.50 | 1.350 | Silver–Müller | 0.8320 | 1.3035 | beyond Float64 | beyond Float64 | 1.14e+164 | 0 |
| Lehe | λ₀/16 | 2.00 | 0.920 | Silver–Müller | 0.8944 | 1.5379 | 175.5 | 174.9 | 1.75 | 123 |
| Lehe | λ₀/16 | 2.00 | 0.930 | Silver–Müller | 0.8944 | 1.5379 | 175.4 | 174.7 | 1.75 | 123 |
| Lehe | λ₀/16 | 2.00 | 0.950 | Silver–Müller | 0.8944 | 1.5379 | 6.026e+07 | 2.694e+05 | 4.33e+03 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.500 | Silver–Müller | 0.8944 | 1.5379 | 173.7 | 172.9 | 1.72 | 246 |
| Lehe | λ₀/32 | 2.00 | 0.925 | Silver–Müller | 0.8944 | 1.5379 | 172.1 | 171.3 | 1.73 | 245 |
| Lehe | λ₀/32 | 2.00 | 0.930 | Silver–Müller | 0.8944 | 1.5379 | 1.149e+10 | 2.932e+05 | 6.99e+04 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.950 | PML on x | 0.8944 | 1.5379 | 5.846e+202 | 2.553e+213 | 7.5e+101 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.950 | PML on x and y | 0.8944 | 1.5379 | 1.727e+237 | beyond Float64 | 5.73e+119 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.950 | PML on y | 0.8944 | 1.5379 | 5.049e+226 | beyond Float64 | 1.56e+114 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.950 | Silver–Müller | 0.8944 | 1.5379 | 2.053e+66 | 7.702e+66 | 1.74e+33 | 0 |
| Lehe | λ₀/32 | 2.00 | 0.950 | periodic in y | 0.8944 | 1.5379 | 6.896e+64 | 1.65e+41 | 3.2e+32 | 0 |
| Lehe | λ₀/64 | 2.00 | 0.920 | Silver–Müller | 0.8944 | 1.5379 | 171.3 | 170.4 | 1.74 | 490 |
| Lehe | λ₀/64 | 2.00 | 0.930 | Silver–Müller | 0.8944 | 1.5379 | 1.37e+70 | 1.665e+66 | 2.21e+34 | 0 |
| Lehe | λ₀/80 | 2.00 | 0.920 | Silver–Müller | 0.8944 | 1.5379 | 171.1 | 170.3 | 1.74 | 612 |
| M4 | λ₀/16 | 2.00 | 0.500 | Silver–Müller | 0.8944 | 0.8944 | 174.3 | 174.3 | 1.74 | 122 |
| M4 | λ₀/16 | 2.00 | 0.700 | Silver–Müller | 0.8944 | 0.8944 | 174.3 | 174.3 | 1.74 | 123 |
| M4 | λ₀/32 | 2.00 | 0.500 | Silver–Müller | 0.8944 | 0.8944 | 171.8 | 171.8 | 1.74 | 245 |
| M4 | λ₀/32 | 2.00 | 0.890 | Silver–Müller | 0.8944 | 0.8944 | 171.8 | 171.8 | 1.74 | 245 |
| M4 | λ₀/32 | 2.00 | 0.895 | Silver–Müller | 0.8944 | 0.8944 | 171.8 | 5.478e+14 | 1.74 | 245 |
| M4 | λ₀/32 | 2.00 | 0.900 | Silver–Müller | 0.8944 | 0.8944 | 1.76e+34 | 1.931e+148 | 2.93e+16 | 41 |
| Yee | λ₀/32 | 1.00 | 0.700 | Silver–Müller | 0.7071 | 0.7071 | 171.4 | 170.5 | 1.75 | 245 |
| Yee | λ₀/32 | 1.00 | 0.720 | Silver–Müller | 0.7071 | 0.7071 | 5.83e+178 | beyond Float64 | 1.54e+89 | 25 |
| Yee | λ₀/16 | 2.00 | 0.500 | Silver–Müller | 0.8944 | 0.8944 | 171.8 | 171.1 | 1.72 | 122 |
| Yee | λ₀/32 | 2.00 | 0.500 | Silver–Müller | 0.8944 | 0.8944 | 171.2 | 170.4 | 1.74 | 245 |
| Yee | λ₀/32 | 2.00 | 0.890 | Silver–Müller | 0.8944 | 0.8944 | 171.6 | 170.8 | 1.74 | 245 |
| Yee | λ₀/32 | 2.00 | 0.895 | Silver–Müller | 0.8944 | 0.8944 | 171.7 | 2.191e+30 | 1.75 | 245 |
| Yee | λ₀/32 | 2.00 | 0.900 | Silver–Müller | 0.8944 | 0.8944 | 1.276e+57 | 4.33e+197 | 1.12e+28 | 38 |

| Lehe, Silver–Müller edges | Δy/Δx | stable to t = 300 at Δt/Δx | diverges at | Yee's interior limit | onset over Yee's limit | Lehe's interior limit |
|---|---|---|---|---|---|---|
| λ₀/32 | 1.00 | 0.730 | 0.750 | 0.7071 | 1.032 to 1.061 | 1.0000 |
| λ₀/24 | 1.50 | 0.870 | 0.900 | 0.8320 | 1.046 to 1.082 | 1.3035 |
| λ₀/16 | 2.00 | 0.930 | 0.950 | 0.8944 | 1.040 to 1.062 | 1.5379 |
| λ₀/32 | 2.00 | 0.925 | 0.930 | 0.8944 | 1.034 to 1.040 | 1.5379 |
| λ₀/64 | 2.00 | 0.920 | 0.930 | 0.8944 | 1.029 to 1.040 | 1.5379 |

Interior stability limit Δt/Δx on Δy = 2Δx cells, from the relations: Yee 0.8944, M4 0.8944, Lehe ≥ 1.2 (stable over the whole scan).

![J over the converged J per solver and grid](wp-095-field-solver-dispersion/figures/j_convergence.png)

![The laser's group-velocity error: stencil relations and vacuum slopes](wp-095-field-solver-dispersion/figures/dispersion.png)

`vacuum_slip.png` (the vacuum centroids against the reference run over time) and `regimes.png` (Yee's error against the wake's physical deficit over resolution, cell shape and dimension) are next to them, each with its sidecar.

## What the runs support

- The dispersion relations (T-1290): Yee's and M4's Courant limits on these cells are both 1/√1.25 = 0.894 Δt/Δx; Yee's error is (k²/8)(Δx² − c²Δt²) to leading order and M4's falls as the fourth power; M4 and Lehe are exact along x at c Δt = Δx, and Lehe's corner mode sits at its x-Nyquist value. The vacuum runs follow the relations averaged over the pulse's spectrum (its mean k² is 1.06). The checks show Smilei's Yee and M4 diverging just above the computed limits (stable at 0.89 Δx, growing at 0.895 Δx on 2:1 cells; stable at 0.70 Δx, growing at 0.72 Δx on square ones).
- Every vacuum centroid, the reference's included, moves faster than c: 1 − v is −2.2·10⁻³ over t = 150 to 290, from −4.0·10⁻³ early to −0.9·10⁻³ late, whatever the solver and grid. The offset decays as the beam diffracts and is common to all runs, so it cancels in the differences; it is not a stencil property. What is left after the differences is the floor above: the M4 runs all lag their relation by 0.5·10⁻⁴ on average, and the half-window spread misses it in two checks (square cells for M4, 2.5:1 cells for Lehe).
- J: in Smilei the solver closes 2.5 % of the 5.3 % that Yee lacks at λ₀/32, about 1.8 seed spreads of one run and 2.8 standard errors of the difference of the five-seed means. The single-seed runs at Δt = 0.5 Δx do not order J by the laser's dispersion: Yee, whose 1 − v_g rises from 14 to 39·10⁻⁴, keeps 0.957, and M4, whose 1 − v_g stays below 10⁻⁴, drops to 0.941 (the bucket's back does move with the dispersion, 26.67 against 27.21 for Yee). In ParticleMesh the compensated gather already brings Yee to 0.984 there, and M4 on top of it overshoots by 4.6 %, still by 1.7 % at λ₀/64 where Yee is at 1.002. Its cause is not found here; WP-094 reports the same overshoot. The CPU reruns reproduce the GPU campaign's J of the same configurations to 6·10⁻¹⁵ relative, and the Float32 runs reproduce the Float64 ones to 1.0·10⁻⁶.
- Lehe: the reruns and the checks confirm the instability and place it. On each cell shape the onset lies 3 to 8 % above Yee's Courant limit (the onset table), whatever the resolution, and well below Lehe's interior limit, which the relations put at 1.0 Δx on square cells, 1.30 Δx on 1.5:1 and 1.54 Δx on 2:1. In every diverging Lehe run the largest E_y at t = 100 sits on x column 0 or 1, and the field-energy maxima of `scalars.txt` sit there from the onset of the growth (t ≈ 87 at 0.93 Δx, rows 245 and 246 of 257; t ≈ 46 at 0.95 Δx, rows 7 to 11). There Smilei's Lehe falls back to Yee's two-point difference on the first B column (`MF_Solver2D_Lehe.cpp`), which runs a few percent past its own limit; changing the edges (PML on x, on y, on both, periodic in y) leaves the growth at 0.95 Δx. Lehe at Yee's Δt is the worst solver here: its laser runs faster than c by about twice Yee's lag.

## Not shown, open

- No run at a low density or over a long plasma: the CETAL statement rests on the relations and their vacuum check.
- The cause of M4's overshoot with the compensated gather, and whether a gather compensated at M4's own wavenumber removes it.
- Why the M4 vacuum runs lag their relation by 0.5·10⁻⁴ (a fast reference run or a grid-dependent offset).
- Whether Smilei's Lehe fallback column is the whole cause: the fallback for B_z at x_min covers rows 2 to n_y − 3 where M4's covers 1 to n_y − 1 (read in the source by the physics breaker, not tested).
- Single runs at λ₀/48 and finer and at Δt = 0.5 Δx; one run's Monte Carlo spread is 1.4 % (five seeds at λ₀/32, three at λ₀/16). The λ₀/64 M4 and Lehe runs sit 2.1 % above the converged J, 1.5 single-run spreads, and the λ₀/96 runs that define the converged J are single runs too.
- The wake's phase velocity from the probes' E_x zeros (in `results.json` as `wake`) scatters by ±15 % between neighbouring grids and is not used.
