# Field solver dispersion on the ionization-injection case

**Summary.**
- WP-065's 2D case in Smilei v5.1 with its Yee, M4 and Lehe solvers at λ₀/16 to λ₀/96 (44 runs), and in ParticleMesh with its own Yee and M4.
- In vacuum each stencil's laser moves as its dispersion relation says: the slopes against the λ₀/64 M4 run match the relation averaged over the pulse's spectrum to 4 % or 0.9·10⁻⁴, whichever is larger.
- Smilei: the solver is worth 2.5 % of J at λ₀/32 (M4 0.980, Yee 0.955 of the converged J, seed spread 0.8 %) and 12 % at λ₀/16.
- ParticleMesh with the compensated gather: Yee is at 0.984 of its λ₀/128 J at λ₀/32, while M4 overshoots to 1.046 (1.155 at λ₀/16, 1.025 at λ₀/48). M4 is not needed for this case at λ₀/32, and with the compensated gather as it stands it moves J further from the converged value. With the plain gather M4 helps (0.883 to 0.940 at λ₀/32).
- At 1.8 to 3·10⁻³ n_c, Yee's laser group-velocity error at λ₀/32 (1.35·10⁻³ in 2D with Δy = 2Δx, 1.93·10⁻³ in 3D) is as large as the wake's physical phase-velocity deficit (0.9 to 1.5·10⁻³). That is a statement about the relation, checked here in vacuum only; no low-density run was made.
- Smilei's Lehe diverges from Δt = 0.93 Δx in this setup (reruns at 0.90 to 1.0 Δx). The growth starts on the x_min boundary column; the interior stencil is stable to Δt = Δx and beyond.
- Smilei's J is 2.4 times ParticleMesh's at λ₀/32 because the codes time the envelope differently (along the wavefront against on the axis). WP-081 measured that factor as 2.37.

| | |
|---|---|
| Work package | WP-095 (`trace/wp/WP-095-field-solver-dispersion-review.md`); goals A2, A7 |
| Driver | `scripts/lowdisp/lowdisp.jl` (namelists, measures, dispersion relations; header), `figures.jl`, `pm_solver.jl`; tests T-1290 to T-1293 in `scripts/crosscode/test/lowdisp.jl` |
| Code and runs | Smilei v5.1 (commit 438d43d) built natively, 4 OpenMP threads: runs/lowdisp-smilei-1 (44 runs, namelists from the Python generator at 501cb04 that `lowdisp.jl` reproduces byte for byte) and runs/lowdisp-wp095-reruns (Lehe at five time steps). ParticleMesh Reference mode, Float64, on the CPU: runs/lowdisp-wp095-reruns (Yee and M4 at λ₀/16 to λ₀/48); its grid campaign on an RTX 5090: runs/gridppc-gpu (`results.tar.gz`, `results-cg.tar.gz`). Each run's manifest and `published.toml` are in `wp-095-field-solver-dispersion/runs/<run>/` |
| Environment | Intel Xeon at 2.1 GHz, 4 cores (cloud container); Julia 1.13.4 |
| Data | `wp-095-field-solver-dispersion/results.json` (every number of this page, from `lowdisp.jl collect`), four figures with sidecars in `figures/` |
| Review | none yet |

## Results

Printed by `lowdisp.jl table wp-095-field-solver-dispersion/results.json`. J is the trapped-energy objective of WP-065 (`trapped_energy`); "converged" is the mean of Smilei's λ₀/96 Yee and M4 runs, 5.833·10⁻². Δy is π/4 divided by the grid's row factor (Δy = 2Δx at every grid but λ₀/96, where it is 2.67Δx); Δt is 0.95 of Yee's Courant limit unless the row says otherwise.

| solver | grid | Δt/Δx | runs | J (10⁻²) | J / converged | seed spread of J (%) | trapped weight (10⁻³) | mean γ − 1 | bucket back at t = 297 |
|---|---|---|---|---|---|---|---|---|---|
| Yee | λ₀/16 | 0.850 | 3 | 4.002 | 0.686 | 0.6 | 2.419 | 16.54 | 26.67 |
| Yee | λ₀/32 | 0.850 | 3 | 5.570 | 0.955 | 0.8 | 3.271 | 17.03 | 27.21 |
| Yee | λ₀/48 | 0.850 | 1 | 5.737 | 0.984 | – | 3.371 | 17.02 | 27.25 |
| Yee | λ₀/64 | 0.850 | 1 | 5.827 | 0.999 | – | 3.406 | 17.11 | 27.24 |
| Yee | λ₀/96 | 0.901 | 1 | 5.844 | 1.002 | – | 3.437 | 17.00 | 27.23 |
| M4 | λ₀/16 | 0.850 | 3 | 4.720 | 0.809 | 1.1 | 2.843 | 16.60 | 27.62 |
| M4 | λ₀/32 | 0.850 | 3 | 5.716 | 0.980 | 0.9 | 3.360 | 17.01 | 27.45 |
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

| vacuum run | grid | Δt/Δx | v_ref − v measured (10⁻⁴) | theory at k = ω₀ (10⁻⁴) | theory over the pulse's spectrum (10⁻⁴) | slip at t = 280 (c/ω₀) | U(t = 100) / target |
|---|---|---|---|---|---|---|---|
| Yee | λ₀/16 | 0.850 | 60.62 | 54.54 | 58.30 | -1.317 | 1.0236 |
| Yee | λ₀/32 | 0.850 | 14.77 | 13.45 | 14.32 | -0.323 | 1.0017 |
| Yee | λ₀/48 | 0.850 | 7.12 | 5.96 | 6.34 | -0.143 | 0.9978 |
| Yee | λ₀/64 | 0.850 | 3.66 | 3.35 | 3.56 | -0.080 | 0.9964 |
| Yee | λ₀/96 | 0.901 | 1.71 | 1.00 | 1.06 | -0.024 | 0.9955 |
| M4 | λ₀/16 | 0.850 | 2.76 | 1.51 | 1.87 | -0.045 | 1.0273 |
| M4 | λ₀/32 | 0.850 | 0.15 | 0.09 | 0.11 | -0.003 | 1.0026 |
| M4 | λ₀/48 | 0.850 | 0.61 | 0.01 | 0.02 | -0.000 | 0.9982 |
| M4 | λ₀/64 | 0.850 | 0.00 | 0.00 | 0.00 | 0.000 | 0.9966 |
| M4 | λ₀/96 | 0.901 | 0.60 | -0.01 | -0.01 | 0.000 | 0.9955 |
| Lehe, Δt as Yee | λ₀/16 | 0.850 | -129.42 | -121.89 | -127.85 | 2.911 | 1.0358 |
| Lehe, Δt as Yee | λ₀/32 | 0.850 | -33.44 | -31.11 | -32.97 | 0.749 | 1.0047 |
| Lehe, Δt as Yee | λ₀/48 | 0.850 | -14.34 | -13.88 | -14.73 | 0.335 | 0.9991 |
| Lehe, Δt as Yee | λ₀/64 | 0.850 | -8.43 | -7.82 | -8.31 | 0.189 | 0.9971 |
| Lehe, Δt = 0.92Δx | λ₀/16 | 0.920 | -68.46 | -63.28 | -66.73 | 1.516 | 1.0352 |
| Lehe, Δt = 0.92Δx | λ₀/32 | 0.920 | -17.02 | -16.07 | -17.05 | 0.387 | 1.0046 |
| Lehe, Δt = 0.92Δx | λ₀/48 | 0.920 | -7.31 | -7.17 | -7.61 | 0.173 | 0.9990 |
| Lehe, Δt = 0.92Δx | λ₀/64 | 0.920 | -3.91 | -4.04 | -4.29 | 0.097 | 0.9971 |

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

| ParticleMesh on the CPU | gather | grid | Δt/Δx | J (10⁻²) | J / its λ₀/128 run |
|---|---|---|---|---|---|
| Yee | plain | λ₀/32 | 0.850 | 2.335 | 0.883 |
| M4 | plain | λ₀/16 | 0.850 | 1.978 | 0.748 |
| M4 | plain | λ₀/32 | 0.850 | 2.486 | 0.940 |
| Yee | compensated | λ₀/16 | 0.850 | 2.338 | 0.884 |
| Yee | compensated | λ₀/32 | 0.850 | 2.601 | 0.984 |
| Yee | compensated | λ₀/48 | 0.850 | 2.637 | 0.998 |
| M4 | compensated | λ₀/16 | 0.850 | 3.052 | 1.155 |
| M4 | compensated | λ₀/32 | 0.850 | 2.765 | 1.046 |
| M4 | compensated | λ₀/48 | 0.850 | 2.708 | 1.025 |

| Smilei Lehe in vacuum, λ₀/32 | Δt/Δx | field energy at t = 100 | at the end | largest abs E_y at t = 100 | its x column of 449 |
|---|---|---|---|---|---|
| rerun | 0.900 | 172.2 | 171.4 | 1.74 | 245 |
| rerun | 0.920 | 172.1 | 171.3 | 1.73 | 245 |
| rerun | 0.930 | 1.149e+10 | 2.932e+05 | 6.99e+04 | 0 |
| rerun | 0.950 | 2.053e+66 | 7.702e+66 | 1.74e+33 | 0 |
| rerun | 1.000 | 5.574e+152 | 2.065e+158 | 4.02e+76 | 0 |

Interior stability limit Δt/Δx on Δy = 2Δx cells, from the relations: Yee 0.8944, M4 0.8944, Lehe ≥ 1.2 (stable over the whole scan).

![J over the converged J per solver and grid](wp-095-field-solver-dispersion/figures/j_convergence.png)

![The laser's group-velocity error: stencil relations and vacuum slopes](wp-095-field-solver-dispersion/figures/dispersion.png)

`vacuum_slip.png` (the vacuum centroids against the reference run over time) and `regimes.png` (Yee's error against the wake's physical deficit over resolution, cell shape and dimension) are next to them, each with its sidecar.

## What the runs support

- The dispersion relations (T-1290): Yee's and M4's Courant limits on these cells are both 1/√1.25 = 0.894 Δt/Δx; Yee's error is (k²/8)(Δx² − c²Δt²) to leading order and M4's falls as the fourth power; M4 and Lehe are exact along x at c Δt = Δx. The vacuum runs follow the relations once the pulse's bandwidth is counted (mean k² of the spectrum 1.06): the k = ω₀ value alone undershoots Yee's measured error by 10 %.
- Every vacuum centroid, the reference's included, moves at 1 − v ≈ −2.2·10⁻³ whatever the solver and grid. The offset is common to all runs and cancels in the differences; it is not a stencil property, and its cause (the focused beam's on-axis group delay is a candidate) is not checked.
- J: in Smilei the solver closes 2.5 % of the 4.5 % that Yee lacks at λ₀/32. In ParticleMesh the compensated gather already brings Yee to 0.984 at λ₀/32, and M4 on top of it overshoots; the overshoot shrinks with resolution (1.155 at λ₀/16, 1.046 at λ₀/32, 1.025 at λ₀/48). The CPU reruns reproduce the GPU campaign's J of the same configurations to 2·10⁻¹⁵ relative. Its cause is not found here; WP-094 reports the same overshoot.
- Lehe: the reruns confirm the instability and place its start on the x_min boundary column, where Smilei's Lehe and M4 fall back to Yee's two-point difference (`MF_Solver2D_Lehe.cpp`) next to the Silver–Müller condition. Lehe at Yee's own Δt is the worst solver here (its laser runs faster than c by about twice Yee's lag).

## Not shown, open

- No run at a low density or over a long plasma: the CETAL statement rests on the relations and on their vacuum check.
- The cause of M4's overshoot with the compensated gather, and whether a gather compensated for M4's own wavenumber removes it.
- Smilei's Lehe with other boundary conditions (PML) at Δt above 0.92 Δx.
- Single runs at λ₀/48 and finer; the Monte Carlo spread of one run is 0.8 % (three seeds at λ₀/16 and λ₀/32). The λ₀/64 M4 and Lehe runs sit 2.1 % above the converged J, 2.6 single-run spreads.
- The wake's phase velocity from the probes' E_x zeros (in `results.json` as `wake`) scatters by ±15 % between neighbouring grids and is not used.
