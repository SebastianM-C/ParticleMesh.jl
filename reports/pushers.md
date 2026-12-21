# WP-015 and WP-016: swappable relativistic pushers against exact orbits, and their resolution in the laser

| | |
|---|---|
| Work package | WP-015 (goals A1, A2, A6, A7, A8, A10) |
| Commits | code and tests: `716ddc08a7fd5a85648b59de5d1188e2447942db`, with Higuera and Cary's system added to T-236 in `3195804754a720c6a3dbc70a75a0ae280d8d88f8`; the energy run ran on the latter with a clean tree |
| Runs | `pushers-energy-20261101T100328` (`scripts/pushers/energy.jl`, 10⁵ periods of 2π per case). The test numbers come from `Pkg.test()` of `lib/ParticleMeshElectromagnetic` at `716ddc0` (92 887 tests passed, 21 min, one thread); the T-236 numbers for Higuera and Cary's system come from `test/pushers.jl` at `3195804` |
| Input hashes | SHA-256 of every input (module sources, the script, both manifests) in `pushers/pushers-energy-20261101T100328.manifest.toml` |
| Environment | Julia 1.13.3, CPU only; the energy run used 4 threads on an Intel Xeon at 2.80 GHz (cloud container); the numbers are single-particle and do not depend on the thread count |
| Figures | `pushers/energy_{hc_py1.625,hc_py1.775,qin_nonrelativistic,qin_relativistic}.png`, their JSON sidecars on the run branch that `pushers/published.toml` names (`scripts/rundata/run-data.sh fetch`); `pushers/pushers-energy-20261101T100328.summary.json` |
| Work package, resolution | WP-016 (goals A1, A2, A7, A8): section 4 and the recommendation in section 5 |
| Commits, resolution | code, tests and scan script: `822245e55bf670dab498c17fcd2c8dadbcf552e5`, the scan ran on it with a clean tree |
| Runs, resolution | `pushers-resolution-20261101T162138` (`scripts/pushers/resolution/scan.jl`); input hashes in `pushers/pushers-resolution-20261101T162138.manifest.toml`; the test numbers of T-240 to T-245 come from `test/pushers_resolution.jl` at the same commit |
| Figures, resolution | `pushers/resolution_{gamma,canonical,drift,position}.png` and `pushers/gordon_hafizi_a0_10.png`, each with its JSON sidecar; `pushers/pushers-resolution-20261101T162138.summary.json` |
| Status | measured, not independently reviewed. Every tolerance below is a proposal (A7), held in `lib/ParticleMeshElectromagnetic/test/tolerances.toml`. Papers were read in arXiv:1701.05605v1 (Higuera and Cary), whose equation numbers are used; the journal version was not read |

## 1. Setup

There are four pushers, `Boris`, `Vay`, `HigueraCary` and `BorisExactRotation`. Each is a `push_momentum` device function in `lib/ParticleMeshElectromagnetic/src/pushers.jl` that takes u, the gathered E and B, and qm_h = (q/m)Δt/2. The module step picks one by the `pusher` field of `EMNumerics` (A10). T-230 runs a Landau case with each pusher, and with `Boris` it gives the same bits as WP-014's default numerics.

- **Boris and Higuera–Cary** share the rotation u⁺ − u⁻ = (u⁺ + u⁻)×τ/γ, with τ = qm_h·B. Boris takes γ = γ(u⁻). Higuera–Cary takes the γ of their Eq. 20 applied to u⁻.
- **Vay** solves u⁺ = u′ + u⁺×τ/γ(u⁺), where u′ = u + qm_h(2E + u×B/γ(u)). It is solved in closed form, with the same Eq. 20 applied to u′.
- **`BorisExactRotation`** rotates u⁻ by Rodrigues' formula. The coefficients are cos θ, sin θ/θ and (1 − cos θ)/θ², taken as functions of θ² = |2τ/γ|². Below √eps(T) they come from a Taylor series, chosen by `ifelse` (a select, not a branch). Duals therefore stay finite at B = 0, where the derivative matches Boris's to roundoff (T-237).

`push_particle` is the test-particle step: drift Δt/2, push with the fields at the midpoint, drift Δt/2. The tests below use it, except where a test steps `push_momentum` alone.

## 2. Results

### Exactness and structure (T-231 to T-234)

Each entry is the largest measured err/(eps(T)·scale) over Float32, Float64 and `Dual{Float32,3}`, with the proposed C in brackets. The scales are given in `tolerances.toml`. The Vay and exact-rotation entries are measured after WP-016's rounding fixes (section 4), at the resolution commit; the other entries did not change.

| | Boris | Vay | Higuera–Cary | Exact rotation |
|---|---|---|---|---|
| T-231 \|u\| in uniform B, per step | 0.72 [2] | 0.72 [2] | 0.67 [2] | 0.56 [2] |
| T-231 gyrophase against the closed form, per step | 0.27 [1] | 0.63 [2] | 0.43 [1] | 0.50 [1] |
| T-232 u in uniform E, per step | 0.42 [1] | 0.18 [1] | 0.42 [1] | 0.42 [1] |
| T-233 stays at E×B/B², per step (Float32, Float64) | (drifts, below) | 0.078 [1] | 0.14 [1] | (drifts, below) |
| T-234 det ∂u′/∂u against target, γ ≤ 10³ | 1.5 [3] | 2.0 [4] | 1.5 [3] | 1.5 [3] |

- T-231's closed-form angles are 2·atan(ΩΔt/2γ) for Boris and Vay, ΩΔt/γ for the exact rotation, and 2·atan(β/γ_new) for Higuera–Cary. All four hold to roundoff.
- Higuera–Cary written as a midpoint, as in the paper, measured 1.6 for |u| and 14 for the phase. The module writes it in Boris's rotation form, the same map in exact arithmetic (`questions/wp-015-pusher-choices.md` §2).
- T-234: the determinant is 1 for Boris, Higuera–Cary and the exact rotation. For Vay it is J(u⁻)/J(u⁺) with J(u) = 1 + (τ² + (u·τ)²)/γ⁴, derived in the test header and identical to Higuera and Cary's Eq. 41 (their β is τ). Neither constant grows with γ up to 10³. Over 1000 steps in constant fields, the product of Vay's determinants equals J(u⁰)/J(u¹⁰⁰⁰) to 6 eps in Float64 and 57 eps in Float32, and differs from 1 by 4·10⁻⁵.

### Uniform E: position error (T-232)

The momentum is exact, and in B = 0 the four pushers are the same map. The position error at t ≈ 10 is second order with either start:

| x¹ᐟ² from | error at ω₀Δt = 0.025 | observed order (0.05 → 0.025) |
|---|---|---|
| the exact solution | 1.89·10⁻⁵ | 2.02 |
| x₀ + (Δt/2)v₀ (a start at t = 0) | 3.73·10⁻⁵ | 2.00 |

The half-step start doubles the error constant but does not lower the order.

### Crossed fields: the drift error of Boris and the exact rotation (T-233)

The particle starts at v = E×B/B². The table gives the relative error of the mean vₓ over 10⁴ steps at ΩΔt = 0.1 (Float64; Float32 agrees to two digits), for v ⊥ B and for v with a component along B:

| E₀/B₀ | 0.1 | 0.5 | 0.9 | 0.99 |
|---|---|---|---|---|
| Boris | 1.2·10⁻⁵, 9.3·10⁻⁶ | 2.3·10⁻⁴, 1.8·10⁻⁴ | 1.9·10⁻⁴, 1.4·10⁻⁴ | 2.3·10⁻⁵, 1.9·10⁻⁵ |
| Exact rotation | 8.1·10⁻⁴, 6.1·10⁻⁴ | 3.9·10⁻⁴, 2.9·10⁻⁴ | 3.4·10⁻⁵, 2.5·10⁻⁵ | 7.4·10⁻⁶, 6.2·10⁻⁶ |
| Vay, Higuera–Cary | ≤ 1.9·10⁻¹³ (roundoff) | | | |

At E₀ = 0.1, over ΩΔt = 0.4, 0.2, 0.1, both drift errors fall with order 2.00. The exact rotation's error is 66 times Boris's there, so it is O((ΩΔt)²) even nonrelativistically, as Zenitani and Umeda state. The averaging window includes the unfinished gyration, which is small because the particle starts on the drift.

### The figure-8 orbit (T-235)

The errors are measured over one period, Float64. Each entry is error/Δt² at ω₀Δt = 0.025.

| | a₀ | Boris | Vay | Higuera–Cary | Exact rotation |
|---|---|---|---|---|---|
| γ − u_z | 0.5 | 0.0015 | 0.0033 | 0.0017 | 0.0027 |
| | 2 | 0.065 | 0.26 | 0.13 | 0.18 |
| u_x + qA_x | 0.5 | 0.010 | 0.011 | 0.010 | 0.010 |
| | 2 | 0.22 | 0.056 | 0.27 | 0.28 |
| closure | 0.5 | 0.023 | 0.0013 | 0.024 | 0.028 |
| | 2 | 1.9 | 9.8 | 0.37 | 2.2 |

- **Orders.** Every invariant error has an order within 0.07 of 2 over ω₀Δt = 0.2 → 0.025, in all three types (proposed tolerance 0.15). The closure order is within 0.18 of 2 on the asserted pair (proposed 0.35).
- **Vay's closure at a₀ = 0.5** changes sign near ω₀Δt ≈ 0.07, which is why its constant is small. Its order over the work package's range is pre-asymptotic, and it reaches 2.0 at 0.025 → 0.0125.
- **Duals.** With a₀ as a dual, the values give the same orders. The derivatives with respect to a₀ are finite but fall at irregular orders. The reason is that the last step, T_p − NΔt, depends on a₀ and jumps with N (`questions/wp-015-pusher-choices.md` §4).
- **Comparison at a₀ = 2.** No pusher is best on all three errors:
  - Boris has the smallest γ − u_z error.
  - Vay has the smallest u_x + qA_x error, but the largest closure error, 5× Boris's.
  - Higuera–Cary has the smallest closure error, 5× below Boris's.

  WP-016's scan over a₀·ω₀Δt is where this gets decided for laser runs.

### Long-run energy (T-236 and `scripts/pushers/energy.jl`)

The script runs each case for 10⁵ periods of 2π: 6.3·10⁶ steps for Higuera and Cary's system and 2·10⁶ for the other. The test runs 10⁴. The drift rate is the least-squares slope of ΔH/H against t, in units of ω₀.

**Higuera and Cary's integrable system** is their Sec. VI, Eqs. 43–51: E = −x x̂, B = 2y x̂, q = m = 1, H = γ + x²/2 = 4, p_z = 0, Δt = 1/10. The start, x = y = 0 with p_x from H, is assumed (`questions/wp-015-pusher-choices.md` §1).

| p_y,0 | Float64 | Boris | Vay | Higuera–Cary | Exact rotation | RK4 |
|---|---|---|---|---|---|---|
| 1.625 | max \|ΔH/H\| | 5.38·10⁻⁴ | 3.1·10⁻² | 5.38·10⁻⁴ | 5.38·10⁻⁴ | 1.4·10⁻² |
| | drift rate | 1.4·10⁻¹² | −2.9·10⁻¹¹ | 1.4·10⁻¹² | 1.4·10⁻¹² | −2.2·10⁻⁸ |
| | max \|ΔI_y\| (test, 10⁴ periods) | 1.1·10⁻¹³ | 0.66 | 2.5·10⁻¹³ | 1.3·10⁻¹³ | |
| | max \|Δp_z\| (test) | 1.9·10⁻² | 1.4·10⁻³ | 4.4·10⁻³ | 3.2·10⁻³ | |
| 1.775 | max \|ΔH/H\| | 4.79·10⁻⁴ | 3.0·10⁻² | 4.79·10⁻⁴ | 4.79·10⁻⁴ | 1.3·10⁻² |
| | drift rate | −7.8·10⁻¹³ | 3.8·10⁻¹³ | −7.8·10⁻¹³ | −7.8·10⁻¹³ | −2.1·10⁻⁸ |
| | max \|ΔI_y\| (test) | 1.4·10⁻¹³ | 0.60 | 4.7·10⁻¹³ | 2.7·10⁻¹³ | |
| | max \|Δp_z\| (test) | 2.1·10⁻² | 1.3·10⁻³ | 4.9·10⁻³ | 4.4·10⁻³ | |

![](pushers/energy_hc_py1.775.png)

- **Vay's energy error.** It oscillates with an amplitude of 3 % of H, δH ≈ 0.12, and does not grow over 10⁵ periods. Its drift rate changes sign between the two orbits and is below 3·10⁻¹¹ per unit time. This is the bounded, periodic error of about 3 % that our literature note attributes to Higuera and Cary's Figs. 3–4; those figures are not in arXiv v1, so the comparison is with the note, not the paper.
- **The other three pushers** stay about 60× smaller, at 5·10⁻⁴. In Float64 their energy errors agree to three digits, which suggests the error comes from the x oscillation in E, common to the three rotations.
- **I_y and p_z.** Vay also loses I_y = u_y² + u_z² by up to 0.66; the other three keep it to roundoff in Float64, because B lies along x and their rotation about B preserves it exactly. On p_z the order reverses: Vay errs least, Boris most, by up to 2·10⁻².
- **Float32.** The exact rotation's envelope creeps up by about a factor 3 over the run, while Boris's and Higuera–Cary's stay flat. That is rounding, since Float64 shows no such growth.
- **RK4** drifts linearly, to 1.3 % by the end.

**B = r ẑ with φ = 10⁻²/r**, the field of Qin et al. 2013, with q/m = 1 and H = γ + φ. Δt = π/10, x₀ = (0, −1, 0), and two initial momenta chosen here:

| u₀ | | Boris | Vay | Higuera–Cary | Exact rotation | RK4 |
|---|---|---|---|---|---|---|
| (0.1, 0.01, 0) | max \|ΔH/H\|, Float64 | 3.45·10⁻⁶ | 3.70·10⁻⁶ | 3.45·10⁻⁶ | 3.45·10⁻⁶ | 5.8·10⁻³ |
| | drift rate, Float64 | −3.7·10⁻¹⁵ | −7.6·10⁻¹⁵ | −6.7·10⁻¹⁵ | −5.0·10⁻¹⁵ | −1.1·10⁻⁹ |
| | drift rate, Float32 | 3.0·10⁻¹² | −1.6·10⁻¹³ | 7.5·10⁻¹³ | −2.3·10⁻¹² | −1.1·10⁻⁹ |
| (1, 0.1, 0), γ₀ ≈ 1.42 | max \|ΔH/H\|, Float64 | 5.88·10⁻⁵ | 8.81·10⁻⁵ | 5.89·10⁻⁵ | 5.90·10⁻⁵ | 0.295 |
| | drift rate, Float64 | −1.7·10⁻¹³ | −4.3·10⁻¹³ | −2.4·10⁻¹⁴ | 3.8·10⁻¹³ | −1.4·10⁻⁸ |
| | drift rate, Float32 | 4.9·10⁻¹¹ | −4.1·10⁻¹¹ | −2.6·10⁻¹¹ | −1.0·10⁻¹⁰ | −1.4·10⁻⁸ |

![](pushers/energy_qin_relativistic.png)

- **The four pushers.** The energy error stays bounded at the level it reaches in the first gyroperiods. In Float64 none shows a drift resolved above the oscillation: rates of order 10⁻¹³ per unit time give 10⁻⁷ over the run, against oscillations of 10⁻⁵.
- **Float32** rates are 10²–10³ times larger, and the envelope wanders. That is rounding, not the scheme.
- **Vay** again has the largest error amplitude in the relativistic case, 1.5× the others.
- **RK4** loses 30 % of its energy in the relativistic case before it saturates.

Proposed for A7, for these systems at these parameters, over 10⁵ periods in Float64: |ΔH/H| ≤ 10⁻³ on Higuera and Cary's system for Boris, Higuera–Cary and the exact rotation (Vay: 5·10⁻²), and ≤ 2·10⁻⁴ on the second system for all four. The tests assert only finiteness until the owner accepts a bound.

## 3. The SciML interface: answers to the work package's questions

The extension is `ParticleMeshElectromagneticOrdinaryDiffEqCoreExt`, with weak dependencies OrdinaryDiffEqCore 4 and SciMLBase 3. `pusher_algorithm(P)` returns a `PusherAlgorithm{P} <: OrdinaryDiffEqAlgorithm`, whose step is `push_particle`, so each pusher has one implementation. T-237 checks that a solve gives the same bits as `push_particle` stepped by hand, for every pusher in Float32, Float64 and `Dual{Float32,3}`.

- **Do the algorithm types wrap the pusher types, or are they the pusher types?** They wrap them. Making `Pusher` a subtype of `OrdinaryDiffEqAlgorithm` would make OrdinaryDiffEqCore a hard dependency of the module, which the work package rules out. The wrapper costs nothing: one field, and dispatch on its type.
- **How is the half-step stagger started, and how are saved states synchronized?** The algorithm drifts half a step, kicks, and drifts half a step. Every saved state therefore has x and u at the same time, and no stagger start is needed. This is the PIC leapfrog relabelled, with u at integer and x at half steps. It differs from one full drift only in rounding (`questions/wp-015-pusher-choices.md` §3). `dt` is required. The algorithm has no interpolant of its own: between steps OrdinaryDiffEq uses its default cubic Hermite interpolation, which evaluates the problem's right-hand side at the neighbouring states. That is not the pusher's orbit, so `saveat` should name step times.
- **Which problem type?** A plain `ODEProblem`, with the true right-hand side `lorentz_rhs!` rather than a placeholder. `particle_problem(x0, u0, tspan; qm, E, B)` builds it, with state `[x; u]`. The same problem then goes to a high-order solver: `Vern9` at tolerance 10⁻¹² closes the a₀ = 2 figure-8 to 3.4× the tolerance and holds both invariants to 0.74× the tolerance (proposed bound 10×). A `DynamicalODEProblem` would split x and u, but the pushers need neither the split nor its two functions, and Vern9 would lose nothing on the plain problem.
- **Can DiffEqGPU's `EnsembleGPUKernel` run these algorithms?** Not as built. This was checked on paper only, from DiffEqGPU's documented design and not against its source in this session. `EnsembleGPUKernel` runs its own kernel-compiled solvers (`GPUTsit5`, `GPUVern7`, `GPUVern9`, ...) on out-of-place problems with static-array state. A third-party `OrdinaryDiffEqAlgorithm` with an in-place cache is not one of them. Two routes would work:
  1. A DiffEqGPU-style kernel solver that calls `push_momentum` per particle. That is what the PIC kernel already does.
  2. `EnsembleGPUArray`, which runs ordinary algorithms on batched arrays. Our `perform_step!` indexes the state element by element, which would be scalar indexing on a GPU array.

  Neither is needed for the in-loop push, which stays a KernelAbstractions kernel (`sciml-reuse.md` §1).

## 4. Resolution in the laser (WP-016)

### The quadratic-unitary pusher (T-240 to T-242, T-244)

`QuadraticUnitary` is Gordon and Hafizi's Eq. 18 (arXiv:2006.10146v1), expanded into real arithmetic in `quadratic_unitary_step`. The expansion agrees with the complex 2×2 spinor form ζ′ = ΛζΛ† to 4·10⁻¹⁵ relative, over 1000 random states and fields in Float64 (a check during development, not a test). Its proper-time step comes from their Eq. 22 at the incoming momentum: κ = (q/m)Δs/2 = (qm_h/γ)(1 − qm_h(E·u)/γ²). Choices and their reasons are in `questions/wp-016-resolution-choices.md`.

What the tests measure, as err/(eps(T)·scale), the largest over Float32, Float64 and `Dual{Float32,3}`, with the proposed C in brackets:

| | measured [C] |
|---|---|
| T-241 Minkowski norm γ² − \|u\|² − 1 with γ carried, random uniform fields | 2.46 [5] |
| T-241 \|u\| for E = 0, per step | 0.72 [2] |
| T-241 gyrophase against 4·atan(ΩΔt/(4γ)), per step | 1.29 [3] |
| T-241 γ − u_z − 1 along the figure-8, per step, scale γ_max | 0.042 [0.1] |
| T-242 stays at E×B/B², per step (Float32, Float64) | 0.096 [0.2] |

- **Gyrophase.** In uniform B the angle per step is 4·atan(ΩΔt/(4γ)), derived in the header of `test/pushers_resolution.jl`. Its error against the exact ΩΔt/γ is (ΩΔt/γ)³/48, a quarter of Boris's (ΩΔt/γ)³/12.
- **The plane wave.** The fields at the particle are a null field, so Λ is the exact operator and every step preserves γ − u_z, whatever Δs is. Along the discrete orbit γ − u_z = 1 holds to roundoff.
- **Crossed fields.** With E·B = 0, Λ is the exact operator of the same field over a rescaled step. A particle at E×B/B² therefore stays there to roundoff, like Vay and Higuera–Cary. The relative drift error is ≤ 1.9·10⁻¹³ in Float64.
- **Uniform E.** Here the update is not exact, unlike Boris, Vay and Higuera–Cary. The relative u error at t ≈ 10 is 3.2·10⁻⁷ at ω₀Δt = 0.025, with order 1.85 on the last pair. The position error from the exact x¹ᐟ² start is 1.0·10⁻⁴, 5× that of the other four (T-232), with order 2.0.
- **The slot.** T-240 runs the Landau case with `QuadraticUnitary`, bitwise reproducibly. T-237 checks that `solve` with `pusher_algorithm(QuadraticUnitary())` gives the same bits as `push_particle`.

### Float32 at weak rotation (T-245, #203)

The setup has t² = (qm_h·B/γ)² = 6.25·10⁻⁸ < eps(Float32), uniform B ⊥ u, and 4·10⁴ steps. T-245 bounds |Δ|u||/(eps·|u₀|·√N) at N = 10⁴ and 4·10⁴:

| | Boris | Vay | Higuera–Cary | Exact rotation | Quadratic-unitary |
|---|---|---|---|---|---|
| before the fixes, N = 10⁴ (#203's reproducer) | 0.16 | 39 | 0.15 | 13 | – |
| after, max over both setups and both N | 0.24 | 0.39 | 0.22 | 0.24 | 0.22 |

The proposed C is 1. A linear drift of 0.01 eps per step reaches 1.0 at N = 10⁴ and 2.0 at 4·10⁴, so it fails.

- **Vay.** `1 + t²` rounds, and dividing the whole vector by it changes |u| by the same relative amount every step. The increment form from #203, u′ + ((u′·t)t + u′×t − t²u′)/(1 + t²), rounds only the small correction.
- **Exact rotation.** Rodrigues' formula multiplies u⁻ by the rounded cos θ ≈ 1. Writing it as an increment with cos θ − 1 = −kθ² did not remove the drift: 1200 eps over 10⁴ steps, against 1300 before. What removes it is the same rotation in Boris's two-cross-product form, u⁻ + (u⁻ + u⁻×t)×s with t = tan(θ/2)·ŵ and s = sin θ·ŵ. That form is the Cayley transform at the exact half angle, and it rounds like Boris. It is used for θ² < 1, and Rodrigues' formula above, where tan(θ/2) is unbounded at θ = π. The map is unchanged in exact arithmetic.
- **Effect on WP-015's values.** The fixes also lower Vay's constants in T-231 (|u| 1.33 → 0.72, gyrophase 9.4 → 0.63), T-233 (0.88 → 0.078) and T-234 (4.0 → 2.0), and the exact rotation's in T-231 (gyrophase 1.3 → 0.50) and T-234 (2.5 → 1.5). The tables of section 2 carry the new values, and their proposed C are tightened to about twice them. Vay's former phase constant was this same rounding accumulating with |u|. Every T-230 to T-237 test passes, and T-235 and T-236 change only in rounding.

### The figure-8 scan (T-243 and `scripts/pushers/resolution/scan.jl`)

The scan runs one figure-8 period (T-235's orbit) for a₀ ∈ {1, 2, 5, 10} and ω₀Δt from 0.4 to 0.0125 in steps of √2, in Float64. It measures four relative errors:

- γ − u_z, whose exact value is 1;
- u_x + qA_x, relative to a₀;
- the drift velocity over the period, against a₀²/(4 + a₀²);
- the position after the period, against (0, 0, πa₀²/2) and relative to πa₀²/2.

Over one period the drift error is the z component of the position error.

![](pushers/resolution_position.png)

The errors at two steps (relative):

| ω₀Δt | a₀ | error | Boris | Vay | Higuera–Cary | Exact rotation | Quadratic-unitary |
|---|---|---|---|---|---|---|---|
| 0.1 | 2 | γ − u_z | 6.5·10⁻⁴ | 2.6·10⁻³ | 1.3·10⁻³ | 1.9·10⁻³ | 9·10⁻¹⁶ |
| | | u_x + qA_x | 1.1·10⁻³ | 2.8·10⁻⁴ | 1.4·10⁻³ | 1.4·10⁻³ | 2.0·10⁻³ |
| | | position | 1.5·10⁻³ | 7.8·10⁻³ | 2.8·10⁻⁴ | 1.7·10⁻³ | 2.1·10⁻³ |
| 0.1 | 10 | γ − u_z | 3.2·10⁻² | 8.5·10⁻² | 3.9·10⁻² | 5.4·10⁻² | 7·10⁻¹⁵ |
| | | u_x + qA_x | 5.6·10⁻³ | 1.0·10⁻⁴ | 8.5·10⁻³ | 8.4·10⁻³ | 1.7·10⁻² |
| | | drift | 5.5·10⁻³ | 8.4·10⁻³ | 5.3·10⁻³ | 5.7·10⁻³ | 2.1·10⁻³ |
| | | position | 2.2·10⁻² | 4.5·10⁻² | 2.2·10⁻² | 2.6·10⁻² | 6.0·10⁻³ |
| 0.025 | 10 | γ − u_z | 2.0·10⁻³ | 5.2·10⁻³ | 2.6·10⁻³ | 3.3·10⁻³ | 1.4·10⁻¹⁴ |
| | | drift | 1.8·10⁻³ | 2.7·10⁻³ | 1.7·10⁻³ | 1.9·10⁻³ | 4.8·10⁻⁵ |
| | | position | 3.1·10⁻³ | 6.2·10⁻³ | 2.9·10⁻³ | 3.3·10⁻³ | 5.5·10⁻⁵ |

The full grid is in `pushers/pushers-resolution-20261101T162138.summary.json`. One sidecar per error holds the plotted values.

**Orders.**
- The two invariant errors have order 2 within 0.15 wherever a₀·ω₀Δt ≤ 1/2, for every pusher. The exception is `QuadraticUnitary`'s γ − u_z, which is roundoff. The largest deviation is `QuadraticUnitary`'s u_x + qA_x, which converges from above.
- The drift and position errors of the four Boris-type pushers converge more slowly at large a₀. At a₀ = 10 their orders over ω₀Δt = 0.2 → 0.025 are 0.6 to 1.5, and order 2 is reached only from ω₀Δt ≈ 0.006 on. At a₀·ω₀Δt = 0.25, a₀ = 5 is already at order 1.9 and a₀ = 10 at 1.1. So a₀·ω₀Δt does not alone set their asymptotic range.
- T-243 asserts their order on Δt down to 0.2/2⁷, where a₀·ω₀Δt ≤ 1/16; the largest deviation there is 0.17.
- Boris's drift error at a₀ = 1 is 10 to 100 times below the others' and has irregular orders at large Δt. This looks like a cancellation between error terms, as Vay's closure at a₀ = 1/2 in T-235. It is not a general advantage.

**Where each pusher stands.**
- **Boris, Higuera–Cary and the exact rotation** are within a factor 2.8 of each other at a₀ ≥ 5 on every error for ω₀Δt ≤ 0.05, and within 6 over the whole grid.
- **Higuera–Cary** has the smallest drift and position errors at a₀ ≤ 2 among the lab-time pushers: 5× below Boris at a₀ = 2. Boris has the smallest γ − u_z error of the four. At a₀ ≥ 5, Higuera–Cary's errors are at most 2.2× Boris's, and Boris's are up to 4.6× Higuera–Cary's.
- **Vay** has by far the smallest u_x + qA_x error, but the largest γ − u_z, drift and position errors.
- **Quadratic-unitary** holds γ − u_z exactly. At a₀ = 10 its drift and position errors fall fastest: 35 to 110× below the others at ω₀Δt = 0.025. At a₀ ≤ 2, though, its drift error is 7 to 9× Higuera–Cary's at ω₀Δt = 0.025, and its u_x + qA_x error is the largest of the five at ω₀Δt = 0.1.

### Thresholds

For each pusher and error, the threshold is the largest scanned a₀·ω₀Δt such that every scanned point at or below it, over all four a₀, stays below the tolerance. The grid is √2-spaced, so a threshold is conservative by up to √2. The table gives the most restrictive of the four errors (`QuadraticUnitary`'s γ − u_z has no threshold). In brackets: the largest ω₀Δt at a₀ = 10 for which the run and every smaller step pass, with 0 meaning none on the grid.

| tolerance | Boris | Vay | Higuera–Cary | Exact rotation | Quadratic-unitary |
|---|---|---|---|---|---|
| 10⁻³ | 0.14 [0.0125] | 0.071 [0] | 0.14 [0.0125] | 0.10 [0] | 0.088 [0.025] |
| 10⁻² | 0.40 [0.05] | 0.25 [0.025] | 0.40 [0.035] | 0.40 [0.035] | 0.25 [0.071] |

- **What limits each pusher.** Boris, Higuera–Cary and the exact rotation are limited at 10⁻³ by γ − u_z, drift and position alike. Vay is limited by drift and position. Quadratic-unitary is limited by drift and position at a₀ ≤ 2.
- **a₀·ω₀Δt as a variable.** It collapses γ − u_z within about a factor 2 across a₀. It does less well for the drift of the Boris family at a₀ ≥ 5, and not at all for quadratic-unitary, whose drift error falls with a₀ at fixed a₀·ω₀Δt.

### Gordon and Hafizi's diagnostic

Their run is a₀ = 10 with 63 constant proper-time steps of ω₀Δs = 0.1, which is a constant phase step, about one period. The lab-time pushers take lab steps from the inverse of their Eq. 22, Δt = γΔs + (q/m)(E·u)Δs²/2, as theirs do. `QuadraticUnitary` runs twice:
- as the module calls it, with a lab Δt and Eq. 22 inside;
- as they run it, in proper time with the world line leapfrogged (their Eq. 20, γ carried).

The reference is the closed form, with η found from t by Newton's method.

![](pushers/gordon_hafizi_a0_10.png)

| | Boris | Vay | Higuera–Cary | Exact rotation | Quadratic-unitary, lab Δt | Quadratic-unitary, proper time |
|---|---|---|---|---|---|---|
| max \|γ − u_z − 1\| | 1.41 | 0.27 | 0.096 | 0.55 | 4·10⁻¹⁵ | 7·10⁻¹⁵ |
| max \|u_x + qA_x\|/a₀ | 0.20 | 0.005 | 0.044 | 0.11 | 0.11 | 4·10⁻⁴ |
| max distance from the exact orbit / (πa₀²/2) | 0.084 | 0.082 | 0.027 | 0.10 | 0.060 | 8·10⁻⁴ |

- **At their resolution their verdict holds.** Boris and Vay are far off: Boris's γ − u_z error exceeds 100 %. Higuera–Cary is visibly off. Quadratic-unitary run in proper time follows the exact orbit to 10⁻³.
- **The advantage needs the proper-time step.** Run through a lab step and Eq. 22, as a PIC code must, quadratic-unitary is off by 6 % in position. The steps are up to ω₀Δt ≈ 5 where γ ≈ 50, and Eq. 22's second-order inversion is the error at those steps.
- **At PIC resolution the verdict softens.** With a fixed lab step, quadratic-unitary is still the best at a₀ = 10 on drift and position, by 2.5 to 7.5× at ω₀Δt = 0.1 and by 35 to 110× at 0.025. At ω₀Δt = 0.2 all five are within a factor 2 of each other on position: 4 to 6·10⁻² at a₀ = 10.

### Applied to LWFA time steps

The steps below are 0.95 of the 2D Courant limit with Δy = 4Δx, for N_λ cells per laser wavelength along x. This gives ω₀Δt ≈ 5.79/N_λ. A5's first 2D LWFA case (`scripts/lwfa/cases/lwfa-2d.toml`) is the row N_λ = 48 at a₀ = 2: ω₀Δt = 0.121, a₀·ω₀Δt = 0.24, inside the rule of §5.

| N_λ | ω₀Δt | a₀·ω₀Δt at a₀ = 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|
| 16 | 0.36 | 0.36 | 0.72 | 1.09 | 1.81 | 3.6 |
| 24 | 0.24 | 0.24 | 0.48 | 0.72 | 1.21 | 2.4 |
| 32 | 0.18 | 0.18 | 0.36 | 0.54 | 0.90 | 1.8 |
| 48 | 0.12 | 0.12 | 0.24 | 0.36 | 0.60 | 1.2 |
| 64 | 0.090 | 0.090 | 0.18 | 0.27 | 0.45 | 0.90 |

- **The usual resolutions are outside the asymptotic range.** At 16 to 32 cells per wavelength, a₀·ω₀Δt is 0.2 to 1.8 for a₀ = 1 to 5. That is outside the asymptotic range of every pusher, and beyond the 10⁻² threshold for a₀ ≥ 2.
- **Meeting 10⁻²** per period at a₀ = 2 takes about 48 cells per wavelength. At a₀ = 5 it takes ω₀Δt ≤ 0.05 to 0.07 by the per-a₀ scan, about 80 to 115 cells per wavelength.
- **What these errors are.** They are one-period errors in an infinite plane wave. An electron crosses a finite pulse in a few periods, and the field it sees is below the peak a₀ for most of them. So these numbers bound the error per period at the peak, not the error of a run.

## 5. Recommendation (a proposal against A2, for the owner)

Higuera–Cary as the default, with a Δt rule in a₀·ω₀Δt next to the CFL condition. Neither is decided by this report.

- **Higuera–Cary** is the most even of the lab-time pushers:
  - In the structural tests (WP-015) it matches Boris on |u|, phase and volume to roundoff.
  - It gets the relativistic E×B drift exactly.
  - In the figure-8 scan it has the smallest drift and position errors at a₀ ≤ 2, and at a₀ ≥ 5 its errors are at most 2.2× Boris's on every error, while Boris's reach 4.6× its own.
  - It costs one square root more than Boris.
- **Quadratic-unitary** is the candidate for runs at a₀ ≳ 5:
  - It holds γ − u_z exactly, and its drift and position errors at a₀ = 10 fall fastest with Δt.
  - It is worse than Higuera–Cary at a₀ ≤ 2, and not exact in uniform E: a wakefield's E lies along the drift, so this matters for the accelerated electrons.
  - Its decisive advantage in Gordon and Hafizi's test comes from stepping in proper time, which a PIC step with a global lab Δt cannot do.
  - Proposed as an option for high-a₀ runs, not as the default.
- **Vay** keeps the largest drift and position errors, and WP-015's energy and volume findings stand. **The exact rotation** brings no gain at laser resolution. Neither is a default candidate.
- **A Δt rule (proposal):** keep a₀·ω₀Δt ≤ 0.25 for a one-period figure-8 error below 10⁻² with any of the five pushers, and a₀·ω₀Δt ≤ 0.07 for 10⁻³. Check it next to the CFL condition when a run is planned, as a warning, not an error. These thresholds are measured on the scan grid, not taken from the literature.
- **AD.** All five are equally smooth for AD (A2's tie-break). T-234, T-237 and T-244 run duals through them with finite derivatives.

Proposed edit of A2: "Higuera–Cary with half-step momentum centring, Boris and quadratic-unitary selectable; the time step satisfies a₀·ω₀Δt ≤ 0.25 at the peak a₀ unless the run states otherwise". This is not part of this package.

## 6. Open items

- The journal version of Higuera and Cary (Phys. Plasmas 24, 052104) was not read. The figures our literature note cites from it (Figs. 3–4, δH ≈ 0.1) and the p_y,0 values are not in arXiv v1.
- Gordon and Hafizi were read in arXiv:2006.10146v1. The arXiv record lists DOI 10.1016/j.cpc.2020.107628, which was not checked against the journal.
- The error at A5's LWFA step should be checked in a focused, finite pulse against a high-order reference (a non-goal of WP-016).
- WP-016's results have not been independently reviewed.
