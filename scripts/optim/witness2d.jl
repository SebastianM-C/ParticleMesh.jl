# WP-052: the 2D optimization at a fixed laser energy. Maximize the witness bunch's mean energy
# gain (WP-047) of a small 2D LWFA run (`cases/witness-2d.toml` of Wakefields) over the pulse duration τ, the plasma
# density n₀ and the witness centre x_c, with a₀ coupled to τ so that the laser energy stays fixed;
# ForwardDiff gradients (Float64, Reference) and the bound-constrained L-BFGS-B, through
# Optimization.jl (CaseOptimization, WP-058). Checks: the launched energy against τ, AD against finite differences, two
# starts, a brute-force grid scan, slices through the optimum, the optimum inside the box, and the
# same problem at fixed a₀ and at a lower energy, where the duration runs to a bound.
#
#   julia +1.13 --project=scripts -t 4 scripts/optim/witness2d.jl
#
# Writes scripts/runs/optim-witness2d-<stamp>/: manifest.toml, results.json, witness2d.png + .json.
# The run asserts its checks (`check`): a failed one stops it with an error after writing
# results.json.

include(joinpath(@__DIR__, "..", "common.jl"))
using ParticleMeshElectromagnetic
using Wakefields: WITNESS_CASE, WITNESS_BOX, a0_for_energy, case_file, witness_problem, witness_state, witness_gain, gain_at_centers
using CaseOptimization: case_problem, value_gradient, Record, path, is_interior_max
using Optimization: solve
using OptimizationLBFGSB: LBFGSB

# The parameters, scaled to O(1) (A1): z = (τ/6, n₀/0.07, x_c/40) in WP-052's box (`WITNESS_BOX`):
# τ ∈ [4, 9], n₀ ∈ [0.04, 0.10], x_c ∈ [30, 50] (3 lengths inside the lattice, which starts at x = 24).
const SCALE = WITNESS_BOX.scale
const BOX = Tuple(zip(WITNESS_BOX.lo, WITNESS_BOX.hi))
const LO, HI = WITNESS_BOX.lo ./ SCALE, WITNESS_BOX.hi ./ SCALE
# L-BFGS-B's settings: `reltol` is its tolerance on the largest component of the projected gradient.
const SOLVE = (; maxiters = 40, reltol = 1e-4)

"""
The objective with the pulse at a fixed `a0` instead of the case's energy (its energy then grows
with τ: section 5).
"""
fixed_a0_gain(a0) = (τ, n, c) -> witness_gain(τ, n, c; energy = energy_at_a0(a0, τ))

"`prob` solved by L-BFGS-B: the solution, the record of its points, and the gradient at the solution."
function optimize(prob)
    rec = Record(prob, LBFGSB(); verbose = true)
    sol = solve(prob, LBFGSB(); callback = rec, SOLVE...)
    return sol, rec, value_gradient(prob, sol.u)[2]
end

"The a₀ of a pulse of duration `τ` at the case's waist and energy."
a0_at_energy(τ) = a0_for_energy(τ, WITNESS_CASE.laser.waist; energy = WITNESS_CASE.laser.energy)

"The energy of a pulse of amplitude `a0` and duration `τ`: the energy keyword that holds a₀ fixed."
energy_at_a0(a0, τ) = WITNESS_CASE.laser.energy * (a0 / a0_at_energy(τ))^2

"The best of the objective over the centre box at (τ, n₀) from one run (the centre is free: weights only), on a 0.25 grid."
function best_over_center(τ, n; kw...)
    st, p = witness_state(τ, n, 40.0; kw...)
    cs = collect(BOX[3][1]:0.25:BOX[3][2])
    Js = gain_at_centers(st, p, cs)
    i = argmax(Js)
    return (; J = Js[i], center = cs[i], Js, centers = cs)
end

"""
The 1D linear-theory reference for the density (derived here, not from a source): at a fixed
energy and duration the wake amplitude is ∝ n₀·exp(−n₀τ²/8) (E₀ = √n₀ times k_pτ·a₀²·exp(−k_p²τ²/8)
with a₀²τ fixed); a witness at c slips against the wake's phase velocity √(1 − n₀) at the rate
s = 1 − √(1 − n₀), so over a distance L, at the best injection phase, it gains the amplitude
times 2·sin(k_p·s·L/2)/(k_p·s) (for k_p·s·L up to 2π; past a slip of π this falls again, which the
`min` below misses, but the maximum lies below it). Returns the density that maximizes it. A rough
scale only: the 2D group velocity's 1/(2w²) term moves it to about 0.091 and a nonlinear wake's
slip of about 3n₀/2 to about 0.05 (physics breaker, WP-052).
"""
function linear_density_optimum(τ, L)
    G(n) = (kp = sqrt(n); s = 1 - sqrt(1 - n); n * exp(-n * τ^2 / 8) * 2 * sin(min(kp * s * L / 2, π / 2)) / (kp * s))
    ns = range(0.01, 0.3; length = 29001)
    return ns[argmax(G.(ns))]
end

function main()
    dir = run_dir("witness2d", @__FILE__; work_package = "WP-052", case = case_file("witness-2d"))
    out = Dict{String,Any}("case" => TOML.parsefile(case_file("witness-2d")), "scale" => collect(SCALE), "box" => [collect(b) for b in BOX])
    checks = Dict{String,Any}[]
    check(name, ok, detail) = (push!(checks, Dict("check" => name, "pass" => ok, "detail" => detail)); println(ok ? "PASS " : "FAIL ", name, ": ", detail); flush(stdout))
    t0 = time()

    # 0. The fixed energy in the simulation: the field energy the antenna has launched into vacuum
    #    (no plasma, 300 steps, t ≈ 108, before the window moves) at three durations.
    vac = Dict{String,Any}[]
    for τ in (4.0, 6.5, 9.0)
        prob = witness_problem(τ, 0.0, 40.0; nsteps = 300, inject = 50.0)
        st = EMState(prob, EMNumerics(; mode = Reference()))
        initialize!(st, prob)
        run!(st, params(prob), prob.nsteps)
        W = field_energy(histories(st))
        push!(vac, Dict("tau" => τ, "a0" => a0_at_energy(τ), "W" => W[end], "W_20_steps_before" => W[end - 20],
                        "laser_energy" => laser_energy(prob.lasers[1])))
        println("vacuum τ = $τ: launched W = $(W[end]), laser_energy = $(laser_energy(prob.lasers[1]))")
    end
    out["launched_energy"] = vac
    Ws = [v["W"] for v in vac]
    check("laser_energy is the case's energy at every τ", all(v -> isapprox(v["laser_energy"], WITNESS_CASE.laser.energy; rtol = 1e-14), vac),
          "laser_energy = $([v["laser_energy"] for v in vac]), energy = $(WITNESS_CASE.laser.energy)")
    spread = (maximum(Ws) - minimum(Ws)) / minimum(Ws)
    check("the launched energy is the same at every τ", spread < 2e-3, "relative spread $spread over τ = 4, 6.5, 9; W/energy = $(Ws ./ WITNESS_CASE.laser.energy)")

    # 1. The gradient at the first start against central differences in z at three steps.
    starts = (("start A", (4.5, 0.05, 36.0)), ("start B", (8.5, 0.095, 47.0)))
    prob0 = case_problem(witness_gain, WITNESS_BOX, starts[1][2])
    J(z) = prob0.f(z, prob0.p)
    z0 = prob0.u0
    f0, g0 = value_gradient(prob0, z0)
    J0 = J(z0)
    # The solver takes the value from a plain run and the gradient from a run with duals.
    check("the run with duals gives the plain run's value", isapprox(f0, J0; rtol = 1e-12), "with duals $f0, plain $J0")
    fdcheck = Dict{String,Any}[]
    for h in (1e-2, 1e-3, 1e-4)
        fd = [(J(z0 .+ h .* (1:3 .== i)) - J(z0 .- h .* (1:3 .== i))) / 2h for i in 1:3]
        push!(fdcheck, Dict("h" => h, "fd" => fd, "rel" => abs.(fd .- g0) ./ abs.(g0)))
        println("FD check h = $h: fd = $fd, ad = $g0")
    end
    out["gradient_check"] = Dict("z" => z0, "ad" => g0, "fd" => fdcheck)
    relmin = minimum(maximum(Float64.(c["rel"])) for c in fdcheck)
    check("AD against central FD at the first start", relmin < 1e-5, "best max relative difference over h = $relmin")

    # 2. The optimizer from two starts on opposite sides of the box.
    runs = Dict{String,Any}[]
    for (name, x0) in starts
        println("optimizing from $name")
        prob = case_problem(witness_gain, WITNESS_BOX, x0)
        sol, rec, g = optimize(prob)
        push!(runs, Dict("name" => name, "start" => prob.u0, "z" => sol.u, "phys" => sol.u .* SCALE, "J" => sol.objective, "grad" => g,
                         "a0" => a0_at_energy(sol.u[1] * SCALE[1]), "retcode" => string(sol.retcode), "evals" => length(rec.u),
                         "seconds" => sol.stats.time, "path" => path(rec, SCALE)))
        println("$name: $(sol.retcode) after $(length(rec.u)) points, (τ, n₀, x_c) = $(sol.u .* SCALE), J = $(sol.objective), ∇J = $g")
    end
    out["optimizer"] = runs
    Ja, Jb = runs[1]["J"], runs[2]["J"]
    check("both starts reach the same value", abs(Ja - Jb) <= 1e-4 * max(Ja, Jb), "J = $Ja and $Jb")
    # Each start stops on one of L-BFGS-B's convergence tests: the projected gradient below `reltol`, or
    # an iteration that lowers −J by less than about 2e-9 relative (OptimizationLBFGSB does not pass that
    # tolerance through, #437, and at a sharp maximum it can fire with the gradient still above
    # `reltol`). Either way, the two starts must end at the same point.
    check("both starts stop on a convergence test", all(r -> r["retcode"] == "Success", runs),
          join(("$(r["retcode"]), |∇J|∞ = $(maximum(abs, r["grad"]))" for r in runs), "; "))
    dz = maximum(abs, Float64.(runs[1]["z"]) .- Float64.(runs[2]["z"]))
    check("both starts end at the same point", dz < 1e-4, "largest difference in z: $dz")
    best = runs[argmax([r["J"] for r in runs])]
    zb = Float64.(best["z"])
    slack = [min(zb[i] - LO[i], HI[i] - zb[i]) / (HI[i] - LO[i]) for i in 1:3]
    check("the optimum is inside the box", all(>(0.02), slack), "distance to the nearest bound as a fraction of the box: $slack")

    # 3. The brute-force grid scan over (τ, n₀), 6 × 7 runs, the centre maximized on a 0.25 grid from each run.
    τs, ns = collect(range(4.0, 9.0; length = 6)), collect(range(0.04, 0.10; length = 7))
    grid = [best_over_center(τ, n) for τ in τs, n in ns]
    Jg = [g.J for g in grid]
    ib = argmax(Jg)
    out["grid"] = Dict("tau" => τs, "density" => ns, "J" => [Jg[i, :] for i in axes(Jg, 1)],
                       "center" => [[g.center for g in grid[i, :]] for i in axes(grid, 1)],
                       "best" => [τs[ib[1]], ns[ib[2]], grid[ib].center, Jg[ib]])
    println("grid best: τ = $(τs[ib[1]]), n₀ = $(ns[ib[2]]), x_c = $(grid[ib].center), J = $(Jg[ib])")
    check("the optimizer is at least the grid's best", best["J"] >= Jg[ib], "optimizer $(best["J"]), grid $(Jg[ib])")

    # 4. Slices through the optimum, ±5 % and ±10 % in τ and n₀ (inside the box), and in x_c from one run.
    τb, nb, cb = Float64.(best["phys"])
    rel = (-0.1, -0.05, 0.0, 0.05, 0.1)
    inbox(v, i) = BOX[i][1] <= v <= BOX[i][2]
    sτ = [τb * (1 + d) for d in rel if inbox(τb * (1 + d), 1)]
    sn = [nb * (1 + d) for d in rel if inbox(nb * (1 + d), 2)]
    sc = [cb * (1 + d) for d in rel if inbox(cb * (1 + d), 3)]
    stb, pb = witness_state(τb, nb, cb)
    out["slices"] = Dict("tau" => sτ, "J_tau" => [witness_gain(τ, nb, cb) for τ in sτ],
                         "density" => sn, "J_density" => [witness_gain(τb, n, cb) for n in sn],
                         "center" => sc, "J_center" => gain_at_centers(stb, pb, sc))
    jc = best["J"]
    s = out["slices"]
    check("gain_at_centers at the optimum's centre is witness_energy_gain", isapprox(gain_at_centers(stb, pb, [cb])[1], jc; rtol = 1e-12),
          "$(gain_at_centers(stb, pb, [cb])[1]) and $jc")
    check("the slices fall below the optimum on both sides",
          is_interior_max(sτ, s["J_tau"], τb, jc) && is_interior_max(sn, s["J_density"], nb, jc) && is_interior_max(sc, s["J_center"], cb, jc),
          "centre $jc, τ slice $(s["J_tau"]), n₀ slice $(s["J_density"]), x_c slice $(s["J_center"])")

    # 5. Why the energy is fixed: the same problem at fixed a₀ (the optimum's), where the energy grows
    #    with τ. A τ slice (the centre maximized) and the optimizer from start A, which should hold τ
    #    at its upper bound; and the τ scan at a fixed energy a factor 2.25 lower (a₀ = 1 at τ = 6).
    τf = [τb * (1 + d) for d in (-0.2, 0.0, 0.2)]
    a0b = a0_at_energy(τb)
    a0s = [witness_problem(τ, nb, cb; energy = energy_at_a0(a0b, τ)).lasers[1].a0 for τ in τf]
    check("the fixed-a₀ problems have the optimum's a₀", all(a -> isapprox(a, a0b; rtol = 1e-14), a0s), "a₀ = $a0s, optimum's $a0b")
    fixed_a0 = [best_over_center(τ, nb; energy = energy_at_a0(a0b, τ)) for τ in τf]
    println("optimizing at fixed a₀ = $a0b from start A")
    sol, rec, g = optimize(case_problem(fixed_a0_gain(a0b), WITNESS_BOX, starts[1][2]))
    println("fixed a₀: $(sol.retcode) after $(length(rec.u)) points, (τ, n₀, x_c) = $(sol.u .* SCALE), J = $(sol.objective), ∇J = $g")
    out["fixed_a0"] = Dict("a0" => a0b, "tau" => τf, "J" => [r.J for r in fixed_a0], "center" => [r.center for r in fixed_a0],
                           "optimizer" => Dict("start" => z0, "z" => sol.u, "phys" => sol.u .* SCALE, "J" => sol.objective, "grad" => g,
                                               "retcode" => string(sol.retcode), "evals" => length(rec.u), "seconds" => sol.stats.time,
                                               "path" => path(rec, SCALE)))
    check("at fixed a₀ the gain grows with τ", issorted([q.J for q in fixed_a0]), "J at τ = $τf: $([q.J for q in fixed_a0])")
    check("at fixed a₀ the optimizer ends with τ on its upper bound", sol.u[1] == HI[1] && g[1] > 0, "τ = $(sol.u[1] * SCALE[1]), ∂J/∂z₁ = $(g[1])")
    τl = [4.0, 5.0, 6.0, 7.0]
    low = [best_over_center(τ, nb; energy = WITNESS_CASE.laser.energy / 2.25) for τ in τl]
    out["low_energy"] = Dict("energy" => WITNESS_CASE.laser.energy / 2.25, "tau" => τl, "J" => [r.J for r in low], "center" => [r.center for r in low])
    println("lower energy: J at τ = $τl: $([r.J for r in low])")

    # 5b. Resolution: the best-centre objective at τ = 4, the optimum's τ and 6 (n₀ of the optimum)
    #     with 4 × 4 particles per cell, Δy = 2Δx and Δx = λ₀/32 (the same box and end time), and
    #     the vertex of the parabola through the three. Recorded, not asserted.
    τr = [4.0, τb, 6.0]
    res = Dict{String,Any}()
    tend = WITNESS_CASE.time.steps * Float64(witness_problem(τb, nb, cb).dt)
    for (name, kw) in (("base", (;)), ("ppc 4x4", (; ppc = (4, 4))),
                       ("dy = 2dx", (; dy_cells = 2, t_end = tend)),
                       ("dx = lambda/32", (; ppl = 32, dy_cells = 8, t_end = tend)))
        vals = [best_over_center(τ, nb; kw...) for τ in τr]
        Jr = [v.J for v in vals]
        # vertex of the parabola through (τr, Jr)
        M = hcat([τ^2 for τ in τr], τr, ones(3))
        cf = M \ Jr
        res[name] = Dict("tau" => τr, "J" => Jr, "center" => [v.center for v in vals], "tau_vertex" => -cf[2] / (2cf[1]))
        println("resolution $name: J = $Jr, τ vertex $(-cf[2] / (2cf[1]))")
    end
    out["resolution"] = res

    # 6. The 1D linear-theory density for the duration found and the witness's acceleration distance
    #    (from its injection to the last step), recorded, not asserted.
    prob = witness_problem(τb, nb, cb)
    dt = Float64(prob.dt)
    L = (prob.nsteps - ParticleMeshElectromagnetic.witness_step(WITNESS_CASE.witness.inject, dt) + 1) * dt
    out["theory"] = Dict("distance" => L, "density_1d_linear" => linear_density_optimum(τb, L),
                         "note" => "1D linear, a witness at c, derived in the docstring of linear_density_optimum; at fixed energy 1D linear theory puts the duration optimum at τ → 0")
    out["seconds"] = time() - t0
    out["checks"] = checks
    open(io -> JSON.print(io, out, 2), joinpath(dir, "results.json"), "w")
    plot_results(dir, out)
    println("done in $(round(out["seconds"]; digits = 1)) s: $dir")
    failed = [c["check"] for c in checks if !c["pass"]]
    isempty(failed) || error("WP-052 checks failed: $(join(failed, "; ")) (results in $dir)")
    return dir
end

function plot_results(dir, out)
    g = out["grid"]
    τs, ns = Float64.(g["tau"]), Float64.(g["density"])
    Jg = permutedims(reduce(hcat, Float64.(r) for r in g["J"]))       # Jg[i, j] at (τs[i], ns[j])
    fig = Figure(size = (1500, 440))
    ax = Axis(fig[1, 1]; xlabel = "pulse duration τ (1/ω₀)", ylabel = "density n₀ (n_c)",
              title = "Witness gain (mₑc², best centre) at fixed energy")
    hm = heatmap!(ax, τs, ns, Jg; colormap = :viridis)
    Colorbar(fig[1, 2], hm)
    for (k, r) in enumerate(out["optimizer"])
        P = reduce(hcat, Float64.(p["phys"]) for p in r["path"])
        scatterlines!(ax, P[1, :], P[2, :]; color = (:red, :orange)[k], linewidth = 2, markersize = 7, label = r["name"])
    end
    Pf = reduce(hcat, Float64.(p["phys"]) for p in out["fixed_a0"]["optimizer"]["path"])
    scatterlines!(ax, Pf[1, :], Pf[2, :]; color = :white, linestyle = :dot, markersize = 5, label = "fixed a₀ (not this map)")
    hlines!(ax, [out["theory"]["density_1d_linear"]]; color = :magenta, linestyle = :dash, label = "1D linear dephasing n₀ (rough)")
    axislegend(ax; position = :rb)
    s = out["slices"]
    best = out["optimizer"][argmax([r["J"] for r in out["optimizer"]])]
    τb, nb, cb = Float64.(best["phys"])
    ax2 = Axis(fig[1, 3]; xlabel = "relative change of the parameter", ylabel = "witness gain (mₑc²)", title = "Slices through the optimum")
    scatterlines!(ax2, Float64.(s["tau"]) ./ τb .- 1, Float64.(s["J_tau"]); label = "τ (a₀ coupled)")
    scatterlines!(ax2, Float64.(s["density"]) ./ nb .- 1, Float64.(s["J_density"]); label = "n₀")
    scatterlines!(ax2, Float64.(s["center"]) ./ cb .- 1, Float64.(s["J_center"]); label = "x_c")
    axislegend(ax2; position = :cb)
    ax3 = Axis(fig[1, 4]; xlabel = "pulse duration τ (1/ω₀)", ylabel = "witness gain (mₑc², best centre)",
               title = "τ at n₀ = $(round(nb; digits = 4)): fixed energy or fixed a₀")
    gi = argmin(abs.(ns .- nb))
    scatterlines!(ax3, τs, Jg[:, gi]; label = "fixed energy, grid n₀ = $(round(ns[gi]; digits = 3))")
    scatterlines!(ax3, Float64.(out["fixed_a0"]["tau"]), Float64.(out["fixed_a0"]["J"]); label = "fixed a₀ = $(round(out["fixed_a0"]["a0"]; digits = 3))")
    scatterlines!(ax3, Float64.(out["low_energy"]["tau"]), Float64.(out["low_energy"]["J"]); label = "energy / 2.25")
    scatter!(ax3, [τb], [best["J"]]; color = :red, markersize = 12, label = "optimum")
    axislegend(ax3; position = :rt)
    save_plot(dir, "witness2d", fig, out)
end

# `julia ... witness2d.jl replot <run dir>` redraws the figure from the run's results.json.
if length(ARGS) == 2 && ARGS[1] == "replot"
    plot_results(ARGS[2], JSON.parsefile(joinpath(ARGS[2], "results.json")))
else
    main()
end
