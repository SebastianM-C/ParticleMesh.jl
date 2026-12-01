# The read-outs of a ParticleMesh run of a cross-code case (src/readouts.jl), WP-092: the case's
# layout is its problem's, the outputs hold the lineouts and spectra the scripts' summaries take,
# and an ionization run reads its charge states and born electrons. Included by runtests.jl after
# pulses.jl. The scripts' tests (scripts/lwfa/test, T-690, T-701, T-707) test them further
# through scripts/lwfa.
using Wakefields: crosscode_layout, ionization_layout, output_steps, pm_window_back, spectrum_edges, pm_spectrum, pm_output, pm_ion_output,
                  electron_measures, smooth_rise, parse_case

const LWFA_CASES = joinpath(@__DIR__, "..", "..", "..", "scripts", "lwfa", "cases")

# lwfa-2d.toml on a box of 5 λ₀ × 16 rows, a weak short pulse and 400 steps (scripts/lwfa's T-707 case)
function small_crosscode_case()
    c = TOML.parsefile(joinpath(LWFA_CASES, "lwfa-2d.toml"))
    c["grid"]["length_wavelengths"], c["grid"]["rows"], c["laser"]["antenna"] = 5, 16, Dict("cells" => 8, "cells_per_wavelength" => 48)
    c["codes"]["smilei_patches"] = [10, 2]
    c["laser"]["a0"], c["laser"]["waist"], c["laser"]["duration"], c["laser"]["delay"], c["laser"]["focus"] = 0.3, 4.0, 2.0, 12.0, 10.0
    c["window"]["start"], c["plasma"]["vacuum"], c["plasma"]["ramp"] = 24.0, 4.0, 5.0
    c["time"]["steps"], c["time"]["fields_every"] = 400, 100
    return parse_case(c)
end

# ionization-2d.toml at λ₀/16 on 64 rows up to t = 190, when the pulse has crossed the dopant's front
function small_ionization_case()
    c = TOML.parsefile(joinpath(LWFA_CASES, "ionization-2d.toml"))
    c["grid"]["cells_per_wavelength"], c["grid"]["rows"], c["laser"]["antenna"]["cells_per_wavelength"] = 16, 64, 16
    c["time"]["t_end"], c["time"]["outputs"] = 190.0, 2
    return parse_case(c)
end

@testset "T-1249 the read-outs of a cross-code run: the case's layout is its problem's, the spectrum's region only narrows the spectrum, and an ionization run's charge states and born electrons [A3, A5, WP-081, WP-092]" begin
    case = small_crosscode_case()
    d = crosscode_layout(case)
    prob = EMProblem(case)
    @test prob.cells == (d.nx + d.na, d.ny) && (d.dx, d.dy) == prob.length ./ prob.cells && d.dt == prob.dt    # the box holds the antenna's columns too
    @test output_steps(case) == collect(0:100:400) && d.jaxis == d.ny ÷ 2
    st = EMState(prob, EMNumerics(case); record = ())
    p = params(prob)
    initialize!(st, prob)
    ρbuf = zero(st.fields.Ex)                       # a field of the grid, as run_pm's `field(backend, Float64, grid)`
    edges = spectrum_edges(case)
    @test length(edges) == Int(case.diagnostics.spectrum_ekin[3]) + 1 && extrema(edges) == Float64.(Tuple(case.diagnostics.spectrum_ekin[1:2]))
    for k in 1:400
        step!(st, p, k)
        k % 100 == 0 || continue
        s = pm_window_back(case, k)
        region = (s + 10, s + 40)
        a, b = pm_output(st, case, k, ρbuf, false), pm_output(st, case, k, ρbuf, k == 400; region)
        @test a["shifts"] == b["shifts"] == s && a["Ey_m0"] == s - d.na && a["Ex_m0"] == a["Ey_m0"] + 1
        # without a region the output has the window's spectrum alone, and every other number is the same
        @test !haskey(a, "spectrum") && !haskey(a, "spectrum_region") && b["spectrum_region"] == collect(region)
        @test all(a[key] == b[key] for key in ("Ex_axis", "Ey_axis", "Ey_envelope", "Ey_absmax", "rho_axis", "spectrum_window"))
        @test a["alive"] == pm_spectrum(st.species[1], edges).alive >= b["alive"] > 0 && a["ekin_max"] >= b["ekin_max"]
        @test sum(b["spectrum"]) > 0 && all(b["spectrum"] .<= a["spectrum_window"] .* (1 + 1e-12))
        @test haskey(b, "map") == (k == 400) && !haskey(a, "map")
    end
    # the measures of a population, by hand: weight, J_born, J_trapped, the fast weight and u_x
    o = (; objective = TRAPPED_CASE.objective, diagnostics = (; spectrum_ekin = (0.0, 4.0, 4)))    # what the measures read of a case
    x, u, w = [5.0, 20.0, 30.0], ([0.0, 6.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]), [1.0, 2.0, 0.5]
    m = electron_measures(x, u, w, o, 0.25)
    g = sqrt.(1 .+ u[1] .^ 2 .+ u[2] .^ 2) .- 1
    S, R = smooth_rise.(x, 12.0, 24.0), smooth_rise.(u[1], 3.0, 5.0)
    @test m["weight"] == 0.25 * 3.5 && m["J_born"] ≈ 0.25 * sum(w .* g .* S) && m["J_trapped"] ≈ 0.25 * sum(w .* g .* S .* R)
    @test m["fast_weight"] == 0.25 * 2.0 && m["ux_max"] == 6.0 && m["spectrum"] == 0.25 .* [0.0, 0.5, 0.0, 0.0]   # the electrons ahead of 12: γ − 1 = 5.08 and 1.24
    # an ionization run: its layout is its problem's, and the three charge states hold the dopant's weight
    ion = small_ionization_case()
    di = ionization_layout(ion)
    prob = EMProblem(ion)
    @test (di.nx, di.ny) == prob.cells && di.dt == prob.dt && di.outputs == [0, di.every, 2 * di.every] && di.steps * di.dt >= 189
    st = EMState(prob, EMNumerics(ion); record = ())
    p = params(prob)
    initialize!(st, prob)
    o0 = pm_ion_output(st, ion, 0)
    @test o0["charge_state_names"] == [5, 6, 7] && o0["charge_states"][2:3] == [0.0, 0.0] && o0["born"]["weight"] == 0
    for k in 1:di.steps
        step!(st, p, k)
    end
    o1 = pm_ion_output(st, ion, di.steps)
    @test o1["shifts"] > 0 && o1["born"]["weight"] > 0 && o1["charge_states"][2] > 0 && o1["lost"] == 0
    @test haskey(o1, "born_particles") && length(o1["born_particles"]["w"]) == length(o1["born_particles"]["x"]) > 0
end
