# Runs of the Palaiseau hydrogen experiment (WP-124, lib/Wakefields/cases/palaiseau-2d.toml and
# palaiseau-3d.toml, whose comments say what the case is) and their figure against the paper's numbers.
#
#   julia +1.13 --project=scripts scripts/palaiseau/palaiseau.jl run <2d|3d> <cpu|cuda> [key=value ...]
#   julia +1.13 --project=scripts scripts/palaiseau/palaiseau.jl figure <run dir>...
#   julia +1.13 --project=scripts scripts/palaiseau/palaiseau.jl table <run dir>...
#   julia +1.13 --project=scripts scripts/palaiseau/palaiseau.jl compare <out dir> <run dir>...
#
# Keys, with the case's own values by default: `ppl` the cells per λ₀ along x, `ycells` those along y (and
# z), `rows` the transverse cells at the case's Δy (the width stays theirs as `ycells` changes), `ppc`
# the electrons per cell as in 2x1x1, `length` the window in λ₀, `t_end`, `a0`; `gas` (1) a factor on the
# gas density, 0 for the pulse in vacuum (the gas is then out of the run's reach); `solver` (m4) or yee;
# `every` (100) the steps between two entries of the series, `tile` (0) as in `EMNumerics`, `dir` the run
# directory. Everything runs in Float32.
#
# M4 is the default because the pulse is short and the way long: in 2D vacuum runs of the case (`2d cpu gas=0
# t_end=1700`) at λ₀/16 the pulse keeps within 2 % of the Gaussian beam's a₀ up to z = 115 µm, and with
# Yee it is 4 to 8 % below it from the focus on. With M4 the particles gather the grid's fields, since
# the case's compensated gather is made for Yee's laser.
#
# A run writes result.json: the series along the gas (the pulse's place and largest |E_y| on the axis, its a₀ as openPMD-viewer defines it, the
# charge above 1.5 MeV, its highest energy and how far behind the window's front 90 % of it is, which shows whether electrons that
# disappear from it left through the back), the electrons at the end (spectrum, angles, and each one above
# 1.5 MeV as `fast`: MeV, mrad in y and z, its charge, µm behind the front), the seconds per
# step and the memory; `figure` draws runs side by side with the paper's a₀ and gas; `table`
# and `compare` make a report's table and figure from runs of this script and of fbpic_check.py.
#
# The paper's charge is of all electrons above 100 keV, which would count the wake's here; of its FBPIC
# spectrum (Figure 6(b)) 8 % lies below 1.5 MeV.
#
# Charges are in pC; a 2D run has pC per µm of its missing axis.

include(joinpath(@__DIR__, "..", "common.jl"))
using ParticleMeshElectromagnetic
using Wakefields: Wakefields, read_case, case_file, FINE_STRUCTURE, HC_EV_M, ELECTRON_REST_ENERGY_EV
const PMC = ParticleMesh.ParticleMeshCore

const MC2_MEV = ELECTRON_REST_ENERGY_EV * 1.0e-6
const UM = 0.8 / 2π                                       # c/ω₀ in µm at λ₀ = 0.8 µm
const Z_ORIGIN = -90.0                                    # the paper's z of the case's x = 0, in µm
# one unit of weight, n_c(c/ω₀)³ electrons, in pC: n_c(c/ω₀)³ = 1/(4π·r_e·k₀), r_e = α·ƛ_e
const WEIGHT_PC = 1 / (4π * (FINE_STRUCTURE * HC_EV_M / ELECTRON_REST_ENERGY_EV / 2π) * (2π / 0.8e-6)) * 1.602176634e-19 * 1.0e12
const FAST_MEV = 1.5
const PAPER = TOML.parsefile(joinpath(pkgdir(Wakefields), "data", "palaiseau_a0.toml"))
# the paper's measured beams in hydrogen: plateau density (10²⁰ cm⁻³), charge (pC) and energy of the spectrum's
# peak (MeV); Figure 5(a), Figure 5(b) and Figure 3
const MEASURED = ((; density = 0.66, charge = 0.97, peak = 4.7), (; density = 0.8, charge = 0.34, peak = 2.7), (; density = 1.15, charge = 2.0, peak = 7.0))
# the two saturated patches on the axis of the pulse's spectrum in hydrogen at z = 75 µm (ω₀), in the paper's Figure 6(c), read from the image's pixels against its ticks
const PAPER_SPECTRUM = ((; low = 0.53, high = 0.80), (; low = 0.92, high = 1.00))
const WONG = Makie.wong_colors()
const PLATEAU = 1.5                                       # 10²⁰ cm⁻³, the paper's simulated plateau, at gas = 1
const GAS = TOML.parsefile(joinpath(pkgdir(Wakefields), "data", "palaiseau_gas.toml"))

"The case `palaiseau-<N>d` with the command line's changes."
function run_case(N, o)
    c = read_case(case_file("palaiseau-$(N)d"))
    G = c.grid
    ycells = o["ycells"] == 0 ? G.y_cells_per_wavelength : o["ycells"]
    rows(n) = (m = (o["rows"] == 0 ? n : o["rows"]) * ycells; m % G.y_cells_per_wavelength == 0 || error("rows·ycells/$(G.y_cells_per_wavelength) must be whole");
               m ÷ G.y_cells_per_wavelength)
    grid = merge(G, (; cells_per_wavelength = o["ppl"] == 0 ? G.cells_per_wavelength : o["ppl"], y_cells_per_wavelength = ycells, rows = rows(G.rows),
                     length_wavelengths = o["length"] == 0 ? G.length_wavelengths : o["length"]))
    N == 3 && (grid = merge(grid, (; z_cells_per_wavelength = ycells, z_rows = rows(G.z_rows))))
    o["gas"] == 0 && (c = Wakefields.with_part(c, :plasma, merge(c.plasma, (; profile = (; c.plasma.profile..., positions = c.plasma.profile.positions .+ 1.0e5)))))
    o["a0"] == 0 || (c = Wakefields.case_with(c; a0 = o["a0"]))
    ppc = o["ppc"] == "" ? c.plasma.particles_per_cell : Tuple(parse.(Int, split(o["ppc"], 'x')))
    c = Wakefields.with_part(c, :grid, grid)
    c = Wakefields.with_part(c, :plasma, merge(c.plasma, (; particles_per_cell = ppc, density = (o["gas"] == 0 ? 1 : o["gas"]) * c.plasma.density)))
    return o["t_end"] == 0 ? c : Wakefields.with_part(c, :time, merge(c.time, (; t_end = o["t_end"])))
end

"The kinetic energy (MeV), the angles u_y/u_x and u_z/u_x (mrad) and the charge of the electrons above `FAST_MEV`, and where they are (µm behind the front)."
function fast_electrons(s, h, front)
    e = @. sqrt(1 + s.u[1]^2 + s.u[2]^2 + s.u[3]^2) - 1
    keep = findall(Array(@. (s.status == PMC.ALIVE) & (e > $(Float32(FAST_MEV / MC2_MEV))) & (s.u[1] > 0)))
    on_device = copyto!(similar(s.cell[1], length(keep)), Int32.(keep))        # so that only these electrons cross to the host
    pick(a) = Float64.(Array(a[on_device]))
    ux, uy, uz = map(pick, s.u)
    x = (pick(s.cell[1]) .- 1 .+ pick(s.offset[1])) .* h[1]
    unit = WEIGHT_PC * prod(h) / (length(h) == 2 ? UM : 1)
    return (; energy = pick(e) .* MC2_MEV, y = 1.0e3 .* uy ./ ux, z = 1.0e3 .* uz ./ ux, charge = pick(s.w) .* unit, behind = (front .- x) .* UM)
end

"The largest |E_y| on the axis and its window x, from the two node rows beside it, and the pulse's a₀ and main frequency (ω₀) as openPMD-viewer's `get_a0` has them (`viewer_a0`)."
function axis_pulse(st)
    g, n = PMC.guards(st.grid), PMC.ncells(st.grid)
    I = (g + 1):(g + n[1])
    mid = map(m -> g + m ÷ 2, Base.tail(n))
    row(j) = Array(length(n) == 2 ? view(st.fields.Ey, I, j) : view(st.fields.Ey, I, j, mid[2] + 1))
    ey, h = Float64.(row(mid[1]) .+ row(mid[1] + 1)) ./ 2, Float64(PMC.cellsize(st.grid)[1])
    a, i = findmax(abs, ey)
    return (; a, x = (i - 1) * h, viewer_a0(ey, h)...)
end

"""
The a₀ of the field `ey` (in units of a₀ at ω₀) at spacing `h` by the definition of openPMD-viewer's `get_a0`: the peak of the envelope over the frequency at which the
spectrum peaks, so a pulse that shifts to the red has more than its field in units of ω₀. A plain Fourier sum, for some hundred cells.
"""
function viewer_a0(ey, h)
    n = length(ey)
    F = [sum(ey[j] * cispi(-2 * (j - 1) * k / n) for j in 1:n) for k in 0:((n - 1) ÷ 2)]       # the upper half is the envelope's to drop
    k = argmax(abs.(F)) - 1
    k == 0 && return (; a_viewer = 0.0, main_frequency = 0.0)
    envelope = maximum(abs(F[1] + 2 * sum(F[m + 1] * cispi(2 * (j - 1) * m / n) for m in 1:(length(F) - 1))) / n for j in 1:n)
    main = 2π * k / (n * h)
    return (; a_viewer = envelope / main, main_frequency = main)
end

weighted_quantile(x, w, q) = (p = sortperm(x); c = cumsum(w[p]); x[p][searchsortedfirst(c, q * c[end])])

"What the paper measures of a beam, from the electrons `f` above `from` MeV: the charge, the peak of the spectrum in bins of 0.25 MeV and the full angles in y and z that hold the middle 76 % of the charge (a Gaussian's FWHM)."
function beam(f; from = FAST_MEV)
    k = findall(>=(from), f.energy)
    isempty(k) && return Dict{String,Any}("charge" => 0.0, "electrons" => 0)
    edges = 0:0.25:(ceil(maximum(f.energy)) + 0.25)
    spectrum = zeros(length(edges) - 1)
    foreach(i -> spectrum[searchsortedlast(edges, f.energy[i])] += f.charge[i] / 0.25, k)
    fwhm(a) = weighted_quantile(a, f.charge[k], 0.88) - weighted_quantile(a, f.charge[k], 0.12)
    return Dict{String,Any}("charge" => sum(f.charge[k]), "electrons" => length(k), "peak_MeV" => edges[argmax(spectrum)] + 0.125,
                            "mean_MeV" => sum(f.charge[k] .* f.energy[k]) / sum(f.charge[k]), "max_MeV" => maximum(f.energy[k]),
                            "fwhm_y_mrad" => fwhm(f.y[k]), "fwhm_z_mrad" => fwhm(f.z[k]), "bin_MeV" => 0.25, "spectrum" => spectrum)
end

function run_palaiseau(N, backend_name, args)
    o, rest = parse_options(args, (; ppl = 0, ycells = 0, rows = 0, ppc = "", length = 0, t_end = 0.0, a0 = 0.0, gas = 1.0, solver = "m4", every = 100, tile = 0, dir = ""))
    isempty(rest) || error("what is $(join(rest, " "))?")
    o["solver"] in ("yee", "m4") || error("solver = $(o["solver"]): yee or m4")
    numerics = o["solver"] == "m4" ? (; solver = M4(), gather = nothing) : (;)
    be = backend_named(backend_name)
    case = run_case(N, o)
    prob = EMProblem(case; float = Float32)
    dir = run_dir("$(N)d-$(case.grid.cells_per_wavelength)", @__FILE__; work_package = "WP-124", params = o, case = case_file("palaiseau-$(N)d"), backend = be,
                  dir = isempty(o["dir"]) ? nothing : o["dir"])
    st = EMState(prob, EMNumerics(case; tile = o["tile"], numerics...); backend = be)
    p = params(prob)
    initialize!(st, p)
    h = Float64.(PMC.cellsize(st.grid))
    println("palaiseau.jl: ", prob.cells, " cells, ", PMC.capacity(st.species[1]), " electron slots, ", prob.nsteps, " steps, in ", dir)
    out = Dict{String,Any}("dimensions" => N, "cells" => collect(prob.cells), "h" => collect(h), "steps" => prob.nsteps, "dt" => Float64(prob.dt),
                           "ppc" => collect(prob.species[1].ppc), "solver" => o["solver"], "gas" => o["gas"], "slots" => PMC.capacity(st.species[1]), "charge_unit" => N == 3 ? "pC" : "pC/µm")
    series = Dict{String,Any}(k => Float64[] for k in ("t", "z_um", "a", "front_um", "a_viewer", "main_frequency", "fast_charge", "fast_behind_um", "fast_max_MeV"))
    seconds = 0.0
    for k in 1:o["every"]:prob.nsteps
        last = min(k + o["every"] - 1, prob.nsteps)
        t0 = time_ns()
        foreach(j -> step!(st, p, j; observer = nothing), k:last)
        KernelAbstractions.synchronize(be)
        k == 1 || (seconds += (time_ns() - t0) / 1.0e9)
        back = window_shifts(st, last) * h[1]
        (; a, x, a_viewer, main_frequency) = axis_pulse(st)
        isfinite(a) || error("the fields are not finite after step $last")
        f = fast_electrons(st.species[1], h, prob.cells[1] * h[1])
        for (key, v) in ("t" => last * Float64(prob.dt), "z_um" => (back + x) * UM + Z_ORIGIN, "a" => a, "a_viewer" => a_viewer, "main_frequency" => main_frequency, "front_um" => (back + prob.cells[1] * h[1]) * UM + Z_ORIGIN,
                         "fast_charge" => sum(f.charge; init = 0.0), "fast_behind_um" => isempty(f.charge) ? 0.0 : weighted_quantile(f.behind, f.charge, 0.9),
                         "fast_max_MeV" => maximum(f.energy; init = 0.0))
            push!(series[key], v)
        end
        if (last ÷ o["every"]) % 10 == 0 || last == prob.nsteps
            println("step $last: pulse at z = ", round(series["z_um"][end]; digits = 1), " µm, a = ", round(a; digits = 3), ", above $FAST_MEV MeV ",
                    round(series["fast_charge"][end]; sigdigits = 3), " ", out["charge_unit"], ", ", round(1.0e3 * seconds / max(1, last - o["every"]); digits = 1), " ms per step")
            flush(stdout)
        end
    end
    f = fast_electrons(st.species[1], h, prob.cells[1] * h[1])
    merge!(out, Dict{String,Any}("series" => series, "beam" => beam(f), "beam_above_3MeV" => beam(f; from = 3.0), "ms_per_step" => 1.0e3 * seconds / max(1, prob.nsteps - o["every"]),
                                 "fast" => Dict(string(k) => round.(v; sigdigits = 5) for (k, v) in pairs(f)), "lost" => collect(window_lost(st)), "behind_um" => isempty(f.charge) ? [] : [weighted_quantile(f.behind, f.charge, q) for q in (0.1, 0.5, 0.9)]))
    be isa CPU || (out["device_memory_GB"] = CUDACore.used_memory() / 1.0e9)
    open(io -> JSON.print(io, out, 1), joinpath(dir, "result.json"), "w")
    println("beam above $FAST_MEV MeV: ", filter(q -> q.first != "spectrum", out["beam"]))
    return dir
end

"The runs of `dirs` against the paper: a₀ and the fast electrons' charge along the gas, and the spectra at the end."
function figure(dirs)
    runs = [(basename(rstrip(d, '/')), JSON.parsefile(joinpath(d, "result.json"))) for d in dirs]
    fig = Figure(; size = (1500, 420))
    a = Axis(fig[1, 1]; xlabel = "z (µm)", ylabel = "a₀ on the axis; gas density (10²⁰ cm⁻³)", title = "the pulse along the gas")
    band!(a, GAS["z_um"], zeros(length(GAS["z_um"])), GAS["density_1e20_cm3"]; color = (:gray, 0.25), label = "gas (paper)")
    lines!(a, PAPER["vacuum"]["z_um"], PAPER["vacuum"]["a0"]; color = :black, linestyle = :dash, label = "vacuum (paper)")
    lines!(a, PAPER["hydrogen"]["z_um"], PAPER["hydrogen"]["a0"]; color = :black, label = "H₂, FBPIC (paper)")
    c = Axis(fig[1, 2]; xlabel = "z of the pulse (µm)", ylabel = "charge above $FAST_MEV MeV (pC; 2D: pC/µm)", title = "fast electrons along the gas")
    b = Axis(fig[1, 3]; xlabel = "kinetic energy (MeV)", ylabel = "dQ/dE (pC/MeV; 2D: pC/(µm MeV))", title = "electrons at the end of the run")
    vlines!(b, [7.0, 8.0]; color = [:black, :gray], linestyle = :dot)
    for (name, r) in runs
        label = "$(r["dimensions"])D, $(r["solver"]), λ₀/$(round(Int, 2π / r["h"][1]))$(r["gas"] == 1 ? "" : ", gas × $(r["gas"])")"
        lines!(a, Float64.(r["series"]["z_um"]), Float64.(r["series"]["a"]); label)
        lines!(c, Float64.(r["series"]["z_um"]), Float64.(r["series"]["fast_charge"]); label)
        haskey(r["beam"], "spectrum") && (s = Float64.(r["beam"]["spectrum"]); stairs!(b, 0.25 .* (eachindex(s) .- 0.5), s; step = :center, label))
    end
    foreach(ax -> xlims!(ax, -90, 156), (a, c))
    xlims!(b, 0, max(12, maximum(((_, r),) -> get(r["beam"], "max_MeV", 0.0), runs)))
    axislegend(a; position = :rt, labelsize = 9, padding = 4)
    any(((_, r),) -> haskey(r["beam"], "spectrum"), runs) && axislegend(b)
    return save_plot(first(dirs), "palaiseau", fig, Dict("runs" => Dict(runs), "paper" => PAPER, "gas" => GAS, "paper_peaks_MeV" => Dict("measured" => 7.0, "FBPIC" => 8.0)))
end

"A run of this script or of `fbpic_check.py` in the terms of the comparison with the paper; the beam of both is `beam`'s. `a0` is the pulse's in vacuum."
function run_record(dir)
    r = JSON.parsefile(joinpath(dir, "result.json"))
    s, name = r["series"], basename(rstrip(dir, '/'))
    if get(r, "code", "") == "FBPIC"
        o, f = r["options"], (; (Symbol(k) => Float64.(v) for (k, v) in r["fast"])...)
        return (; name, code = "FBPIC", gas = parse(Float64, o["gas"]), a0 = 1.0263, neutral = o["ionize"] == "1", ppl = round(Int, 0.8 / r["dz_um"]), series = s, beam = beam(f), spectrum_map = get(r, "spectrum_map", nothing))
    end
    o = TOML.parsefile(joinpath(dir, "manifest.toml"))["parameters"]
    return (; name, code = "ParticleMesh" * (r["solver"] == "m4" ? "" : ", Yee"), gas = Float64(r["gas"]), a0 = o["a0"] == 0 ? 1.0263 : o["a0"], neutral = false,
            ppl = round(Int, 2π / r["h"][1]), series = s, beam = r["beam"], spectrum_map = nothing)
end

"Whether the pulse of a series was at every z from `a` to `b` (µm), so that a shorter run gets no number there."
covers(series, a, b = a) = !isempty(series["z_um"]) && minimum(series["z_um"]) <= a && b <= maximum(series["z_um"])

function at_z(series, key, z)
    covers(series, z) || error("the series does not reach z = $z µm")
    zs, v = Float64.(series["z_um"]), Float64.(series[key])
    i = clamp(searchsortedlast(zs, z), 1, length(zs) - 1)
    return v[i] + (v[i + 1] - v[i]) * (z - zs[i]) / (zs[i + 1] - zs[i])
end

"The mean distance of a run's a₀, as openPMD-viewer defines it, from the paper's curve in hydrogen over z = −80 to 154 µm, or nothing for a run that does not cover that."
curve_distance(s) = (zs = -80:2:154; covers(s, first(zs), last(zs)) || return nothing; sum(z -> abs(at_z(s, "a_viewer", z) - at_z(PAPER["hydrogen"], "a0", z)), zs) / length(zs))

"The table of a report, a row per run: the plateau's density, the pulse against the paper's Figure 6(d) and 6(c), and the beam above `FAST_MEV` at the end."
function table(dirs)
    println("| run | code | plateau, 10²⁰ cm⁻³ | a₀ | gas at the start | λ₀/Δx | largest field at ω₀, at z (µm) | largest a₀, at z (µm) | mean distance from the paper's a₀ | frequency at z = 75 µm, ω₀ | charge, pC | mean, MeV | peak, MeV | highest, MeV |")
    println("|", "---|"^14)
    d(x, n) = string(round(x; digits = n))
    for r in sort(map(run_record, dirs); by = r -> (-r.gas, r.code, r.name))
        s, b, has = r.series, r.beam, haskey(r.series, "a_viewer")
        a, i = has ? findmax(Float64.(s["a_viewer"])) : (0.0, 1)
        f, j = findmax(Float64.(s["a"]))
        println("| ", join((r.name, r.code, d(PLATEAU * r.gas, 2), d(r.a0, 2), r.neutral ? "neutral" : "ionized", r.ppl, "$(d(f, 2)), $(d(s["z_um"][j], 0))", has ? "$(d(a, 2)), $(d(s["z_um"][i], 0))" : "", has && !isnothing(curve_distance(s)) ? d(curve_distance(s), 3) : "",
                            has && covers(s, 75.0) ? d(s["main_frequency"][argmin(abs.(s["z_um"] .- 75.0))], 2) : "", d(b["charge"], 2), (haskey(b, k) ? d(b[k], 1) : "" for k in ("mean_MeV", "peak_MeV", "max_MeV"))...), " | "), " |")
    end
end

"The figure of the report: the pulse's a₀ along the gas by openPMD-viewer's definition, its spectrum at z = 75 µm on the axis from FBPIC, and the charge against the plateau's density, of the runs `dirs`, the paper's simulation and its measurements."
function compare(out, dirs)
    runs = map(run_record, dirs)
    fig = Figure(; size = (1500, 480))
    a = Axis(fig[1, 1]; xlabel = "z (µm)", ylabel = "a₀ (openPMD-viewer's definition)", title = "the pulse's a₀ along the gas")
    w = Axis(fig[1, 2]; xlabel = "k_z (k₀)", ylabel = "|E(k_z)| on the axis over its largest value", title = "the pulse's spectrum at z = 75 µm")
    q = Axis(fig[1, 3]; xlabel = "plateau density (10²⁰ cm⁻³)", ylabel = "charge (pC)", yscale = log10, yticks = [0.1, 0.3, 1, 3, 10, 30, 100], title = "charge above $FAST_MEV MeV (▽: none)")
    lines!(a, PAPER["vacuum"]["z_um"], PAPER["vacuum"]["a0"]; color = :black, linestyle = :dash, label = "vacuum (paper)")
    lines!(a, PAPER["hydrogen"]["z_um"], PAPER["hydrogen"]["a0"]; color = :black, linewidth = 3, label = "H₂, FBPIC (paper)")
    drawn = filter(r -> haskey(r.series, "a_viewer") && r.a0 == 1.0263 && r.gas in (0.5, 1.0) && r.ppl == (r.code == "FBPIC" ? 39 : 16), runs)
    for r in drawn
        style = (; label = "$(r.code), $(r.gas == 1 ? "the stated density" : "half density")", color = r.gas == 1 ? WONG[2] : r.code == "FBPIC" ? WONG[1] : WONG[3])
        z = Float64.(r.series["z_um"])
        lines!(a, z, Float64.(r.series["a_viewer"]); style...)
        isnothing(r.spectrum_map) || lines!(w, Float64.(r.spectrum_map["k"]), [Float64(row[1]) for row in r.spectrum_map["amplitude"]]; style...)
    end
    vspan!(w, [p.low for p in PAPER_SPECTRUM], [p.high for p in PAPER_SPECTRUM]; color = (:gray, 0.3), label = "saturated in the paper's Figure 6(c)")
    for (code, marker, color) in (("FBPIC", :circle, WONG[1]), ("ParticleMesh", :rect, WONG[3]))
        for (a0, fill) in ((1.0263, true), (0.92, false))
            rs = filter(r -> r.code == code && r.a0 == a0, runs)
            isempty(rs) || scatter!(q, [PLATEAU * r.gas for r in rs], [max(r.beam["charge"], 0.06) for r in rs]; marker = [r.beam["charge"] > 0 ? marker : :dtriangle for r in rs],
                                    color = fill ? color : :transparent, strokewidth = 1.5, strokecolor = color, markersize = 11, label = "$code, a₀ = $(round(a0; digits = 2))")
        end
    end
    scatter!(q, [PLATEAU], [10.06]; marker = :star5, color = :black, markersize = 16, label = "paper's FBPIC, stated density")
    scatter!(q, [m.density for m in MEASURED], [m.charge for m in MEASURED]; marker = :xcross, color = :red, markersize = 14, label = "measured (paper)")
    foreach(m -> text!(q, m.density, m.charge; text = "$(m.peak) MeV", fontsize = 11, offset = (8, -5)), MEASURED)
    xlims!(a, -90, 156); xlims!(w, 0, 2); ylims!(w, 0, 1.4)
    ylims!(a, 0, 4); ylims!(q, 0.04, 150)
    axislegend(a; position = :rt, labelsize = 10, padding = 4); axislegend(w; position = :rt, labelsize = 10, padding = 4); axislegend(q; position = :rb, labelsize = 10, padding = 4)
    records = [Dict(string(k) => v for (k, v) in pairs(r)) for r in runs]
    foreach(d -> d["spectrum_map"] = isnothing(d["spectrum_map"]) ? nothing : Dict("k" => d["spectrum_map"]["k"], "on_axis" => first.(d["spectrum_map"]["amplitude"])), records)
    return save_plot(out, "palaiseau-3d", fig, Dict("runs" => records, "paper" => PAPER, "spectrum_z75" => [Dict(pairs(p)) for p in PAPER_SPECTRUM], "measured" => [Dict(pairs(m)) for m in MEASURED]))
end

if abspath(PROGRAM_FILE) == @__FILE__
    usage = "palaiseau.jl run <2d|3d> <cpu|cuda> [key=value ...] | figure <run dir>... | table <run dir>... | compare <out dir> <run dir>..."
    length(ARGS) >= 2 || error(usage)
    ARGS[1] == "run" && ARGS[2] in ("2d", "3d") && length(ARGS) >= 3 ? run_palaiseau(parse(Int, ARGS[2][1:1]), ARGS[3], ARGS[4:end]) :
    ARGS[1] == "figure" ? println(figure(ARGS[2:end])) :
    ARGS[1] == "table" ? table(ARGS[2:end]) :
    ARGS[1] == "compare" && length(ARGS) >= 3 ? println(compare(ARGS[2], ARGS[3:end])) : error(usage)
end
