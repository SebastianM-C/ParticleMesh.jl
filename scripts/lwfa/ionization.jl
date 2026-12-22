# The ionization-injection case of WP-064 and WP-065 in ParticleMesh, Smilei and PIConGPU, from one
# case file (WP-081; `scripts/lwfa/cases/ionization-2d.toml`), and its 3D variant (WP-082).
#
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl prepare <case.toml> <tag> [codes …]  # scripts/runs/ion-<tag>/
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl run-pm <dir> [cpu|cuda]             # ParticleMesh into <dir>/summary.json
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl summarize-smilei <dir>              # Smilei's diagnostics into the same format
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl summarize-picongpu <dir>            # PIConGPU's dumps into the same format
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl compare <runs dir> <out dir>        # the comparison, figures and sidecars
#   julia +1.13 --project=scripts scripts/lwfa/ionization.jl table <comparison.json>             # its table for the report (ion_table)
#
# A prepared run has one directory per code, medium and variant: `pm-vacuum`, `pm-plasma`, the
# ParticleMesh runs with the other codes' rate conventions `pm-plasma-rates-smilei` and
# `pm-plasma-rates-picongpu`, and the Monte Carlo codes' plasma runs once per seed
# (`smilei-plasma-s<seed>`, `picongpu-plasma-s<seed>`) next to their vacuum runs.
#
# How the codes are matched (each line a choice; the case file holds the numbers):
#
# - Coordinates. x is the box coordinate of Wakefields' `born-2d.toml`: 0 at the back of
#   ParticleMesh's window at t = 0, which is Smilei's xmin. A lattice node sits at x = m·Δx in
#   every code; ParticleMesh's node i (1-based, interior) after s window shifts is m = i − 1 + s,
#   Smilei's primal index i (from 0) is m = i + x_moved/Δx. PIConGPU's are in the LWFA PIConGPU column's terms
#   with its lab x = 0 on the antenna plane, m_box = m_lab + n_a, n_a the antenna's columns.
# - The laser is the case's `[laser]` on the antenna plane x_a = n_a·Δx, with the
#   envelope along the curved wavefront (`envelope = "wavefront"`, ParticleMesh's WavefrontTime),
#   the pulse Smilei and PIConGPU launch (scripts/lwfa/lwfa.jl's header, "The laser"). Smilei's
#   laser enters at its xmin, two ghost cells behind x = 0, with the envelope's peak there at
#   t = delay − x_a − 2Δx, so that it crosses the antenna plane at t = delay as ParticleMesh's;
#   the launch factor and the narrower waist are lwfa.jl's (`smilei_launch_factor`, T-710).
# - The plasma: cold electrons on a 2 × 2 lattice (Smilei's `regular`), density 0 up to `vacuum`,
#   a sin² ramp, then the plateau; ions immobile and left out (no code solves Poisson's equation
#   here). The dopant: nitrogen loaded as N⁵⁺, density `dopant.density` times the DopantSection's
#   factor along x, on the 2·half_rows rows around the axis, frozen; its K shell ionizes to N⁷⁺.
# - Ionization. The one physics in which the codes are not the same scheme:
#   * ParticleMesh (`FieldIonization`, WP-059): macro-atoms on a 1 × 1 lattice that release the
#     expected fraction of an electron every step, ADK with FBPIC's l* (from the neutral's first
#     ionization energy, Wakefields' `adk_level`), no ionization current, no random numbers.
#   * Smilei v5.1 (`ionization_model = "tunnel"`, `Ionization/IonizationTunnel.cpp`): Monte Carlo
#     per macro-ion and step, ADK with l* = n* − 1 (`beta_tunnel` = 2^{2n*}(2l + 1)/(n*Γ(2n*))·I),
#     several levels in one step by the cumulative probability, and the ionization current.
#   * PIConGPU 0.8.0 (`ADKCircPol`, `particles/ionization/byField/ADK/AlgorithmADK.hpp`): Monte
#     Carlo, probability rate·Δt, at most one level per step, the ADK form of Ammosov et al. with
#     Stirling's approximation of the Γ functions, D = (4eZ³/(E n*⁴))^{n*}; the linear-polarization
#     variant `ADKLinPol` multiplies the instantaneous rate by the cycle-average factor
#     √(3n*³E/(πZ³)), which a resolved laser field must not get, so the deck takes `ADKCircPol`,
#     the instantaneous rate. No ionization current (`None`).
#   All three take the same exponent (field 2(2I)^{3/2}, power 2n* − 1) and differ in the
#   prefactor only (`rate_ratio`); `pm-plasma-rates-<code>` runs ParticleMesh with the other
#   code's prefactor, so that a code's distance splits into its rate convention's share and the
#   rest. The Monte Carlo codes run several seeds; their spread is the comparison's noise.
# - Boundaries. Open in y: ParticleMesh's PML (`pml_cells`), Smilei's Silver–Müller, PIConGPU's
#   PML. Along x the window's back: ParticleMesh's PML, Smilei's Silver–Müller, PIConGPU's
#   absorber (picongpu.jl). Particles are removed at every open face.
# - Numerics. Yee, Esirkepov (ParticleMesh's flux deposition), quadratic shapes, Boris, no
#   filter, Float64; ParticleMesh in Reference mode with the plain gather (Smilei and PIConGPU
#   have no compensated gather).
# - What is compared (`compare`): the pulse in vacuum on the axis (peak envelope, its position,
#   the carrier phase), the wake's E_x on the axis behind the pulse, the dopant's charge states
#   in the window over time, the born electrons' weight, the objectives of WP-064 (born energy
#   with the position weight `fade`) and WP-065 (every electron with u_x weighted by `rise`), and
#   the born electrons' kinetic-energy spectrum.

isdefined(@__MODULE__, :smilei_namelist) || include(joinpath(@__DIR__, "lwfa.jl"))     # once, when the tests have it already
using Wakefields
using Wakefields: parse_case, case_with, ionization_layout as ion_derived, ekin_histogram, spectrum_edges, electron_measures, pm_particles,
                  pm_ion_output
using SpecialFunctions: gamma
using ParticleMeshElectromagnetic: ionization_state, ionization_electrons, ionization_lost, ionization_frame, window_back_band

# --- the case -------------------------------------------------------------------------------------

"The dopant's longitudinal factor of the case at box x: `DopantSection`'s, r(x − start)·(1 − r(x − stop)), r the sin² rise over `ramp`."
function dopant_section_factor(case, x)
    s = case.dopant.section
    s0, s1, r = Float64(s.start), Float64(s.stop), Float64(s.ramp)
    rise(u) = (v = clamp(u / r, 0.0, 1.0); sin(π * v / 2)^2)
    return rise(x - s0) * (1 - rise(x - s1))
end

# --- rate conventions -----------------------------------------------------------------------------

"""
    rate_ratio(convention, energy_eV, charge) -> Float64

The prefactor of a code's ADK rate over Smilei's for one level, at the same field: all three
codes take W = P·(F/E)^{2n* − 1}·exp(−F/(3E)) with F = 2(2I)^{3/2} (atomic units) and differ in P
(header, "Ionization"). Smilei: P = 2^{2n*}(2l + 1)/(n*Γ(2n*))·I, l = 0 for the K shell;
`"pm"`: ParticleMesh's default, C² with FBPIC's l* (`adk_numbers`); `"picongpu"`: PIConGPU's
E·D²/(8πZ) with D = (4eZ³/(E n*⁴))^{n*}, which is P·F^{2n* − 1} = (4eZ³/n*⁴)^{2n*}/(8πZ).
"""
function rate_ratio(convention, energy_eV, charge; ground_eV)
    I = energy_eV / 27.211386245988                       # Hartree
    Z = charge
    n = Z / sqrt(2I)
    smilei = 2^(2n) / (n * gamma(2n)) * I
    convention == "smilei" && return 1.0
    if convention == "pm"
        a = adk_numbers(energy_eV, charge; wavelength = 0.8e-6, ground_eV)
        return a.C2 * I / smilei
    elseif convention == "picongpu"
        F = 2 * (2I)^1.5
        return (4 * exp(1) * Z^3 / n^4)^(2n) / (8π * Z) / F^(2n - 1) / smilei
    end
    error("rate convention $convention: pm, smilei or picongpu")
end

"""
    case_levels(T, case; rates = "pm") -> Tuple of ADKLevel

ParticleMesh's levels of the case's dopant with the rate convention of `rates` (`"pm"`,
`"smilei"` or `"picongpu"`): ParticleMesh's own levels with the prefactor scaled by
`rate_ratio(rates)/rate_ratio("pm")`, the field and the power unchanged.
"""
function case_levels(::Type{T}, case; rates = "pm") where {T}
    D = case.dopant
    el = Symbol(D.element)
    λ = Float64(case.laser.wavelength)
    return Tuple(map(collect(Int, D.levels)) do z
        l = adk_level(Float64, el, z; wavelength = λ, cutoff = Float64(D.cutoff))
        rates == "pm" && return ParticleMeshElectromagnetic.level_as(T, l)
        e, g = ionization_energy(el, z), ionization_energy(el, 1)
        f = rate_ratio(rates, e, z; ground_eV = g) / rate_ratio("pm", e, z; ground_eV = g)
        ADKLevel(T(l.prefactor * f), T(l.field), T(l.power); cutoff = T(l.cutoff))
    end)
end

# --- ParticleMesh ---------------------------------------------------------------------------------

"""
    pm_ion_problem(case; T = Float64, plasma = true, dopant = true, rates = "pm", envelope) -> EMProblem

The case as a ParticleMesh problem in 2D or 3D, Wakefields' `EMProblem` of the case: Wakefields'
`born_problem` written from the case file (T-1120 holds the two to the same numbers), with the laser's envelope from the case
(`envelope` overrides it) and the rate convention `rates` (`case_levels`). `plasma = false` is
the laser in vacuum; `dopant = false` the plasma without the dopant.
"""
pm_ion_problem(case; T = Float64, plasma = true, dopant = true, rates = "pm", envelope = laser_envelope(case)) =
    EMProblem(case; float = T, plasma, dopant, levels = rates == "pm" ? nothing : case_levels(T, case; rates), envelope)

"The case's numerics in ParticleMesh: Reference mode, the PMLs of the case, the plain gather."
pm_ion_numerics(case; mode = Reference()) = EMNumerics(case; mode)

"""
Run the ParticleMesh column of the ionization case in `dir` (its `case.toml` and `kind.txt`:
`vacuum`, `plasma`, `plasma-rates-<code>`, `plasma-nodopant`, `plasma-axis`) into `summary.json`,
on `backend`, in Float64 (`float = Float32` for a 3D run on the GPU).
"""
function run_pm_ion(dir; backend = CPU(), float = Float64)
    case = read_case(joinpath(dir, "case.toml"))
    kind = strip(read(joinpath(dir, "kind.txt"), String))
    plasma = kind != "vacuum"
    fieldof = match(r"^plasma-rates-(smilei|picongpu)-a0$", kind)
    rates = fieldof !== nothing ? String(fieldof.captures[1]) :
            startswith(kind, "plasma-rates-") ? String(kind[(length("plasma-rates-") + 1):end]) : "pm"
    if fieldof !== nothing                         # that code's rate and its launched peak field (the case's [comparison])
        case = case_with(case; a0 = Float64(case.laser.a0) * Float64(getfield(case.comparison, Symbol("$(rates)_field_ratio"))))
    end
    envelope = kind == "plasma-axis" ? AxisTime() : laser_envelope(case)
    prob = pm_ion_problem(case; T = float, plasma, dopant = kind != "plasma-nodopant", rates, envelope)
    st = EMState(prob, pm_ion_numerics(case); record = (), backend)
    p = params(prob)
    initialize!(st, p)
    d = ion_derived(case)
    outs = Any[pm_ion_output(st, case, 0)]
    t0 = time()
    for k in 1:prob.nsteps
        step!(st, p, k)
        if k in d.outputs
            push!(outs, pm_ion_output(st, case, k))
            println("pm $(basename(dir)): step $k of $(prob.nsteps), $(round(time() - t0; digits = 1)) s")
            flush(stdout)
        end
    end
    elapsed = time() - t0
    ionization_frame(st) === nothing || ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot: raise dopant.capacity")
    hw = merge(hardware(backend), Dict{String,Any}("float" => string(float)))
    open(io -> JSON.print(io, merge(Dict{String,Any}("code" => "ParticleMesh", "kind" => kind, "rates" => rates, "outputs" => outs,
                                                     "seconds" => elapsed, "nsteps" => prob.nsteps,
                                                     "spectrum_edges" => spectrum_edges(case)), hw)),
         joinpath(dir, "summary.json"), "w")
    write_manifest(dir; root = REPO, backend, extra = Dict{String,Any}("run_seconds" => elapsed, "float" => string(float)))
    return dir
end

# --- prepare --------------------------------------------------------------------------------------

"The ParticleMesh kinds of a prepared run: the case, the other codes' rate conventions, each with that code's launched peak field, WP-064's pulse, no dopant."
const PM_ION_KINDS = ("vacuum", "plasma", "plasma-rates-smilei", "plasma-rates-picongpu", "plasma-rates-smilei-a0", "plasma-rates-picongpu-a0", "plasma-axis",
                      "plasma-nodopant")

"Whether the case can run `kind`: a run at another code's peak field needs the ratio the vacuum runs measured (the case's [comparison])."
function ion_kind_available(case, kind)
    m = match(r"^plasma-rates-(smilei|picongpu)-a0$", kind)
    return m === nothing || case.comparison !== nothing && haskey(case.comparison, Symbol("$(m.captures[1])_field_ratio"))
end

"""
    prepare_ion(case_path, tag; codes = ("pm", "smilei", "picongpu"), seeds = 1:4, runs) -> root

Write the run directories of the ionization case under scripts/runs/ion-<tag>/ (`runs` in place
of scripts/runs/ writes them elsewhere): ParticleMesh's `PM_ION_KINDS`, and each Monte Carlo
code's vacuum run, plasma run without the dopant and plasma runs for `seeds`.
"""
function prepare_ion(case_path, tag; codes = ("pm", "smilei", "picongpu"), seeds = 1:4, runs = joinpath(REPO, "scripts", "runs"))
    case = read_case(case_path)
    ion_derived(case)
    root = joinpath(runs, "ion-$tag")
    ispath(root) && error("$root exists")
    dirs = String[]
    function make(name, kind, code; seed = 1)
        dir = joinpath(root, name)
        mkpath(dir)
        cp(case_path, joinpath(dir, "case.toml"))
        write(joinpath(dir, "kind.txt"), kind * "\n")
        inputs = ["case.toml", "kind.txt"]
        if code == "smilei"
            write(joinpath(dir, "namelist.py"), smilei_ion_namelist(case; plasma = kind != "vacuum", seed, dopant = kind != "plasma-nodopant"))
            write(joinpath(dir, "run.sh"), SMILEI_ION_RUN_SH)
            chmod(joinpath(dir, "run.sh"), 0o755)
            append!(inputs, ["namelist.py", "run.sh"])
        elseif code == "picongpu"
            append!(inputs, prepare_picongpu_ion(dir, case; kind, seed, tag))
        end
        write_manifest(dir; root = REPO, inputs,
                       extra = Dict{String,Any}("run_id" => "ion-$tag/$name", "code" => Dict("pm" => "ParticleMesh", "smilei" => "Smilei v5.1", "picongpu" => "PIConGPU 0.8.0")[code],
                                                "case" => case.name, "kind" => kind, "seed" => seed, "generator" => "scripts/lwfa/ionization.jl"))
        push!(dirs, dir)
    end
    "pm" in codes && foreach(k -> make("pm-$k", k, "pm"), [k for k in PM_ION_KINDS if ion_kind_available(case, k)])
    for code in ("smilei", "picongpu")
        code in codes || continue
        make("$code-vacuum", "vacuum", code)
        make("$code-plasma-nodopant", "plasma-nodopant", code)
        foreach(s -> make("$code-plasma-s$s", "plasma", code; seed = s), seeds)
    end
    return root
end

# --- compare ----------------------------------------------------------------------------------

"The measures of `compare_ion`'s table, per species group of an output."
const ION_MEASURES = ("weight", "J_born", "J_trapped", "fast_weight", "ux_max")

# mean, sample standard deviation, minimum and maximum of numbers
function ion_stats(v)
    v = Float64.(v)
    n = length(v)
    m = sum(v) / n
    return Dict{String,Any}("mean" => m, "std" => n > 1 ? sqrt(sum(abs2, v .- m) / (n - 1)) : 0.0, "min" => minimum(v), "max" => maximum(v), "n" => n)
end

"The groups of runs under `runs` that `compare_ion` compares: ParticleMesh's kinds one each, a Monte Carlo code's seeds together."
function ion_groups(runs)
    G = Dict{String,Vector{String}}()
    for name in sort(readdir(runs))
        isfile(joinpath(runs, name, "summary.json")) || continue
        key = replace(name, r"-s\d+$" => "")
        push!(get!(G, key, String[]), joinpath(runs, name))
    end
    return G
end

"""
    ion_series(summaries, group, measure) -> (t, mean, min, max)

A measure of the born (`group = "born"`) or plasma electrons against time over the runs of one
group: per output the mean, minimum and maximum over the seeds (one run: all three the same).
"""
function ion_series(S, group, measure)
    outs = [s["outputs"] for s in S]
    n = minimum(length, outs)
    t = Float64[outs[1][k]["t"] for k in 1:n]
    v = [Float64[haskey(o[k], group) ? Float64(o[k][group][measure]) : NaN for o in outs] for k in 1:n]
    return t, [sum(x) / length(x) for x in v], minimum.(v), maximum.(v)
end

"""
    lineout_distance(a, a0, b, b0, region) -> Float64

The relative rms distance of two axis lineouts on the box nodes they share inside `region`
(a range of m): `a[j]` (j from 0) sits on m = j + a0, `b[j]` on m = j + b0; the rms of a − b
over the larger of the two rms values, NaN when they share no node or both vanish there.
"""
function lineout_distance(a, a0, b, b0, region)
    lo = max(a0, b0, first(region))
    hi = min(a0 + length(a) - 1, b0 + length(b) - 1, last(region))
    hi < lo && return NaN
    A = Float64[a[m - a0 + 1] for m in lo:hi]
    B = Float64[b[m - b0 + 1] for m in lo:hi]
    r = max(sqrt(sum(abs2, A) / length(A)), sqrt(sum(abs2, B) / length(B)))
    return r == 0 ? NaN : sqrt(sum(abs2, A .- B) / length(A)) / r
end

"""
    ion_lineout_distances(S, case) -> Dict

The codes' axis lineouts against each other, pair by pair, in vacuum (E_y) and in the plasma
without the dopant (E_y and the wake's E_x), seed 1 of each Monte Carlo code: per output the
`lineout_distance` on ParticleMesh's window less its back PML and as much again, and the largest
over the outputs, E_y's from t = 50 (the pulse has entered), E_x's from the time the pulse's peak
reaches the plasma, delay + vacuum − x_a (before it, E_x is the pulse's small longitudinal field).
"""
function ion_lineout_distances(S, case)
    d = ion_derived(case)
    cut = 2 * pm_ion_numerics(case).back_absorber.cells
    t_wake = Float64(case.laser.delay) + Float64(case.plasma.vacuum) - d.xa
    res = Dict{String,Any}()
    for (medium, kind) in (("vacuum", "vacuum"), ("plasma", "plasma-nodopant"))
        codes = [c for c in ("pm", "smilei", "picongpu") if haskey(S, "$c-$kind")]
        for (i, a) in enumerate(codes), b in codes[(i + 1):end]
            oa, ob = S["$a-$kind"][1]["outputs"], S["$b-$kind"][1]["outputs"]
            # outputs paired by step: a code may lack some (`summarize_picongpu_ion`'s unreadable outputs)
            byb = Dict(Int(o["step"]) => o for o in ob)
            pairs = [(x, byb[Int(x["step"])]) for x in oa if haskey(byb, Int(x["step"]))]
            isempty(pairs) && error("$a-$kind and $b-$kind: no output at a common step")
            for (field, key, m0) in (("Ey", "Ey_axis", "m0"), ("Ex", "Ex_axis", "Ex_m0"))
                (medium == "vacuum" && field == "Ex") && continue
                t, v = Float64[], Float64[]
                for (xa, xb) in pairs
                    tk = Float64(xa["t"])
                    tk < (field == "Ex" ? t_wake : 50.0) && continue
                    s = pm_window_shifts(case, Int(xa["step"]))
                    r = lineout_distance(xa[key], Int(xa[m0]), xb[key], Int(xb[m0]), (s + cut):(s + d.nx - 1))
                    isnan(r) && continue                      # no shared node, or no field on either
                    push!(t, tk)
                    push!(v, r)
                end
                res["$medium $field $a / $b"] = Dict("t" => t, "relrms" => v, "max" => isempty(v) ? nothing : maximum(v))
            end
        end
    end
    res["t_wake"] = t_wake
    return res
end

const ION_TABLE_ROWS = (("pm-plasma", "ParticleMesh"), ("pm-plasma-rates-smilei", "ParticleMesh, Smilei's rate"),
                        ("pm-plasma-rates-smilei-a0", "ParticleMesh, Smilei's rate and peak field"),
                        ("pm-plasma-rates-picongpu", "ParticleMesh, PIConGPU's rate"),
                        ("pm-plasma-rates-picongpu-a0", "ParticleMesh, PIConGPU's rate and peak field"), ("pm-plasma-axis", "ParticleMesh, WP-064's pulse"),
                        ("smilei-plasma", "Smilei"), ("picongpu-plasma", "PIConGPU"))

"""
    ion_table(comparison) -> String

The comparison's final results as Markdown: per run (a Monte Carlo code's seeds as mean ± sample
standard deviation) the born electrons' weight, J_born and J_trapped at the read-out, N⁶⁺ at its
peak and J_born over each Monte Carlo code's mean; then the largest lineout distances by pair.
"""
function ion_table(c)
    F = c["final"]
    t = round(F["pm-plasma"]["t"]; digits = 1)
    mcs = [k for k in ("smilei-plasma", "picongpu-plasma") if haskey(F, k)]
    fmt(x) = string(round(x; sigdigits = 3))
    cell(st, scale) = st["n"] > 1 ? "$(fmt(st["mean"] * scale)) ± $(fmt(st["std"] * scale))" : fmt(st["mean"] * scale)
    io = IOBuffer()
    head = ["born weight (10⁻³)", "J_born (10⁻²)", "J_trapped (10⁻²)", "N⁶⁺ at its peak (10⁻³)"]
    append!(head, ["J_born / $(Dict("smilei-plasma" => "Smilei", "picongpu-plasma" => "PIConGPU")[k])" for k in mcs])
    println(io, "| at t = $t | ", join(head, " | "), " |")
    println(io, "|---|", repeat("---|", length(head)))
    for (k, label) in ION_TABLE_ROWS
        haskey(F, k) || continue
        e = F[k]
        n = length(e["runs"])
        row = [cell(e["born"]["weight"], 1e3), cell(e["born"]["J_born"], 1e2), cell(e["born"]["J_trapped"], 1e2),
               cell(e["charge_states"]["populations"][2], 1e3)]
        append!(row, [fmt(e["born"]["J_born"]["mean"] / F[r]["born"]["J_born"]["mean"]) for r in mcs])
        println(io, "| ", label, n > 1 ? " ($n seeds)" : "", " | ", join(row, " | "), " |")
    end
    L = get(c, "lineouts", Dict())
    if !isempty(L)
        names = Dict("pm" => "ParticleMesh", "smilei" => "Smilei", "picongpu" => "PIConGPU")
        pairs = unique([join(split(k)[3:end], " ") for k in keys(L) if k != "t_wake"])
        order = ["pm / smilei", "pm / picongpu", "smilei / picongpu"]
        pairs = [p for p in order if p in pairs]
        println(io)
        println(io, "| largest relative rms distance on the axis (%) | ", join([join(map(x -> names[x], split(p, " / ")), "–") for p in pairs], " | "), " |")
        println(io, "|---|", repeat("---|", length(pairs)))
        for (label, key) in (("vacuum, E_y", "vacuum Ey"), ("plasma without the dopant, E_y", "plasma Ey"), ("plasma without the dopant, wake E_x from t = $(round(Int, L["t_wake"]))", "plasma Ex"))
            println(io, "| ", label, " | ", join([haskey(L, "$key $p") && L["$key $p"]["max"] !== nothing ? fmt(100 * L["$key $p"]["max"]) : "–" for p in pairs], " | "), " |")
        end
    end
    return String(take!(io))
end

"""
    compare_ion(runs, out) -> Dict

Compare the summaries under `runs` (`prepare_ion`'s directories) and write `comparison.json`,
the figures with their sidecars, and a manifest into `out`. `final` holds, per group of runs
(ParticleMesh's kinds, each Monte Carlo code's seeds together), the measures of the born and the
plasma electrons at the read-out and the dopant's charge states at the output where N⁶⁺ peaks;
`ratios` the born measures of each ParticleMesh run over each Monte Carlo code's seed mean, with
the seeds' relative standard deviation next to them; `laser` the largest |E_y| in the window per
output and group; `lineouts` the codes' axis lineouts against each other (`ion_lineout_distances`);
`seconds` the runtimes as the summaries have them.
"""
function compare_ion(runs, out)
    mkpath(out)
    G = ion_groups(runs)
    S = Dict(k => [JSON.parsefile(joinpath(d, "summary.json")) for d in v] for (k, v) in G)
    case = read_case(joinpath(first(G[first(sort(collect(keys(G))))]), "case.toml"))
    d = ion_derived(case)
    final = Dict{String,Any}()
    for (k, ss) in S
        e = Dict{String,Any}("runs" => [basename(x) for x in G[k]], "t" => last(ss[1]["outputs"])["t"])
        for group in ("born", "plasma")
            haskey(last(ss[1]["outputs"]), group) || continue
            e[group] = Dict(m => ion_stats([Float64(last(s["outputs"])[group][m]) for s in ss]) for m in ION_MEASURES)
        end
        if haskey(last(ss[1]["outputs"]), "charge_states")
            # the output where N⁶⁺ peaks in the first run: the dopant is in the window and half ionized
            o1 = ss[1]["outputs"]
            kpk = argmax([Float64(o["charge_states"][2]) for o in o1])
            cs = [Float64.(s["outputs"][kpk]["charge_states"]) for s in ss]
            e["charge_states"] = Dict("t" => o1[kpk]["t"], "names" => [5, 6, 7],
                                      "populations" => [ion_stats([c[i] for c in cs]) for i in 1:3])
        end
        final[k] = e
    end
    ratios = Dict{String,Any}()
    mc = [k for k in keys(final) if !startswith(k, "pm-") && haskey(final[k], "born")]
    for k in keys(final), ref in mc
        startswith(k, "pm-") && haskey(final[k], "born") || continue
        q(a, b) = b == 0 ? nothing : a / b               # nothing when the reference has no born electrons
        ratios["$k / $ref"] = Dict(m => Dict("ratio" => q(final[k]["born"][m]["mean"], final[ref]["born"][m]["mean"]),
                                             "ref_rel_std" => q(final[ref]["born"][m]["std"], final[ref]["born"][m]["mean"]),
                                             "ref_seeds" => final[ref]["born"][m]["n"])
                                   for m in ("weight", "J_born", "J_trapped"))
    end
    laser = Dict(k => Dict("t" => Float64[o["t"] for o in ss[1]["outputs"]],
                           "Ey_absmax" => [ion_stats([Float64(s["outputs"][i]["Ey_absmax"]) for s in ss])["mean"] for i in eachindex(ss[1]["outputs"])])
                 for (k, ss) in S)
    result = Dict{String,Any}("case" => case.name, "dx" => d.dx, "dt" => d.dt, "steps" => d.steps, "groups" => Dict(k => basename.(v) for (k, v) in G),
                              "final" => final, "ratios" => ratios, "laser" => laser, "lineouts" => ion_lineout_distances(S, case),
                              "seconds" => Dict(basename(x) => get(JSON.parsefile(joinpath(x, "summary.json")), "seconds", nothing) for v in values(G) for x in v))
    open(io -> JSON.print(io, result, 2), joinpath(out, "comparison.json"), "w")
    plot_ion_objectives(out, S; N = d.N)
    plot_ion_charge_states(out, S; N = d.N)
    plot_ion_spectra(out, S; N = d.N)
    plot_ion_phase_space(out, S)
    plot_ion_wake(out, S, d)
    write_manifest(out; root = REPO,
                   extra = Dict{String,Any}("runs" => relpath(abspath(runs), REPO), "case" => case.name,
                                            "summaries" => Dict(basename(x) => "sha256:" * RunManifests.file_hash(joinpath(x, "summary.json")) for v in values(G) for x in v)))
    return result
end

const ION_COLORS = Dict("pm-plasma" => "#1f77b4", "pm-plasma-rates-smilei" => "#9467bd", "pm-plasma-rates-picongpu" => "#17becf",
                        "pm-plasma-rates-picongpu-a0" => "#bcbd22", "pm-plasma-rates-smilei-a0" => "#e377c2",
                        "pm-plasma-axis" => "#7f7f7f", "smilei-plasma" => "#d62728", "picongpu-plasma" => "#2ca02c")
const ION_LABELS = Dict("pm-plasma" => "ParticleMesh", "pm-plasma-rates-smilei" => "ParticleMesh, Smilei's rate",
                        "pm-plasma-rates-picongpu" => "ParticleMesh, PIConGPU's rate", "pm-plasma-axis" => "ParticleMesh, WP-064's pulse",
                        "pm-plasma-rates-picongpu-a0" => "ParticleMesh, PIConGPU's rate and peak field",
                        "pm-plasma-rates-smilei-a0" => "ParticleMesh, Smilei's rate and peak field",
                        "smilei-plasma" => "Smilei (seeds)", "picongpu-plasma" => "PIConGPU (seeds)")
ion_dopant_groups(S) = [k for k in ("pm-plasma", "pm-plasma-rates-smilei", "pm-plasma-rates-smilei-a0", "pm-plasma-rates-picongpu",
                                    "pm-plasma-rates-picongpu-a0", "pm-plasma-axis",
                                    "smilei-plasma", "picongpu-plasma") if haskey(S, k)]

"The measure a weight is counted in: an area in 2D (per unit depth), a volume in 3D."
ion_measure_unit(N) = N == 2 ? "(c/ω₀)²" : "(c/ω₀)³"

# The born electrons' weight and the two objectives against time; a Monte Carlo code's band spans its seeds.
function plot_ion_objectives(out, S; N = 2)
    fig = Figure(size = (1500, 420))
    side = Dict{String,Any}()
    for (col, (m, lab)) in enumerate((("weight", "born electrons (n_c $(ion_measure_unit(N)))"), ("J_born", "J_born, WP-064 (mₑc² n_c $(ion_measure_unit(N)))"),
                                      ("J_trapped", "J_trapped, WP-065 (mₑc² n_c $(ion_measure_unit(N)))")))
        ax = Axis(fig[1, col]; xlabel = "t (1/ω₀)", ylabel = lab)
        for k in ion_dopant_groups(S)
            t, mean, lo, hi = ion_series(S[k], "born", m)
            length(S[k]) > 1 && band!(ax, t, lo, hi; color = (ION_COLORS[k], 0.25))
            lines!(ax, t, mean; color = ION_COLORS[k], label = ION_LABELS[k], linestyle = startswith(k, "pm-") ? :solid : :dash)
            side["$(m)_$k"] = Dict("t" => t, "mean" => mean, "min" => lo, "max" => hi)
        end
        col == 1 && axislegend(ax; position = :lt, labelsize = 11)
    end
    save_plot(out, "born_objectives", fig, side)
end

function plot_ion_charge_states(out, S; N = 2)
    fig = Figure(size = (1000, 420))
    side = Dict{String,Any}()
    for (col, (i, lab)) in enumerate(((2, "N⁶⁺ in the window"), (3, "N⁷⁺ in the window")))
        ax = Axis(fig[1, col]; xlabel = "t (1/ω₀)", ylabel = "$lab (n_c $(ion_measure_unit(N)))")
        for k in ion_dopant_groups(S)
            outs = [s["outputs"] for s in S[k]]
            t = Float64[o["t"] for o in outs[1]]
            v = [sum(Float64(o[j]["charge_states"][i]) for o in outs) / length(outs) for j in eachindex(t)]
            scatterlines!(ax, t, v; color = ION_COLORS[k], label = ION_LABELS[k], markersize = 6)
            side["$(i + 4)_$k"] = Dict("t" => t, "mean" => v)
        end
        col == 1 && axislegend(ax; position = :lt, labelsize = 11)
    end
    save_plot(out, "charge_states", fig, side)
end

function plot_ion_spectra(out, S; N = 2)
    k0 = first(ion_dopant_groups(S))
    edges = Float64.(S[k0][1]["spectrum_edges"])
    mids = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
    fig = Figure(size = (900, 420))
    ax = Axis(fig[1, 1]; xlabel = "E_kin (mₑc²)", ylabel = "born electrons per bin (n_c $(ion_measure_unit(N)))",
              title = "born electrons ahead of the fade at the read-out (bins of $(round(edges[2] - edges[1]; digits = 3)) mₑc²)")
    side = Dict{String,Any}("ekin" => mids)
    for k in ion_dopant_groups(S)
        h = sum(Float64.(last(s["outputs"])["born"]["spectrum"]) for s in S[k]) ./ length(S[k])
        stairs!(ax, edges, vcat(h, h[end]); step = :post, color = ION_COLORS[k], label = ION_LABELS[k])
        side[k] = h
    end
    axislegend(ax; position = :lt, labelsize = 11)
    save_plot(out, "born_spectrum", fig, side)
end

# The born electrons of the first run of each group at the read-out: window x against u_x.
function plot_ion_phase_space(out, S)
    ks = [k for k in ion_dopant_groups(S) if haskey(last(S[k][1]["outputs"]), "born_particles") &&
                                             any(>(0), Float64.(last(S[k][1]["outputs"])["born_particles"]["w"]))]
    isempty(ks) && return nothing                           # no run kept a born electron
    fig = Figure(size = (450 * length(ks), 400))
    side = Dict{String,Any}()
    for (col, k) in enumerate(ks)
        p = last(S[k][1]["outputs"])["born_particles"]
        x, ux, w = Float64.(p["x"]), Float64.(p["ux"]), Float64.(p["w"])
        ax = Axis(fig[1, col]; xlabel = "window x (c/ω₀)", ylabel = "u_x", title = ION_LABELS[k])
        keep = w .> 0
        scatter!(ax, x[keep], ux[keep]; markersize = 2, color = (ION_COLORS[k], 0.5))
        side[k] = Dict("particles" => count(keep), "x_range" => isempty(x) ? nothing : extrema(x), "ux_range" => isempty(ux) ? nothing : extrema(ux))
    end
    save_plot(out, "born_phase_space", fig, side)
end

# E_x on the axis against box x at three outputs, every code's run without the dopant (one seed: the plasma's load is not random).
function plot_ion_wake(out, S, d)
    ks = [k for k in ("pm-plasma-nodopant", "smilei-plasma-nodopant", "picongpu-plasma-nodopant") if haskey(S, k)]
    isempty(ks) && return
    n = length(S[ks[1]][1]["outputs"])
    picks = unique(clamp.((n - 4, n - 2, n), 1, n))
    fig = Figure(size = (1100, 280 * length(picks)))
    side = Dict{String,Any}()
    col = Dict("pm-plasma-nodopant" => "#1f77b4", "smilei-plasma-nodopant" => "#d62728", "picongpu-plasma-nodopant" => "#2ca02c")
    for (row, j) in enumerate(picks)
        ax = Axis(fig[row, 1]; xlabel = "x (c/ω₀), box", ylabel = "E_x on the axis", title = "t = $(round(S[ks[1]][1]["outputs"][j]["t"]; digits = 1))")
        for k in ks
            o = S[k][1]["outputs"][j]
            ex = Float64.(o["Ex_axis"])
            x = ((0:(length(ex) - 1)) .+ Int(o["Ex_m0"]) .- 0.5) .* d.dx
            lines!(ax, x, ex; color = col[k], label = Dict("pm" => "ParticleMesh", "smilei" => "Smilei", "picongpu" => "PIConGPU")[split(k, "-")[1]])
            side["$(k)_t$(o["step"])"] = Dict("x0" => first(x), "dx" => d.dx, "Ex" => ex)
        end
        row == 1 && axislegend(ax; position = :lb)
    end
    save_plot(out, "wake_axis", fig, side)
end

# --- command line ---------------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = get(ARGS, 1, "")
    if cmd == "prepare"
        codes = Tuple(w for w in ARGS[4:end] if w in ("pm", "smilei", "picongpu"))
        println(prepare_ion(ARGS[2], ARGS[3]; codes = isempty(codes) ? ("pm", "smilei", "picongpu") : codes))
    elseif cmd == "run-pm"
        be = backend_named(get(ARGS, 3, "cpu"))
        float = get(ARGS, 4, "Float64") == "Float32" ? Float32 : Float64
        run_pm_ion(ARGS[2]; backend = be, float)
    elseif cmd == "summarize-smilei"
        summarize_smilei_ion(ARGS[2])
    elseif cmd == "summarize-picongpu"
        summarize_picongpu_ion(ARGS[2])
    elseif cmd == "compare"
        compare_ion(ARGS[2], ARGS[3])
    elseif cmd == "table"
        print(ion_table(JSON.parsefile(ARGS[2])))
    else
        error("usage: ionization.jl prepare <case> <tag> [pm|smilei|picongpu …] | run-pm <dir> [cpu|cuda] [Float64|Float32] | summarize-smilei <dir> | summarize-picongpu <dir> | compare <runs> <out> | table <comparison.json>")
    end
end
