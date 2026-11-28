# The table and the figure of reports/wp-101-ionization-rate-fidelity.md (WP-101): what the K-shell
# rate law and the particles' gather do to the objective J of the trapped-beam case (WP-065) and
# to its gradient, from the runs of gridppc.jl, and how each law's release of N⁵⁺ in a vacuum
# pulse compares with the MCTDHF rates (the numbers of T-1361).
#
#   julia +1.13 --project=scripts scripts/resolution/laws.jl summary <runs dir> <summary.json>
#   julia +1.13 --project=scripts scripts/resolution/laws.jl table <summary.json>
#   julia +1.13 --project=scripts scripts/resolution/laws.jl figures <summary.json> <out dir>
#
# <runs dir> holds `gridppc-gpu/results.tar.gz` (WP-094's run branch runs/gridppc-gpu: the grid
# campaign's ADK runs and the numerics campaign's Tong–Lin and fit-convention runs, all with the
# grid's fields, on an RTX 5090) and `box-wp101-laws/wp101-laws/` (this package's laws campaign:
# the three laws with the compensated gather, on the CPU box), as `scripts/rundata/run-data.sh
# fetch` and `scripts/cpu-box.sh fetch` put them. `summary` keeps of every run J, the born weight
# and the elasticities d ln J/d ln z in the four free parameters, and the release ratios of
# T-1361, in one JSON file that the report commits; `table` and `figures` read only that file, and
# T-1362 holds the report's table to it.

using JSON
using Printf
using Wakefields

include(joinpath(@__DIR__, "..", "..", "lib", "Wakefields", "test", "release.jl"))
using ParticleMeshElectromagnetic: ionization_rate

"The diagonal grids, Δy = 2Δx: (cells per wavelength, ny)."
const LAW_GRIDS = ((16, 1), (32, 2), (48, 3), (64, 4))

"The laws, by gridppc's names, and how the report names them."
const LAW_NAMES = (("adk", "ADK, FBPIC's conventions"), ("tonglin", "Tong–Lin, the fit's conventions"),
                   ("adk_tl", "the fit's tunnelling rate without the factor"))

"The free parameters' positions in a job's x = (duration, waist, focus, delay, density)."
const FREE = (1, 2, 3, 5)

"Where each run is: (law, gather, ppl, ny) => (source, file stem)."
function run_files(runs)
    files = Dict{NTuple{4,Any},String}()
    tgz = joinpath(runs, "gridppc-gpu", "results.tar.gz")
    if isfile(tgz)
        tmp = mktempdir()
        run(`tar -xzf $tgz -C $tmp`)
        for (ppl, ny) in LAW_GRIDS
            files[("adk", "plain", ppl, ny)] = joinpath(tmp, "grid", "grid-r$(ppl)x$(ny)")
            for law in ("tonglin", "adk_tl")
                files[(law, "plain", ppl, ny)] = joinpath(tmp, "numerics", "num-r$(ppl)x$(ny)-$law")
            end
        end
    end
    box = joinpath(runs, "box-wp101-laws", "wp101-laws")
    for (ppl, ny) in LAW_GRIDS, (law, _) in LAW_NAMES
        files[(law, "compensated", ppl, ny)] = joinpath(box, "laws-r$(ppl)x$(ny)-$law-compensated")
    end
    return files
end

"A run's scalars: J and the born weight of the plain run, the elasticities of the dual run, where and how it ran."
function run_record(stem)
    (isfile(stem * ".json") && isfile(stem * "-grad.json")) || return nothing
    p, g = JSON.parsefile(stem * ".json"), JSON.parsefile(stem * "-grad.json")
    x = Float64.(g["x"])
    el = [g["gradient"][k] * x[FREE[k]] / g["J"] for k in eachindex(FREE)]
    return Dict{String,Any}("J" => p["J"], "J_grad_run" => g["J"], "weight_born" => p["weight_born"], "elasticities" => el,
                            "names" => g["gradient_names"], "backend" => p["backend"], "threads" => get(p, "threads", nothing),
                            "law" => p["law"], "gather" => get(p, "gather", "plain"), "T" => p["T"], "seconds" => p["seconds"] + g["seconds"])
end

"""
The release of N⁵⁺ on the axis of the vacuum pulse at a₀ = 1.3:0.1:2.2 by each law over the MCTDHF
reference's, with the reference's piecewise rate (T-1361's numbers from 1.7 on) and with its smooth
one (`<law>_smooth`); and the release of N⁶⁺ → N⁷⁺ by Tong and Lin's level over ADK's
(`n6_tong_lin_over_adk`), which has no reference.
"""
function release_ratios()
    λ = Wakefields.BORN_CASE.laser.wavelength
    R = mctdhf_reference(Wakefields, λ)
    laws = release_laws(Wakefields, λ)
    a0s = collect(1.3:0.1:2.2)
    Pref = [axis_release(R.Wref, a; Ecut = R.E[1]) for a in a0s]
    Psmooth = [axis_release(R.Wsmooth, a; Ecut = R.E[1]) for a in a0s]
    out = Dict{String,Any}("a0" => a0s, "reference" => Pref, "reference_smooth" => Psmooth, "barrier_a0" => R.Ebs)
    for (k, l) in pairs(laws)
        P = [axis_release(e -> ionization_rate(l, e), a; Ecut = R.E[1]) for a in a0s]
        out[string(k)] = P ./ Pref
        out[string(k) * "_smooth"] = P ./ Psmooth
    end
    n6 = (adk = Wakefields.adk_level(Float64, :N, 7; wavelength = λ, cutoff = 1.0e6),
          tong_lin = Wakefields.tong_lin_level(Float64, :N, 7; wavelength = λ, cutoff = 1.0e6))
    out["n6_tong_lin_over_adk"] = [axis_release(e -> ionization_rate(n6.tong_lin, e), a) / axis_release(e -> ionization_rate(n6.adk, e), a) for a in a0s]
    return out
end

function summary(runs, path)
    S = Dict{String,Any}("runs" => Dict{String,Any}(), "release" => release_ratios())
    for ((law, gather, ppl, ny), stem) in run_files(runs)
        r = run_record(stem)
        r === nothing || (S["runs"]["$law/$gather/$ppl"] = r)
    end
    open(io -> JSON.print(io, S, 1), path, "w")
    println("wrote $path: $(length(S["runs"])) runs")
end

fmt(v; d = 4) = v === nothing ? "–" : @sprintf("%.*f", d, v)

"The report's table: J per law and gather at each grid, J over ADK's of the same gather at λ₀/64, and the elasticities at λ₀/64."
function table(S)
    io = IOBuffer()
    println(io, "| law | gather | J at λ₀/16 | λ₀/32 | λ₀/48 | λ₀/64 | over ADK at λ₀/64 | d ln J/d ln z at λ₀/64: duration, waist, focus, density |")
    println(io, "|---|---|---|---|---|---|---|---|")
    R = S["runs"]
    for gather in ("plain", "compensated"), (law, name) in LAW_NAMES
        J = [haskey(R, "$law/$gather/$p") ? R["$law/$gather/$p"]["J"] : nothing for (p, _) in LAW_GRIDS]
        all(isnothing, J) && continue
        ref = get(R, "adk/$gather/64", nothing)
        r64 = get(R, "$law/$gather/64", nothing)
        ratio = ref === nothing || r64 === nothing ? nothing : r64["J"] / ref["J"]
        el = r64 === nothing ? "–" : join((@sprintf("%.2f", e) for e in r64["elasticities"]), ", ")
        println(io, "| $name | $(gather == "plain" ? "grid's fields" : "compensated") | ", join((fmt(j) for j in J), " | "), " | ", fmt(ratio; d = 3), " | ", el, " |")
    end
    return String(take!(io))
end

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = get(ARGS, 1, "")
    if cmd == "summary" && length(ARGS) == 3
        summary(ARGS[2], ARGS[3])
    elseif cmd == "table" && length(ARGS) == 2
        print(table(JSON.parsefile(ARGS[2])))
    elseif cmd == "figures" && length(ARGS) == 3
        include(joinpath(@__DIR__, "laws_figures.jl"))   # CairoMakie, loaded only here
        Base.invokelatest(figures, JSON.parsefile(ARGS[2]), ARGS[3])
    else
        println(stderr, "usage: laws.jl summary <runs dir> <summary.json> | table <summary.json> | figures <summary.json> <out dir>")
        exit(2)
    end
end
