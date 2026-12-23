# WP-118: the 3D optima of the beam metric √Q·E/ΔE next to each other, with J's, at several carrier phases.
#
#   julia +1.13 --project=scripts scripts/optim/pulse3d_quality.jl <out dir> <label>=<dir>/<prefix> ...
#       pulse3d_quality.png with its JSON sidecar and compare.md, from the plain runs with spectra
#       <dir>/<prefix>p<k>.json that `pulse3d_opt.jl spectra` writes (prefix `r4-`, `reference-`, ...)

const QUALITY3_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
include(joinpath(@__DIR__, "pulse3d_opt.jl"))
include(joinpath(@__DIR__, "pulse3d_opt_report.jl"))

"The records `<at>p<k>.json` in the order of their carrier phases; `at` is a directory and the file names' prefix."
function quality3_records(at)
    dir, prefix = dirname(at), basename(at)
    files = filter(f -> startswith(f, prefix) && occursin(r"^p\d+\.json$", chopprefix(f, prefix)), readdir(dir))
    isempty(files) && error("no records $(at)p<k>.json")
    recs = sort([JSON.parsefile(joinpath(dir, f)) for f in files]; by = r -> r["phase"])
    length(unique(r["free"] for r in recs)) == 1 || error("the records $(at)p<k>.json are of several shapes")
    return recs
end

"""
    quality3_table(io, sets)

One row per `label => records` of `sets`: the shape, and means over the carrier phases with their
range of the metric S with every counted electron, S of the dopant's electrons alone, J, the charge,
E and ΔE, then S by the published reading ([`pulse3_metric`](@ref)) in √pC, the charge in its peak, the dark charge, and
the fewest effective macro-electrons.
"""
function quality3_table(io, sets)
    println(io, "| point | focus, z12, GDD, TOD | S | S, dopant only | J | E (mₑc²) | ΔE (mₑc²) | S (√pC) | charge in the peak (pC) | dark charge (pC) | fewest macro-electrons |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
    for (label, recs) in sets
        x, m = recs[1]["free"], pulse3_metric.(recs)
        col(k; d = 3) = p3range([r[k] for r in recs]; d)
        println(io, "| ", join([label; join(p3fmt.([x[1], pulse3_z12(x), x[end - 1], x[end]]; d = 3), ", "); col("quality"); col("quality_born"); col("J_trapped"); col("quality_energy"); col("quality_width");
                                p3range([q.S for q in m]; d = 3); p3range([q.charge for q in m]; d = 3); p3range([WEIGHT3_PC * r["dark_weight"] for r in recs]; d = 3); p3fmt(minimum(r["quality_electrons"] for r in recs); d = 3)], " | "), " |")
    end
end

"The figure of the same `sets`: the spectra at the first carrier phase, and S over the carrier phase with every electron and with the dopant's alone."
function quality3_figure(out, sets)
    colors = Makie.wong_colors()
    fig = Figure(; size = (1200, 460))
    a = Axis(fig[1, 1]; xlabel = "kinetic energy (MeV)", ylabel = "dQ/dE (pC/MeV)", yscale = log10, title = "trapped electrons at carrier phase 0 (dashed: the dopant's alone)")
    b = Axis(fig[1, 2]; xlabel = "carrier phase (π)", ylabel = "S = √Q·E/ΔE", yscale = log10, yticks = [0.05, 0.1, 0.2, 0.5, 1, 2], title = "the metric (dashed: the dopant's electrons alone)")
    sidecar = Dict{String,Any}()
    for (i, (label, recs)) in enumerate(sets)
        c, s = colors[mod1(i, length(colors))], recs[1]["spectrum"]
        n, de = max(length(s["born"]), length(s["plasma"])), s["de"] * MC2_MEV
        born = [get(s["born"], j, 0.0) for j in 1:n] .* (WEIGHT3_PC / de)
        all_ = born .+ [get(s["plasma"], j, 0.0) for j in 1:n] .* (WEIGHT3_PC / de)
        E = ((1:n) .- 0.5) .* de
        floor_(q) = max.(q, 1.0e-6)                      # the axis is logarithmic
        lines!(a, E, floor_(all_); color = c, label)
        lines!(a, E, floor_(born); color = c, linestyle = :dash)
        phase, S, S_born = [r["phase"] / π for r in recs], [r["quality"] for r in recs], [r["quality_born"] for r in recs]
        scatterlines!(b, phase, S; color = c, label)
        lines!(b, phase, S_born; color = c, linestyle = :dash)
        sidecar[label] = Dict{String,Any}("free" => recs[1]["free"], "energy_MeV" => collect(E), "dQdE_pC_per_MeV" => all_, "dQdE_dopant_pC_per_MeV" => born, "phase_over_pi" => phase, "S" => S, "S_dopant" => S_born)
    end
    ylims!(a, 1.0e-5, nothing)
    Legend(fig[1, 3], a)
    save_plot(out, "pulse3d_quality", fig, sidecar)
end

function main_quality3(args)
    out, sets = args[1], [(l => quality3_records(at)) for (l, at) in split.(args[2:end], '='; limit = 2)]
    quality3_figure(out, sets)
    open(io -> quality3_table(io, sets), joinpath(out, "compare.md"), "w")
    println("written to $out")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(QUALITY3_ARGS) >= 2 || error("usage: pulse3d_quality.jl <out dir> <label>=<dir>/<prefix> ...")
    main_quality3(QUALITY3_ARGS)
end
