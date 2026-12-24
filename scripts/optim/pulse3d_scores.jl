# WP-128: the same 3D pulse shapes under the ionization rate laws, from the runs of
# `pulse3d_opt.jl score`.
#
#   julia +1.13 --project=scripts scripts/optim/pulse3d_scores.jl <out dir> <score dir> ...
#       scores.md and pulse3d_scores.png with its JSON sidecar, from <score dir>/<law>/<label>-p<k>.json;
#       several directories (shapes run in boxes of different widths) are read as one set, where a
#       shape that ran in several boxes, such as `reference`, has a row for each
#
# The two laws differ by more than a suppression factor: Tong and Lin's is used with the conventions
# its parameters were fitted with (`case_levels` in lib/Wakefields/src/case.jl), so its N⁵⁺ rate
# is above ADK's below |E| = 1.93 mₑcω₀/e, about the pulse's a₀, and below it only at higher fields;
# its N⁶⁺ rate is about 0.6 of ADK's there.

const SCORES_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
include(joinpath(@__DIR__, "pulse3d_quality.jl"))

"The laws' names in the table and the figure."
const LAW_NAMES = Dict("adk" => "ADK", "tong-lin" => "Tong–Lin")

"""
    score_sets(dirs) -> Vector of (; label, rows, records)

The shapes that `pulse3d_opt.jl score` ran into `dirs`, in the order of the directories and their
labels (`reference` first), `rows` the box's cross-section in cells and `records` a dictionary from
the law to its runs in the order of their carrier phases ([`quality3_records`](@ref)). Every law must
have run the same shape, box, resolution and phases, or the difference between two laws would not be
the law's. A label that ran in several boxes stands once per box, as `label (rows)`, and must be the
same shape in each.
"""
function score_sets(dirs)
    sets = @NamedTuple{label::String, rows::Int, records::Dict{String,Vector{Dict{String,Any}}}}[]
    for dir in dirs
        laws = filter(l -> haskey(LAW_NAMES, l) && isdir(joinpath(dir, l)), readdir(dir))
        isempty(laws) && error("$dir has no directory of a rate law")
        labels(l) = unique(m[1] for m in match.(r"^(.*)-p\d+\.json$", readdir(joinpath(dir, l))) if m !== nothing)
        all(l -> sort(labels(l)) == sort(labels(laws[1])), laws) || error("the laws in $dir did not run the same shapes: finish the series")
        for label in sort(labels(laws[1]); by = l -> (l != "reference", l))
            records = Dict(l => Vector{Dict{String,Any}}(quality3_records(joinpath(dir, l, label * "-"))) for l in laws)
            for (l, recs) in records
                all(r -> r["law"] == l, recs) || error("$dir/$l holds records of another law at $label")
                same(r) = [r[k] for k in ("free", "phase", "ppl", "nt", "cells", "wait", "tail", "length_wavelengths", "eltype")]
                same.(recs) == same.(records[laws[1]]) || error("$label was not run alike under the laws $(join(laws, " and ")) in $dir")
            end
            r = records[laws[1]][1]
            rows = r["cells"][2] ÷ r["nt"]
            for s in sets
                s.label == label || continue
                s.rows == rows && error("the shape $label in a box of $rows cells is in more than one directory")
                s.records[first(keys(s.records))][1]["free"] == r["free"] || error("$label names another shape in $dir than in the directories before it")
            end
            push!(sets, (; label, rows, records))
        end
    end
    several(s) = count(q -> q.label == s.label, sets) > 1
    return [merge(s, (; label = several(s) ? "$(s.label) ($(s.rows))" : s.label)) for s in sets]
end

"The charge above u_x = `rise[2]` behind the first bucket, which J and S leave out, the dopant's and the plasma's ([`beam_spectrum`](@ref)'s `dark`), in pC."
charge_behind(r) = WEIGHT3_PC * sum(r["spectrum"]["dark"]; init = 0.0)

"The mean over the phases, and range, of the ratio of `f` between the laws `a` and `b` at the same phase; a dash when `f` is 0 under `b` at one of them."
function law_ratio(f, records, a, b)
    any(iszero ∘ f, records[b]) && return "–"
    return p3range([f(x) / f(y) for (x, y) in zip(records[a], records[b])]; d = 3)
end

"""
    scores_table(io, sets)

One row per shape and law of `sets` ([`score_sets`](@ref)): means over the carrier phases with
their range of J, S (every counted electron, and the dopant's alone), the charge that S counts, with
its weights, and that charge's energy (S's E, weighted by the square of the charge), and the charge
above u_x = 5 behind the first bucket, which neither counts, the dopant's and the plasma's together
and the plasma's alone; then, per shape, Tong and Lin's J, S and dopant charge over ADK's at the same
phase.
"""
function scores_table(io, sets)
    println(io, "| shape | box (cells) | focus, z12, GDD, TOD, rms of the other modes | rate | J | S | S, dopant only | counted charge (pC) | S's E (mₑc²) | charge above u_x = 5 behind the first bucket (pC) | of it the plasma's (pC) |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
    for (; label, rows, records) in sets, law in sort(collect(keys(records)))
        recs = records[law]
        col(f) = p3range(f.(recs); d = 3)
        println(io, "| ", join([label, rows, pulse3_brief(recs[1]["free"]; d = 3), LAW_NAMES[law], col(r -> r["J_trapped"]), col(r -> r["quality"]), col(r -> r["quality_born"]),
                                col(r -> WEIGHT3_PC * r["quality_charge"]), col(r -> r["quality_energy"]), col(charge_behind), col(r -> WEIGHT3_PC * r["dark_weight"])], " | "), " |")
    end
    both = filter(s -> issubset(("adk", "tong-lin"), keys(s.records)), sets)
    isempty(both) && return nothing
    println(io, "\nTong and Lin's rate over ADK's at the same shape and carrier phase, mean and range of the ratio:\n")
    println(io, "| shape | J | S | S, dopant only | dopant's counted charge |\n|---|---|---|---|---|")
    for (; label, records) in both
        println(io, "| ", join([label; [law_ratio(r -> r[k], records, "tong-lin", "adk") for k in ("J_trapped", "quality", "quality_born", "quality_born_charge")]], " | "), " |")
    end
end

"J and S of every shape under each law, the mean over the carrier phases with its range."
function scores_figure(out, sets)
    fig = Figure(; size = (1100, 460))
    sidecar = Dict{String,Any}()
    for (c, (key, name)) in enumerate(("J_trapped" => "J", "quality" => "S = √Q·E/ΔE"))
        ax = Axis(fig[1, c]; ylabel = name, xticks = (1:length(sets), [s.label for s in sets]), xticklabelrotation = π / 6, title = "$name over the carrier phases, by ionization rate")
        for (i, law) in enumerate(("adk", "tong-lin"))
            at = findall(s -> haskey(s.records, law), sets)
            isempty(at) && continue
            v = [Float64[r[key] for r in sets[k].records[law]] for k in at]
            x, mean = at .+ (i - 1.5) * 0.24, sum.(v) ./ length.(v)
            color = Makie.wong_colors()[i]
            rangebars!(ax, x, minimum.(v), maximum.(v); color)
            scatter!(ax, x, mean; color, marker = (:circle, :rect)[i], markersize = 11, label = LAW_NAMES[law])
            for (k, w) in zip(at, v)
                get!(sidecar, sets[k].label, Dict{String,Any}("free" => sets[k].records[law][1]["free"]))["$key $law"] = w
            end
        end
        ylims!(ax, 0, nothing)
        c == 1 && axislegend(ax; position = :lt)
    end
    save_plot(out, "pulse3d_scores", fig, sidecar)
end

function main_scores(args)
    out, sets = args[1], score_sets(args[2:end])
    mkpath(out)
    open(io -> scores_table(io, sets), joinpath(out, "scores.md"), "w")
    scores_figure(out, sets)
    println("written to $out")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(SCORES_ARGS) >= 2 || error("usage: pulse3d_scores.jl <out dir> <score dir> ...")
    main_scores(SCORES_ARGS)
end
