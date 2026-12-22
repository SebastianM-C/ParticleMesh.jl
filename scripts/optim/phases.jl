# Series of plain runs of one case at several carrier phases (WP-087): the phases, and the checks that
# a directory's records are one finished series before their mean is printed. Included by
# pulse2d_frames.jl and pulse3d_opt.jl.

"""
    ablation_phases(n) -> Vector

`n` carrier phases evenly over half a cycle, the optimization's 0 first. The next half cycle flips
the field, which for a wavefront even across the polarization axis only mirrors the run.
"""
ablation_phases(n) = [π * k / n for k in 0:(n - 1)]

"""
    phase_count(recs, key) -> n

The number of carrier phases the records `recs` cover, after checking that every point `key(r)` has
one record at each of the phases kπ/n ([`ablation_phases`](@ref)): a mean over an unfinished
series, or over a mixture of two, would be over other phases than its table says.
"""
function phase_count(recs, key)
    isempty(recs) && error("no runs to average over the carrier phase")
    points = Dict{Any,Vector{Float64}}()
    for r in recs
        push!(get!(points, key(r), Float64[]), r["phase"])
    end
    n = maximum(length, values(points))
    for (k, phases) in points
        length(phases) == n && isapprox(sort(phases), ablation_phases(n); atol = 1e-6) ||
            error("$k has runs at the carrier phases $(sort(phases)), not at the $n phases kπ/$n: finish the series, or take a directory with one series only")
    end
    return n
end

"""
    refuse_records(d; but = ())

Errors when the directory `d` holds JSON records other than the file names `but`: a run that
overwrites only some of them would leave the rest under a manifest that states its own parameters.
"""
function refuse_records(d; but = ())
    isdir(d) || return nothing
    old = filter(f -> endswith(f, ".json") && !(f in but), readdir(d))
    isempty(old) || error("$d holds runs already ($(first(old))): take another directory")
    return nothing
end
