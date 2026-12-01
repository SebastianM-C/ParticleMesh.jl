# Reads PIConGPU openPMD HDF5 output (group- or file-based) and reports non-finite fields and particles.
# usage: julia --project=scripts nan25.jl <simOutput/openPMD dir>
using HDF5

dir = ARGS[1]
const STEPS = length(ARGS) > 1 ? parse.(Int, split(ARGS[2], ",")) : [20, 25]
files = sort(filter(f -> endswith(f, ".h5"), readdir(dir; join = true)))
println("files: ", basename.(files))

attrs(o) = Dict(k => read_attribute(o, k) for k in keys(attributes(o)))

function report_field(name, ds)
    a = read(ds)
    bad = findall(x -> !isfinite(x), a)
    print("  $name: julia size $(size(a)), eltype $(eltype(a)), non-finite $(length(bad))")
    if !isempty(bad)
        ci = Tuple.(bad)
        n = length(size(a))
        rng = [extrema(getindex.(ci, d)) for d in 1:n]
        print(", index ranges (1-based, julia dims) ", rng, ", first ", ci[1:min(5, end)])
        nnan = count(isnan, a); print(", nan $nnan, inf $(length(bad) - nnan)")
    end
    fin = filter(isfinite, a)
    isempty(fin) || print(", max|finite| ", maximum(abs, fin), ", nonzero ", count(!iszero, fin))
    println()
end

function walk_fields(g)
    for rec in keys(g)
        o = g[rec]
        if o isa HDF5.Dataset
            report_field(rec, o)
        else
            haskey(attributes(o), "axisLabels") && println("  $rec axisLabels (C order) = ", read_attribute(o, "axisLabels"))
            for c in keys(o)
                oc = o[c]
                oc isa HDF5.Dataset ? report_field("$rec/$c", oc) : println("  $rec/$c: group")
            end
        end
    end
end

readcomp(g, rec) = g[rec] isa HDF5.Dataset ? Dict("" => read(g[rec])) :
    Dict(c => (g[rec][c] isa HDF5.Dataset ? read(g[rec][c]) : fill(read_attribute(g[rec][c], "value"), 0)) for c in keys(g[rec]))

function walk_particles(g, sp)
    haskey(g, sp) || (println("  no species $sp; have ", keys(g)); return)
    s = g[sp]
    println("  species $sp records: ", keys(s))
    w = haskey(s, "weighting") ? (s["weighting"] isa HDF5.Dataset ? read(s["weighting"]) : nothing) : nothing
    pos = readcomp(s, "position"); off = readcomp(s, "positionOffset"); mom = readcomp(s, "momentum")
    comps = sort(collect(keys(pos)))
    N = length(pos[comps[1]])
    println("  count $N")
    badp = falses(N); badm = falses(N)
    for c in comps
        badp .|= .!isfinite.(pos[c]); badm .|= .!isfinite.(mom[c])
    end
    badw = w === nothing ? falses(N) : .!isfinite.(w)
    println("  non-finite: position $(count(badp)), momentum $(count(badm)), weighting $(count(badw)), any $(count(badp .| badm .| badw))")
    if w !== nothing
        fw = w[isfinite.(w)]
        println("  weighting min $(minimum(fw)), max $(maximum(fw)), zeros $(count(iszero, w)), < 1e-3: $(count(<(1e-3), w)), < 1: $(count(<(1), w)), < 10: $(count(<(10), w))")
    end
    cell(i) = Tuple(off[c][i] + pos[c][i] for c in comps)
    show_p(i) = println("    i=$i cell($(join(comps, ","))) = ", cell(i), " w = ", w === nothing ? "-" : w[i], " p = ", Tuple(mom[c][i] for c in comps))
    bad = findall(badp .| badm .| badw)
    isempty(bad) || println("  first non-finite particles:")
    foreach(show_p, bad[1:min(10, end)])
    if w !== nothing
        small = findall(<(1e-3), w)
        isempty(small) || println("  particles with weighting < 1e-3 (first 10):")
        foreach(show_p, small[1:min(10, end)])
        # smallest weightings
        o = partialsortperm(w, 1:min(5, N))
        println("  the 5 smallest weightings:"); foreach(show_p, o)
    end
end

for f in files
    h5open(f, "r") do h
        println("== file $(basename(f)): root attrs ", filter(p -> p.first in ("basePath", "meshesPath", "particlesPath", "iterationEncoding"), attrs(h)))
        data = h["data"]
        for it in sort(parse.(Int, keys(data)))
            it in STEPS || continue
            g = try data[string(it)] catch e; println("=== step $it: unreadable (", first(split(sprint(showerror, e), "\n")), ")"); continue end
            println("=== step $it")
            haskey(g, "fields") && walk_fields(g["fields"])
            haskey(g, "particles") && walk_particles(g["particles"], "e")
        end
    end
end
