# The deposition study's claims as ratios of benchmark rows, from the run directories of
# bench2d.jl and bench3d.jl (reports/wp-096-deposition-study.md pastes its output):
#
#   julia +1.13 --project=scripts scripts/deposition/summary.jl [--detail[=<id>,...]] <run directory>...
#
# A claim is a ratio a/b of two rows of one run: the time of row `a` over the time of row `b`, on
# the same state, element type and device, so a ratio above 1 means b is faster. A row name that
# starts with "min:" is the least of the rows of that run whose names start with the rest (or with
# one of its parts between "|"). Only rows of the same run are divided, never rows of two runs.
# The compact table lists the claims, then gives per claim, day of the runs (from the run
# directory's name), device and kind of element type (floats or duals) the range of the ratio over
# the runs' cases (sizes, grids, element types); `--detail` prints every ratio with its run and
# case instead, and `--detail=R,K` those of claims R and K.
using JSON

"""
The claims: an id, what it says, the element types it is about (`nothing`: every one), the
dimension, and the rows `a` and `b` whose ratio a/b measures it.
"""
const CLAIMS = [
    (id = "T2", what = "2D tiles against the engine's patch (above 1: the patch is faster)", types = nothing, dim = 2,
     a = "min:tiles S = ", b = "engine: patch + reduce"),
    (id = "T2b", what = "2D: the least of the tiles, coloured or not, against the least of the patches, the engine's and the prototypes'", types = nothing, dim = 2,
     a = "min:tiles S = |coloured tiles", b = "min:patch|engine: patch + reduce"),
    (id = "C2", what = "2D duals: the engine's patch against one component per launch", types = ("Dual{Float32,2}", "Dual{Float64,2}"), dim = 2,
     a = "engine: patch + reduce", b = "patch, one component per launch"),
    (id = "C2b", what = "2D duals, nearest-node bins: factored stencil, all components, against one component per launch",
     types = ("Dual{Float32,2}", "Dual{Float64,2}"), dim = 2,
     a = "patch, nearest-node binning, factored stencil", b = "patch, nearest-node binning, one component per launch"),
    (id = "C2e", what = "2D, the engine as it is: one component per launch against all three in one", types = nothing, dim = 2,
     a = "engine: patch + reduce, 1 per launch", b = "engine: patch + reduce"),
    (id = "A3", what = "3D prototype: 4-wide atomics on sorted particles against the register patch by nearest-node bins",
     types = ("Float32", "Float64"), dim = 3,
     a = "atomics 4 × 4 × 4, sorted particles", b = "patch in registers, nearest-node binning, 4 × 5 × 5 per component"),
    (id = "A3r", what = "3D prototype: the same atomics on particles in random order against the same patch", types = ("Float32", "Float64"), dim = 3,
     a = "atomics 4 × 4 × 4, shuffled particles", b = "patch in registers, nearest-node binning, 4 × 5 × 5 per component"),
    (id = "A3e", what = "3D engine: Fast() on sorted particles against Reference() by node bins", types = ("Float32", "Float64"), dim = 3,
     a = "engine Fast, sorted particles", b = "engine Reference, by node bins, default planes per launch"),
    (id = "A3er", what = "3D engine: Fast() on particles in random order against Reference() by node bins", types = ("Float32", "Float64"), dim = 3,
     a = "engine Fast, shuffled particles", b = "engine Reference, by node bins, default planes per launch"),
    (id = "P3", what = "3D duals: all planes in one launch against two planes per launch (prototype)", types = ("Dual{Float32,3}",), dim = 3,
     a = "patch in registers, nearest-node binning, straight-line stencil, all planes per launch",
     b = "patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch"),
    (id = "P3t", what = "3D duals: the least of the tiles against two planes per launch (prototype)", types = ("Dual{Float32,3}",), dim = 3,
     a = "min:tiles S = ", b = "patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch"),
    (id = "P3f", what = "3D floats: two planes per launch against all planes in one (prototype)", types = ("Float32", "Float64"), dim = 3,
     a = "patch in registers, nearest-node binning, straight-line stencil, 2 planes per launch",
     b = "patch in registers, nearest-node binning, straight-line stencil, all planes per launch"),
    (id = "P3e", what = "3D engine by node bins: one plane per launch against the default", types = nothing, dim = 3,
     a = "engine Reference, by node bins, 1 planes per launch", b = "engine Reference, by node bins, default planes per launch"),
    (id = "P3e2", what = "3D engine by node bins: two planes per launch against the default", types = nothing, dim = 3,
     a = "engine Reference, by node bins, 2 planes per launch", b = "engine Reference, by node bins, default planes per launch"),
    (id = "B3e", what = "3D engine: Reference() by cells against by node bins", types = nothing, dim = 3,
     a = "engine Reference, by cells, default planes per launch", b = "engine Reference, by node bins, default planes per launch"),
    (id = "R", what = "the keys' merge sort against their radix sort (above 1: radix is faster)", types = nothing, dim = nothing,
     a = "engine sort: keys, sort! (merge sort) and decode alone", b = "engine sort: keys, sort! (radix sort) and decode alone"),
    (id = "K", what = "sortperm! of the keys against the faster sort! of them", types = nothing, dim = nothing,
     a = "engine sort: keys and sortperm! alone", b = "min:engine sort: keys, sort! ("),
]

function row_time(ms, name)
    if startswith(name, "min:")
        prefixes = split(name[5:end], '|')
        ts = [v for (k, v) in ms if any(p -> startswith(k, p), prefixes)]
        return isempty(ts) ? nothing : minimum(ts)
    end
    return get(ms, name, nothing)
end

"The runs of a run directory: one entry per `bench2d.json` or `bench3d.json` in it, with the device it ran on and its rows."
function load_runs(dir)
    files = filter(p -> occursin(r"^bench[23]d\.json$", basename(p)), readdir(dir; join = true))
    isempty(files) && error("summary.jl: no bench2d.json or bench3d.json in $dir")
    return map(files) do f
        j = JSON.parsefile(f)
        device = j["gpu"] === nothing ? "$(j["cpu"]), $(j["threads"]) threads" : j["gpu"]
        dim = basename(f) == "bench2d.json" ? 2 : 3
        (; run = basename(normpath(dir)) * (length(files) > 1 ? "/$(basename(f))" : ""), device, dim, rows = j["rows"])
    end
end

case_of(r, dim) = dim == 2 ? "size $(r["size"])" : join(r["cells"], "×") * ", $(r["ppc"]) per cell"

"Every ratio the runs give: claim id, device, run, case, element type, a, b, a/b."
function ratios(runs)
    out = NamedTuple[]
    for c in CLAIMS, run in runs
        c.dim === nothing || c.dim == run.dim || continue
        for r in run.rows
            c.types === nothing || r["T"] in c.types || continue
            a, b = row_time(r["ms"], c.a), row_time(r["ms"], c.b)
            (a === nothing || b === nothing) && continue
            push!(out, (id = c.id, device = run.device, run = run.run, case = case_of(r, run.dim), T = r["T"], a, b, ratio = a / b))
        end
    end
    return out
end

fmt(x) = x >= 100 ? string(round(Int, x)) : x >= 10 ? string(round(x; digits = 1)) : string(round(x; digits = 2))

"The day a run directory was made, from its name (`...-20261128T164306`), or \"undated\" if the name has none."
run_date(run) = (m = match(r"(\d{4})(\d{2})(\d{2})T\d{6}", run); m === nothing ? "undated" : join(m.captures, "-"))

function compact(rs)
    io = IOBuffer()
    for c in CLAIMS
        any(r -> r.id == c.id, rs) && println(io, "- $(c.id): $(c.what)")
    end
    println(io)
    println(io, "| Claim | Date | Device | Kind | Ratio a/b | Cases | Runs |")
    println(io, "|---|---|---|---|---|---|---|")
    days = sort(unique(run_date(r.run) for r in rs))
    for c in CLAIMS, day in days, device in unique(r.device for r in rs), duals in (false, true)
        sel = filter(r -> r.id == c.id && run_date(r.run) == day && r.device == device && startswith(r.T, "Dual") == duals, rs)
        isempty(sel) && continue
        lo, hi = extrema(r.ratio for r in sel)
        range = lo == hi ? fmt(lo) : "$(fmt(lo)) to $(fmt(hi))"
        cases = join(unique(r.case for r in sel), ", ") * "; " * join(unique(r.T for r in sel), ", ")
        println(io, "| $(c.id) | $day | $device | $(duals ? "duals" : "floats") | $range | $cases | $(length(unique(r.run for r in sel))) |")
    end
    return String(take!(io))
end

function detail(rs)
    io = IOBuffer()
    println(io, "| Claim | Device | Run | Case | Type | a (ms) | b (ms) | a/b |")
    println(io, "|---|---|---|---|---|---|---|---|")
    for r in rs
        println(io, "| $(r.id) | $(r.device) | $(r.run) | $(r.case) | `$(r.T)` | $(fmt(r.a)) | $(fmt(r.b)) | $(fmt(r.ratio)) |")
    end
    return String(take!(io))
end

function main(args)
    opts = filter(startswith("--detail"), args)
    dirs = filter(!startswith("--detail"), args)
    isempty(dirs) && error("summary.jl: name the run directories of bench2d.jl or bench3d.jl")
    runs = reduce(vcat, map(load_runs, dirs))
    rs = ratios(runs)
    if isempty(opts)
        print(compact(rs))
    else
        ids = occursin('=', only(opts)) ? split(split(only(opts), '=')[2], ',') : nothing
        print(detail(ids === nothing ? rs : filter(r -> r.id in ids, rs)))
    end
    return rs
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
