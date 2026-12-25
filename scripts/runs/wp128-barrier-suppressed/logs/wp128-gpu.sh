#!/bin/bash
# Version 4: S's derivatives against its values, and searches by values; continues a work dir of versions 1 to 3.
# WP-128 on one rented NVIDIA card: 3D pulse shapes under ADK's and Tong and Lin's ionization rates.
# Self-contained; run as root on a fresh Ubuntu with an NVIDIA driver:
#
#   BUDGET_MIN=30 bash wp128-gpu.sh [work dir, default /root/wp128]
#
# Run it again with the same work dir to continue: every finished run and package is kept. It stops by itself between two
# runs (each under a minute) when BUDGET_MIN minutes have passed since this call began, or when the file <work dir>/stop appears,
# and a hard limit ends it 6 minutes after the budget. No time in it is a result, but it keeps the card busy, so do not
# run a timing next to it. It needs the network for the public repository and Julia packages, and uploads nothing.
# Results: <work dir>/results (JSON records, manifests, run.log, steps.txt; a few tens of MB). GPU memory: below 24 GB expected.
# The last line, whatever happens, starts with "# wp128-gpu finished:" and says "all steps done" or "NOT complete".
set -u
W=${1:-/root/wp128}
COMMIT=5865b665a37f6e1ff20b27c342334d0510350163   # main
export BUDGET_MIN=${BUDGET_MIN:-30} DEVICE=${DEVICE:-cuda}   # cpu and DRY=1 only to try this script without a card
export W R=$W/results T0=$(date +%s)
mkdir -p "$R"
rm -f "$W/stop"
exec > >(tee -a "$R/run.log") 2>&1
STATE="NOT complete"
trap 'echo "# wp128-gpu finished: $STATE, $((($(date +%s) - T0) / 60)) min in this call, results in $R"; sleep 1' EXIT
echo "== call at $(date -u +%FT%TZ), budget $BUDGET_MIN min"
unset LD_LIBRARY_PATH
export DEBIAN_FRONTEND=noninteractive PATH=$HOME/.juliaup/bin:$PATH
export JULIA_PKG_PRECOMPILE_AUTO=0                # precompile what the drivers load, in parallel, and not every package of scripts/
CORES=$(nproc)
export JULIA_NUM_PRECOMPILE_TASKS=$((CORES < 16 ? CORES : 16))
left() { echo $((BUDGET_MIN * 60 + 360 - ($(date +%s) - T0))); }   # seconds to the hard limit

{ grep -m1 "model name" /proc/cpuinfo; echo "$CORES cores"; free -g | sed -n 2p
  [ "$DEVICE" = cuda ] && nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit --format=csv; } | tee "$R/machine.txt"

command -v git > /dev/null && command -v curl > /dev/null || { apt-get update -q && apt-get install -yq git curl ca-certificates; } || exit 1
command -v juliaup > /dev/null || curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 || exit 1
juliaup add 1.13 2> /dev/null || true             # an error if the channel is there already
if [ ! -f "$W/pm/.git/checked-out" ]; then        # one commit of the public repository without its reports (200 MB)
    rm -rf "$W/pm"
    git init -q "$W/pm" && git -C "$W/pm" remote add origin https://github.com/SebastianM-C/ParticleMesh.jl &&
        git -C "$W/pm" sparse-checkout set --no-cone '/*' '!/reports/' && git -C "$W/pm" fetch -q --depth 1 --filter=blob:none origin "$COMMIT" &&
        git -C "$W/pm" -c advice.detachedHead=false checkout -q FETCH_HEAD && touch "$W/pm/.git/checked-out" || exit 1
fi
git -C "$W/pm" log -1 --format='%H %s'
cd "$W/pm" || exit 1
timeout -k 20 "$(left)" julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate()
    Pkg.precompile(["CairoMakie", "ParticleMesh", "ParticleMeshElectromagnetic", "Wakefields", "CaseOptimization", "RunManifests", "KernelAbstractions", "ForwardDiff", "CUDACore", "JSON"])' || exit 1

cat > "$R/wp128.jl" <<'EOF'
# WP-128's runs, one Julia process: every step continues from its records. See wp128-gpu.sh.
include(joinpath(pwd(), "scripts", "optim", "pulse3d_opt.jl"))
using CUDACore: CUDACore
const R, W, T0, BUDGET = ENV["R"], ENV["W"], parse(Float64, ENV["T0"]), 60 * parse(Float64, ENV["BUDGET_MIN"])
const DEVICE, DRY = ENV["DEVICE"], get(ENV, "DRY", "0") == "1"
DEVICE == "cuda" && (CUDACore.functional() || error("CUDA is not functional"); println("card: ", CUDACore.name(CUDACore.device())))

struct OutOfTime <: Exception end
intime() = time() - T0 < BUDGET && !isfile(joinpath(W, "stop"))
const NRUNS = Ref(0)
const SEEN = Dict{Any,Dict{String,Any}}()
"A run of the case, unless the time is over: then nothing starts, and the records stay whole."
function run128(x; kw...)
    intime() || throw(OutOfTime())
    DRY && sleep(0.05)
    # L-BFGS-B's line search ends in points that differ past Float32's digits only: version 1 ran nine in a row with the same bits
    # in J and its gradient. Such a point takes the earlier run's numbers and names it in `same_as`.
    key = get(kw, :grad, false) ? (Float32.(x), sort!([string(k) => string(v) for (k, v) in kw])) : nothing
    if haskey(SEEN, key)
        q = SEEN[key]
        return merge(q, Dict{String,Any}("free" => collect(Float64, x), "z" => collect(Float64, x) ./ PULSE3_BOX.scale, "seconds" => 0.0, "same_as" => q["free"]))
    end
    NRUNS[] += 1
    q = DRY ? stub(x; kw...) : pulse3_run_point(x; kw...)
    key === nothing || (SEEN[key] = copy(q))
    return q
end
"A stand-in for a run (DRY=1), to try the script: a parabola with its top at a shape of the rate law."
function stub(x; law, grad, objective = "trapped", ppl, nt = 1, float, rows, mirror = false, directions = 1:14, kw...)
    m = (law == "adk" ? 0.97 : 0.9) .* Sr4
    s = PULSE3_BOX.scale
    J = 3 - sum(abs2, (x .- m) ./ s) / 50
    g = zeros(14); g[collect(directions)] .= (-2 .* (x .- m) ./ s .^ 2 ./ 50)[collect(directions)]
    return Dict{String,Any}("J" => J, "J_trapped" => J, "quality" => J, "quality_born" => J, "gradient" => grad ? g : nothing, "free" => collect(Float64, x), "a0" => 1.9, "seconds" => 0.0, "law" => law,
                            "objective" => objective, "ppl" => ppl, "nt" => nt, "eltype" => string(float), "cells" => [192, rows * nt, rows * nt ÷ (mirror ? 2 : 1)], "mirror" => mirror)
end

# The shapes, from the branches runs/wp118-pulse3d-quality-5090 and runs/wp118-pulse3d-focus200-4080: J's optima under ADK's
# rate in all fourteen parameters, the beam metric S's, and the dopant-only S's at focus 140 and 152.
const Jr1 = [110.0, 0.010369822048479136, -0.019169319505885116, 0.0005736861770360664, -0.004766393465580764, 0.004794910844460406, -1.1150605012665884e-05, -0.0006655608674562898, 0.0022138262315225406, -0.0758925910847987, -0.009788469103096217, -0.001067256925418667, 6.948475178419012, 24.494786375207752]
const Jr2 = [110.0, -0.024349391689264973, 0.00866972168188746, 0.0026646387038320334, -0.005808997195188929, 0.009619996609993443, -0.0012090667971408724, -0.00197084540740489, -0.011162270985649508, -0.07304237458311424, 0.005311013923637108, 0.0011153374202518267, 12.0, -17.937907133435676]
const Jr4 = [110.0, 0.005486891323877737, -0.0013765070890206094, -0.0008983132704665077, -0.005751272244364073, -0.002798727713728223, 0.0002807097998454326, -0.004528585201033117, 0.0022756635753678604, -0.07456623136705977, 0.0003182863611546655, -0.005945439146760759, 6.834533961086178, 11.42647030819122]
const Jr5 = [110.0, -0.005845486504965653, 0.0002273461742345012, -0.001131341406551867, -0.0033717033342896318, 0.0016265709725549954, 0.0033827953191643036, -0.0022528247875489627, -0.0028625282447790404, -0.07724787550456674, 0.0014792286555887517, -0.007101585543511505, 5.890727198629352, 30.0]
const Sr4 = [110.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 21.58106000595214, -73.15217238335244]
const D140 = [140.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.04132073904580334, 0.0, 0.0, 22.79976053435119, -76.40754266274494]
const D152 = [151.8876931331469, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.04713896484414587, 0.0, 0.0, 21.73988218487066, -90.0]
even4(x) = (y = zeros(14); y[[1, 10, 13, 14]] = x[[1, 10, 13, 14]]; y)      # focus, z12, GDD and TOD alone
const LONG = ["wait=36", "tail=1e-3", "length_wavelengths=18"]              # the box and window that hold every chirp here
opts(defaults, a...) = first(parse_options([String["backend=$DEVICE"]; collect(String, a)], defaults))
opts0(defaults, a...) = first(parse_options(collect(String, a), defaults))
const SDIR = mkpath(joinpath(R, "shapes"))
"A shape as a record that `score` reads."
shape(label, x) = (f = joinpath(SDIR, label * ".json"); open(io -> JSON.print(io, Dict("free" => x)), f, "w"); "$label=$f")

const DONE = String[]
const FAILED = String[]
"Run the step `f` unless the time is over; a failure is noted, and the next step runs."
function step(f, name)
    intime() || return false
    t, n = time(), NRUNS[]
    println("== ", name, " at ", round((t - T0) / 60; digits = 1), " min"); flush(stdout)
    how = try
        f(); push!(DONE, name); "done"
    catch e
        if e isa OutOfTime
            "stopped, out of time"
        else
            push!(FAILED, name); showerror(stdout, e, catch_backtrace()); println(); "FAILED"
        end
    end
    line = "$name: $how, $(NRUNS[] - n) runs in $(round((time() - t) / 60; digits = 1)) min"
    println("== ", line); flush(stdout)
    open(io -> println(io, line), joinpath(R, "steps.txt"), "a")
    return how == "done"
end

"""
Half the box against the whole one under Tong and Lin's rate, with duals of the four parameters: S at its ADK optimum, and S and J
at J's. At S's optimum version 1 of this script found dS/dz 7.6 % apart, over its limit of 3 %, with J within 0.03 % and S within
0.08 %. So the whole box also runs at a GDD changed by 1e-6 of itself, which shows how far the roundoff alone moves its
partials. Returns for which runs the half box is good: those of values alone where the values agree to 0.5 %, and an objective's
gradients where its partials also agree (in z, of the largest component) to 3 %, or to three times what the whole box's own move.
"""
function mirrorcheck()
    f = joinpath(R, "mirrorcheck2.json")
    d4 = [1, 10, 13, 14]
    partials(q) = q["gradient"][d4] .* PULSE3_BOX.scale[d4]
    apart(a, b) = maximum(abs, partials(b) .- partials(a)) / maximum(abs, partials(a))
    if !isfile(f)
        rows = map((("S-optimum", Sr4, "quality"), ("J-optimum", even4(Jr5), "quality"), ("J-optimum", even4(Jr5), "trapped"))) do (at, x, objective)
            go(y, mirror) = run128(y; ppl = 16, nt = 1, float = Float32, backend = opt_backend(DEVICE), chunk = 4, objective, wait = 36.0, tail = 1e-3, length_wavelengths = 18, rows = 128, mirror,
                                   law = "tong-lin", grad = true, directions = d4)
            near = copy(x); near[13] *= 1 + 1e-6
            whole, moved, half = go(x, false), go(near, false), go(x, true)
            value(q) = abs(q["J"] / whole["J"] - 1)
            Dict("at" => at, "objective" => objective, "whole" => whole, "moved" => moved, "half" => half, "value_half" => value(half), "value_moved" => value(moved),
                 "partials_half" => apart(whole, half), "partials_moved" => apart(whole, moved))
        end
        values = all(r -> r["value_half"] < 0.005, rows)
        good(objective) = values && all(r -> r["objective"] != objective || r["partials_half"] < max(0.03, 3 * r["partials_moved"]), rows)
        ok = Dict("values" => values, "trapped" => good("trapped"), "quality" => good("quality"))
        open(io -> JSON.print(io, Dict("rows" => collect(rows), "ok" => ok), 2), f, "w")
    end
    c = JSON.parsefile(f)
    for r in c["rows"]
        println(r["objective"], " at the ", r["at"], ": the half box is ", r["value_half"], " off in the value and ", r["partials_half"], " in the partials; the whole box at a GDD 1e-6 away ",
                r["value_moved"], " and ", r["partials_moved"])
        foreach(k -> println("    ", rpad(k, 6), " value ", r[k]["J"], ", partials in z ", partials(r[k]), ", ", r[k]["seconds"], " s"), ("whole", "moved", "half"))
    end
    println("half box used for: ", join(sort!([k for (k, v) in c["ok"] if v]), ", "))
    return Dict{String,Bool}(c["ok"])
end

"""
`mirror=` for the runs in results/`name`, `kind` "values", "trapped" or "quality": what its records were run with, if it has any (both boxes give the same values, but a
directory holds one kind of run), else what the check allows.
"""
function boxof(name, kind = "values")
    for f in (joinpath(R, name, "manifest.toml"), joinpath(R, name, "adk", "manifest.toml"))
        isfile(f) && return "mirror=$(TOML.parsefile(f)["parameters"]["mirror"])"
    end
    return "mirror=$(Int(HALF[][kind]))"
end

score(name, shapes, a...) = main_pulse3_score(joinpath(R, name), [shape(l, x) for (l, x) in shapes], opts(PULSE3_SCORE_DEFAULTS, a...); run = run128)
function optimize(name, law, starts, a...)
    from = join((join(x, ",") for x in starts), ";")
    main_pulse3_opt(joinpath(R, name), opts(PULSE3_OPT_DEFAULTS, "law=$law", "free=focus,z12,gdd,tod", "starts=", "from=$from", a...); point = run128)
end
const HALF = Ref(Dict{String,Bool}())
"The best start's shape of an optimization."
best(name) = (rs = load_results(joinpath(R, name)); Float64.(rs[argmax(n -> rs[n]["J"], collect(keys(rs)))]["free"]))

"""
Shapes on lines through J's best earlier shape with the four parameters and S's: one of z12, GDD, TOD and the focus moves at a
time, past the optimization's bounds in GDD (12 for J), TOD (30) and z12 (-0.1) too. One carrier phase, J and S from the same run.
"""
function scan_shapes()
    lines = [("Jr5", even4(Jr5), (z12 = [-0.1, -0.09, -0.085, -0.08, -0.075, -0.07, -0.06, -0.05], gdd = [-6, 0, 3, 9, 12, 16, 22, 30], tod = [-60, -30, -10, 10, 20, 40, 50], focus = [100, 105])),
             ("Sr4", Sr4, (z12 = [-0.12, -0.11, -0.095, -0.09, -0.085, -0.08, -0.07, -0.06], gdd = [6, 12, 16, 19, 24, 27, 30], tod = [-30, -45, -60, -67, -80, -90], focus = [100, 105]))]
    out = Pair{String,Vector{Float64}}[]
    for (label, x, axes) in lines
        push!(out, label => x)
        for (axis, vals) in pairs(axes), (k, v) in enumerate(vals)
            y = copy(x); y[(focus = 1, z12 = 10, gdd = 13, tod = 14)[axis]] = v
            push!(out, "$(label)_$(axis)_$k" => y)
        end
    end
    return out
end
"The scan's best shape under `law` by the record's number `key`, inside the bounds `gdd` and `tod` of its optimization, if it is not among `starts` already."
function scan_best(law, key, starts, gdd, tod)
    inside(x) = 64 <= x[1] <= 110 && abs(x[10]) <= 0.1 && gdd[1] <= x[13] <= gdd[2] && tod[1] <= x[14] <= tod[2]
    all_shapes = filter(p -> inside(p.second), scan_shapes())
    value(p) = JSON.parsefile(joinpath(R, "scan", law, "$(p.first)-p0.json"))[key]
    x = argmax(value, all_shapes).second
    return x in starts ? Vector{Float64}[] : [x]
end

"""
S's partials at its ADK optimum (duals, four parameters), in the whole and in half the box, at a GDD changed by 1e-3 and 1e-2 of itself
and in a box of 160 cells: if they scatter as much from one of these to the next as from the whole box to its half, the mirror
plane is not what moves them.
"""
function mirrorwhy()
    d4 = [1, 10, 13, 14]
    for (label, gdd, rows) in (("gdd-1e-3", 1 - 1e-3, 128), ("gdd+1e-3", 1 + 1e-3, 128), ("gdd-1e-2", 1 - 1e-2, 128), ("gdd+1e-2", 1 + 1e-2, 128), ("rows160", 1.0, 160)), mirror in (false, true)
        f = joinpath(mkpath(joinpath(R, "mirrorwhy")), "$label-$(mirror ? "half" : "whole").json")
        if !isfile(f)
            x = copy(Sr4); x[13] *= gdd
            q = run128(x; ppl = 16, nt = 1, float = Float32, backend = opt_backend(DEVICE), chunk = 4, objective = "quality", wait = 36.0, tail = 1e-3, length_wavelengths = 18, rows, mirror,
                       law = "tong-lin", grad = true, directions = d4)
            open(io -> JSON.print(io, q, 2), f, "w")
        end
        q = JSON.parsefile(f)
        println(rpad(basename(f), 22), " S ", q["J"], ", partials in z ", q["gradient"][d4] .* PULSE3_BOX.scale[d4]); flush(stdout)
    end
end
"Shapes at ±`h` in z along z12, GDD and TOD around S's and J's best earlier shapes: the slopes of the values, next to the duals'."
slope_shapes() = ["$(l)_$(a)_h$(k)$(sgn > 0 ? "p" : "m")" => (y = copy(x); y[i] += sgn * h * PULSE3_BOX.scale[i]; y)
                  for (l, x) in (("Sr4", Sr4), ("Jr5", even4(Jr5))) for (a, i) in (("z12", 10), ("gdd", 13), ("tod", 14)) for (k, h) in enumerate((0.003, 0.01, 0.03)) for sgn in (1, -1)]

"The records of plain runs under `law` at carrier phase 0 for the shapes `xs`, from the scan and the searches' own directory; what neither has is run there."
function plain_values(law, xs)
    known() = Dict(Float64.(q["free"]) => q for d in ("scan", "search") for q in map(JSON.parsefile, filter(f -> endswith(f, "-p0.json"), isdir(joinpath(R, d, law)) ? readdir(joinpath(R, d, law); join = true) : String[])))
    have = known()
    if !all(x -> haskey(have, x), xs)
        label(x) = "x_" * join((string(reinterpret(UInt64, x[i]); base = 16) for i in (1, 10, 13, 14)), "_")
        dir = joinpath(R, "search", law)
        old = isdir(dir) ? [Float64.(JSON.parsefile(f)["free"]) for f in readdir(dir; join = true) if endswith(f, "-p0.json") && !startswith(basename(f), "reference")] : Vector{Float64}[]
        score("search", [label(x) => x for x in unique([old; filter(x -> !haskey(have, x), xs)])], boxof("search"), "phases=1", "laws=$law", LONG...)
        have = known()
    end
    return [have[x] for x in xs]
end

"""
A search for the largest record number `key` by values alone, focus fixed: both neighbours along z12, GDD and TOD, and the top of the
parabolas through them; it moves to the best, or halves the steps where the centre is the best, three times. The result, with the
path, goes to results/search-<name>.json.
"""
function search(name, law, key, x0, lo, hi)
    axes, steps, x, level, path = [10, 13, 14], [0.01, 2.0, 8.0], copy(x0), 0, []
    ok(y) = pulse3_fits(y; ppl = 16, wait = 36.0, tail = 1e-3, length_wavelengths = 18)
    v(y) = Float64(plain_values(law, [y])[1][key])
    while level <= 3 && length(path) < 15
        moved(i, s) = (n = copy(x); n[axes[i]] = clamp(x[axes[i]] + s * steps[i] / 2.0^level, lo[i], hi[i]); n)
        around = [(moved(i, -1), moved(i, 1)) for i in 1:3]
        near = unique(filter(ok, [[x]; reduce(vcat, collect.(around))]))
        val = Dict(zip(near, (Float64(q[key]) for q in plain_values(law, near))))
        top = copy(x)
        for (i, (a, b)) in enumerate(around)
            k = axes[i]
            haskey(val, a) && haskey(val, b) && a != x && b != x || continue
            l, u = (val[x] - val[a]) / (x[k] - a[k]), (val[b] - val[x]) / (b[k] - x[k])
            c = (u - l) / (b[k] - a[k])                       # half the curvature
            c < 0 && (top[k] = clamp(x[k] - (l * (b[k] - x[k]) + u * (x[k] - a[k])) / (b[k] - a[k]) / 2c, a[k], b[k]))
        end
        ok(top) && !haskey(val, top) && (val[top] = v(top))
        y = argmax(k -> val[k], collect(keys(val)))
        push!(path, Dict("x" => x, "value" => val[x], "level" => level))
        println("  ", name, " ", length(path), ": ", key, " ", val[x], " at z12, GDD, TOD ", x[axes], ", steps / ", 2^level); flush(stdout)
        val[y] > val[x] ? (x = y) : (level += 1)
    end
    r = Dict("free" => x, "law" => law, "key" => key, "value" => v(x), "lo" => lo, "hi" => hi, "path" => path, "converged" => level > 3)
    open(io -> JSON.print(io, r, 2), joinpath(R, "search-$name.json"), "w")
    println("search ", name, ": ", key, " = ", r["value"], " at ", x[axes])
end
found(name) = Float64.(JSON.parsefile(joinpath(R, "search-$name.json"))["free"])

if step(() -> (HALF[] = mirrorcheck()), "mirrorcheck")
    # 1. the earlier shapes under both rates: whole box where a shape has a mode odd in z, 160 cells past focus 110
    step(() -> score("scores-128", ["Jr1" => Jr1, "Jr2" => Jr2, "Jr4" => Jr4, "Jr5" => Jr5, "Sr4" => Sr4], LONG...), "scores-128")
    step(() -> score("scores-160", ["D140" => D140, "D152" => D152], "rows=160", boxof("scores-160"), LONG...), "scores-160")
    Jstarts, Sstarts = [even4(Jr5), even4(Jr2)], [Sr4]
    # 2. values on lines through the two best shapes, under both rates: does the top move?
    scanned = step(() -> score("scan", scan_shapes(), boxof("scan"), "phases=1", LONG...), "scan")
    Jtop(law) = scanned ? scan_best(law, "J_trapped", Jstarts, (-12, 12), (-30, 30)) : Vector{Float64}[]
    Stop(law) = scanned ? scan_best(law, "quality", Sstarts, (-12, 30), (-90, 30)) : Vector{Float64}[]
    # 3. are S's derivatives those of its values, and is the half box to blame for their difference?
    step(mirrorwhy, "mirrorwhy")
    step(() -> score("slopes", slope_shapes(), boxof("slopes"), "phases=1", "laws=tong-lin", LONG...), "slopes")
    # 4. searches by values at focus 110: S inside its optimization's bounds, S with z12 to -0.2, J with TOD to 60 and GDD to 30
    searched = [step(() -> search("$n-$law", law, key, start(law), lo, hi), "search-$n-$law")
                for (n, key, start, lo, hi) in (("S", "quality", law -> first([Stop(law); Sstarts]), [-0.1, -12.0, -90.0], [0.1, 30.0, 30.0]),
                                                ("Swide", "quality", law -> found("S-$law"), [-0.2, -12.0, -90.0], [0.1, 30.0, 30.0]),
                                                ("Jwide", "J_trapped", law -> first([Jtop(law); Jstarts]), [-0.2, -12.0, -90.0], [0.1, 30.0, 60.0])) for law in ("tong-lin", "adk")]
    # 5. J by gradients from the best earlier shapes and the scan's best, under the new rate and, as the control, under ADK's
    J2 = [step(() -> optimize("opt-J-$law", law, [Jstarts; Jtop(law)], boxof("opt-J-$law", "trapped")), "opt-J-$law") for law in ("tong-lin", "adk")]
    if all(searched) && all(J2)
        # 6. every law's optima under both laws, the gradients at J's, then the ratios at a finer grid
        optima = ["$(n)_$l" => (n == "J" ? best("opt-J-$law") : found("$n-$law")) for n in ("J", "Jwide", "S", "Swide") for (l, law) in (("tl", "tong-lin"), ("adk", "adk"))]
        step(() -> score("cross", optima, boxof("cross"), LONG...), "cross")
        check(n) = step(() -> main_pulse3_check(joinpath(R, n), opts0(PULSE3_CHECK_DEFAULTS, "steps=3,5,7", "directions=3"); run = run128), "check-$n")
        foreach(check, ("opt-J-tong-lin", "opt-J-adk"))
        step(() -> score("cross-ppl24", optima, boxof("cross-ppl24"), "ppl=24", LONG...), "cross-ppl24")
        # 7. S by gradients, as WP-118 did it under ADK's rate
        chirp = ["objective=quality", "gdd=-12:30", "tod=-90:30", LONG...]
        for law in ("tong-lin", "adk")
            step(() -> optimize("opt-S-$law", law, [Sstarts; Stop(law)], boxof("opt-S-$law", "quality"), chirp...), "opt-S-$law") && check("opt-S-$law")
        end
    end
end
const NSTEPS = 22
println(length(DONE), " of ", NSTEPS, " steps done, failed: ", isempty(FAILED) ? "none" : join(FAILED, ", "))
exit(length(DONE) == NSTEPS ? 0 : isempty(FAILED) ? 3 : 4)
EOF
timeout -k 20 "$(left)" julia +1.13 --project=scripts -t 4 "$R/wp128.jl"
code=$?
case $code in
    0) STATE="all steps done" ;;
    3) STATE="NOT complete, run it again to continue" ;;
    *) STATE="NOT complete, exit code $code, see run.log" ;;
esac
cat "$R/steps.txt" 2> /dev/null
exit $code
