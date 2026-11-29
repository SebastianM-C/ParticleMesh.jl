# The table and the figures of reports/wp-094-grid-particle-pusher.md (WP-094): what the grid, the
# particles per cell, the element type, the field solver, the gather, the pusher and the particle
# shape do to the objective J of the trapped-beam case (WP-065), from the runs of gridppc.jl,
# gridppc3d.jl and born_orbits.jl on their run branches.
#
#   julia +1.13 --project=scripts scripts/resolution/report.jl summary <runs dir> <summary.json>
#   julia +1.13 --project=scripts scripts/resolution/report.jl table <summary.json>
#   julia +1.13 --project=scripts scripts/resolution/report.jl figures <summary.json> <out dir>
#
# <runs dir> holds the run directories as `scripts/rundata/run-data.sh fetch` and
# `scripts/cpu-box.sh fetch` put them (`SOURCES`; the older run branches hold tarballs, which
# `summary` unpacks into a temporary directory). `summary` keeps of every run the scalars the
# table and the figures need, and the reduced test-particle errors of born_orbits.jl, in one JSON
# file that the report commits; `table` and `figures` read only that file, so the report's table
# is held to it by a test (scripts/optim/test/runtests.jl, T-1284).
#
# J∞, the continuum estimate every row is measured against, is the second-order limit of the
# baseline (Yee, the compensated gather, Δy = 2Δx) from its two finest grids, λ₀/64 and λ₀/96:
# J∞ = J₉₆ + (J₉₆ − J₆₄)/((96/64)² − 1). The table prints it with the same limits of two other
# families beside it, which test the assumption of second order.

using JSON
using Printf

"The grids of the table's columns, as cells per laser wavelength along x."
const COLUMNS = (16, 24, 32, 48, 64, 96)

"The diagonal family Δy = 2Δx (λ₀/24 with Δy = λ₀/16, as the v2 campaign ran it): ny by ppl."
const DIAG = Dict(16 => 1, 24 => 2, 32 => 2, 48 => 3, 64 => 4, 96 => 6)

"The grids of the pusher study (λ₀/24 with Δy = λ₀/8): ny by ppl."
const PDIAG = Dict(16 => 1, 24 => 1, 32 => 2, 48 => 3, 64 => 4)

"""
Where the runs are, relative to the runs directory: a directory of job JSONs, or a tarball and the
campaign directory inside it. A source that is not there is left out (the pusher-cg rerun before
it has run); the table then has no row for it.
"""
const SOURCES = [(; path = "gridppc-v2-5090/v2", inner = ""), (; path = "gridppc-v2-5090/g3", inner = ""),
                 (; path = "gridppc-gpu/results-cg.tar.gz", inner = "cg"), (; path = "pshape-gpu/results.tar.gz", inner = "pusher"),
                 (; path = "pshape-gpu/results.tar.gz", inner = "gather"), (; path = "pshape-gpu/results.tar.gz", inner = "shape"),
                 (; path = "box-pshape1/gather", inner = ""), (; path = "box-pshape1/shape", inner = ""),
                 (; path = "box-wp094-cg2/pusher-coarse", inner = ""), (; path = "wp094-cpu/pshape-cpu/shape", inner = ""),
                 (; path = "box-wp094-cg2/pusher-cg", inner = ""), (; path = "box-wp094-cg2/linear", inner = ""),
                 (; path = "box-wp094-offdiag/offdiag", inner = ""), (; path = "box-wp094-review/review", inner = "")]

"The pusher campaign's λ₀/48 jobs on the CPU box, kept apart from the same jobs on the GPU to compare the two backends."
const CPU48 = "box-pshape1/pusher48"

"The born_orbits.jl output, relative to the runs directory."
const BORN = "wp094-born/born_orbits.json"

"The scalars of a run that the summary keeps."
const KEEP = ("id", "J", "W", "ppl", "ny", "nt", "rows", "dx", "dy", "dz", "dt", "nsteps", "eltype", "mode", "gather", "solver", "pusher", "shape",
              "comp", "ppc", "ion_ppc", "x", "gradient", "grad", "seconds", "backend", "ionization_lost", "threads")

function source_dir(root, src, tmp)
    p = joinpath(root, src.path)
    if endswith(p, ".tar.gz")
        isfile(p) || return nothing
        out = joinpath(tmp, replace(src.path, '/' => '_'))
        isdir(out) || (mkpath(out); run(`tar xzf $p -C $out`))
        d = joinpath(out, src.inner)
        return isdir(d) ? d : nothing
    end
    return isdir(p) ? p : nothing
end

"""
    summarize(root) -> Dict

Every run of `SOURCES` under `root` by its id (an id met twice must be the same run to the bit, J and
gradient, as CPU reruns of a job on another machine are; otherwise an error), with the source it came from, and
the test-particle study's errors.
"""
function summarize(root)
    runs = Dict{String,Any}()
    mktempdir() do tmp
        for src in SOURCES
            d = source_dir(root, src, tmp)
            d === nothing && (println("no ", src.path, src.inner == "" ? "" : " ($(src.inner))", ": left out"); continue)
            for f in sort(readdir(d))
                (endswith(f, ".json") && f != "jobs.json") || continue
                r = JSON.parsefile(joinpath(d, f))
                (r isa AbstractDict && haskey(r, "J")) || continue
                q = Dict{String,Any}(k => r[k] for k in KEEP if haskey(r, k) && r[k] !== nothing)
                q["source"] = src.inner == "" ? src.path : src.path * ":" * src.inner
                id = r["id"]
                if haskey(runs, id)
                    (runs[id]["J"] == q["J"] && get(runs[id], "gradient", nothing) == get(q, "gradient", nothing)) ||
                        error("run $id twice with different J or gradient: $(runs[id]["source"]) and $(q["source"])")
                    continue
                end
                runs[id] = q
            end
        end
    end
    out = Dict{String,Any}("runs" => runs)
    d = joinpath(root, CPU48)
    if isdir(d)
        out["cpu48"] = Dict{String,Any}(r["id"] => Dict{String,Any}(k => r[k] for k in ("J", "gradient") if haskey(r, k))
                                        for r in (JSON.parsefile(joinpath(d, f)) for f in readdir(d) if endswith(f, ".json") && f != "jobs.json")
                                        if r isa AbstractDict && haskey(r, "J"))
    end
    b = joinpath(root, BORN)
    isfile(b) && (out["born"] = born_summary(JSON.parsefile(b)))
    return out
end

"The test-particle errors at a₀ = 1.9 on the time steps of the study's grids: per pusher, the charge-weighted rms error of the residual u_y and of x, with the physical rms of the residual u_y."
function born_summary(b)
    rows = Dict{String,Any}[]
    for g in b["grids"]
        r = only(filter(q -> q["a0"] == 1.9 && q["dt"] == g["dt"], b["runs"]))
        push!(rows, Dict{String,Any}("ppl" => g["ppl"], "ny" => g["ny"], "dt" => g["dt"], "uy_rms" => r["physical"]["uy_rms"],
                                     "uy_err" => Dict(k => v["uy_rms_err"] for (k, v) in r["pushers"]),
                                     "x_err" => Dict(k => v["x_rms_err"] for (k, v) in r["pushers"])))
    end
    return rows
end

# --- reductions -------------------------------------------------------------------------------------

"The second-order limit of two runs at `pa` and `pb` cells per wavelength."
richardson(Ja, Jb, pa, pb) = Jb + (Jb - Ja) / ((pb / pa)^2 - 1)

"The observed order of convergence of three runs at pa < pb < pc (bisection; `nothing` where the differences do not shrink)."
function observed_order(Ja, Jb, Jc, pa, pb, pc)
    lhs = (Jc - Jb) / (Jb - Ja)
    0 < lhs < 1 || return nothing
    f(p) = (pb^-p - pc^-p) / (pa^-p - pb^-p) - lhs
    lo, hi = 0.2, 8.0
    f(lo) * f(hi) < 0 || return nothing
    for _ in 1:80
        m = (lo + hi) / 2
        f(lo) * f(m) <= 0 ? (hi = m) : (lo = m)
    end
    return (lo + hi) / 2
end

v2id(p, n, solver, gather) = "v2-r$(p)x$(n)-$(solver)-$(gather)"
getJ(S, id) = haskey(S["runs"], id) ? S["runs"][id]["J"] : nothing

"The three limits of the table's header: (baseline, Yee with the plain gather, M4 with the compensated gather), each from λ₀/64 and λ₀/96 (the plain gather from λ₀/48 and λ₀/64, its finest runs)."
function limits(S)
    lim(a, b, pa, pb) = (a === nothing || b === nothing) ? nothing : richardson(a, b, pa, pb)
    y = lim(getJ(S, v2id(64, 4, "yee", "compensated")), getJ(S, v2id(96, 6, "yee", "compensated")), 64, 96)
    p = lim(getJ(S, v2id(48, 3, "yee", "plain")), getJ(S, v2id(64, 4, "yee", "plain")), 48, 64)
    m = lim(getJ(S, v2id(64, 4, "m4", "compensated")), getJ(S, v2id(96, 6, "m4", "compensated")), 64, 96)
    ord(ps, solver) = (js = [getJ(S, v2id(q, DIAG[q], solver, "compensated")) for q in ps];
                       any(isnothing, js) ? nothing : observed_order(js..., ps...))
    return (; baseline = y, plain = p, m4 = m, order = ord((48, 64, 96), "yee"), order_coarse = ord((32, 48, 64), "yee"),
            order_m4 = ord((48, 64, 96), "m4"))
end

"The elasticities d ln J / d ln xᵢ of a gradient run in (duration, waist, focus, density)."
function elasticities(r)
    x = r["x"][[1, 2, 3, 5]]
    return r["gradient"] .* x ./ r["J"]
end

rel(a, b) = (a === nothing || b === nothing) ? nothing : a / b - 1

"The steps of the rough scans (cg campaign): run s scales one input by 1 + s·2⁻¹⁰."
const ROUGH = -16:16

"The least-squares coefficients (c₀, c₁, c₂) of c₀ + c₁u + c₂u² through the points (u, J), from the normal equations by Cramer's rule."
function quadfit(u, J)
    m = [sum(u .^ (i + j)) for i in 0:2, j in 0:2]
    r = [sum(J .* u .^ i) for i in 0:2]
    det3(a) = a[1, 1] * (a[2, 2] * a[3, 3] - a[2, 3] * a[3, 2]) - a[1, 2] * (a[2, 1] * a[3, 3] - a[2, 3] * a[3, 1]) +
              a[1, 3] * (a[2, 1] * a[3, 2] - a[2, 2] * a[3, 1])
    d = det3(m)
    return [det3(hcat(m[:, 1:k-1], r, m[:, k+1:3])) / d for k in 1:3]
end

"""
    roughfit(S, grid, input) -> (; elasticity, residual, dual) or nothing

The quadratic least-squares fit of J against ln(1 + s·2⁻¹⁰) over a rough scan: d ln J / d ln x
from the fit's slope over its value at s = 0, the rms residual about the fit over that value, and
the dual's elasticity at the scan's centre (its `-0-grad` run).
"""
function roughfit(S, grid, input)
    ids = ["cg-rough-$grid-p2x2-$input-$s" for s in ROUGH]
    all(id -> haskey(S["runs"], id), ids) || return nothing
    u = [log1p(s / 1024) for s in ROUGH]
    J = [S["runs"][id]["J"] for id in ids]
    c = quadfit(u, J)
    res = J .- (c[1] .+ c[2] .* u .+ c[3] .* u .^ 2)
    g = get(S["runs"], "cg-rough-$grid-p2x2-$input-0-grad", nothing)
    dual = g === nothing ? nothing : elasticities(g)[input == "duration" ? 1 : 4]
    return (; elasticity = c[2] / c[1], residual = sqrt(sum(abs2, res) / length(res)) / c[1], dual)
end

"""
    rows(S) -> Vector of (label, unit, Dict(ppl => value))

The table's rows. Each row's values are by cells per wavelength; `unit` is how they print: `"%"`
(a relative difference in percent), `"rel"` (a relative difference, in scientific notation), `"J"`
(J itself) or `"e"` (an elasticity or a ratio).
"""
function rows(S)
    J∞ = limits(S).baseline
    out = Tuple{String,String,Dict{Int,Float64}}[]
    function row!(label::String, unit::String, f, ppls = COLUMNS)
        d = Dict{Int,Float64}()
        for p in ppls
            v = f(p)
            v === nothing || (d[p] = v)
        end
        isempty(d) || push!(out, (label, unit, d))
        return out
    end
    row!(f::Function, label::String, unit::String, ppls = COLUMNS) = row!(label, unit, f, ppls)
    row!("J, Yee, compensated gather, Δy = 2Δx", "J", p -> getJ(S, v2id(p, DIAG[p], "yee", "compensated")))
    J∞ === nothing && return out
    for (solver, sname) in (("yee", "Yee"), ("m4", "M4")), (gather, gname) in (("compensated", "compensated gather"), ("plain", "grid's fields"),
                                                                               ("galerkin-compensated", "Galerkin + compensated"))
        row!("$sname, $gname, Δy = 2Δx", "%", p -> rel(getJ(S, v2id(p, DIAG[p], solver, gather)), J∞))
    end
    for (solver, sname) in (("yee", "Yee"), ("m4", "M4"))
        row!("$sname, compensated gather, Δy = λ₀/8", "%", p -> rel(getJ(S, v2id(p, 1, solver, "compensated")), J∞))
    end
    # off the diagonal (the offdiag campaign): Δy = λ₀/16 and λ₀/32 at every Δx, and the diagonal at half the time step
    od(p, n) = (id = v2id(p, n, "yee", "compensated"); haskey(S["runs"], id) ? getJ(S, id) : getJ(S, "offdiag-r$(p)x$(n)"))
    row!("Yee, compensated gather, Δy = λ₀/16", "%", p -> rel(od(p, 2), J∞))
    row!("Yee, compensated gather, Δy = λ₀/32", "%", p -> rel(od(p, 4), J∞))
    row!("Yee, compensated gather, Δy = 2Δx, Courant number 0.48 (λ₀/16) and 0.50 (λ₀/32)", "%",
         p -> rel(getJ(S, p == 16 ? "offdiag-r16x1-cfl48" : "cg-num-r$(p)x$(DIAG[p])-cfl50"), J∞), (16, 32))
    # the number format and the deposition mode, against Float64 Reference on the same grid (the cg campaign)
    cgref(p) = "cg-grid-r$(p)x$(PDIAG[p])"
    row!("Float32 against Float64, Yee, compensated", "rel", (16, 32, 48, 64, 96)) do p
        g = "r$(p)x$(p == 96 ? DIAG[p] : PDIAG[p])"
        rel(getJ(S, "cg-types-$g-f32"), getJ(S, "cg-grid-$g"))
    end
    row!("Float32 rerun against Float32", "rel", p -> rel(getJ(S, "cg-types-r$(p)x$(PDIAG[p])-f32-again"), getJ(S, "cg-types-r$(p)x$(PDIAG[p])-f32")),
         (16, 32, 48, 64))
    row!("Fast (atomics), Float32, largest of 2 runs against Reference", "rel", (16, 32, 48, 64)) do p
        ref = getJ(S, "cg-types-r$(p)x$(PDIAG[p])-f32")
        v = [rel(getJ(S, "cg-types-r$(p)x$(PDIAG[p])-f32-fast-$k"), ref) for k in 1:2]
        any(isnothing, v) ? nothing : v[argmax(abs.(v))]
    end
    row!("Fast (atomics), Float64, largest of 2 runs against Reference", "rel", (16, 32, 48, 64)) do p
        ref = getJ(S, cgref(p))
        v = [rel(getJ(S, "cg-types-r$(p)x$(PDIAG[p])-f64-fast-$k"), ref) for k in 1:2]
        any(isnothing, v) ? nothing : v[argmax(abs.(v))]
    end
    # the particles per cell at λ₀/32
    for (id, what) in (("p1x1", "plasma 1×1 per cell"), ("p4x4", "plasma 4×4 per cell"), ("p2x2-i2x2", "dopant 2×2 per cell"))
        row!("$what, against plasma 2×2 and dopant 1×1, Yee, compensated", "%", p -> rel(getJ(S, "cg-ppc-r32x2-$id"), getJ(S, cgref(32))), (32,))
    end
    # the gradient: elasticities of the baseline, and their change from Float64 to Float32
    names = ("duration", "waist", "focus", "density")
    for (i, nm) in enumerate(names)
        row!("d ln J / d ln $nm, Yee, compensated", "e", (16, 24, 32, 48, 64, 96)) do p
            r = get(S["runs"], "cg-grid-r$(p)x$(DIAG[p])-grad", nothing)
            r === nothing ? nothing : elasticities(r)[i]
        end
    end
    # the dual's elasticities against a quadratic fit of the rough scans over ±1.6 % (λ₀/24 here at Δy = λ₀/8)
    for input in ("duration", "density")
        row!("rough scan of $input, ±1.6 %: d ln J / d ln $input of a quadratic fit", "e", p -> (f = roughfit(S, "r$(p)x$(PDIAG[p])", input);
                                                                                             f === nothing ? nothing : f.elasticity), (24, 32))
        row!("rough scan of $input: the dual's d ln J / d ln $input at its centre", "e", p -> (f = roughfit(S, "r$(p)x$(PDIAG[p])", input);
                                                                                           f === nothing ? nothing : f.dual), (24, 32))
        row!("rough scan of $input: rms residual about the fit over J", "rel", p -> (f = roughfit(S, "r$(p)x$(PDIAG[p])", input);
                                                                                f === nothing ? nothing : f.residual), (24, 32))
    end
    for (id, what) in (("p1x1", "plasma 1×1 per cell"), ("p4x4", "plasma 4×4 per cell"), ("p2x2-i2x2", "dopant 2×2 per cell"))
        row!("largest |Δ elasticity|, $what against plasma 2×2 and dopant 1×1", "e", (32,)) do p
            a, b = get(S["runs"], "cg-ppc-r32x2-$id-grad", nothing), get(S["runs"], "cg-grid-r32x2-grad", nothing)
            (a === nothing || b === nothing) ? nothing : maximum(abs.(elasticities(a) .- elasticities(b)))
        end
    end
    row!("largest |Δ elasticity|, Float32 against Float64", "e", (16, 32, 48, 64)) do p
        a, b = get(S["runs"], "cg-types-r$(p)x$(PDIAG[p])-f32-grad", nothing), get(S["runs"], "cg-grid-r$(p)x$(PDIAG[p])-grad", nothing)
        (a === nothing || b === nothing) ? nothing : maximum(abs.(elasticities(a) .- elasticities(b)))
    end
    # the pushers, against Boris on the same grid, with the grid's fields (as the pusher study ran them) and with the compensated gather
    for (camp, gname) in (("pusher", "grid's fields"), ("pusher-cg", "compensated gather")), (pu, pname) in (("hc", "Higuera–Cary"), ("vay", "Vay"),
                                                                                                         ("exact", "exact rotation"), ("qu", "quadratic unitary"))
        row!("$pname against Boris, $gname", "%", p -> rel(getJ(S, "$camp-r$(p)x$(PDIAG[p])-$pu"), getJ(S, "$camp-r$(p)x$(PDIAG[p])-boris")), keys(PDIAG))
    end
    # the pushers with M4 (the review campaign), where the field solver's error has the other sign
    for (pu, pname) in (("hc", "Higuera–Cary"), ("vay", "Vay"), ("exact", "exact rotation"), ("qu", "quadratic unitary"))
        row!("$pname against Boris, M4, compensated gather", "%", p -> rel(getJ(S, "pusher-m4-r$(p)x2-$pu"), getJ(S, "pusher-m4-r$(p)x2-boris")), (32,))
    end
    row!("Boris, M4, compensated gather, against J∞", "%", p -> rel(getJ(S, "pusher-m4-r$(p)x2-boris"), J∞), (32,))
    if haskey(S, "cpu48")
        row!("CPU (EPYC 9655) against GPU (RTX 5090), largest over the five pushers, grid's fields", "rel", (48,)) do p
            v = [rel(c["J"], getJ(S, id)) for (id, c) in S["cpu48"] if !endswith(id, "-grad")]
            (isempty(v) || any(isnothing, v)) ? nothing : v[argmax(abs.(v))]
        end
    end
    # the shapes: the study's corrected gather (comp = 1, the engine's CompensatedGather to roundoff) and the grid's fields
    row!("linear against quadratic, both corrected", "%", p -> rel(getJ(S, "gather-r$(p)x$(PDIAG[p])-linear"), getJ(S, "gather-r$(p)x$(PDIAG[p])-quad")), keys(PDIAG))
    row!("cubic against quadratic, both corrected", "%", p -> rel(getJ(S, "shape-r$(p)x$(PDIAG[p])-cubic-comp"), getJ(S, "gather-r$(p)x$(PDIAG[p])-quad")), keys(PDIAG))
    row!("linear against quadratic, grid's fields", "%", p -> rel(getJ(S, "gather-r$(p)x$(PDIAG[p])-linear-plain"), getJ(S, "pusher-r$(p)x$(PDIAG[p])-boris")), keys(PDIAG))
    row!("cubic against quadratic, grid's fields", "%", p -> rel(getJ(S, "shape-r$(p)x$(PDIAG[p])-cubic"), getJ(S, "pusher-r$(p)x$(PDIAG[p])-boris")), keys(PDIAG))
    row!("quadratic, corrected, against J∞", "%", p -> rel(getJ(S, "gather-r$(p)x$(PDIAG[p])-quad"), J∞), keys(PDIAG))
    # the linear and quadratic runs again with the engine's gathers on main (linear, pusher-cg), against the shape study's
    row!("engine's gathers on main against the shape study's runs, largest over linear and quadratic", "rel", keys(PDIAG)) do p
        g = "r$(p)x$(PDIAG[p])"
        v = [rel(getJ(S, "linear-$g-compensated"), getJ(S, "gather-$g-linear")), rel(getJ(S, "linear-$g-plain"), getJ(S, "gather-$g-linear-plain")),
             rel(getJ(S, "pusher-cg-$g-boris"), getJ(S, "gather-$g-quad"))]
        any(isnothing, v) ? nothing : v[argmax(abs.(v))]
    end
    # the test particles: the pusher's own error on the born electrons at each grid's time step (a₀ = 1.9)
    if haskey(S, "born")
        for (pu, pname) in (("boris", "Boris"), ("hc", "Higuera–Cary"), ("vay", "Vay"), ("exact", "exact rotation"), ("qu", "quadratic unitary"))
            row!("test particles, $pname: rms error of x over Δx", "e", keys(PDIAG)) do p
                b = filter(q -> q["ppl"] == p && q["ny"] == PDIAG[p], S["born"])
                isempty(b) ? nothing : only(b)["x_err"][pu] / (2π / p)
            end
        end
        for (pu, pname) in (("boris", "Boris"), ("hc", "Higuera–Cary"), ("vay", "Vay"), ("exact", "exact rotation"), ("qu", "quadratic unitary"))
            row!("test particles, $pname: rms error of residual u_y over its rms", "e", keys(PDIAG)) do p
                b = filter(q -> q["ppl"] == p && q["ny"] == PDIAG[p], S["born"])
                isempty(b) ? nothing : only(b)["uy_err"][pu] / only(b)["uy_rms"]
            end
        end
    end
    # 3D, Float32, Δy = Δz = π/4, 2 × 1 × 1 plasma electrons per cell, against the 3D baseline at λ₀/64
    j3(p, s) = getJ(S, "g3-r$(p)-p2x1x1-$(s)")
    for (s, nm) in (("yee", "Yee"), ("m4", "M4"))
        row!("3D, $nm, compensated, against 3D Yee at λ₀/64", "%", p -> rel(j3(p, s), j3(64, "yee")), (16, 24, 32, 48, 64))
    end
    return out
end

function cell(unit, v)
    unit == "%" && return @sprintf("%+.2f", 100v)
    unit == "rel" && return v == 0 ? "0" : @sprintf("%+.1e", v)
    unit == "J" && return @sprintf("%.6f", v)
    return @sprintf("%.3g", v)
end

"""
    table(S) -> String

The report's table as Markdown, with the three limits above it: rows from [`rows`](@ref), a column
per grid of `COLUMNS`, "–" where no run exists.
"""
function table(S)
    L = limits(S)
    f(v) = v === nothing ? "–" : @sprintf("%.6f", v)
    g(v) = v === nothing ? "–" : @sprintf("%.2f", v)
    io = IOBuffer()
    println(io, "J∞ = ", f(L.baseline), " (Yee, compensated gather, λ₀/64 and λ₀/96); the same limit of M4 with the compensated gather: ", f(L.m4),
            "; of Yee with the grid's fields (λ₀/48 and λ₀/64): ", f(L.plain), ". The observed order of the baseline is ", g(L.order),
            " from λ₀/48, /64 and /96 and ", g(L.order_coarse), " from λ₀/32, /48 and /64; of M4 with the compensated gather ",
            g(L.order_m4), " from λ₀/48, /64 and /96.")
    println(io)
    println(io, "| row | unit | ", join(("λ₀/$p" for p in COLUMNS), " | "), " |")
    println(io, "|---|---|", repeat("---|", length(COLUMNS)))
    unitname = Dict("%" => "%", "rel" => "relative", "J" => "J", "e" => "ratio")
    for (label, unit, d) in rows(S)
        println(io, "| ", label, " | ", unitname[unit], " | ", join((haskey(d, p) ? cell(unit, d[p]) : "–" for p in COLUMNS), " | "), " |")
    end
    return String(take!(io))
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) >= 3 && ARGS[1] == "summary"
        S = summarize(ARGS[2])
        open(io -> JSON.print(io, S, 1), ARGS[3], "w")
        println(length(S["runs"]), " runs into ", ARGS[3])
    elseif length(ARGS) >= 2 && ARGS[1] == "table"
        print(table(JSON.parsefile(ARGS[2])))
    elseif length(ARGS) >= 3 && ARGS[1] == "figures"
        include(joinpath(@__DIR__, "report_figures.jl"))   # CairoMakie, loaded only here
        Base.invokelatest(figures, JSON.parsefile(ARGS[2]), ARGS[3])
    else
        println("usage: report.jl summary <runs dir> <summary.json> | table <summary.json> | figures <summary.json> <out dir>")
    end
end
