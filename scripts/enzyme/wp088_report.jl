# WP-088's tables, from the published run data (`scripts/rundata/run-data.sh fetch wp088-gpu`):
#     julia +1.13 --project=scripts scripts/enzyme/wp088_report.jl [scripts/runs/wp088-gpu] [reports/wp-088-exact-trapped-reverse.md]
# With the report as second argument it fails unless every table line it prints is in the report.
# 1. the reverse gradients of the trapped-beam case against Dual{1} and Dual{4};
# 2. the per-piece dot-product checks (trapped_pieces.jl ... check), before and after the births' kinks
#    were left out of the tangent;
# 3. one Enzyme call through n steps against n chained one-step calls (trapped.jl segcheck).
using TOML, Printf

root = get(ARGS, 1, joinpath(@__DIR__, "..", "runs", "wp088-gpu"))
out = IOBuffer()
runs(dir) = sort!(filter(d -> isfile(joinpath(d, "result.toml")), [joinpath(dir, x) for x in readdir(dir)]))
card(m) = replace(m["gpu"], "NVIDIA GeForce " => "")
short(c) = c[1:8]
reldiff(a, b) = abs(a - b) / max(abs(a), abs(b))

names = ("dJ/dτ", "dJ/dw", "dJ/dfocus", "dJ/dn")
rows = []        # (label, card, commit, gradient, J of the run's primal)
for (d, sub) in ((joinpath(root, "5090", "wp088-5090"), ""), (joinpath(root, "4080", "wp088-4080-b", "runs"), ""), (joinpath(root, "4080", "wp088-4080", "runs"), ""))
    isdir(d) || continue
    for r in runs(d)
        m, x = TOML.parsefile(joinpath(r, "manifest.toml")), TOML.parsefile(joinpath(r, "result.toml"))
        if haskey(x, "gradient_reverse")
            c = x["case"]
            label = "reverse, C = $(c["checkpoint_every"]), $(c["steps_per_call"]) step(s) per call, $(c["checkpoint_memory"]) checkpoints"
            push!(rows, (label, card(m), short(m["commit"]), x["gradient_reverse"], x["J"]))
            push!(rows, ("Dual{4} (same process)", card(m), short(m["commit"]), x["gradient_dual4"], x["J_dual"]))
        elseif get(x, "method", "") == "dual1"
            j = findfirst(==(x["dual1_parameter"]), ("duration", "waist", "focus", "density"))
            g = fill(NaN, 4); g[j] = x["rows"][end]["gradient"][1]
            push!(rows, ("Dual{1} in the $(x["dual1_parameter"])", card(m), short(m["commit"]), g, x["rows"][end]["J"]))
        end
    end
end
# Dual{1}: one row with the components that ran
d1 = [r for r in rows if startswith(r[1], "Dual{1}")]
rows = [r for r in rows if !startswith(r[1], "Dual{1}")]
if !isempty(d1)
    g = [something(findfirst(!isnan, [r[4][j] for r in d1]) |> (i -> i === nothing ? nothing : d1[i][4][j]), NaN) for j in 1:4]
    allequal(r[5] for r in d1) || error("the Dual{1} runs differ in J")
    push!(rows, ("Dual{1}, one run per parameter", d1[1][2], d1[1][3], g, d1[1][5]))
end
# the Dual{4} rows of one card agree with each other bitwise; keep one per card and commit
seen = Set{Tuple}()
rows = [r for r in rows if !startswith(r[1], "Dual{4}") || (k = (r[2], r[3], r[4]); k in seen ? false : (push!(seen, k); true))]
ref = isempty(d1) ? nothing : rows[end][4]
println(out, "| gradient | card | commit | J of the run's primal | ", join(names, " | "), " | largest relative difference from Dual{1} (w, focus, n) |")
println(out, "|---|---|---|---|", repeat("---|", length(names) + 1))
for (label, c, commit, g, J) in rows
    cells = [isnan(v) ? "" : @sprintf("%.6e", v) for v in g]
    d = ref === nothing || startswith(label, "Dual{1}") ? "" : @sprintf("%.1e", maximum(reldiff(g[j], ref[j]) for j in 2:4 if !isnan(ref[j])))
    println(out, "| $label | $c | $commit | ", @sprintf("%.10f", J), " | ", join(cells, " | "), " | $d |")
end

println(out)
println(out, "| piece | card | commit | tangent | births' kinks | ⟨Jᵀr,v⟩−⟨r,v⟩ | ⟨r,Jv⟩−⟨r,v⟩ | relative |")
println(out, "|---|---|---|---|---|---|---|---|")
for (dir, c, commitfile) in ((joinpath(root, "5090", "wp088-5090"), "RTX 5090", "checks-commit.txt"),
                             (joinpath(root, "4080", "wp088-4080"), "RTX 4080 SUPER", "commit.txt"),
                             (joinpath(root, "4080", "wp088-4080-b"), "RTX 4080 SUPER", "commit.txt"))
    isdir(dir) || continue
    commit = short(strip(readline(joinpath(dir, commitfile))))
    for f in sort!(filter(x -> startswith(x, "check-"), readdir(dir)))
        text = read(joinpath(dir, f), String)
        mm = match(r"piece (\S+) check: .*⟨Jᵀr,v⟩−⟨r,v⟩ = (\S+), ⟨r,Jv⟩−⟨r,v⟩ = (\S+), relative (\S+)", text)
        mm === nothing && continue
        piece, rev, fwd, rel = mm.captures
        kinks = occursin("kinks: no tangent", text) ? "left out" : (piece in ("ionize", "ionize_k", "step") ? "tangent on them" : "")
        tangent = endswith(f, "-pending.log") ? "on pending only" : "every array"
        println(out, "| $piece | $c | $commit | $tangent | $kinks | $rev | $fwd | $rel |")
    end
end

seg = filter(d -> occursin("segcheck", d), runs(joinpath(root, "5090", "wp088-5090")))
for r in seg
    m, x = TOML.parsefile(joinpath(r, "manifest.toml")), TOML.parsefile(joinpath(r, "result.toml"))
    println(out)
    println(out, "One call through n steps against n chained calls, from step $(x["case"]["s0"]) ($(card(m)), $(short(m["commit"])), seed $(x["case"]["seed"])):")
    println(out)
    println(out, "| n | largest relative difference over the start state's arrays | that array | replay gap |")
    println(out, "|---|---|---|---|")
    for row in x["rows"]
        @printf(out, "| %d | %.2e | %s | %.2e |\n", row["n"], row["worst_relative"], row["worst_array"], row["replay_gap"])
    end
end

text = String(take!(out))
print(text)
if length(ARGS) >= 2
    report = read(ARGS[2], String)
    absent = [l for l in split(text, '\n') if !isempty(l) && !occursin(l, report)]
    isempty(absent) || error("$(length(absent)) table line(s) not in $(ARGS[2]), the first: $(absent[1])")
    println("every table line is in ", ARGS[2])
end
