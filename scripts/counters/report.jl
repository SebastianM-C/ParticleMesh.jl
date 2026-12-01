# Figures and tables of the hardware-counter study (WP-091) from the `kernels.json` of each cell
# of one or more collection runs (`study.jl collect`, then `study.jl reduce`).
#
#   julia +1.13 --project=scripts scripts/counters/report.jl <out dir> <label>=<run dir> ... [plain=<dir>] [revplain=<dir>] [timeline=<dir> [compare=<dir>]]
#
# Each <run dir> holds one directory per cell; the label names the GPU ("5090", "4080"). Writes
# into <out dir>, each PNG next to its JSON sidecar (F3):
#
# - `shares.png`: the time share of each kernel group in each cell (from the `time` collection:
#   one pass, no cache flush), coloured by the group's phase of the step;
# - `sol.png`: speed of light per kernel group, SM against memory throughput as fractions of
#   peak (from the `detail` collection), the area by time share, the colour by limiter label;
# - `stalls.png`: the stall reasons of the groups that hold the most time, in cycles per issued
#   instruction;
# - `occupancy.png`: achieved and theoretical occupancy and the registers per thread of the
#   same groups;
#
# `tables.md`, the steps' kernel time against their timed steps and one table per cell, and
# `targets.md`, every group above 5 % of a cell's kernel time ranked by its time per step. `plain=<dir>`
# names `workload.jl` runs without ncu (`<case>-<eltype>-r<k>.toml`), whose step times the steps'
# table sets beside the ones timed under ncu; without it, a `timeline=` scan's window nearest the
# profiled one gives that column. For the reverse cells, `revplain=<dir>` names `reverse.jl` runs
# without ncu (`<dir>/<case>/reverse.toml`). The phase of a kernel group is a match on its name
# (`PHASES`); a group no pattern matches is `other`.
#
# A cell that also has `memory.json` (`study.jl`'s `traffic` and `analyse` passes, GPUDiagnostics
# 0.9) adds `memory.md`: per kernel, the local-memory instructions executed and what they are
# (tagged spills, accesses through a generic address, the rest private arrays and stack), what L1
# did with the local loads and how many local-store sectors went on to L2, the kept allocas, and the
# source lines with the most local accesses. `timeline=<dir>` names a `study.jl timeline` run
# (`timeline.json` per cell) and adds `timeline.png` (the busiest kernels' device time per step
# at each window of the run) and `timeline.md`. `compare=<dir>` names a second scan of the same
# cells, at another commit, and adds `compare.md` (`timeline_compare`), that scan against the first.
include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
using Statistics: median

"The phase of the step a kernel group belongs to, by the first pattern its name matches."
const PHASES = [
    "push" => r"push"i,
    "gather" => r"gather|sharpen|compensat"i,
    "sort" => r"sort|rank|scan|perm|merge|key|histo|radix|tile"i,
    "deposit" => r"depos|flux|current|patch|segment|reduce_j|accum"i,
    "field solve" => r"yee|curl|solve|faraday|ampere|update_[eb]|m4|field"i,
    "absorbers" => r"pml|absorb|damp|retire_open"i,
    "window" => r"window|shift|retire|refill|inject"i,
    "guards" => r"guard"i,
    "ionization" => r"ioniz|adk|birth|born"i,
]
phase_of(group) = something(findfirst(p -> occursin(last(p), group), PHASES) |> i -> i === nothing ? nothing : first(PHASES[i]), "other")
const PHASE_NAMES = [first.(PHASES); "other"]
const PHASE_COLORS = Dict(zip(PHASE_NAMES, Makie.wong_colors()[[1, 2, 3, 4, 5, 6, 7]] |> c -> [c; Makie.RGBf(0.35, 0.35, 0.35); Makie.RGBf(0.55, 0.45, 0.65); Makie.RGBf(0.7, 0.7, 0.7)]))
const LIMITERS = ["memory_bound", "compute_bound", "latency_bound", "occupancy_limited", "mixed", "unknown"]
const LIMITER_COLORS = Dict(zip(LIMITERS, [Makie.wong_colors()[1], Makie.wong_colors()[6], Makie.wong_colors()[2], Makie.wong_colors()[4],
                                           Makie.wong_colors()[3], Makie.RGBf(0.6, 0.6, 0.6)]))

num(x) = x === nothing ? NaN : Float64(x)
share(r) = num(something(r["time_share"], r["share"], NaN))
lim(r) = something(r["limiter"], "unknown")
"The first raw counter of `names` the row has (a duration-weighted mean), or NaN."
raw(r, names...) = (i = findfirst(n -> haskey(r["raw"], n), names); i === nothing ? NaN : Float64(r["raw"][names[i]]))

"The cells of all runs as (label, cell, rows), in run order and cell order."
function load_cells(runs)
    cells = Tuple{String,String,Vector{Any},Dict{String,Any}}[]
    for (label, dir) in runs, c in sort(readdir(dir))
        f = joinpath(dir, c, "kernels.json")
        isfile(f) || continue
        d = JSON.parsefile(f)
        push!(cells, (label, c, d["rows"], d))
    end
    return cells
end

"The groups holding the most time, until `cover` of the cell's time or `n` groups."
function top_rows(rows; n = 8, cover = 0.9)
    rs = sort(filter(r -> isfinite(share(r)), rows); by = share, rev = true)
    out, acc = Any[], 0.0
    for r in rs
        (length(out) >= n || acc >= cover) && break
        push!(out, r)
        acc += share(r)
    end
    return out
end

function shares_figure(cells)
    fig = Figure(size = (900, 120 + 70 * length(cells)))
    ax = Axis(fig[1, 1]; xlabel = "share of the kernel time in the profiled steps", yticks = (1:length(cells), ["$l $c" for (l, c, _, _) in cells]),
              yreversed = true, xticks = 0:0.2:1, xtickformat = v -> string.(round.(Int, 100 .* v), " %"))
    side = Dict{String,Any}()
    for (i, (label, cell, rows, _)) in enumerate(cells)
        byphase = Dict(p => 0.0 for p in PHASE_NAMES)
        for r in rows
            isfinite(share(r)) && (byphase[phase_of(r["group"])] += share(r))
        end
        left = 0.0
        for p in PHASE_NAMES
            w = byphase[p]
            w > 0 || continue
            barplot!(ax, [i], [w]; offset = left, direction = :x, color = PHASE_COLORS[p], width = 0.7)
            w > 0.06 && text!(ax, left + w / 2, i; text = p, align = (:center, :center), fontsize = 11, color = :white)
            left += w
        end
        side["$label $cell"] = byphase
    end
    Legend(fig[2, 1], [PolyElement(color = PHASE_COLORS[p]) for p in PHASE_NAMES], PHASE_NAMES; orientation = :horizontal, framevisible = false, nbanks = 2)
    return fig, Dict("share_by_phase" => side, "phase_patterns" => Dict(p => r.pattern for (p, r) in PHASES))
end

function sol_figure(cells)
    nc = min(2, length(cells))
    fig = Figure(size = (520 * nc, 440 * cld(length(cells), nc) + 60))
    side = Dict{String,Any}()
    for (i, (label, cell, rows, _)) in enumerate(cells)
        ax = Axis(fig[cld(i, nc), mod1(i, nc)]; title = "$label $cell", xlabel = "memory throughput (fraction of peak)",
                  ylabel = "SM throughput (fraction of peak)", limits = (0, 1, 0, 1), aspect = 1)
        lines!(ax, [0, 1], [0, 1]; color = (:gray, 0.4), linestyle = :dash)
        pts = Any[]
        for r in sort(filter(r -> isfinite(share(r)), rows); by = share)
            x, y = num(get(r, "nvidia_memory_throughput", nothing)), num(get(r, "nvidia_sm_throughput", nothing))
            (isfinite(x) && isfinite(y)) || continue
            scatter!(ax, [x], [y]; markersize = 6 + 60 * sqrt(share(r)), color = (LIMITER_COLORS[lim(r)], 0.7), strokewidth = 0.5)
            share(r) > 0.05 && text!(ax, x, y; text = r["group"], fontsize = 10, offset = (6, 4))
            push!(pts, Dict("group" => r["group"], "memory" => x, "sm" => y, "share" => share(r), "limiter" => lim(r)))
        end
        side["$label $cell"] = pts
    end
    Legend(fig[cld(length(cells), nc) + 1, 1:nc], [MarkerElement(marker = :circle, color = LIMITER_COLORS[l], markersize = 12) for l in LIMITERS],
           LIMITERS; orientation = :horizontal, framevisible = false)
    return fig, side
end

const STALLS = ["long_scoreboard", "lg_throttle", "short_scoreboard", "mio_throttle", "math_pipe_throttle", "wait", "barrier", "membar",
                "branch_resolving", "no_instruction", "dispatch_stall", "tex_throttle", "drain", "sleeping", "misc"]

function stalls_figure(cells)
    nc = min(2, length(cells))
    fig = Figure(size = (560 * nc, 380 * cld(length(cells), nc) + 80))
    colors = Makie.cgrad(:tab20, length(STALLS); categorical = true)
    side = Dict{String,Any}()
    for (i, (label, cell, rows, _)) in enumerate(cells)
        top = top_rows(rows)
        ax = Axis(fig[cld(i, nc), mod1(i, nc)]; title = "$label $cell", xlabel = "cycles per issued instruction",
                  yticks = (1:length(top), [string(r["group"], " (", round(Int, 100 * share(r)), " %)") for r in top]), yreversed = true)
        rowsout = Any[]
        for (j, r) in enumerate(top)
            left = 0.0
            st = Dict{String,Float64}()
            for (k, s) in enumerate(STALLS)
                v = num(get(r, "nvidia_stall_" * s, nothing))
                (isfinite(v) && v > 0) || continue
                barplot!(ax, [j], [v]; offset = left, direction = :x, color = colors[k], width = 0.7)
                left += v
                st[s] = v
            end
            push!(rowsout, Dict("group" => r["group"], "share" => share(r), "stalls" => st))
        end
        side["$label $cell"] = rowsout
    end
    Legend(fig[cld(length(cells), nc) + 1, 1:nc], [PolyElement(color = colors[k]) for k in eachindex(STALLS)], STALLS;
           orientation = :horizontal, nbanks = 3, framevisible = false)
    return fig, side
end

function occupancy_figure(cells)
    nc = min(2, length(cells))
    fig = Figure(size = (560 * nc, 360 * cld(length(cells), nc)))
    side = Dict{String,Any}()
    for (i, (label, cell, rows, _)) in enumerate(cells)
        top = top_rows(rows)
        ax = Axis(fig[cld(i, nc), mod1(i, nc)]; title = "$label $cell", xlabel = "occupancy (fraction of the SM's warp slots)", limits = ((0, 1), nothing),
                  yticks = (1:length(top), [string(r["group"], " · ", r["registers"] === nothing ? "?" : r["registers"], " regs") for r in top]), yreversed = true)
        th = [num(get(r, "nvidia_theoretical_occupancy", nothing)) for r in top]
        ac = [num(get(r, "nvidia_active_occupancy", nothing)) for r in top]
        barplot!(ax, 1:length(top), th; direction = :x, color = (:gray, 0.35), width = 0.75)
        barplot!(ax, 1:length(top), ac; direction = :x, color = Makie.wong_colors()[1], width = 0.45)
        side["$label $cell"] = [Dict("group" => r["group"], "theoretical" => t, "achieved" => a, "registers" => r["registers"]) for (r, t, a) in zip(top, th, ac)]
    end
    return fig, side
end

# The raw counters of a row are duration-weighted means over the group's dispatches (`study.jl`'s
# `raw_means`). A ratio of two such means is the ratio of duration-weighted sums, which equals the
# group's true ratio only when its dispatches are alike; a rate (per second) weighted by duration is
# exact: its mean times the group's summed duration is the group's total.
"The share of a group's executed instructions that load from or store to local memory: register spills, and arrays or structs the compiler keeps in local memory."
local_fraction(r) = (raw(r, "smsp__sass_inst_executed_op_local_ld.sum") + raw(r, "smsp__sass_inst_executed_op_local_st.sum")) / raw(r, "smsp__inst_executed.sum")
"The share of a group's executed instructions that ncu counts as register spills (`sass__inst_executed_register_spilling`), a part of `local_fraction`."
spill_fraction(r) = raw(r, "sass__inst_executed_register_spilling") / raw(r, "smsp__inst_executed.sum")
"Active threads per executed warp instruction as a fraction of 32: 1 without divergence or predication."
lane_fraction(r) = raw(r, "smsp__thread_inst_executed_per_inst_executed.ratio") / 32
"The group's DRAM bytes (reads and writes) over all its dispatches in the window, from the detail collection: its mean DRAM rate times its summed duration."
dram_total(r) = raw(r, "dram__bytes.sum.per_second") * num(get(r, "time_s", nothing))
"Global and shared-memory atomic instructions (atom and red) of one dispatch, duration-weighted means."
global_atomics(r) = raw(r, "l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum") + raw(r, "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum")
shared_atomics(r) = raw(r, "smsp__inst_executed_op_shared_atom.sum")
"The window's steps of a cell, from its workload record."
window_steps(d) = get(get(get(d, "workload", Dict()), "time", Dict()), "window_steps", NaN)

"""
Kernel time per step (the `time` collection) against the step timed outside the window under ncu
(`ncu_s`) and, where a plain run of the workload without ncu exists (`plain`, the median of its
repeats), against that; dispatches per step; particles alive.
"""
function step_summary(d; plain = Dict{String,Any}())
    w = get(get(d, "workload", Dict()), "time", Dict())
    ns = window_steps(d)
    kt = d["total_time_s_unflushed"] / ns
    nd = sum(r -> something(r["dispatches_time"], 0), d["rows"]) / ns
    p = get(plain, d["cell"], Float64[])
    return (; kernel_s = kt, ncu_s = get(w, "seconds_per_step", get(w, "reverse_seconds_per_step", NaN)), plain_s = isempty(p) ? NaN : median(p),
            plain_n = length(p), dispatches = nd, alive = get(w, "particles_alive", NaN))
end

"Plain timings: `<dir>/<case>-<eltype>-r<k>.toml` files of `workload.jl` runs without ncu, as cell => seconds per step."
function load_plain(dir)
    out = Dict{String,Vector{Float64}}()
    dir === nothing && return out
    for f in sort(readdir(dir))
        m = match(r"^(\w+)-(\w+)-r\d+\.toml$", f)
        m === nothing && continue
        push!(get!(() -> Float64[], out, "$(m[1])-$(m[2])"), TOML.parsefile(joinpath(dir, f))["seconds_per_step"])
    end
    return out
end

pct(x) = isfinite(x) ? string(round(100x; digits = 1)) : "–"
fmt(x; d = 2) = isfinite(x) ? string(round(x; digits = d)) : "–"

"One Markdown table per cell: the groups holding 95 % of the time."
function tables(cells; plain = Dict{String,Vector{Float64}}(), plain_label = Dict{String,String}())
    io = IOBuffer()
    println(io, "### Steps\n")
    if isempty(plain)
        println(io, "| cell | ms per step, timed under ncu outside the window | kernel ms per step | kernel time % of that step | dispatches per step |")
        println(io, "|---|---|---|---|---|")
    else
        println(io, "| cell | ms per step, timed under ncu outside the window | ms per step without ncu (runs, or the scan's window) | kernel ms per step | kernel time % of the step without ncu | dispatches per step |")
        println(io, "|---|---|---|---|---|---|")
    end
    for (label, cell, _, d) in cells
        sm = step_summary(d; plain)
        println(io, "| $label $cell | ", fmt(1e3 * sm.ncu_s), " | ",
                isempty(plain) ? "" : string(isfinite(sm.plain_s) ? string(fmt(1e3 * sm.plain_s), " (", get(plain_label, cell, string(sm.plain_n)), ")") : "–", " | "),
                fmt(1e3 * sm.kernel_s), " | ", pct(sm.kernel_s / (isempty(plain) ? sm.ncu_s : sm.plain_s)), " | ", fmt(sm.dispatches; d = 1), " |")
    end
    println(io)
    for (label, cell, rows, d) in cells
        w = get(get(d, "workload", Dict()), "time", Dict())
        println(io, "### $label $cell\n")
        sm = step_summary(d; plain)
        isempty(w) || println(io, "Cells ", join(get(w, "cells", []), " × "), ", ", get(w, "particles_alive", "?"), " particles alive, window at step ",
                              get(w, "window_first_step", "?"), " of ", get(w, "nsteps", "?"), "; kernel time ", fmt(1e3 * sm.kernel_s), " ms per step in ",
                              fmt(sm.dispatches; d = 1), " dispatches per step.\n")
        println(io, "| kernel group | phase | share % | SM % | memory % | DRAM % | L1 hit % | L2 hit % | occupancy achieved / theoretical % | registers | local-memory instructions % | of which spills % | active lanes % | DRAM MB per step | atomics per dispatch, global / shared | top stalls (cycles per issue) | limiter |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in top_rows(rows; n = 25, cover = 0.95)
            st = join(["$(s["reason"]) $(fmt(s["cycles_per_issue"]; d = 1))" for s in r["top_stalls"]], ", ")
            println(io, "| ", r["group"], " | ", phase_of(r["group"]), " | ", pct(share(r)), " | ", pct(num(get(r, "nvidia_sm_throughput", nothing))),
                    " | ", pct(num(get(r, "nvidia_memory_throughput", nothing))), " | ", pct(num(get(r, "nvidia_dram_throughput", nothing))),
                    " | ", fmt(raw(r, "l1tex__t_sector_hit_rate.pct"); d = 1), " | ", fmt(raw(r, "lts__t_sector_hit_rate.pct"); d = 1),
                    " | ", pct(num(get(r, "nvidia_active_occupancy", nothing))), " / ", pct(num(get(r, "nvidia_theoretical_occupancy", nothing))),
                    " | ", something(r["registers"], "–"), " | ", pct(local_fraction(r)), " | ", pct(spill_fraction(r)), " | ", pct(lane_fraction(r)),
                    " | ", fmt(dram_total(r) / window_steps(d) / 1e6; d = 1), " | ", fmt(global_atomics(r); d = 0), " / ", fmt(shared_atomics(r); d = 0), " | ", st, " | ", lim(r), " |")
        end
        println(io)
    end
    return String(take!(io))
end

"""
The study's ranking table: every group that holds at least `min_share` of a cell's kernel time,
ordered by its time per step, with what the counters say limits it. `DRAM %` is DRAM throughput as a
fraction of the card's peak; `DRAM bytes per particle per step` is the group's DRAM traffic over the
window (`dram_total`) per step and per particle alive in all species.
"""
function targets(cells; min_share = 0.05, plain = Dict{String,Vector{Float64}}())
    rows = Any[]
    for (label, cell, rs, d) in cells
        sm = step_summary(d; plain)
        for r in rs
            share(r) >= min_share || continue
            n = something(r["dispatches_time"], 0) / window_steps(d)
            push!(rows, (; label, cell, group = r["group"], ms = 1e3 * share(r) * sm.kernel_s, share = share(r), dispatches = n,
                         dram = num(get(r, "nvidia_dram_throughput", nothing)), bpp = dram_total(r) / window_steps(d) / sm.alive,
                         loc = local_fraction(r), spill = spill_fraction(r), lanes = lane_fraction(r),
                         regs = r["registers"], occ = num(get(r, "nvidia_active_occupancy", nothing)), lim = lim(r)))
        end
    end
    sort!(rows; by = r -> r.ms, rev = true)
    io = IOBuffer()
    println(io, "| cell | kernel group | ms per step | share of the cell's kernel time % | dispatches per step | DRAM % of peak | DRAM bytes per particle per step | local-memory instructions % | of which spills % | active lanes % | registers | occupancy % | limiter |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows
        println(io, "| $(r.label) $(r.cell) | ", r.group, " | ", fmt(r.ms), " | ", pct(r.share), " | ", fmt(r.dispatches; d = 1), " | ", pct(r.dram), " | ",
                round(Int, r.bpp), " | ", pct(r.loc), " | ", pct(r.spill), " | ", pct(r.lanes), " | ", something(r.regs, "–"), " | ", pct(r.occ), " | ", r.lim, " |")
    end
    return String(take!(io))
end

"A kernel's name without the KernelAbstractions decoration: `#gpu_push_kernel!` → `push_kernel`."
kname(n) = replace(String(n), r"^#*(gpu_)?" => "", "!" => "")

"Each `memory.json` kernel summed over its specializations, as name => Dict of summed fields; `ms` from the window's kernel times."
function memory_groups(m)
    steps = get(get(m, "meta", Dict()), "window_steps", 1)
    tbyentry = Dict{Int,Float64}()
    for r in get(get(m, "kernel_times", Dict()), "rows", [])
        r["entry"] > 0 && (tbyentry[r["entry"]] = get(tbyentry, r["entry"], 0.0) + r["total_s"])
    end
    g = Dict{String,Dict{String,Any}}()
    for k in m["kernels"]
        n = kname(k["name"])
        d = get!(() -> Dict{String,Any}("specializations" => 0, "joined" => 0, "ms" => 0.0, "joined_ms" => 0.0, "allocas" => Any[], "sites" => Any[],
                                        "registers" => 0, "stack_frame_bytes" => 0, "errors" => String[]), g, n)
        d["specializations"] += 1
        ms = 1e3 * get(tbyentry, k["entry"], 0.0) / steps
        d["ms"] += ms
        res = get(k, "resources", Dict())
        d["registers"] = max(d["registers"], get(res, "registers", 0))
        d["stack_frame_bytes"] = max(d["stack_frame_bytes"], get(res, "isa_stack_frame_bytes", 0))
        append!(d["allocas"], get(k, "allocas", []))
        haskey(k, "traffic_error") && push!(d["errors"], k["traffic_error"])
        t = get(k, "traffic", nothing)
        t === nothing && continue
        d["joined"] += 1
        d["joined_ms"] += ms
        for (f, v) in t
            startswith(f, "traffic_") && v isa Number && !(v isa Bool) && (d[f] = get(d, f, 0) + v)
        end
        for (f, v) in get(k, "caches", Dict())
            startswith(f, "caches_") && v isa Number && !(v isa Bool) && (d[f] = get(d, f, 0) + v)
        end
        append!(d["sites"], get(k, "measured_local_sites", []))
    end
    for d in values(g)
        d["steps"] = steps
    end
    return g
end

"Local accesses as a fraction of executed instructions, and the parts of them that are tagged spills and generic accesses."
function local_split(d)
    ex = get(d, "traffic_executed", 0)
    ex > 0 || return (NaN, NaN, NaN)
    loc = get(d, "traffic_local_load", 0) + get(d, "traffic_local_store", 0)
    return (loc / ex, (get(d, "traffic_spill_load", 0) + get(d, "traffic_spill_store", 0)) / ex,
            (get(d, "traffic_local_generic_load", 0) + get(d, "traffic_local_generic_store", 0)) / ex)
end

"""
The measured local sites of a group, one row per source line: the specializations' rows of the same
line summed, and the share taken of the group's executed instructions.
"""
function merged_sites(d)
    by = Dict{String,Dict{String,Any}}()
    for s in d["sites"]
        r = get!(() -> Dict{String,Any}("site" => s["site"], "executed" => 0, "loads" => 0, "stores" => 0, "spills" => 0, "local_sectors" => 0), by, s["site"])
        for f in ("executed", "loads", "stores", "spills")
            r[f] += something(s[f], 0)
        end
        r["local_sectors"] = s["local_sectors"] === nothing || r["local_sectors"] === nothing ? nothing : r["local_sectors"] + s["local_sectors"]
    end
    ex = get(d, "traffic_executed", 0)
    for r in values(by)
        r["share"] = ex > 0 ? r["executed"] / ex : NaN
    end
    return sort(collect(values(by)); by = r -> -r["executed"])
end

"""
`memory.md`: per cell, the kernels with local accesses, then each one's top source lines. A kernel
group's measured columns sum the specializations the join matched; the second column says how
many of them and how much of the group's time they hold.
"""
function memory_tables(runs)
    io = IOBuffer()
    for (label, dir) in runs, c in sort(readdir(dir))
        f = joinpath(dir, c, "memory.json")
        isfile(f) || continue
        m = JSON.parsefile(f)
        g = memory_groups(m)
        kt = get(m, "kernel_times", Dict())
        steps = get(get(m, "meta", Dict()), "window_steps", 1)
        println(io, "### $label $c\n")
        nj, nk = sum(d -> d["joined"], values(g); init = 0), sum(d -> d["specializations"], values(g); init = 0)
        tj, tk = sum(d -> d["joined_ms"], values(g); init = 0.0), sum(d -> d["ms"], values(g); init = 0.0)
        isempty(kt) || println(io, "Kernel time without a profiler (CUPTI launch records): ", fmt(1e3 * something(kt["kernel_s"], NaN) / steps),
                               " ms per step, kernels busy ", fmt(1e3 * something(kt["busy_s"], NaN) / steps), " ms per step. ",
                               m["measured"] ? string(nj, " of ", nk, " compiled kernels joined to their per-instruction counters, holding ",
                                                      pct(tj / tk), " % of the kernel time.") : "No traffic collection.", "\n")
        rows = sort([(n, d) for (n, d) in g if first(local_split(d)) > 0 || !isempty(d["allocas"])]; by = x -> -x[2]["ms"])
        if isempty(rows)
            println(io, "No kernel executed a local-memory access or kept an alloca.\n")
            continue
        end
        dram = any(d -> haskey(d, "caches_dram_read_bytes"), values(g))     # absent from the export on some cards
        println(io, "| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | ",
                dram ? "DRAM MB per step read / written | " : "", "kept allocas (bytes; reasons) |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|", dram ? "---|" : "", "---|")
        for (n, d) in rows
            loc, sp, gen = local_split(d)
            req, hit = get(d, "caches_requested_local_load", 0), get(d, "caches_l1_hits_local_load", 0)
            st = get(d, "caches_requested_local_store", NaN) * 32 / steps / 1e6
            al = join(unique(["$(something(a["bytes"], "?")) B; $(isempty(a["reasons"]) ? "constant offsets" : join(a["reasons"], ", "))" for a in d["allocas"]]), "<br>")
            println(io, "| ", n, " | ", d["specializations"], ", ", d["joined"], " (", pct(d["joined_ms"] / d["ms"]), ") | ", fmt(d["ms"]), " | ", d["registers"], " | ",
                    d["stack_frame_bytes"], " | ", pct(loc), " | ", pct(sp), " | ", pct(gen), " | ", req > 0 ? pct(hit / req) : "–", " | ", fmt(st; d = 1), " | ",
                    dram ? string(fmt(get(d, "caches_dram_read_bytes", NaN) / steps / 1e6; d = 1), " / ",
                                  fmt(get(d, "caches_dram_write_bytes", NaN) / steps / 1e6; d = 1), " | ") : "",
                    isempty(al) ? "–" : al, " |")
        end
        println(io)
        for (n, d) in rows
            first(local_split(d)) >= 0.01 || continue
            sites = merged_sites(d)
            isempty(sites) && continue
            println(io, "**$n**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):\n")
            println(io, "| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |")
            println(io, "|---|---|---|---|---|---|")
            for s in first(sites, 8)
                println(io, "| `", s["site"], "` | ", s["executed"], " | ", s["loads"], " / ", s["stores"], " | ", s["spills"], " | ", pct(s["share"]), " | ",
                        something(s["local_sectors"], "–"), " |")
            end
            println(io)
        end
    end
    return String(take!(io))
end

"""
Without `plain=`, the step time without ncu from the time scan: per forward cell, the timed steps of
the scan's window nearest the profiled window.
"""
function plain_from_timeline(tls, cells)
    out, label = Dict{String,Vector{Float64}}(), Dict{String,String}()
    for (_, cell, _, d) in cells, (c, tl) in tls
        c == cell && haskey(first(tl["windows"]), "seconds_per_step") || continue
        kw = get(get(get(d, "workload", Dict()), "time", Dict()), "window_first_step", nothing)
        kw === nothing && continue
        w = argmin(w -> abs(w["first_step"] - kw), tl["windows"])
        out[cell] = [w["seconds_per_step"]]
        ts = parse(Int, string(get(get(tl, "keys", Dict()), "tsteps", "5")))      # workload.jl's timeline default
        label[cell] = string("scan, steps ", w["first_step"] - ts, " to ", w["first_step"] - 1)
    end
    return out, label
end

"""
The reverse cells' step time without ncu from `reverse.jl` runs (`revplain=`): per `<dir>/<case>/reverse.toml`,
the median of its timed reverse passes per step, as the cell `<case>-rev`. A record timed at another step
than the profiled cell's window is left out with a warning. Like `plain=` and the scan, it is keyed by cell
name alone, so with several GPU labels every label's `<case>-rev` gets these times.
"""
function plain_from_reverse(dir, cells)
    out, label = Dict{String,Vector{Float64}}(), Dict{String,String}()
    for c in sort(readdir(dir))
        f = joinpath(dir, c, "reverse.toml")
        isfile(f) || continue
        d = TOML.parsefile(f)
        steps = unique(get(get(get(x, "workload", Dict()), "time", Dict()), "window_first_step", nothing) for (_, cell, _, x) in cells if cell == "$c-rev")
        if any(k -> k !== nothing && k != d["window_first_step"], steps)
            @warn "report.jl: $f was timed at step $(d["window_first_step"]), the profiled $c-rev at $(steps); left out"
            continue
        end
        out["$c-rev"] = [d["reverse_seconds_per_step"]]
        label["$c-rev"] = string("reverse.jl, median of ", length(d["reverse_seconds"]), " passes at step ", d["window_first_step"])
    end
    return out, label
end

"The windows of each cell's `timeline.json` in `dir`, as (cell, timeline)."
load_timelines(dir) = [(c, JSON.parsefile(joinpath(dir, c, "timeline.json"))) for c in sort(readdir(dir)) if isfile(joinpath(dir, c, "timeline.json"))]

"Device ms per step of each kernel (specializations summed) at each window, and the busy time."
function timeline_series(tl)
    ws = tl["windows"]
    names = String[]
    for w in ws, n in keys(w["kernel_times"]["kernels"])
        kname(n) in names || push!(names, kname(n))
    end
    ms = Dict(n => zeros(length(ws)) for n in names)
    for (i, w) in enumerate(ws), (n, d) in w["kernel_times"]["kernels"]
        ms[kname(n)][i] += 1e3 * d["seconds_per_step"]
    end
    busy = [1e3 * something(w["kernel_times"]["busy_s_per_step"], NaN) for w in ws]
    return [w["fraction"] for w in ws], ms, busy
end

function timeline_figure(tls; ntop = 6)
    nc = min(2, length(tls))
    fig = Figure(size = (560 * nc, 380 * cld(length(tls), nc)))
    side = Dict{String,Any}()
    for (i, (c, tl)) in enumerate(tls)
        x, ms, busy = timeline_series(tl)
        top = first(sort(collect(keys(ms)); by = n -> -sum(ms[n])), ntop)
        top_y = 1.6 * maximum(filter(isfinite, busy); init = 1.0)       # room above the curves for the legend
        ax = Axis(fig[cld(i, nc), mod1(i, nc)]; title = c, xlabel = "window position (fraction of the run's steps)", ylabel = "device ms per step",
                  limits = (0, 1, 0, top_y))
        lines!(ax, x, busy; color = :black, linewidth = 2, label = "kernels busy")
        for (j, n) in enumerate(top)
            scatterlines!(ax, x, ms[n]; color = Makie.wong_colors()[mod1(j, 7)], label = n, markersize = 6)
        end
        axislegend(ax; position = :lt, labelsize = 9, framevisible = false, nbanks = 2)
        side[c] = Dict("fraction" => x, "busy_ms_per_step" => busy, "kernel_ms_per_step" => Dict(n => ms[n] for n in top),
                       "alive" => [w["alive"] for w in tl["windows"]], "first_step" => [w["first_step"] for w in tl["windows"]])
    end
    return fig, side
end

"`timeline.md`: per cell and window, the particles alive, the step time, the busy time and the shares of the busiest kernels."
function timeline_tables(tls; ntop = 5)
    io = IOBuffer()
    for (c, tl) in tls
        x, ms, busy = timeline_series(tl)
        top = first(sort(collect(keys(ms)); by = n -> -sum(ms[n])), ntop)
        rev = get(tl, "mode", "") == "reverse-timeline"
        println(io, "### $c\n")
        println(io, "| step | particles alive per species | ", rev ? "plain step ms" : "step ms (timed)", " | ", rev ? "reverse " : "", "kernels busy ms per step | ",
                join(("$n %" for n in top), " | "), " |")
        println(io, "|", repeat("---|", 4 + length(top)))
        for (i, w) in enumerate(tl["windows"])
            stepms = 1e3 * (rev ? w["plain_seconds_per_step"] : w["seconds_per_step"])
            println(io, "| ", w["first_step"], " of ", tl["nsteps"], " | ", join(w["alive"], " / "), " | ", fmt(stepms), " | ", fmt(busy[i]), " | ",
                    join((pct(ms[n][i] / busy[i]) for n in top), " | "), " |")
        end
        println(io)
    end
    return String(take!(io))
end

"""
`compare.md`: per cell in both scans, each busiest kernel's device ms per step before and after (the
mean over the scan's windows), the busy time and the timed step, then the particles alive at the
last window of each (a change to the code may change the bits of a CUDA run and so its particles).
"""
function timeline_compare(before, after; ntop = 6)
    io = IOBuffer()
    a = Dict(after)
    mean_(v) = sum(v) / length(v)
    for (c, tb) in before
        haskey(a, c) || continue
        ta = a[c]
        xb, msb, busyb = timeline_series(tb)
        xa, msa, busya = timeline_series(ta)
        xb == xa || (println(io, "### $c\n\nThe two scans' windows differ; not compared.\n"); continue)
        rev = get(tb, "mode", "") == "reverse-timeline"
        stepkey = rev ? "plain_seconds_per_step" : "seconds_per_step"
        top = first(sort(collect(keys(msb)); by = n -> -sum(msb[n])), ntop)
        moved(n) = haskey(msa, n) && (d = abs(mean_(msa[n]) - mean_(msb[n])); d > 0.02 && d > 0.05 * mean_(msb[n]))
        append!(top, sort([n for n in keys(msb) if n ∉ top && moved(n)]; by = n -> -sum(msb[n])))
        println(io, "### $c\n")
        println(io, "| kernel (the busiest, then any other that moved by more than 5 % and 0.02 ms) | ms per step before | ms per step after | after / before |")
        println(io, "|---|---|---|---|")
        row(n, b, x) = println(io, "| ", n, " | ", fmt(b), " | ", fmt(x), " | ", fmt(x / b; d = 3), " |")
        row(rev ? "reverse kernels busy" : "kernels busy", mean_(busyb), mean_(busya))
        # the first window holds the compilation: the timed step is taken from the others
        row(rev ? "plain step, timed (windows 2 on)" : "step, timed (windows 2 on)", 1e3 * mean_([w[stepkey] for w in tb["windows"][2:end]]),
            1e3 * mean_([w[stepkey] for w in ta["windows"][2:end]]))
        for n in top
            row(n, mean_(msb[n]), haskey(msa, n) ? mean_(msa[n]) : NaN)
        end
        println(io, "\nParticles alive per species at step ", last(tb["windows"])["first_step"], ": ", join(last(tb["windows"])["alive"], " / "),
                " before, ", join(last(ta["windows"])["alive"], " / "), " after.\n")
    end
    return String(take!(io))
end

function main(args)
    length(args) >= 2 || error("usage: report.jl <out dir> <label>=<run dir> ... [plain=<dir>] [revplain=<dir>] [timeline=<dir> [compare=<dir>]]")
    out = mkpath(abspath(args[1]))
    pairs_ = [String(first(split(a, "="; limit = 2))) => abspath(String(last(split(a, "="; limit = 2)))) for a in args[2:end]]
    plain = load_plain(something(get(Dict(pairs_), "plain", nothing), Some(nothing)))
    runs = filter(p -> first(p) ∉ ("plain", "revplain", "timeline", "compare"), pairs_)
    tldir = get(Dict(pairs_), "timeline", nothing)
    cells = load_cells(runs)
    isempty(cells) && error("report.jl: no kernels.json under $(last.(runs))")
    plain_label = Dict{String,String}()
    if isempty(plain) && tldir !== nothing
        plain, plain_label = plain_from_timeline(load_timelines(tldir), cells)
    end
    rpdir = get(Dict(pairs_), "revplain", nothing)
    if rpdir !== nothing
        rp, rl = plain_from_reverse(rpdir, cells)
        merge!(plain, rp)
        merge!(plain_label, rl)
    end
    for (name, f) in (("shares", shares_figure), ("sol", sol_figure), ("stalls", stalls_figure), ("occupancy", occupancy_figure))
        fig, side = f(cells)
        save_plot(out, name, fig, Dict("runs" => Dict(l => relpath(d, REPO) for (l, d) in runs), "data" => side))
    end
    write(joinpath(out, "tables.md"), tables(cells; plain, plain_label))
    write(joinpath(out, "targets.md"), targets(cells; plain))
    mem = memory_tables(runs)
    isempty(mem) || write(joinpath(out, "memory.md"), mem)
    if tldir !== nothing
        tls = load_timelines(tldir)
        fig, side = timeline_figure(tls)
        save_plot(out, "timeline", fig, Dict("run" => relpath(tldir, REPO), "data" => side))
        write(joinpath(out, "timeline.md"), timeline_tables(tls))
        cmpdir = get(Dict(pairs_), "compare", nothing)
        cmpdir === nothing || write(joinpath(out, "compare.md"), timeline_compare(tls, load_timelines(cmpdir)))
    end
    println("report.jl: wrote ", out)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
