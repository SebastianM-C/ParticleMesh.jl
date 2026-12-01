# The hardware-counter study of WP-091: which kernels of a step hold the GPU's time, what limits
# each, and what their local memory is, from Nsight Compute counters collected through
# GPUDiagnostics 0.9 around a few steady-state steps of the optimization's cases (`workload.jl`,
# and Enzyme's reverse pass in `reverse.jl`).
#
#   julia +1.13 --project=scripts scripts/counters/study.jl probe <out dir>
#   julia +1.13 --project=scripts scripts/counters/study.jl known <out dir>
#   julia +1.13 --project=scripts scripts/counters/study.jl collect <out dir> [cell ...]
#   julia +1.13 --project=scripts scripts/counters/study.jl reduce <out dir>
#   julia +1.13 --project=scripts scripts/counters/study.jl memory <out dir> [cell ...]
#   julia +1.13 --project=scripts scripts/counters/study.jl timeline <out dir> [cell ...]
#   julia +1.13 --project=scripts scripts/counters/study.jl stage <out dir> <published dir>
#
# `probe` checks that counters can be collected at all: the tool, the driver's profiling setting,
# GPUDiagnostics' known-count kernel (131072 DFMA thread instructions per launch, `probe_kernel.jl`)
# and one step of a small 2D case through the whole pipeline; a few minutes. `known` is the
# known-count check alone, into `<out dir>/known/`. `collect` runs each
# cell (the forward cells of `CELLS` by default) three times under ncu, each time inside the
# workload's profiling window only (`profile_from_start = false`), then once without it:
#
# - `time`: one metric, gpu__time_duration.sum, with no cache flush and no clock lock, so the
#   kernels run once each, at the clocks the card holds: their durations are close to an
#   unprofiled run's and give the time shares;
# - `detail`: ncu's `detailed` section set plus WarpStateStats and SchedulerStats (speed of light,
#   occupancy, memory tables, launch statistics, every stall reason), replayed per kernel with the
#   caches flushed, at the clocks the card holds;
# - `traffic`: GPUDiagnostics' `:traffic` and `:caches` presets in one collection
#   (`TRAFFIC_OPTS` of `memory_view.jl`): every instruction's executions, address space and
#   sectors, and what L1, L2 and DRAM did with the kernel's sectors; its source page is exported
#   next to it (`traffic_source.csv`, `hw_counter_source_command`);
# - `analyse`: the same workload without ncu (`mode=analyse`), which records the window's kernels
#   and launches and writes `memory.json` (`memory_view.jl`): per kernel the static local-memory
#   sites and kept allocas, the measured traffic joined onto them, the cache view, and the
#   kernels' device times without a profiler.
#
# `reduce` turns each cell's two collections into `<cell>/kernels.json`: one row per kernel group
# (`kernel_name_stem`), with the `time` share, the `detail` collection's `hw_counter_by_kernel`
# columns and limiter, and the duration-weighted mean of every raw counter of the detail export.
# Every reader is told how its collection was made (`hw_counter_provenance` of the keywords that
# built the command), and `kernels.json` and `known.toml` record it under `collection`.
# `report.jl` makes the figures and tables from those files. The run's manifest (F3) is written by
# `collect` into the out dir. `collect` without cell names runs the four forward cells; the
# reverse cells (`rev`: Enzyme's reverse pass of one step, `reverse.jl`) run when named. `memory`
# runs only `traffic` and `analyse`. `timeline` runs each cell (all six by default) once without
# ncu in `mode=timeline`: kernel times at ten windows spread over the run, to see how much the
# profiled window's shares depend on where in the run it sits (`timeline.json`). `stage` copies what may be published (the reduced files, the
# workload records, the collection logs, the manifest) into another directory for
# `run-data.sh publish`: the raw exports and the analysis log carry the machine's paths.
#
# On a machine with a GPU queue, start it outside the queue with
# PM_GPU_HOLD="~/gpu-queue/gpu-run --hold -t <tag>": each workload then compiles on a small case
# before it takes the GPU (`with_turn` of `workload.jl`), and the known-count run takes its own turn.
include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
include(joinpath(@__DIR__, "memory_view.jl"))
include(joinpath(@__DIR__, "..", "..", "lib", "ParticleMeshCore", "test", "gpu_switch.jl"))

"The study's cells: name => (case, element type, workload keys). `steps` is the profiled window."
const CELLS = [
    "2d-f32" => ("2d", "f32", ["steps=2"]),
    "2d-dual4" => ("2d", "dual4", ["steps=2"]),
    "3d-f32" => ("3d", "f32", ["steps=1", "tsteps=10"]),
    "3d-dual4" => ("3d", "dual4", ["steps=1", "tsteps=5"]),
    "2d-rev" => ("2d", "rev", ["steps=1"]),
    "3d-rev" => ("3d", "rev", ["steps=1"]),
]
"The probe's small cell: the 2D case at λ₀/16, one step in the window."
const PROBE_CELL = "2d-small" => ("2d", "f32", ["ppl=16", "ny=1", "tsteps=2", "steps=1"])

const WORKLOAD = joinpath(@__DIR__, "workload.jl")
julia_cmd(script, args...) = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(REPO, "scripts")) $script $args`
const REVERSE = joinpath(@__DIR__, "reverse.jl")
"""
The reverse workload's command: the electromagnetic test environment (Enzyme, CUDA) with the root
project, lib/Wakefields and scripts/ (GPUDiagnostics) stacked behind it, on CUDA, with a device
malloc heap of PM_CUDA_HEAP bytes (default 1 GiB) for Enzyme's dynamic tapes.
"""
reverse_cmd(case, info, keys) =
    addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(REPO, "lib", "ParticleMeshElectromagnetic", "test")) $REVERSE $case $info $keys`,
           "JULIA_LOAD_PATH" => join(["@", REPO, joinpath(REPO, "lib", "Wakefields"), joinpath(REPO, "scripts"), "@stdlib"], ":"),
           "PM_BACKEND" => "cuda", "PM_COUNTERS_BACKEND" => "cuda", "PM_CUDA_HEAP" => get(ENV, "PM_CUDA_HEAP", string(2^30)))
"The workload command of a cell: `workload.jl` for f32 and dual4, `reverse.jl` for rev."
cell_cmd(case, eltype, info, keys) = eltype == "rev" ? reverse_cmd(case, info, keys) : julia_cmd(WORKLOAD, case, eltype, info, keys...)

"What the machine says about its profiler: ncu's version and path, the driver, the legacy profiling flag."
function tool_info()
    out = Dict{String,Any}()
    exe = hw_counter_status(NsightCompute()).executable
    out["ncu_executable"] = ismissing(exe) ? "not found" : exe
    out["ncu_version"] = ismissing(exe) ? "not found" : strip(read(ignorestatus(`$exe --version`), String))
    out["nvidia_smi"] = strip(read(ignorestatus(`nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader`), String))
    params = "/proc/driver/nvidia/params"
    flag = isfile(params) ? filter(l -> startswith(l, "RmProfilingAdminOnly"), readlines(params)) : String[]
    out["RmProfilingAdminOnly"] = isempty(flag) ? "not readable" : only(flag)
    out["nvidia_caps"] = isdir("/dev/nvidia-caps") ? readdir("/dev/nvidia-caps") : String[]
    return out
end

"The ncu keywords of a collection kind; `traffic` takes `TRAFFIC_OPTS`, from which `memory_view` states its provenance."
collection_opts(kind) = kind == "time" ? (; metrics = ["gpu__time_duration.sum"], cache_control = :none, profile_from_start = false, clock_control = :none) :
                        kind == "detail" ? (; section_set = :detailed, sections = ["WarpStateStats", "SchedulerStats"], profile_from_start = false, clock_control = :none) :
                        kind == "traffic" ? TRAFFIC_OPTS : error("study.jl: no collection kind $kind")

"""
Run the steps `kinds` of one cell into `<dir>/<name>/`; their logs go to `<name>/<kind>.log`.
`time`, `detail` and `traffic` are ncu collections of the window; after `traffic` its source page
is exported (`traffic_source.csv`). `analyse` runs the workload without ncu (`mode=analyse`).
"""
function collect_cell(dir, cell; kinds = ("time", "detail", "traffic", "analyse"), timeout_s = nothing)
    name, (case, eltype, keys) = cell
    timeout_s = something(timeout_s, eltype == "rev" ? 14_400 : case == "3d" ? 10_800 : 3_600)
    cdir = mkpath(joinpath(dir, name))
    ncu = hw_counter_status(NsightCompute()).executable
    for kind in kinds
        info = joinpath(cdir, "workload-$kind.toml")
        log = joinpath(cdir, "$kind.log")
        if kind == "analyse"
            work = cell_cmd(case, eltype, info, [keys; "mode=analyse"])
            cmd = Cmd(`timeout -k 20 $timeout_s $(work.exec)`; env = work.env, dir = work.dir)
        else
            cmd = hw_counter_command(NsightCompute(), cell_cmd(case, eltype, info, keys); dir = cdir, name = kind, timeout_s, collection_opts(kind)...)
        end
        println("study.jl: $name $kind: ", cmd)
        t = @elapsed ok = success(pipeline(cmd; stdout = log, stderr = log, append = true))
        if ok && kind == "traffic"
            src = hw_counter_source_command(cdir; name = "traffic", output = joinpath(cdir, TRAFFIC_SOURCE), executable = ncu)
            ok = success(pipeline(src; stdout = log, stderr = log, append = true))
            println("study.jl: $name traffic: source page ", ok ? "exported" : "export FAILED")
        end
        println("study.jl: $name $kind: ", ok ? "done" : "FAILED", " in ", round(t; digits = 1), " s")
        ok || return false
    end
    return true
end

# The raw counters of a group: the duration-weighted mean of every numeric counter over the group's dispatches.
# Unweighted when any dispatch lacks a duration. Extensive counters (bytes, instructions) come out as
# a weighted mean per dispatch, not a total: a total is a rate (`*.per_second`) times the summed duration.
function raw_means(hcs)
    sums, weights = Dict{String,Float64}(), Dict{String,Float64}()
    timed = all(d -> !ismissing(d.duration_s), (d for h in hcs for d in h.dispatches))
    for h in hcs, (j, c) in enumerate(h.counters), (i, d) in enumerate(h.dispatches)
        v = h.values[i, j]
        (ismissing(v) || !isfinite(v)) && continue
        w = timed ? d.duration_s : 1.0
        sums[c] = get(sums, c, 0.0) + w * v
        weights[c] = get(weights, c, 0.0) + w
    end
    return Dict(c => sums[c] / weights[c] for c in keys(sums) if weights[c] > 0)
end

plain(x) = x isa Symbol ? String(x) : x isa Pair ? Dict("reason" => first(x), "cycles_per_issue" => last(x)) :
           x isa AbstractVector ? map(plain, x) : ismissing(x) ? nothing : x

"One cell's `kernels.json`: the rows of the detail collection by kernel group, with the time collection's shares."
function reduce_cell(cdir)
    tcsv, dcsv = joinpath(cdir, "time_ncu.csv"), joinpath(cdir, "detail_ncu.csv")
    prov = Dict(k => hw_counter_provenance(NsightCompute(); collection_opts(k)...) for k in ("time", "detail"))
    trows = hw_counter_by_kernel(tcsv; provenance = prov["time"])
    tshare = Dict(r.group => (share = r.share, time_s = r.time_s, dispatches = r.dispatches) for r in trows)
    hcs = hw_counter_kernels(dcsv; provenance = prov["detail"])
    byg = Dict{String,Vector{HWCounters}}()
    for h in hcs
        push!(get!(() -> HWCounters[], byg, kernel_name_stem(h.kernel)), h)
    end
    rows = map(hw_counter_by_kernel(hcs)) do r
        d = Dict{String,Any}(String(k) => plain(v) for (k, v) in pairs(r))
        t = get(tshare, r.group, nothing)
        d["time_share"] = t === nothing ? nothing : plain(t.share)
        d["time_s_unflushed"] = t === nothing ? nothing : plain(t.time_s)
        d["dispatches_time"] = t === nothing ? nothing : t.dispatches
        d["raw"] = raw_means(byg[r.group])
        d["registers"] = maximum(get(dd.resources, "registers", missing) for h in byg[r.group] for dd in h.dispatches)
        d["grid_size"] = plain(maximum(get(dd.resources, "grid_size", missing) for h in byg[r.group] for dd in h.dispatches))
        d["workgroup_size"] = plain(maximum(get(dd.resources, "workgroup_size", missing) for h in byg[r.group] for dd in h.dispatches))
        d
    end
    sort!(rows; by = r -> something(r["time_share"], -1.0), rev = true)
    missing_in_detail = [g for g in keys(tshare) if !haskey(byg, g)]
    info = Dict(k => TOML.parsefile(joinpath(cdir, "workload-$k.toml")) for k in ("time", "detail") if isfile(joinpath(cdir, "workload-$k.toml")))
    out = Dict{String,Any}("cell" => basename(cdir), "rows" => rows, "workload" => info, "groups_only_in_time" => missing_in_detail, "collection" => prov,
                           "total_time_s_unflushed" => sum(r -> something(r.time_s, 0.0), trows))
    open(io -> JSON.print(io, out, 1), joinpath(cdir, "kernels.json"), "w")
    return out
end

"A short table of a reduced cell on stdout: share, throughputs, occupancy, top stall, limiter."
function print_cell(out; n = 15)
    println("\n", out["cell"], ": ", length(out["rows"]), " kernel groups")
    f(x) = x === nothing ? "-" : string(round(100 * x; digits = 1))
    for r in first(out["rows"], n)
        st = isempty(r["top_stalls"]) ? "-" : r["top_stalls"][1]["reason"]
        println(rpad(r["group"], 42), " share ", lpad(f(r["time_share"]), 5), " %  sm ", lpad(f(get(r, "nvidia_sm_throughput", nothing)), 5),
                "  mem ", lpad(f(get(r, "nvidia_memory_throughput", nothing)), 5), "  occ ", lpad(f(get(r, "nvidia_active_occupancy", nothing)), 5),
                "  regs ", lpad(string(r["registers"]), 3), "  stall ", rpad(st, 16), " ", something(r["limiter"], "-"))
    end
end

function write_run_manifest(dir, cells, what)
    gpu = strip(read(ignorestatus(`nvidia-smi --query-gpu=name --format=csv,noheader`), String))
    run_dir("counters", @__FILE__; dir, prefix = "counters", work_package = "WP-091", backend = "KernelAbstractions CUDA",
            params = Dict{String,Any}("command" => what, "cells" => [Dict("name" => n, "case" => c, "eltype" => e, "keys" => k) for (n, (c, e, k)) in cells]),
            extra_inputs = [WORKLOAD, REVERSE, joinpath(REPO, "scripts", "enzyme", "common.jl"), joinpath(REPO, "scripts", "enzyme", "contract.jl"),
                            joinpath(REPO, "scripts", "enzyme", "ka_reverse_rule.jl"), joinpath(@__DIR__, "probe_kernel.jl"), joinpath(REPO, "scripts", "optim", "trapped3d_case.jl"),
                            joinpath(REPO, "scripts", "optim", "trapped2d_case.jl"), joinpath(REPO, "scripts", "optim", "born2d_case.jl"),
                            (joinpath(REPO, "lib", "Wakefields", d, f) for d in ("src", "cases") for f in readdir(joinpath(REPO, "lib", "Wakefields", d)))...],
            extra = merge(Dict{String,Any}("gpu" => gpu, "gpudiagnostics" => string(pkgversion(GPUDiagnostics))), tool_info()))
end

"GPUDiagnostics' known count: launches 2 and 3 of `probe_kernel.jl` under ncu must count 131072 DFMA thread instructions each."
function known(dir)
    info = tool_info()
    foreach(((k, v),) -> println("study.jl known: ", k, " = ", v), info)
    # the known count: launches 2 and 3 of counter_probe, 131072 DFMA thread instructions each
    kdir = mkpath(joinpath(dir, "known"))
    opts = (; set = :fp64, kernel = "counter_probe", launch_skip = 1, launch_count = 2)
    cmd = hw_counter_command(NsightCompute(), julia_cmd(joinpath(@__DIR__, "probe_kernel.jl")); dir = kdir, name = "probe", timeout_s = 600, opts...)
    ok = gpu_turn(() -> success(pipeline(cmd; stdout = joinpath(kdir, "probe.log"), stderr = joinpath(kdir, "probe.log"))))
    println("study.jl known: known-count run ", ok ? "ran" : "FAILED (see $(joinpath(kdir, "probe.log")) and probe_ncu.csv)")
    if ok
        hc = hw_counters(kdir; name = "probe", kernel = "counter_probe", slots = 4096 * 32,
                         required_metrics = COUNTER_SETS[:nvidia][:fp64].metrics, provenance = hw_counter_provenance(NsightCompute(); opts...))
        dfma = hc["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"]
        println("study.jl known: DFMA per launch ", dfma, " (expected 131072 each): ", all(==(131072), dfma) ? "ok" : "WRONG")
        open(io -> TOML.print(io, Dict("dfma_per_launch" => collect(dfma), "expected" => 131072, "ok" => all(==(131072), dfma),
                                       "collection" => hc.provenance)), joinpath(kdir, "known.toml"), "w")
        ok = all(==(131072), dfma)
    end
    return ok
end

"A few lines per kernel of a cell's `memory.json` on stdout: device time, local and spill executions, the L1 hits of local loads."
function summarize_memory(cdir)
    f = joinpath(cdir, "memory.json")
    isfile(f) || return println("study.jl: no memory.json in ", cdir)
    m = JSON.parsefile(f)
    kt = get(m, "kernel_times", nothing)
    kt === nothing || println("\n", basename(cdir), ": wall ", round(1e3 * kt["wall_s"]; digits = 2), " ms, kernels busy ",
                              kt["busy_s"] === nothing ? "-" : round(1e3 * kt["busy_s"]; digits = 2), " ms, measured ", m["measured"])
    for k in m["kernels"]
        t = get(k, "traffic", Dict())
        c = get(k, "caches", Dict())
        ex = get(t, "traffic_executed", 0)
        pct(x) = ex > 0 ? string(round(100 * x / ex; digits = 1), " %") : "-"
        loc = get(t, "traffic_local_load", 0) + get(t, "traffic_local_store", 0)
        sp = get(t, "traffic_spill_load", 0) + get(t, "traffic_spill_store", 0)
        req, hit = get(c, "caches_requested_local_load", nothing), get(c, "caches_l1_hits_local_load", nothing)
        println(rpad(k["name"], 40), " launches ", lpad(k["launches"], 3), "  local ", lpad(pct(loc), 7), "  spill ", lpad(pct(sp), 7),
                "  local-load L1 hits ", req === nothing || hit === nothing || req == 0 ? "-" : string(round(100 * hit / req; digits = 1), " %"),
                haskey(k, "traffic_error") ? "  (no join)" : "")
    end
end

"Copy what may be published of a run into `out`: reduced files, workload records, collection logs, the manifest and the known count."
function stage(dir, out)
    keep(f) = f in ("kernels.json", "memory.json", "timeline.json", "timeline.log", "manifest.toml", "known.toml") || (startswith(f, "workload-") && endswith(f, ".toml")) ||
              f in ("time.log", "detail.log", "traffic.log")
    n = 0
    for (root, _, files) in walkdir(dir), f in files
        keep(f) || continue
        dst = joinpath(out, relpath(root, dir), f)
        mkpath(dirname(dst))
        cp(joinpath(root, f), dst; force = true)
        n += 1
    end
    println("study.jl stage: ", n, " files into ", out)
end

function probe(dir)
    mkpath(dir)
    known(dir)
    write_run_manifest(dir, [PROBE_CELL], "probe")
    collect_cell(dir, PROBE_CELL; timeout_s = 900) || return println("study.jl probe: the small case FAILED")
    summarize_memory(joinpath(dir, first(PROBE_CELL)))
    print_cell(reduce_cell(joinpath(dir, first(PROBE_CELL))); n = 40)
end

function main(args)
    isempty(args) && error("usage: study.jl probe|known|collect|memory|timeline|reduce|stage <out dir> [...]")
    cmd, dir = args[1], abspath(args[2])
    if cmd == "probe"
        probe(dir)
    elseif cmd == "known"
        mkpath(dir)
        known(dir)
    elseif cmd in ("collect", "memory")
        names = length(args) > 2 ? args[3:end] : [n for (n, (_, e, _)) in CELLS if e != "rev"]
        cells = [c for c in CELLS if first(c) in names]
        length(cells) == length(names) || error("study.jl: unknown cell in $names (cells: $(first.(CELLS)))")
        mkpath(dir)
        known(dir) || error("study.jl: the known-count check failed, so no collection (see $(joinpath(dir, "known")))")
        write_run_manifest(dir, cells, cmd)
        kinds = cmd == "collect" ? ("time", "detail", "traffic", "analyse") : ("traffic", "analyse")
        for c in cells
            ok = collect_cell(dir, c; kinds)
            cdir = joinpath(dir, first(c))
            ok && cmd == "collect" && print_cell(reduce_cell(cdir))
            summarize_memory(cdir)
        end
    elseif cmd == "timeline"
        names = length(args) > 2 ? args[3:end] : first.(CELLS)
        cells = [c for c in CELLS if first(c) in names]
        length(cells) == length(names) || error("study.jl: unknown cell in $names (cells: $(first.(CELLS)))")
        mkpath(dir)
        write_run_manifest(dir, cells, cmd)
        for (name, (case, eltype, keys)) in cells
            cdir = mkpath(joinpath(dir, name))
            log = joinpath(cdir, "timeline.log")
            work = cell_cmd(case, eltype, joinpath(cdir, "workload-timeline.toml"), ["mode=timeline"])
            cmd = Cmd(`timeout -k 20 $(eltype == "rev" ? 14_400 : 7_200) $(work.exec)`; env = work.env, dir = work.dir)
            t = @elapsed ok = success(pipeline(cmd; stdout = log, stderr = log, append = true))
            println("study.jl: $name timeline: ", ok ? "done" : "FAILED", " in ", round(t; digits = 1), " s")
            foreach(l -> occursin("timeline: step", l) && println("  ", l), readlines(log))
        end
    elseif cmd == "stage"
        length(args) == 3 || error("usage: study.jl stage <out dir> <published dir>")
        stage(dir, abspath(args[3]))
    elseif cmd == "reduce"
        for c in sort(readdir(dir)), f in (joinpath(dir, c, "detail_ncu.csv"),)
            isfile(f) && print_cell(reduce_cell(joinpath(dir, c)))
        end
    else
        error("study.jl: the command is probe, known, collect, memory, timeline, reduce or stage, got $cmd")
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
