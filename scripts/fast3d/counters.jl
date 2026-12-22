# The memory traffic of the 3D Fast step after WP-106 (#550): Nsight Compute counters of every
# kernel of a few late steps of `fast3d.jl profile`, per variant and particles per cell.
#
#   julia +1.13 --project=scripts scripts/fast3d/counters.jl collect <out dir> [cell ...]
#   julia +1.13 --project=scripts scripts/fast3d/counters.jl reduce <out dir>
#
# Each cell runs three times under ncu, inside the workload's profiling window only
# (`profile_from_start = false`), with WP-091's tooling (`scripts/counters/study.jl`):
#
# - `time`: gpu__time_duration.sum alone, no cache flush, no clock lock: the time shares;
# - `traffic`: the bytes DRAM reads and writes and the L2 sectors by operation, no cache flush, so
#   that the L2 holds what the step left there (the 5090's L2 holds the current arrays of 128³);
# - `detail`: ncu's `detailed` set, WarpStateStats, SchedulerStats and the memory metrics below,
#   replayed per kernel with the caches flushed (WP-091's `detail` with the metrics added).
#
# `reduce` writes `<cell>/kernels.json` (study.jl's `reduce_cell` on the detail collection) and
# `traffic.json` and `traffic.md`: per cell and kernel group, ms per step, DRAM bytes per particle
# and step and the bandwidth they make, L2 sectors of reductions per particle and step, L1 and L2
# hit rates and sectors per request of global loads and reductions. The run's manifest (F3) is
# written by `collect`. Metrics the GPU does not have (`ncu --query-metrics`) are left out and
# listed in `<cell>/metrics.toml`.
include(joinpath(@__DIR__, "..", "counters", "study.jl"))

const FAST3D = joinpath(@__DIR__, "fast3d.jl")

"The cells: name => keys of `fast3d.jl profile`. 128³ at one and eight particles per cell, late in the run (step 420 on)."
const FCELLS = [string("p", p, "-", v) => ["cells=128", "ppc=$(p == 1 ? "1x1x1" : "2x2x2")", "variant=$v", "at=400", "tsteps=20", "window=5"]
                for p in (1, 8) for v in ("reference-sort4", "fast", "fast-sort4")]

"The traffic pass: few metrics, so few replays of a kernel that sees warm caches."
const TRAFFIC_METRICS = ["gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum", "lts__t_sectors_op_red.sum", "lts__t_sectors_op_atom.sum"]

"The detail pass's metrics next to its sections."
const DETAIL_METRICS = vcat(TRAFFIC_METRICS, [
    "lts__t_sector_hit_rate.pct", "lts__t_sector_op_read_hit_rate.pct", "lts__t_sector_op_red_hit_rate.pct",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "smsp__inst_executed_op_global_red.sum"])

"The metrics of `want` whose base name ncu lists for the installed GPU; all of them when the query fails."
function available(want)
    exe = hw_counter_status(NsightCompute()).executable
    ismissing(exe) && return want, String[]
    out = try
        read(`$exe --query-metrics`, String)
    catch
        return want, String[]
    end
    bases = Set(first(split(l)) for l in split(out, '\n') if !isempty(strip(l)))
    keep = filter(m -> first(rsplit(m, '.'; limit = 2)) in bases, want)
    return keep, setdiff(want, keep)
end

function collect_fcell(dir, cell; timeout_s = 3_600)
    name, keys = cell
    cdir = mkpath(joinpath(dir, name))
    traffic, t_missing = available(TRAFFIC_METRICS)
    detail, d_missing = available(DETAIL_METRICS)
    open(io -> TOML.print(io, Dict("traffic" => traffic, "detail" => detail, "not_on_this_gpu" => union(t_missing, d_missing))),
         joinpath(cdir, "metrics.toml"), "w")
    for kind in ("time", "traffic", "detail")
        info = joinpath(cdir, "workload-$kind.toml")
        work = julia_cmd(FAST3D, "profile", "cuda", info, keys...)
        opts = kind == "time" ? (; metrics = ["gpu__time_duration.sum"], cache_control = :none) :
               kind == "traffic" ? (; metrics = traffic, cache_control = :none) :
               (; metrics = detail, section_set = :detailed, sections = ["WarpStateStats", "SchedulerStats"])
        cmd = hw_counter_command(NsightCompute(), work; dir = cdir, name = kind, profile_from_start = false, clock_control = :none, timeout_s, opts...)
        println("counters.jl: $name $kind: ", cmd)
        t = @elapsed ok = success(pipeline(cmd; stdout = joinpath(cdir, "$kind.log"), stderr = joinpath(cdir, "$kind.log"), append = true))
        println("counters.jl: $name $kind: ", ok ? "done" : "FAILED", " in ", round(t; digits = 1), " s")
        ok || return false
    end
    return true
end

# Per kernel group of one collection: the dispatches, their summed duration in seconds (`time_s`),
# the sum over them of every extensive counter (bytes, sectors, instructions), and the
# duration-weighted mean of every ratio (`.pct`, `.ratio`).
function group_sums(csv)
    out = Dict{String,Dict{String,Float64}}()
    for h in hw_counter_kernels(csv)
        g = get!(() -> Dict{String,Float64}(), out, kernel_name_stem(h.kernel))
        g["dispatches"] = get(g, "dispatches", 0.0) + length(h)
        g["time_s"] = get(g, "time_s", 0.0) + sum(d -> coalesce(d.duration_s, NaN), h.dispatches)
        for (j, c) in enumerate(h.counters), i in 1:length(h)
            v = h.values[i, j]
            (ismissing(v) || !isfinite(v)) && continue
            if endswith(c, ".pct") || endswith(c, ".ratio")
                w = coalesce(h.dispatches[i].duration_s, 1.0)
                g[c * "#w"] = get(g, c * "#w", 0.0) + w
                g[c] = get(g, c, 0.0) + w * v
            else
                g[c] = get(g, c, 0.0) + v
            end
        end
    end
    for g in values(out), c in collect(keys(g))
        endswith(c, "#w") || continue
        r = c[1:(end - 2)]
        g[r] = g[c] > 0 ? g[r] / g[c] : NaN
        delete!(g, c)
    end
    return out
end

const SECTOR = 32   # bytes

"One cell's traffic rows: per kernel group, per step and per particle-step."
function traffic_cell(cdir)
    w = TOML.parsefile(joinpath(cdir, "workload-traffic.toml"))
    steps, np = w["window_steps"], w["particles"]
    tm = isfile(joinpath(cdir, "time_ncu.csv")) ? group_sums(joinpath(cdir, "time_ncu.csv")) : Dict()
    tr = group_sums(joinpath(cdir, "traffic_ncu.csv"))
    de = isfile(joinpath(cdir, "detail_ncu.csv")) ? group_sums(joinpath(cdir, "detail_ncu.csv")) : Dict()
    get0(d, g, c) = haskey(d, g) ? get(d[g], c, NaN) : NaN
    ratio(a, b) = b > 0 ? a / b : NaN
    rows = map(collect(union(keys(tm), keys(tr)))) do g
        t = get0(tm, g, "time_s")
        rd, wr = get0(tr, g, "dram__bytes_op_read.sum"), get0(tr, g, "dram__bytes_op_write.sum")
        Dict{String,Any}("group" => g,
            "dispatches_per_step" => get0(tr, g, "dispatches") / steps,
            "ms_per_step" => 1e3 * t / steps,
            "dram_read_bytes_per_particle_step" => rd / (np * steps),
            "dram_write_bytes_per_particle_step" => wr / (np * steps),
            "dram_GB_per_s" => (rd + wr) / t / 1e9,
            "l2_read_bytes_per_particle_step" => SECTOR * get0(tr, g, "lts__t_sectors_op_read.sum") / (np * steps),
            "l2_write_bytes_per_particle_step" => SECTOR * get0(tr, g, "lts__t_sectors_op_write.sum") / (np * steps),
            "l2_red_sectors_per_particle_step" => get0(tr, g, "lts__t_sectors_op_red.sum") / (np * steps),
            "l2_atom_sectors_per_particle_step" => get0(tr, g, "lts__t_sectors_op_atom.sum") / (np * steps),
            "flushed_dram_bytes_per_particle_step" => (get0(de, g, "dram__bytes_op_read.sum") + get0(de, g, "dram__bytes_op_write.sum")) / (np * steps),
            "l2_hit_pct" => get0(de, g, "lts__t_sector_hit_rate.pct"),
            "l2_red_hit_pct" => get0(de, g, "lts__t_sector_op_red_hit_rate.pct"),
            "l1_ld_hit_pct" => 100 * ratio(get0(de, g, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"), get0(de, g, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")),
            "ld_sectors_per_request" => ratio(get0(de, g, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"), get0(de, g, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")),
            "red_sectors_per_request" => ratio(get0(de, g, "l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum"), get0(de, g, "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum")),
            "red_instructions_per_particle_step" => get0(de, g, "smsp__inst_executed_op_global_red.sum") / (np * steps))
    end
    sort!(rows; by = r -> isnan(r["ms_per_step"]) ? -1.0 : r["ms_per_step"], rev = true)
    return Dict{String,Any}("cell" => basename(cdir), "particles" => np, "window_steps" => steps, "variant" => w["variant"],
                            "ms_per_step_unprofiled" => w["ms_per_step"], "rows" => rows)
end

f3(x) = x isa Real && isfinite(x) ? string(round(x; sigdigits = 3)) : "-"

function traffic_table(cells)
    io = IOBuffer()
    println(io, "| Cell | Kernel group | ms/step | DRAM read / write, B per particle-step | DRAM GB/s | L2 red sectors per particle-step | ",
            "L2 hit % (flushed) | L1 load hit % | load / red sectors per request |")
    println(io, "|---|---|---|---|---|---|---|---|---|")
    for c in cells
        println(io, "| **", c["cell"], "** (", c["particles"], " particles, ", f3(c["ms_per_step_unprofiled"]), " ms/step unprofiled) | | | | | | | | |")
        for r in c["rows"]
            (r["ms_per_step"] isa Real && r["ms_per_step"] >= 0.01) || continue
            println(io, "| | ", r["group"], " | ", f3(r["ms_per_step"]), " | ", f3(r["dram_read_bytes_per_particle_step"]), " / ", f3(r["dram_write_bytes_per_particle_step"]),
                    " | ", f3(r["dram_GB_per_s"]), " | ", f3(r["l2_red_sectors_per_particle_step"]), " | ", f3(r["l2_hit_pct"]), " | ", f3(r["l1_ld_hit_pct"]),
                    " | ", f3(r["ld_sectors_per_request"]), " / ", f3(r["red_sectors_per_request"]), " |")
        end
    end
    return String(take!(io))
end

function reduce_all(dir)
    cells = Any[]
    for c in sort(readdir(dir))
        cdir = joinpath(dir, c)
        isfile(joinpath(cdir, "traffic_ncu.csv")) || continue
        isfile(joinpath(cdir, "detail_ncu.csv")) && print_cell(reduce_cell(cdir); n = 12)
        push!(cells, traffic_cell(cdir))
    end
    finite(x) = x isa AbstractFloat && !isfinite(x) ? nothing : x isa AbstractDict ? Dict(k => finite(v) for (k, v) in x) :
                x isa AbstractVector ? map(finite, x) : x
    open(io -> JSON.print(io, finite(cells), 1), joinpath(dir, "traffic.json"), "w")
    t = traffic_table(cells)
    write(joinpath(dir, "traffic.md"), t)
    print(t)
    return cells
end

function fmain(args)
    length(args) >= 2 || error("usage: counters.jl collect|reduce <out dir> [cell ...]")
    cmd, dir = args[1], abspath(args[2])
    if cmd == "collect"
        names = length(args) > 2 ? args[3:end] : first.(FCELLS)
        cells = [c for c in FCELLS if first(c) in names]
        length(cells) == length(names) || error("counters.jl: unknown cell in $names (cells: $(first.(FCELLS)))")
        mkpath(dir)
        known(dir) || error("counters.jl: the known-count check failed, so no collection (see $(joinpath(dir, "known")))")
        gpu = strip(read(ignorestatus(`nvidia-smi --query-gpu=name --format=csv,noheader`), String))
        run_dir("fast3d-counters", @__FILE__; dir, prefix = "fast3d-counters", work_package = "WP-106", backend = "KernelAbstractions CUDA",
                params = Dict{String,Any}("cells" => Dict(n => k for (n, k) in cells), "traffic_metrics" => TRAFFIC_METRICS, "detail_metrics" => DETAIL_METRICS),
                extra_inputs = [FAST3D, joinpath(REPO, "scripts", "counters", "study.jl")],
                extra = merge(Dict{String,Any}("gpu" => gpu, "gpudiagnostics" => string(pkgversion(GPUDiagnostics))), tool_info()))
        for c in cells
            collect_fcell(dir, c)
        end
        reduce_all(dir)
    elseif cmd == "reduce"
        reduce_all(dir)
    else
        error("counters.jl: collect or reduce, got $cmd")
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && fmain(ARGS)
