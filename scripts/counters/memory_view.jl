# The memory view of the counter study's kernels, from GPUDiagnostics 0.9 (WP-091): what each
# kernel of a step keeps in local memory and why (static: the machine code's local accesses per
# source line, spills tagged, and the private arrays the optimized IR kept), how often those
# accesses ran and what the caches did with them (measured: Nsight Compute's per-instruction
# `:traffic` counters and the `:caches` counters of the same collection, joined onto the listing),
# and each kernel's device time without a profiler (CUPTI launch records).
#
# `workload.jl` and `reverse.jl` call `memory_view` with `mode=analyse`, in a process without ncu,
# after `study.jl collect` ran the cell's `traffic` collection and exported its source page: the
# join needs the listing from a compilation in the analysing process. `study.jl` takes
# `TRAFFIC_OPTS` from here, so that the collection and the provenance its reader states are built
# from the same keywords.
#
# Paths in the output are made repository- or package-relative (`site_file`): the published
# `memory.json` holds no machine path.
using GPUDiagnostics
using GPUDiagnostics: NsightCompute
using JSON

"The keywords of the `traffic` collection, for `hw_counter_command` and `hw_counter_provenance` alike."
const TRAFFIC_OPTS = (; set = (:traffic, :caches), profile_from_start = false, clock_control = :none)
"The source page of the `traffic` collection, exported next to it by `study.jl`."
const TRAFFIC_SOURCE = "traffic_source.csv"

const COUNTERS_REPO = normpath(joinpath(@__DIR__, "..", ".."))

"""
A source file as the output may name it: relative to the repository, `<Package>/<path>` for an
installed package (the depot's `packages/<Package>/<slug>/` dropped), Julia's own files as the
line table gives them (`./float.jl`), anything else by its base name.
"""
function site_file(f)
    f === missing && return "(no line info)"
    f = String(f)
    startswith(f, COUNTERS_REPO) && return relpath(f, COUNTERS_REPO)
    m = match(r"/packages/([^/]+)/[^/]+/(.*)$", f)
    m === nothing || return string(m[1], "/", m[2])
    m = match(r"/(?:dev|share/julia)/(.*)$", f)
    m === nothing || return m[1]
    return isabspath(f) ? basename(f) : f
end
site_string(file, line) = file === missing ? "(no line info)" : string(site_file(file), ":", line)
stack_strings(stack; n = 6) = [site_string(fr.file, fr.line) for fr in first(stack, n)]

jsonable(x) = x === missing || x === nothing ? nothing : x isa Symbol ? String(x) : x isa AbstractVector ? map(jsonable, x) : x

"The rows of a site table, at most `n`, with relative paths and the stack cut to a few frames."
function site_rows(rows; n = 25)
    map(first(rows, n)) do r
        d = Dict{String,Any}()
        for (k, v) in pairs(r)
            k in (:site, :file, :line, :stack) && continue
            d[String(k)] = jsonable(v)
        end
        d["site"] = site_string(r.file, r.line)
        d["stack"] = stack_strings(r.stack)
        d
    end
end

"An alloca the optimizer kept: its type, size, accesses and reasons, and the user lines of its accesses."
function alloca_row(a)
    lines = unique!([site_string(f.file, f.line) for s in a.sites for f in (isempty(s.stack) ? () : (user_frame(s.stack),)) if f !== nothing])
    Dict{String,Any}("function" => a.function_name, "name" => a.name, "type" => a.type, "bytes" => jsonable(a.bytes),
                     "loads" => a.loads, "stores" => a.stores, "memcpys" => a.memcpys, "dynamic_loads" => a.dynamic_loads,
                     "dynamic_stores" => a.dynamic_stores, "escapes" => a.escapes, "reasons" => String.(a.reasons),
                     "lines" => first(lines, 12))
end

"""
A `KernelTimes` per step and per kernel name (the specializations of one kernel summed): seconds
and launches per step, and the block's wall, busy and summed kernel time per step.
"""
function times_per_step(kt, steps)
    byname = Dict{String,Any}()
    for r in kt.rows
        d = get!(() -> Dict{String,Any}("seconds_per_step" => 0.0, "launches_per_step" => 0.0), byname, r.name)
        d["seconds_per_step"] += r.total_s / steps
        d["launches_per_step"] += r.launches / steps
    end
    per(x) = x === missing ? nothing : x / steps
    return Dict{String,Any}("wall_s_per_step" => kt.wall_s / steps, "busy_s_per_step" => per(kt.busy_s), "kernel_s_per_step" => per(kt.kernel_s),
                            "status" => String(kt.status), "kernels" => byname)
end

"The element types of the device arrays in a kernel's name or signature, in order: `CuDeviceArray<Float32, …>` or `CuDeviceArray{Float32, …}`."
array_eltypes(s) = [m[1] for m in eachmatch(r"CuDevice(?:Array|Vector|Matrix)[<{]([A-Za-z0-9_]+)", s)]

"""
`memory_traffic(m, ics)`, and when two specializations have the same code (the join cannot tell
them apart), the one launch name among them whose device-array element types are those of the
compiled kernel's signature.
"""
function joined_traffic(m, ics, signature)
    try
        return memory_traffic(m, ics)
    catch e
        occursin("does not tell them apart", sprint(showerror, e)) || rethrow()
        want = array_eltypes(signature)
        names = unique(ic.kernel for ic in ics if array_eltypes(ic.kernel) == want)
        ts = [t for t in (try memory_traffic(m, ics; kernel = n) catch; nothing end for n in names) if t !== nothing]
        length(ts) == 1 || rethrow()
        return only(ts)
    end
end

"""
    memory_view(cks, backend; dir, out = joinpath(dir, "memory.json"), meta = Dict())

The memory view of the kernels `cks` (one `compiled_kernels(…; launches = true)` call over the
profiled window): per kernel the resources (`kernel_resources`), the static mix and local sites
(`kernel_instruction_mix`, `memory_sites`, exception paths left out), the kept allocas, and,
when `dir` holds the `traffic` collection and its exported source page, the measured traffic
(`memory_traffic`), its sites by sectors and by executions, and the cache view
(`cache_traffic`); plus the window's `kernel_times`. A step that fails for one kernel is
recorded as that kernel's error, not thrown. Written to `out` as JSON and returned.
"""
function memory_view(cks, backend; dir, out = joinpath(dir, "memory.json"), meta = Dict{String,Any}())
    res = Dict{String,Any}("meta" => meta, "gpudiagnostics" => string(pkgversion(GPUDiagnostics)))
    kt = try
        kernel_times(cks)
    catch e
        res["kernel_times_error"] = sprint(showerror, e)
        nothing
    end
    if kt !== nothing
        res["kernel_times"] = Dict{String,Any}("wall_s" => kt.wall_s, "busy_s" => jsonable(kt.busy_s), "kernel_s" => jsonable(kt.kernel_s),
            "overlap_s" => jsonable(kt.overlap_s), "outside_s" => jsonable(kt.outside_s), "launches" => kt.launches, "status" => String(kt.status),
            "rows" => [Dict{String,Any}("entry" => r.entry, "name" => r.name, "matched" => r.matched, "launches" => r.launches, "total_s" => r.total_s,
                                        "median_s" => r.median_s, "min_s" => r.min_s, "max_s" => r.max_s, "share" => r.share,
                                        "block_sizes" => r.block_sizes) for r in kt.rows])
    end
    src = joinpath(dir, TRAFFIC_SOURCE)
    ics = isfile(src) ? hw_counter_instructions(src) : nothing
    hs = nothing
    if ics !== nothing
        try
            hs = hw_counter_kernels(dir; name = "traffic", provenance = hw_counter_provenance(NsightCompute(); TRAFFIC_OPTS...))
        catch e
            res["caches_error"] = sprint(showerror, e)
        end
    end
    res["measured"] = ics !== nothing
    kernels = Any[]
    for (i, ck) in enumerate(cks)
        k = Dict{String,Any}("entry" => i, "name" => ck.name, "launches" => length(something(ck.launches, ())))
        push!(kernels, k)
        try
            k["resources"] = diagnostics_dict(kernel_resources(backend, ck))
        catch e
            k["resources_error"] = sprint(showerror, e)
        end
        m = try
            kernel_instruction_mix(backend, ck)
        catch e
            k["mix_error"] = sprint(showerror, e)
            continue
        end
        k["mix"] = diagnostics_dict(m)
        user = !is_exception_helper
        k["static_sites"] = site_rows(memory_sites(m; functions = user))
        k["static_hot_loop_sites"] = site_rows(memory_sites(m; functions = user, hot_loop = true))
        k["static_generic_sites"] = site_rows(memory_sites(m; spaces = (:generic,), functions = user); n = 10)
        if m.ir !== nothing
            k["ir"] = diagnostics_dict(m.ir)
            ismissing(m.ir.allocas) || (k["allocas"] = [alloca_row(a) for a in m.ir.allocas if !is_exception_helper(a.function_name)])
        end
        ics === nothing && continue
        t = try
            joined_traffic(m, ics, ck.signature)
        catch e
            k["traffic_error"] = sprint(showerror, e)
            continue
        end
        k["traffic"] = diagnostics_dict(t)
        k["traffic_ordinals"] = collect(t.ordinals)
        k["measured_sites"] = site_rows(memory_sites(t; spaces = (:local, :global), functions = user))
        k["measured_local_sites"] = site_rows(memory_sites(t; spaces = (:local,), by = :executed, functions = user))
        hs === nothing && continue
        try
            h = only(filter(h -> h.kernel == t.kernel, hs))
            c = cache_traffic(h; traffic = t)
            k["caches"] = diagnostics_dict(c)
        catch e
            k["caches_error"] = sprint(showerror, e)
        end
    end
    res["kernels"] = kernels
    mkpath(dirname(abspath(out)))
    open(io -> JSON.print(io, res, 1), out, "w")
    println("memory_view: ", length(kernels), " kernels, measured ", ics !== nothing, " -> ", out)
    return res
end
