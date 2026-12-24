"""
    RunManifests

The provenance of a run (F3): `manifest.toml` next to a run's outputs, with the commit it ran
(and the SHA-256 of every tracked file that differed from it), the SHA-256 of every input that
the commit does not fix, the hardware of the backend it ran on, and whatever the caller adds
(parameters, the container image, wall times). [`run_dir`](@ref) makes a script's run directory
with its manifest; [`write_manifest`](@ref) writes or extends one,
[`read_manifest`](@ref) reads it back, [`file_hash`](@ref) is the hash it records,
[`git_commit`](@ref) the commit; [`backend_named`](@ref) is the KernelAbstractions backend a script's
command line names and [`hardware`](@ref) what a manifest records about it;
[`image_from_header`](@ref) reads a run's container image from its log, and
[`stamp_interval`](@ref) and [`stamp_intervals`](@ref) its wall times from the time stamps a
container writes.
"""
module RunManifests

import Dates

using SHA: sha256
using TOML
using Dates: now, UTC
using KernelAbstractions: KernelAbstractions, CPU

export file_hash, write_manifest, read_manifest, git_commit, image_from_header, stamp_interval, stamp_intervals

"""
    backend_named(name) -> KernelAbstractions backend

The backend a script's command line names: `"cpu"` is `KernelAbstractions.CPU()`, `"cuda"` is
`CUDACore.CUDABackend()` once CUDACore is loaded (the extension `RunManifestsCUDACoreExt` adds
it, and refuses a machine where CUDA is not functional), and `"rocm"` is `AMDGPU.ROCBackend()` once
AMDGPU is loaded, in the same way. A script that can run on CUDA loads
CUDACore at its top level (`using CUDACore`), before any of its functions run, so that every
method of the backend is older than the calls that use it. Not exported, like [`hardware`](@ref):
scripts name them (`using RunManifests: backend_named, hardware`).
"""
backend_named(name::AbstractString) = backend_named(Val(Symbol(name)))
backend_named(::Val{:cpu}) = CPU()
backend_named(::Val{name}) where {name} =
    throw(ArgumentError(name === :cuda ? "backend cuda: load CUDACore at the top level of the script (`using CUDACore`) first" :
                        name === :rocm ? "backend rocm: load AMDGPU at the top level of the script (`using AMDGPU`) first" :
                        "backend $name: the backends are cpu, cuda and rocm"))

"The host's part of [`hardware`](@ref): CPU model, thread count and Julia version."
host_hardware() = Dict{String,Any}("cpu" => Sys.cpu_info()[1].model, "threads" => Threads.nthreads(), "julia" => string(VERSION))

"""
    hardware(backend) -> Dict

What a manifest records about the machine a run used on `backend`: `"backend"` (a label such as
`"KernelAbstractions CPU"`), `"cpu"` (the host's CPU model), `"threads"` (Julia's thread count)
and `"julia"` (its version), and for CUDA (from the extension) `"gpu"` (the device's name),
`"gpu_total_memory_bytes"` and `"cudacore"` (CUDACore's version), for ROCm the same with `"amdgpu"`.
"""
hardware(be::KernelAbstractions.Backend) = merge!(host_hardware(), Dict{String,Any}("backend" => "KernelAbstractions " * string(nameof(typeof(be)))))
# `CPU` names the POCL backend's type, whose own name says less than the label manifests have always had
hardware(::CPU) = merge!(host_hardware(), Dict{String,Any}("backend" => "KernelAbstractions CPU"))

"""
    file_hash(path) -> String

The SHA-256 of the file at `path`, as 64 lowercase hex digits (a manifest records it as
`"sha256:" * file_hash(path)`).
"""
file_hash(path) = bytes2hex(open(sha256, path))

"""
    git_commit(root) -> (; commit, dirty, commit_source)

The commit of the checkout at `root` and whether tracked files differ from it. Read through
`git` when it can see the repository (`commit_source = "git"`). Otherwise, as in a sandbox or
container that mounts the worktree without the repository's `.git`, from the environment
variable `PM_COMMIT` that the runner sets to the commit it checked out (`"PM_COMMIT"`, and
`dirty` is then `missing`); `"unknown"` (`"none"`) when neither is available.
"""
function git_commit(root)
    commit, commit_source = try
        (readchomp(pipeline(`git -C $root rev-parse HEAD`; stderr = devnull)), "git")
    catch
        c = get(ENV, "PM_COMMIT", "")
        occursin(r"^[0-9a-f]{40}$", c) ? (c, "PM_COMMIT") : ("unknown", "none")
    end
    commit_source == "git" || return (; commit, dirty = missing, commit_source)
    dirty = try
        !isempty(readchomp(`git -C $root status --porcelain --untracked-files=no`))
    catch
        missing
    end
    return (; commit, dirty, commit_source)
end

"""
    tracked_files(root) -> (; clean, changed, top) or nothing

The files that git tracks in the checkout at `root`, as absolute paths under its top directory
`top`: `clean` (a set) those whose content is the commit's, `changed` (sorted) those that differ
from it, deleted and renamed ones included; `nothing` when `git` cannot see a repository there.
"""
function tracked_files(root)
    # both from the top of the checkout, whose paths they then name: ls-files in a subdirectory
    # would list only that directory's files, relative to it
    top, listed, status = try
        top = readchomp(pipeline(`git -C $root rev-parse --show-toplevel`; stderr = devnull))
        (top, readchomp(pipeline(`git -C $top ls-files -z`; stderr = devnull)),
         readchomp(pipeline(`git -C $top status --porcelain -z --untracked-files=no`; stderr = devnull)))
    catch
        return nothing
    end
    tracked = Set(normpath(joinpath(top, f)) for f in split(listed, '\0'; keepempty = false))
    changed = Set{String}()
    entries = split(status, '\0'; keepempty = false)
    i = 1
    while i <= length(entries)
        e = entries[i]
        push!(changed, normpath(joinpath(top, e[4:end])))
        # a rename or copy is followed by the path it came from
        e[1] in ('R', 'C') && (i += 1; push!(changed, normpath(joinpath(top, entries[i]))))
        i += 1
    end
    return (; clean = setdiff(tracked, changed), changed = sort!(collect(changed)), top)
end

"""
    write_manifest(dir; inputs, extra, root, backend) -> path

Write `dir/manifest.toml` with the entries of `extra` (a dictionary, merged at the top level)
and the hash of every file in `inputs` (paths relative to `dir` or absolute) that the commit
does not fix. With `root`, the checkout a run's code comes from, the manifest records the commit
([`git_commit`](@ref)) and, under `changed`, the hash of every tracked file that differs from it,
and the inputs that git tracks unchanged are left out of `inputs`, since the commit fixes them;
the other inputs are recorded relative to `dir` when inside it, else relative to `root` when
inside that, else by the path given. Without `root`, or where git cannot see a repository, every
input is hashed. With `backend`, the manifest records its [`hardware`](@ref). Existing entries of
a manifest in `dir` are kept unless overwritten, so the prepare and analyze steps add to one
manifest.
"""
function write_manifest(dir; inputs = String[], extra = Dict{String,Any}(), root = nothing, backend = nothing)
    path = joinpath(dir, "manifest.toml")
    m = isfile(path) ? TOML.parsefile(path) : Dict{String,Any}()
    files = nothing
    if root !== nothing
        c = git_commit(root)
        m["commit"] = c.commit
        c.dirty === missing ? delete!(m, "dirty") : (m["dirty"] = c.dirty)
        c.commit_source == "git" ? delete!(m, "commit_source") : (m["commit_source"] = c.commit_source)
        files = c.commit_source == "git" ? tracked_files(root) : nothing
        if files === nothing
            delete!(m, "changed")
        else
            m["changed"] = Dict{String,Any}(relpath(f, files.top) => (isfile(f) ? "sha256:" * file_hash(f) : "deleted") for f in files.changed)
        end
    end
    within(f, d) = startswith(f, joinpath(abspath(d), ""))
    hashes = get(m, "inputs", Dict{String,Any}())
    for p in inputs
        full = normpath(isabspath(p) ? p : joinpath(dir, p))
        # git names the checkout by its real path, which a symbolic link in `root` would hide
        files === nothing || realpath(full) in files.clean && continue
        rel = within(full, dir) ? relpath(full, dir) : root !== nothing && within(full, root) ? relpath(full, root) : p
        hashes[rel] = "sha256:" * file_hash(full)
    end
    m["inputs"] = hashes
    m["updated"] = string(now(UTC)) * "Z"
    backend === nothing || merge!(m, hardware(backend))
    merge!(m, extra)
    open(io -> TOML.print(io, m; sorted = true), path, "w")
    return path
end

"""
    run_dir(root, name, script; work_package, prefix, params, case, inputs, backend, extra, dir) -> dir

Make the directory of a run of `script` in the checkout at `root`, write its manifest
([`write_manifest`](@ref)) and return its path: `<root>/scripts/runs/<prefix>-<name>-<timestamp>`
(UTC, to the second; `prefix` is the name of the script's directory by default), or `dir` when
the caller has named one (a request to another machine, a run that continues). The manifest holds
`run_id` (the directory's name), `script` (relative to `root`), `work_package`, `parameters`
(`params`), the commit with the tracked files that differ from it, the [`hardware`](@ref) of
`backend` (the CPU by default) and the entries of `extra`. `case` is the path of the case file the
run reads: an input, and recorded relative to `root` as `case`. `inputs` are the other files it
reads, hashed where the commit does not fix them. A relative path is relative to the working
directory. Not exported: scripts wrap it with their own root.
"""
function run_dir(root, name, script; work_package, prefix = basename(dirname(script)), params = Dict{String,Any}(), case = nothing,
                 inputs = String[], backend = CPU(), extra = Dict{String,Any}(), dir = nothing)
    stamp = Dates.format(now(UTC), "yyyymmddTHHMMSS")
    dir = dir === nothing ? joinpath(root, "scripts", "runs", "$prefix-$name-$stamp") : abspath(dir)
    mkpath(dir)
    entries = Dict{String,Any}("run_id" => basename(dir), "work_package" => work_package, "parameters" => params, "script" => relpath(script, root))
    case === nothing || (entries["case"] = relpath(case, root))
    files = case === nothing ? inputs : [case; inputs]
    write_manifest(dir; root, backend, inputs = map(abspath, files), extra = merge(entries, extra))      # its own relative paths start at `dir`
    return dir
end

"The manifest of the run in `dir`, `dir/manifest.toml` parsed."
read_manifest(dir) = TOML.parsefile(joinpath(dir, "manifest.toml"))

"""
    image_from_header(files...) -> (; name, id)

The container image of a run from the first `# image:` line found in `files` (the runner's
log, whose header reads `# image: <name> id <id>`, or run-smilei.sh's `image.txt`, which reads
`# image: <name> <id>`; `nothing` entries and missing files are skipped). `id` is the bare
64-hex image id, without a `sha256:` prefix; both fields are `"unknown"` when no line is found.
"""
function image_from_header(files...)
    for f in files
        (f === nothing || !isfile(f)) && continue
        for line in eachline(f)
            m = match(r"^#\s*image:\s*(\S+)\s+(?:id\s+)?(?:sha256:)?([0-9a-f]{64})\s*$"i, line)
            m === nothing || return (; name = String(m.captures[1]), id = lowercase(m.captures[2]))
        end
    end
    return (; name = "unknown", id = "unknown")
end

"""
Seconds between a `# <what> start:` line and the first `end:` line after it in a
container.txt, from the last start line before that end (a run that was killed and run again
in a later job, which appends to the file, starts more than once), or nothing.
"""
function stamp_interval(f, start_prefix, end_prefix)
    intervals = stamp_intervals(f, start_prefix, end_prefix)
    return isempty(intervals) ? nothing : first(intervals)
end

"Every start-to-end interval of `stamp_interval` in a container.txt, in order (one per job for the compile)."
function stamp_intervals(f, start_prefix, end_prefix)
    isfile(f) || return Float64[]
    stamp(l, prefix) = Dates.DateTime(strip(l[length(prefix)+1:end])[1:23])
    out, t0 = Float64[], nothing
    for l in eachline(f)
        if startswith(l, start_prefix)
            t0 = stamp(l, start_prefix)
        elseif startswith(l, end_prefix) && t0 !== nothing
            push!(out, (stamp(l, end_prefix) - t0) / Dates.Millisecond(1000))
            t0 = nothing
        end
    end
    return out
end

end
