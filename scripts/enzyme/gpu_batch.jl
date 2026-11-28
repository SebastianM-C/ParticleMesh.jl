# A batch of GPU runs of scripts/enzyme/ drivers, each in its own process (a CUDA error leaves its
# context unusable), with nvidia-smi sampling the card beside each. A Julia driver, so that it fits a
# GPU queue that runs only `julia` (it sets the children's environment itself). Run it in a worktree
# of the branch, through the machine's GPU queue or lock:
#     julia +1.13 --startup=no scripts/enzyme/gpu_batch.jl <out dir> <runs file> [instantiate]
# The runs file has one run per line (`#` starts a comment): optional `VAR=value` words, then a
# script under scripts/enzyme/ and its arguments, e.g. `PM_DUAL_TRIG=split probes/dual_start.jl 1 zero 3 32`.
# Every child gets PM_BACKEND=cuda, PM_CUDA_HEAP=1 GiB, the repository and lib/Wakefields on its load path,
# and PM_ENZYME_PATCH=scripts/enzyme/active_reduce.jl while that file exists. Logs, the commit and the
# drivers' run directories (scripts/runs/enzyme-*) land in <out dir>.
using Dates
out, runsfile = abspath(ARGS[1]), abspath(ARGS[2])
W = abspath(joinpath(@__DIR__, "..", ".."))
mkpath(out)
stamp() = Dates.format(now(UTC), "HH:MM:SS")
say(s) = (println("[", stamp(), "] ", s); flush(stdout))
cd(W)
write(joinpath(out, "commit.txt"), read(`git rev-parse HEAD`, String), read(`git log --oneline -3`, String))
smi = Sys.which("nvidia-smi")
smi === nothing || write(joinpath(out, "nvidia-smi-start.txt"), read(ignorestatus(`$smi`), String))
if get(ARGS, 3, "") == "instantiate"
    say("instantiate")
    open(joinpath(out, "instantiate.log"), "w") do io
        run(pipeline(`julia +1.13 --project -e 'using Pkg; Pkg.instantiate(workspace = true)'`; stdout = io, stderr = io))
    end
end
runs = [strip(first(split(l, "#"))) for l in eachline(runsfile)]
filter!(!isempty, runs)
cp(runsfile, joinpath(out, "runs.txt"); force = true)
env = Dict("PM_BACKEND" => "cuda", "PM_CUDA_HEAP" => "1073741824", "JULIA_LOAD_PATH" => "@:$W:$W/lib/Wakefields:@stdlib")
isfile(joinpath(W, "scripts", "enzyme", "active_reduce.jl")) && (env["PM_ENZYME_PATCH"] = "scripts/enzyme/active_reduce.jl")
rundirs() = isdir(joinpath(W, "scripts", "runs")) ? filter(startswith("enzyme-"), readdir(joinpath(W, "scripts", "runs"))) : String[]
before = Set(rundirs())
for (i, r) in enumerate(runs)
    words = split(r)
    vars = Dict(String(first(split(w, "="))) => String(last(split(w, "="; limit = 2))) for w in words if occursin(r"^[A-Z_][A-Z0-9_]*=", w))
    rest = [String(w) for w in words if !occursin(r"^[A-Z_][A-Z0-9_]*=", w)]
    name = lpad(i, 2, '0') * "-" * replace(join(rest, "-"), r"[^A-Za-z0-9_,.-]" => "") * (isempty(vars) ? "" : "-" * join(sort(collect(values(vars))), "-"))
    name = replace(name, ".jl" => "")
    say(r)
    smiproc = smi === nothing ? nothing :
              run(pipeline(`$smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -lms 500`; stdout = joinpath(out, "$name.smi.csv")); wait = false)
    cmd = addenv(`timeout 5400 julia +1.13 --startup=no -t 2 --project=lib/ParticleMeshElectromagnetic/test scripts/enzyme/$(rest[1]) $(rest[2:end])`, merge(env, vars))
    p = open(io -> run(pipeline(ignorestatus(cmd); stdout = io, stderr = io)), joinpath(out, "$name.log"), "w")
    say("$r: exit $(p.exitcode)")
    smiproc === nothing || kill(smiproc)
end
for d in rundirs()
    d in before || cp(joinpath(W, "scripts", "runs", d), joinpath(out, d); force = true)
end
smi === nothing || write(joinpath(out, "nvidia-smi-end.txt"), read(ignorestatus(`$smi`), String))
say("done")
