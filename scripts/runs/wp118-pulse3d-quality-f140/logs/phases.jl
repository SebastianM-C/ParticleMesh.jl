# Four carrier phases, as plain runs with spectra, at the best recorded point of a start that was stopped before the solver ended. phases.jl <dir> <into> <lowest TOD of the points to pick from>
include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
dir, into, todmin = ARGS[1], ARGS[2], parse(Float64, ARGS[3])
recs = filter(r -> r["free"][end] >= todmin, [JSON.parsefile(f) for f in readdir(joinpath(dir, "points"); join = true)])
best = recs[argmax([r["J"] for r in recs])]
x = Float64.(best["free"])
println("best J = ", best["J"], " at ", x); flush(stdout)
out = mkpath(joinpath(dir, into))
for k in 0:3
    r = pulse3_run_point(x; ppl = 16, nt = 1, float = Float32, backend = CUDABackend(), grad = false, objective = best["objective"], wait = 36.0, tail = 1e-3, length_wavelengths = 18, phase = π * k / 4)
    r["phase"] = π * k / 4
    open(io -> JSON.print(io, r, 1), joinpath(out, "p$k.json"), "w")
    println("p$k: S = ", r["quality"], " dopant ", r["quality_born"], " Q ", r["quality_charge"], " E ", r["quality_energy"], " dE ", r["quality_width"], " dark ", r["dark_weight"], " J_plasma ", r["J_plasma"]); flush(stdout)
end
println("PHASES DONE")
