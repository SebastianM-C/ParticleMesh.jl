# ParticleMesh's own Yee against its M4 (WP-079) on WP-065's case, both with the compensated
# gather (WP-068), the check the Smilei study (lowdisp.jl) could make only by proxy (WP-095).
#
#   julia +1.13 --project=scripts scripts/lowdisp/pm_solver.jl <out> <ppl> <ny> Yee|M4 [Float64|Float32] [compensated|plain]
#
# The case of scripts/optim/trapped2d_case.jl at its base point and budget (a₀ = 1.9, the pulse's
# envelope timed on the axis as in the grid campaign of runs/gridppc-gpu), Reference mode, on the
# CPU, with `born_numerics`'s absorbers and the solver chosen here; J is `trapped_energy`. Writes
# <out>/summary.json (J and `trapped_summary`) and the run's manifest.
include(joinpath(@__DIR__, "..", "optim", "trapped2d_case.jl"))
using ParticleMeshElectromagnetic: CompensatedGather, Yee, M4, ionization_lost
using JSON, RunManifests

const REPO = normpath(joinpath(@__DIR__, "..", ".."))

"""
The case's numerics at λ₀/`ppl` with `ny` rows per base row: `born_numerics`'s, Reference mode and
its absorbers, with the field solver `solver_name` (Yee or M4) and the gather `gather_name`
(compensated: `CompensatedGather(k = 1)`; plain: the grid's fields).
"""
function numerics(ppl, ny, solver_name, gather_name)
    solver = solver_name == "M4" ? M4() : solver_name == "Yee" ? Yee() : error("solver: Yee or M4")
    gather = gather_name == "compensated" ? CompensatedGather(; k = 1) : gather_name == "plain" ? nothing : error("gather: compensated or plain")
    return EMNumerics(; mode = Reference(), solver, gather, absorber = PML(; cells = BCASE.pml_y * ny),
                      back_absorber = PML(; cells = max(4, round(Int, BCASE.pml_x_wavelengths * ppl))))
end

function main(out, ppl, ny, solver_name, float, gather_name = "compensated")
    T = float == "Float32" ? Float32 : Float64
    x0 = TCASE.x0
    prob = trapped_problem(T.(x0)...; ppl, ny, law = "adk")     # WP-095's runs had the ADK law (the case's is Tong and Lin's since WP-101)
    num = numerics(ppl, ny, solver_name, gather_name)
    st = EMState(prob, num; record = (), backend = CPU())
    p = params(prob)
    initialize!(st, p)
    t0 = time()
    run!(st, p, prob.nsteps)
    elapsed = time() - t0
    ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot")
    s = trapped_summary(st)
    mkpath(out)
    res = Dict{String,Any}("code" => "ParticleMesh", "solver" => solver_name, "gather" => gather_name, "ppl" => ppl, "ny" => ny,
                           "float" => string(T), "J" => Float64(trapped_energy(st)), "summary" => Dict(string(k) => v for (k, v) in pairs(s)),
                           "dt" => Float64(prob.dt), "nsteps" => prob.nsteps, "seconds" => elapsed, "threads" => Threads.nthreads(),
                           "cpu" => Sys.cpu_info()[1].model)
    open(io -> JSON.print(io, res, 1), joinpath(out, "summary.json"), "w")
    write_manifest(out; root = REPO, extra = Dict{String,Any}("run_seconds" => elapsed, "julia" => string(VERSION), "threads" => Threads.nthreads(),
                                                             "cpu" => Sys.cpu_info()[1].model, "driver" => "scripts/lowdisp/pm_solver.jl",
                                                             "args" => [out, string(ppl), string(ny), solver_name, string(T), gather_name]))
    println(out, " J = ", res["J"], " in ", round(elapsed; digits = 1), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4], length(ARGS) >= 5 ? ARGS[5] : "Float64", length(ARGS) >= 6 ? ARGS[6] : "compensated")
end
