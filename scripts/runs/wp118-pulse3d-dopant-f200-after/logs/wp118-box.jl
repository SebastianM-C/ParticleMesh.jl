include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
X(f, z12, gdd, tod) = [f; zeros(8); z12; 0; 0; gdd; tod]
const POINTS = ["reference" => X(80.0, 0.0, 0.0, 0.0), "f110" => X(110.0, -0.1, 21.58106000595214, -73.15217238335244),
                "f140" => X(140.0, -0.04132073904580334, 22.79976053435119, -76.40754266274494), "f150" => X(150.0, -0.04132073904580334, 22.79976053435119, -76.40754266274494)]
for (name, x) in POINTS, rows in (128, 160, 192, 224), phase in (0.0, π / 2)
    try
        r = pulse3_run_point(x; nt = 1, ppl = 16, float = Float32, backend = CUDABackend(), objective = "quality_born", wait = 36.0, tail = 1e-3, length_wavelengths = 18, rows, phase, grad = false)
        println("$name rows $rows phase ", round(phase; digits = 2), ": S_born ", r["quality_born"], " S ", r["quality"], " Q_born ", r["quality_born_charge"], " w_plasma ", r["weight_plasma"], " J_plasma ", r["J_plasma"], " electrons ", r["quality_electrons"], " launched ", r["launched_interior"], " dark ", r["dark_weight"], "  ", round(r["seconds"]; digits = 1), " s")
    catch e
        println("$name rows $rows phase $phase: ", first(sprint(showerror, e), 300))
    end
    flush(stdout); GC.gc(); CUDA.reclaim()
end
println("BOX DONE")
