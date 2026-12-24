include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
const RUNS = "scripts/runs"
const KW = (; ppl = 16, nt = 1, float = Float32, backend = CUDABackend(), grad = false, objective = "quality_born", wait = 36.0, tail = 1e-3, length_wavelengths = 18, rows = 160)
out = mkpath(joinpath(RUNS, "wp118-pulse3d-dopant-f200-after"))
function plain(id, x; kw...)
    try
        r = pulse3_run_point(x; KW..., kw...)
        r["id"] = id; r["settings"] = Dict(string(k) => string(v) for (k, v) in kw)
        open(io -> JSON.print(io, r, 1), joinpath(out, id * ".json"), "w")
        println(id, ": S_born ", r["quality_born"], " S ", r["quality"], " Q ", r["quality_born_charge"], " E ", r["quality_born_energy"], " dE ", r["quality_born_width"], " J_plasma ", r["J_plasma"], " w_plasma ", r["weight_plasma"], " dark ", r["dark_weight"], " a0 ", r["a0"], " launched ", r["launched_interior"], "  ", round(r["seconds"]; digits = 1), " s")
        return r["quality_born"]
    catch e
        println(id, ": ", first(sprint(showerror, e), 300)); return NaN
    finally
        flush(stdout); GC.gc(); CUDA.reclaim()
    end
end
function best(dir)
    recs = [JSON.parsefile(f) for f in readdir(joinpath(RUNS, dir, "points"); join = true)]
    return recs[argmax([r["J"] for r in recs])]
end
near, far = best("wp118-pulse3d-dopant-f200"), best("wp118-pulse3d-dopant-f200-far")
f140 = [140.0; zeros(8); -0.04132073904580334; 0; 0; 22.79976053435119; -76.40754266274494]
for (name, x) in ("near" => Float64.(near["free"]), "far" => Float64.(far["free"]), "f140" => f140, "reference" => collect(Float64, PCASE3.x0))
    println(name, " at ", x)
    for k in 0:3
        plain("$name-p$k", x; phase = π * k / 4)
    end
end
top = near["J"] >= far["J"] ? near : far
x = Float64.(top["free"])
println("checks at ", x, " J ", top["J"], " gradient ", top["gradient"][[1, 10, 13, 14]])
plain("wide", x; rows = 224)
plain("ppc2", x; ppc = (4, 1, 1))
plain("ppl24", x; ppl = 24)
if isnan(plain("nt2", x; nt = 2))
    plain("nt2-rows128", x; nt = 2, rows = 128)
    plain("nt1-rows128", x; rows = 128)
end
coords = BoxCoords(PULSE3_BOX)
z, gz = z_of(coords, x), grad_z(coords, z_of(coords, x), Float64.(top["gradient"]))
g = sqrt(sum(abs2, gz))
for (q, d) in enumerate((gz ./ g, random_direction(1; free = [1, 10, 13, 14]))), s in (3, 5, 7, 9)
    h = 2.0^-s
    a, b = plain("fd-d$q-s$s-p", free_of(coords, z .+ h .* d)), plain("fd-d$q-s$s-m", free_of(coords, z .- h .* d))
    println("direction $q step 2^-$s: central difference ", (a - b) / 2h, " gradient ", sum(gz .* d))
end
println("AFTER DONE")
