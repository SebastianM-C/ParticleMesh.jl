include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
const X(f) = [f; zeros(8); -0.04132073904580334; 0; 0; 22.79976053435119; -76.40754266274494]
const KW = (; nt = 1, ppl = 16, float = Float32, backend = CUDABackend(), objective = "quality_born", wait = 36.0, tail = 1e-3, length_wavelengths = 18)
say(a...) = (println(a...); flush(stdout))
for rows in (128, 160), f in (140.0, 150.0, 160.0, 170.0, 180.0, 200.0)
    try
        r = pulse3_run_point(X(f); KW..., rows, grad = false)
        say("rows $rows focus $f: S_born ", r["quality_born"], " S ", r["quality"], " J_plasma ", r["J_plasma"], " launched ", r["launched_interior"], " dark ", r["dark_weight"], " Q ", r["quality_born_charge"], " E ", r["quality_born_energy"], " dE ", r["quality_born_width"], "  ", round(r["seconds"]; digits = 1), " s")
    catch e
        say("rows $rows focus $f: ", first(sprint(showerror, e), 400))
    end
    GC.gc(); CUDA.reclaim()
end
for (rows, chunk) in ((160, 4), (160, 2), (128, 4)), k in 1:2
    try
        t = @elapsed r = pulse3_run_point(X(140.0); KW..., rows, grad = true, chunk, directions = [1, 10, 13, 14])
        say("gradient rows $rows chunk $chunk: ", round(t; digits = 1), " s, S_born ", r["J"], " gradient ", r["gradient"][[1, 10, 13, 14]])
        k == 1 && CUDA.pool_status()
    catch e
        say("gradient rows $rows chunk $chunk: ", first(sprint(showerror, e), 400))
    end
    GC.gc(); CUDA.reclaim()
end
say("PROBE DONE")
