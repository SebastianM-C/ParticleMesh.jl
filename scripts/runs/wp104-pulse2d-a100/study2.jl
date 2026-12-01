# WP-104: the dopant's and the plasma's particle counts apart, Tong-Lin, every setting in one process.
include("/workspace/pm/scripts/optim/pulse2d_opt.jl")
opt_backend("cuda")
const D = "scripts/runs/optim-pulse2d-opt-4080"
for (a, b) in ((2, 2), (2, 4), (4, 1)), (pw, g) in ((7, 1), (10, 2))
    o, _ = parse_options(["backend=cuda", "points=best,reference", "power=$pw", "grad=$g", "law=tong-lin", "ppc=$a", "ion_ppc=$b"], PULSE_CHECK_DEFAULTS)
    t = @elapsed Base.invokelatest(main_pulse_check, D, o)
    println("setting ppc=$a ion_ppc=$b power=$pw grad=$g done in ", round(t; digits = 1), " s"); flush(stdout)
end
println("STUDY2-DONE")
