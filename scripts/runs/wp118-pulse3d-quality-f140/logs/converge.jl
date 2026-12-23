# Does the plasma's own injected beam at the focus-140 optimum (start x1 of wp118-pulse3d-quality-f140) survive more cells and particles? Plain runs; prints the metric with and without the plasma's electrons.
include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
const X1 = [140.0; zeros(8); -0.02015754012188864; 0; 0; 11.007453757863392; -27.719266658767438]
runs = [(; ppl = 16, ppc = (2, 1, 1)), (; ppl = 16, ppc = (4, 1, 1)), (; ppl = 16, ppc = (2, 2, 2)), (; ppl = 24, ppc = (2, 1, 1)), (; ppl = 32, ppc = (2, 1, 1))]
for r in runs, phase in (0.0, π / 2)
    try
        t = @elapsed begin
            st = pulse3_state(X1; backend = CUDABackend(), wait = 36.0, length_wavelengths = 18, tail = 1e-3, phase, r...)
            q, b = beam_quality(st), beam_quality(st; plasma = false)
        end
        println(r, " phase ", round(phase; digits = 2), ": S = ", q.S, " Q ", q.charge, " E ", q.energy, " dE ", q.width, " electrons ", q.electrons, " | dopant S = ", b.S, "  ", round(t; digits = 1), " s"); flush(stdout)
        st = nothing; GC.gc(); CUDA.reclaim()
    catch e
        println(r, ": ", sprint(showerror, e)[1:min(end, 400)]); flush(stdout)
    end
end
println("CONVERGE DONE")
