# Does the untrimmed case's window cut the optima's long front? The metric at start r4's optimum in the case of PR #702, whose window can be longer. Run in a worktree of that branch.
include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
using CUDA
X = ["r4" => [110.0; zeros(8); -0.1; 0; 0; 21.58106000595214; -73.15217238335244]]
for (n, x) in X, phase in (0.0, π / 2), (wait, len, tail) in ((42.0, 14, 5e-2), (72.0, 18, 5e-2), (72.0, 24, 2e-5), (96.0, 30, 2e-5))
    try
        t = @elapsed q = beam_quality(pulse3_state(x; backend = CUDABackend(), wait, length_wavelengths = len, tail, phase))
        println(n, " phase ", round(phase; digits = 2), " wait ", wait, " length ", len, " tail ", tail, ": S = ", q.S, "  ", (; q...), "  ", round(t; digits = 1), " s"); flush(stdout)
    catch e
        println(n, " ", wait, " ", len, ": ", sprint(showerror, e)[1:min(end, 400)]); flush(stdout)
    end
end
println("WINDOW DONE")
