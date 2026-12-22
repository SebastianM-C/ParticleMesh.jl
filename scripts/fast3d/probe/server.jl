# runs /w/in/NN-*.jl files as they appear, in one process
append!(empty!(ARGS), ["run", "cuda"])
include("/w/pm/scripts/fast3d/trapped.jl")
using CUDA
const TABLES = haskey(ENV, "TABLES")        # also run the tables of the first round (02 to 12)
const UA = PMC.UnsafeAtomics
const Adapt = PMC.Adapt
done = Set{String}()
println("server up"); flush(stdout)
while true
    for f in sort(readdir("/w/in"; join = true))
        (endswith(f, ".jl") && !(f in done)) || continue
        push!(done, f)
        t = time()
        open(joinpath("/w/out", basename(f) * ".log"), "w") do io
            redirect_stdio(; stdout = io, stderr = io) do
                try
                    include(f)
                catch e
                    showerror(stdout, e, catch_backtrace())
                end
                println("\nDONE ", round(time() - t; digits = 1), " s")
            end
        end
    end
    sleep(0.5)
end
