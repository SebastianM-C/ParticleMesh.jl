# The command line of CrossCode's PIConGPU generator (lib/CrossCode/src/picongpu.jl, module PIConGPUDeck):
#
#   julia +1.13 --project=scripts scripts/crosscode/picongpu.jl prepare <case> [tag] [--precision Float32] [--budget <s>]
#   julia +1.13 --project=scripts scripts/crosscode/picongpu.jl params <case> [--precision Float32]
#
# `prepare` writes scripts/runs/<tag>/ (PIConGPUDeck.prepare_run, which says what is in it) and
# prints the directory; `params` prints the generated .param files.

using CrossCode.PIConGPUDeck
using CrossCode.SmileiDeck: cli_options, load_case

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = get(ARGS, 1, "")
    rest, opts = cli_options(ARGS[2:end], ("--precision", "--budget"))
    prec = get(opts, "--precision", nothing)
    budget = haskey(opts, "--budget") ? parse(Int, opts["--budget"]) : nothing
    if cmd == "prepare" && length(rest) >= 1
        println(prepare_run(rest[1]; tag = get(rest, 2, nothing), precision = prec, budget))
    elseif cmd == "params" && length(rest) >= 1
        for (n, t) in sort(collect(param_files(load_case(rest[1]); precision = prec)))
            println("=== ", n); print(t)
        end
    else
        println(stderr, "usage: picongpu.jl prepare <case> [tag] [--precision Float32] [--budget <seconds>] | params <case>")
        exit(2)
    end
end
