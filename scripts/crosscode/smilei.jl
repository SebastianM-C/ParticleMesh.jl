# The command line of CrossCode's Smilei generator (lib/CrossCode/src/smilei.jl, module SmileiDeck):
#
#   julia +1.13 --project=scripts scripts/crosscode/smilei.jl prepare <case> [tag] [--budget <s>] [--gpu] [--no-fastmath] [--patches <px>x<py>] [--load-check] [--first-seeds <n>]
#   julia +1.13 --project=scripts scripts/crosscode/smilei.jl namelist <case> [--gpu] [--patches <px>x<py>] [--load-check]
#
# `prepare` writes scripts/runs/<tag>/ (SmileiDeck.prepare_run, which says what is in it) and
# prints the directory; `namelist` prints the namelist of the case's first seed.

using CrossCode.SmileiDeck

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = get(ARGS, 1, "")
    args = collect(ARGS[2:end])
    flag(f) = (i = findfirst(==(f), args); i === nothing ? false : (deleteat!(args, i); true))
    gpu, nofast, load_check = flag("--gpu"), flag("--no-fastmath"), flag("--load-check")
    rest, opts = cli_options(args, ("--budget", "--patches", "--first-seeds"))
    first_seeds = haskey(opts, "--first-seeds") ? parse(Int, opts["--first-seeds"]) : nothing
    budget = haskey(opts, "--budget") ? parse(Int, opts["--budget"]) : nothing
    patches = haskey(opts, "--patches") ? Tuple(parse.(Int, split(opts["--patches"], "x"))) : nothing
    if cmd == "prepare" && length(rest) >= 1
        dir = prepare_run(rest[1]; tag = get(rest, 2, nothing), budget, gpu, fastmath = !nofast, patches, load_check, first_seeds)
        println(dir)
    elseif cmd == "namelist" && length(rest) >= 1
        print(namelist(load_case(rest[1]); gpu, patches, load_check))
    else
        println(stderr, "usage: smilei.jl prepare <case> [tag] [--budget <seconds>] [--gpu] [--no-fastmath] [--patches <px>x<py>] [--load-check] [--first-seeds <n>] | namelist <case> [--gpu] [--patches <px>x<py>] [--load-check]")
        exit(2)
    end
end
