# The Reference digests of both test suites on one backend, one line per run: what a change that must
# keep the bits compares between two trees, on one machine (A4). Run it in the electromagnetic
# module's test environment of each tree, which picks the tree, and `diff` the two outputs:
#
#   julia +1.13 --project=<tree>/lib/ParticleMeshElectromagnetic/test [-t <n>] scripts/digest/digest.jl [cpu|cuda] [family,...] > digests.txt
#
# The script loads each suite's test/cases.jl (its setup and shared runs, without its testsets) of
# that tree into a module of its own and prints every family of its `DIGEST_FAMILIES` (and of
# `CPU_DIGEST_FAMILIES` on the CPU): `<suite> <family> <fields>`, the fields of one result entry,
# the digest last. `cuda` runs on the GPU of the CUDA test switch (PM_TEST_GPU, test/gpu_switch.jl);
# a list of family names restricts the run to them. Timings go to stderr. A tree from before WP-108
# has no test/cases.jl and cannot be read.

module DigestDriver

const SUITES = (("core", joinpath("lib", "ParticleMeshCore", "test")), ("em", joinpath("lib", "ParticleMeshElectromagnetic", "test")))

"The tree whose electromagnetic test environment is active."
active_tree() = normpath(joinpath(dirname(Base.active_project()), "..", "..", ".."))

"A suite's test/cases.jl, loaded into a new module `name` under `parent`."
function load_suite(parent::Module, name::Symbol, dir)
    m = Core.eval(parent, :(module $name end))
    Base.include(m, joinpath(dir, "cases.jl"))
    return m
end

"One field of a result entry: a type by the suite's label, anything else as `string` prints it."
field(m::Module, x) = x isa Type ? m.type_label(x) : string(x)

"The output lines of one family's result: a line string as it is, a tuple's fields joined by spaces."
entry_line(m::Module, x::AbstractString) = String(x)
entry_line(m::Module, x::Tuple) = join(map(y -> field(m, y), x), " ")

"""
    family_lines(m, f, be) -> Vector{String}

The lines of the family `f` of the suite module `m` on the backend `be`: ParticleMeshCore's
families take the backend as their argument (`CPU_DIGEST_FAMILIES` none), the module's as the
keyword `be`.
"""
function family_lines(m::Module, f, be)
    result = !(f in m.DIGEST_FAMILIES) ? f() : hasmethod(f, Tuple{typeof(be)}) ? f(be) : f(; be)
    return [entry_line(m, x) for x in result]
end

"The families of the suite module `m` that run on `be`, by name, restricted to `only` when it is not empty."
function families(m::Module, be, only)
    fs = m.DIGEST_FAMILIES
    be isa typeof(m.CPU()) && isdefined(m, :CPU_DIGEST_FAMILIES) && (fs = (fs..., m.CPU_DIGEST_FAMILIES...))
    return isempty(only) ? fs : filter(f -> string(nameof(f)) in only, fs)
end

"""
    run(io, suites, be; only = String[])

Print `<suite> <family> <fields>` for every family of the suite modules `suites` (name => module)
that runs on `be`, timings to stderr.
"""
function run(io::IO, suites, be; only = String[])
    for (name, m) in suites, f in families(m, be, only)
        t = @elapsed lines = family_lines(m, f, be)
        foreach(l -> println(io, name, " ", nameof(f), " ", l), lines)
        flush(io)
        println(stderr, name, " ", nameof(f), ": ", length(lines), " lines, ", round(t; digits = 1), " s")
    end
end

"The backend (`cpu` or `cuda`) and the family names of the command line `args`."
function parse_args(args)
    where = isempty(args) ? "cpu" : args[1]
    where in ("cpu", "cuda") || error("digest.jl: the backend is cpu or cuda, not $(repr(where))")
    only = length(args) >= 2 ? String.(split(args[2], ',')) : String[]
    return where, only
end

"Both suites of the tree `tree`, each loaded into a module of its own under this one: `name => module`."
function load_suites(tree = active_tree())
    isfile(joinpath(tree, SUITES[2][2], "cases.jl")) || error("digest.jl: $tree has no test/cases.jl (a tree from before WP-108)")
    return [name => load_suite(@__MODULE__, Symbol(name, "_suite"), joinpath(tree, dir)) for (name, dir) in SUITES]
end

"""
    main(suites, args = ARGS; io = stdout)

Run the command line `args` on the loaded `suites` (`load_suites`). It reads the suite modules'
bindings, so it runs in a top-level statement after the one that loaded them: a function that
made the modules and read them in one call would run in the world before them.
"""
function main(suites, args = ARGS; io = stdout)
    where, only = parse_args(args)
    em = Dict(suites)["em"]
    be = where == "cpu" ? em.CPU() : em.GPU_BACKEND
    be === nothing && error("digest.jl: no GPU: ", em.GPU_SWITCH.reason)
    names = Set(string(nameof(f)) for (_, m) in suites for f in families(m, be, String[]))
    unknown = setdiff(only, names)
    isempty(unknown) || error("digest.jl: no family named $(join(unknown, ", "))")
    println(stderr, "digest.jl: on ", where, " with ", Threads.nthreads(), " thread(s)")
    run(io, suites, be; only)
end

"The suites the command line loaded, for its second statement."
const LOADED = Ref{Any}()

end

# The command line, in two top-level statements: the first checks the arguments and loads the
# suites of the active tree, the second runs in the world that has their modules.
abspath(PROGRAM_FILE) == @__FILE__() && (DigestDriver.parse_args(ARGS); DigestDriver.LOADED[] = DigestDriver.load_suites())
abspath(PROGRAM_FILE) == @__FILE__() && DigestDriver.main(DigestDriver.LOADED[])
