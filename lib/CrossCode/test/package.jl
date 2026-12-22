# The package itself (WP-113). Included by runtests.jl.
using Aqua

@testset "T-1460 CrossCode passes Aqua's checks and depends on no simulation code [A6, A9, WP-113]" begin
    Aqua.test_all(CrossCode)
    # what the generators and readers need, and nothing that loads ParticleMesh or the LWFA layer,
    # so a change there does not run this suite (CI picks suites from these files); Wakefields only
    # as the weak dependency of the LWFA extension, which this suite does not load
    project = TOML.parsefile(joinpath(pkgdir(CrossCode), "Project.toml"))
    @test Set(keys(project["deps"])) == Set(["Dates", "HDF5", "JSON", "RunManifests", "SHA", "Statistics", "TOML"])
    @test Set(keys(project["weakdeps"])) == Set(["Wakefields"])
    @test project["extensions"] == Dict("CrossCodeWakefieldsExt" => "Wakefields")
    @test Base.get_extension(CrossCode, :CrossCodeWakefieldsExt) === nothing
    @test !any(id -> startswith(id.name, "ParticleMesh") || id.name == "Wakefields", keys(Base.loaded_modules))   # nor through a dependency
end

# The variants of a case that prepare_run is asked for: the builds, layouts, modes and budget that
# the command line offers, on every case, refusals included.
const SMILEI_VARIANTS = (("cpu", (;)), ("gpu", (; gpu = true)), ("gpu-nofast", (; gpu = true, fastmath = false)),
                         ("p4x4", (; patches = (4, 4))), ("loadcheck", (; load_check = true)),
                         ("loadcheck-gpu", (; load_check = true, gpu = true)), ("budget", (; budget = 100)))
const PICONGPU_VARIANTS = (("fp64", (;)), ("fp32", (; precision = "Float32")), ("budget", (; budget = 100)))

"Every file of a prepared run directory but its manifest, by SHA-256, under `key/`."
function record_run!(out, key, dir)
    for (root, _, fs) in walkdir(dir), f in fs
        f == "manifest.toml" && continue
        p = joinpath(root, f)
        out[key * "/" * relpath(p, dir)] = bytes2hex(sha256(read(p)))
    end
end

"`prepare_run` of one variant, recorded, or the start of the error it refuses the variant with."
function record_variant!(out, key, prepare)
    try
        record_run!(out, key, prepare())
    catch e
        out[key] = "error: " * first(sprint(showerror, e), 200)
    end
end

@testset "T-1461 every case's generated namelists, decks and run scripts are those recorded before the move [A4, A5, WP-113]" begin
    recorded = TOML.parsefile(joinpath(@__DIR__, "generated-hashes.toml"))
    out = Dict{String,Any}()
    runs = mktempdir()
    cases = sort([splitext(f)[1] for f in readdir(joinpath(CC, "cases")) if endswith(f, ".toml")])
    for c in cases
        two = load_case(c)["schema"] == 2
        for (tag, kw) in (two ? SMILEI_VARIANTS : SMILEI_VARIANTS[1:1])
            record_variant!(out, "smilei/$c/$tag", () -> SmileiDeck.prepare_run(c; tag = "smilei-$c-$tag", runs, kw...))
        end
        for (tag, kw) in PICONGPU_VARIANTS
            record_variant!(out, "picongpu/$c/$tag", () -> PIConGPUDeck.prepare_run(c; tag = "picongpu-$c-$tag", runs, kw...))
        end
    end
    @test length(out) == length(recorded) > 800
    @test sort(collect(keys(out))) == sort(collect(keys(recorded)))
    @test [k for k in keys(recorded) if get(out, k, nothing) != recorded[k]] == String[]
    # the record covers what it claims: namelists, .param files, run scripts and the refusals
    @test count(k -> endswith(k, "namelist.py"), keys(recorded)) > 100   # seeded cases: one per seed
    @test count(k -> occursin("/params/", k), keys(recorded)) > 100
    @test count(k -> endswith(k, "run.sh"), keys(recorded)) == 46         # one per variant that is not refused
    @test count(v -> startswith(v, "error: "), values(recorded)) == 10
end
