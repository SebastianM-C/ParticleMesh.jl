# The Smilei and PIConGPU columns of the LWFA and ionization cases as CrossCode.LWFA, with their
# methods in CrossCode's extension on Wakefields (WP-113). Included by runtests.jl after ionization.jl.
using CrossCode: CrossCode, LWFA
using SHA: sha256
using TOML

@testset "T-1464 every function of CrossCode.LWFA has its methods in LWFA or in the extension on Wakefields, and the extension holds exactly those that take a case [A9, WP-113]" begin
    ext = Base.get_extension(CrossCode, :CrossCodeWakefieldsExt)
    @test ext isa Module
    fs = [getfield(LWFA, n) for n in names(LWFA) if getfield(LWFA, n) isa Function]
    @test length(fs) == 45
    for f in fs
        @test !isempty(methods(f))
        @test all(m -> m.module === LWFA || m.module === ext, methods(f))
    end
    from_ext = [f for f in fs if all(m -> m.module === ext, methods(f))]
    @test length(from_ext) == 27
    @test smilei_namelist in from_ext && summarize_picongpu_ion in from_ext && spectrum_region in from_ext
    # what needs no case is in LWFA itself, so it works without Wakefields
    @test all(m -> m.module === LWFA, methods(write_summary)) && all(m -> m.module === LWFA, methods(container_seconds))
end

"Every `GlobalRef` in an expression of lowered code."
globalrefs!(out, x) = (x isa GlobalRef && push!(out, x); x isa Expr && foreach(a -> globalrefs!(out, a), x.args); out)

@testset "T-1466 every global name that a method of CrossCode.LWFA or its extension on Wakefields uses, closures included, is defined: the readers of the plasma runs, which no other test runs, find what the scripts' `using Wakefields` gave them [A5, WP-113]" begin
    ext = Base.get_extension(CrossCode, :CrossCodeWakefieldsExt)
    ms = Method[]
    Base.visit(m -> (m.module === ext || m.module === LWFA) && push!(ms, m), Core.methodtable)
    @test length(ms) >= 100
    undefined = sort(unique([(string(m.name), string(g.name)) for m in ms
                             for g in globalrefs!(GlobalRef[], Expr(:block, Base.uncompressed_ir(m).code...)) if !isdefined(g.mod, g.name)]))
    @test isempty(undefined)
    isempty(undefined) || @info "T-1466: undefined names (method, name)" undefined
end

"Every file of the prepared runs under `root` by SHA-256 under `key/`, and of each manifest the generator's keys (not the commit, the time or the machine)."
function record_prepared!(out, key, root)
    for (dir, _, fs) in walkdir(root), f in fs
        p = joinpath(dir, f)
        r = relpath(p, root)
        if f == "manifest.toml"
            m = TOML.parsefile(p)
            for k in ("run_id", "code", "case", "kind", "seed", "generator", "precision", "reference_wavelength_m", "arguments", "layout", "inputs")
                haskey(m, k) && (out[key * "/" * r * "#" * k] = repr(m[k]))
            end
        else
            out[key * "/" * r] = bytes2hex(sha256(read(p)))
        end
    end
    return out
end

@testset "T-1465 the LWFA and ionization generators write the bytes they wrote before CrossCode.LWFA took them: every case, code and medium, and the manifests' generator keys [A5, WP-113]" begin
    want = TOML.parsefile(joinpath(@__DIR__, "generated-hashes.toml"))
    cases = joinpath(@__DIR__, "..", "cases")
    runs = mktempdir()
    got = Dict{String,Any}()
    for f in sort(filter(endswith(".toml"), readdir(cases)))
        name = splitext(f)[1]
        tag = "t1465-$name"
        root = startswith(name, "ionization") ? prepare_ion(joinpath(cases, f), tag; runs) : prepare(joinpath(cases, f), tag; runs)
        record_prepared!(got, name, root)
    end
    @test length(got) == 1039
    @test count(k -> endswith(k, "namelist.py"), keys(got)) == 24 && count(k -> endswith(k, "simulation.param"), keys(got)) == 24
    @test sort(collect(keys(got))) == sort(collect(keys(want)))
    differ = sort([k for k in keys(want) if get(got, k, nothing) != want[k]])
    @test isempty(differ)
    isempty(differ) || @info "T-1465: generated inputs that differ from the record" differ
end
