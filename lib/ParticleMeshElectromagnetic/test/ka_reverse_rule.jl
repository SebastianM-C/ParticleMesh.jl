# WP-098: scripts/enzyme/ka_reverse_rule.jl, the one patch of KernelAbstractions' Enzyme reverse rule
# for kernels that every reverse gradient of scripts/enzyme/ runs through (#546). T-1330 checks its
# guard and its options in this process, without installing it; T-1331 runs its worker
# (scripts/enzyme/test/ka_reverse_rule_worker.jl) in a subprocess on the CPU backend, since the
# patch replaces the rule for every kernel of the process it is installed in; T-1332's body runs the
# same worker on CUDA (gpu.jl), with one engine step against a forward-mode dual.

const KA_RULE_FILE = joinpath(REPO, "scripts", "enzyme", "ka_reverse_rule.jl")
const KA_RULE_WORKER = joinpath(REPO, "scripts", "enzyme", "test", "ka_reverse_rule_worker.jl")
"The patch's functions, included into a module of their own, never installed in this process."
module KARule
include(joinpath(@__DIR__, "..", "..", "..", "scripts", "enzyme", "ka_reverse_rule.jl"))
end

"""
    ka_rule_worker(where, args...) -> (; ok, values, log)

Run the worker on `where` ("cpu" or "cuda") with `args` in a fresh process of this test
environment, and collect its `KARULE|key|value` lines.
"""
function ka_rule_worker(where, args...)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $KA_RULE_WORKER $where $args`
    buf = IOBuffer()
    ok = success(pipeline(ignorestatus(cmd); stdout = buf, stderr = buf))
    log = String(take!(buf))
    values = Dict{String,String}()
    for l in eachline(IOBuffer(log))
        startswith(l, "KARULE|") || continue
        _, k, v = split(l, "|"; limit = 3)
        values[k] = v
    end
    (ok && get(values, "done", "") == "true") || println(log)
    return (; ok, values, log)
end

"The installation's checks of the worker on `where` with the switches `ow` and `kc` (common.jl took them out of ARGS, `rest` is left)."
function check_ka_rule_install(v, where, ow, kc, rest = "")
    @test v["unpatched_refuses"] == "true"               # KernelAbstractions' own rule refuses an Active argument
    @test v["installed"] == "$ow;$kc" && v["same_options_again"] == "true" && v["other_options_refused"] == "true"
    @test v["args_left"] == strip("$where $rest")
    # under overwritten=all every non-Active argument counts as overwritten, under enzyme Enzyme's own (none here)
    @test v["modified_between"] == (ow == "all" ? "(true, false, true, false)" : "(false, false, false, false)")
    @test (v["constify_from"] == "ka_reverse_rule.jl") == (kc == "plain")
    @test v["manifest"] == join(("true", ow, kc, pkgversion(KARule.KernelAbstractions), pkgversion(KARule.Enzyme),
                                 pkgversion(KARule.EnzymeCore), "true"), ";")
end

"The checks of the worker's results that hold on every backend (#546's examples through the patch)."
function check_ka_rule_worker(v, where)
    check_ka_rule_install(v, where, "all", "plain")
    @test v["mwe1_da"] == "10.0f0" && v["mwe1_dsb"] == "30.0f0"          # #546's expected adjoints, exactly
    @test parse(Float64, v["toy_da_rel"]) <= 1e-5 && parse(Float64, v["toy_dsb_rel"]) <= 1e-5
    @test v["toy_dsc"] == "3000.0f0"                     # Σ s.n·ȳ over 1000 threads
    @test v["toy_dsn"] == "0"                            # an integer field: no adjoint
    @test v["complex_dz"] == "10.0f0 + 30.0f0im"         # a complex field's adjoint summed, not the first thread's
    @test v["empty_launch"] == "(0.0f0, 0.0f0, 0.0f0)"    # no thread, zero adjoints
    @test v["mwe2_dv"] == "Float32[0.5, 0.5, 0.5, 0.5]"  # #546's second example: the array's adjoint c·ȳ
    # its scalar's adjoint (10 in #546) is dropped by the patch, and the manifest names the kernel
    @test v["mwe2_dc"] == "0.0f0"
    @test occursin("km!", v["dropped"]) && occursin(":: P", v["dropped"])
end

@testset "T-1330 the Enzyme patch accepts the manifest's Enzyme, EnzymeCore and KernelAbstractions and refuses any other version, a changed extension and the old patch variables; its switches are driver options [A4, WP-098]" begin
    # the versions of this environment are the checked ones: a dependency update that changes them
    # fails here until T-1332 has run with the new versions on a GPU and KA_RULE_CHECKED lists them
    v = KARule.ka_rule_versions()
    @test KARule.ka_rule_refusal(v) === nothing
    @test v.enzyme == pkgversion(KARule.Enzyme) && v.kernelabstractions == pkgversion(KARule.KernelAbstractions)
    for f in ("EnzymeExt.jl", "EnzymeCore08Ext.jl")
        @test bytes2hex(open(KARule.sha256, joinpath(pkgdir(KARule.KernelAbstractions), "ext", f))) == KARule.KA_RULE_CHECKED.ext_sha256[f]
    end
    # the installation refuses what the guard refuses, before it changes anything
    bad = merge(v, (; enzyme = v"0.13.222"))
    @test_throws ErrorException KARule.install_ka_reverse_rule!(; versions = bad)
    @test KARule.KA_RULE_STATE[] === nothing
    for (k, other) in ((:enzyme, v"0.13.222"), (:enzymecore, v"0.8.29"), (:kernelabstractions, v"0.10.9"))
        msg = KARule.ka_rule_refusal(merge(v, NamedTuple{(k,)}((other,))))
        @test msg isa String && occursin("$k $other", msg) && occursin("T-1332", msg)
    end
    changed = merge(v, (; ext_sha256 = merge(v.ext_sha256, Dict("EnzymeCore08Ext.jl" => "0"^64))))
    @test occursin("ext/EnzymeCore08Ext.jl", KARule.ka_rule_refusal(changed))
    # the options: taken out of the driver's arguments, defaults all and plain, bad values refused
    args = ["grad", "ppl=16", "overwritten=enzyme", "kaconst=ka", "c=12"]
    @test KARule.ka_rule_options!(args; env = Dict{String,String}()) == (; overwritten = :enzyme, kaconst = :ka)
    @test args == ["grad", "ppl=16", "c=12"]
    @test KARule.ka_rule_options!(["fast", "4"]; env = Dict{String,String}()) == (; overwritten = :all, kaconst = :plain)
    @test_throws ArgumentError KARule.ka_rule_options!(["overwritten=some"]; env = Dict{String,String}())
    @test_throws ArgumentError KARule.ka_rule_options!(["kaconst=yes"]; env = Dict{String,String}())
    for k in ("PM_ENZYME_PATCH", "PM_ENZYME_ALL_OVERWRITTEN", "PM_ENZYME_NO_CONST")
        @test_throws ErrorException KARule.ka_rule_options!(String[]; env = Dict(k => "1"))
    end
    @test_throws ArgumentError KARule.install_ka_reverse_rule!(; overwritten = :some)
    # not installed here: the manifest says so
    @test KARule.ka_rule_manifest()["installed"] == false
    # no driver chooses a file through an environment variable any more
    # (spike/trapped_pieces.jl is WP-088's probe, which that thread moves to scripts/enzyme/probes/ and switches)
    for (dir, _, files) in walkdir(joinpath(REPO, "scripts", "enzyme")), f in joinpath.(dir, files)
        endswith(f, r"\.(jl|sh)") && f != KA_RULE_FILE && !endswith(f, joinpath("spike", "trapped_pieces.jl")) || continue
        @test !occursin("PM_ENZYME_PATCH", read(f, String))
    end
end

@testset "T-1331 through the Enzyme patch on the CPU backend, #546's Active scalar and struct get their exact adjoints, a struct of an array and a scalar keeps the array's and the dropped scalar is recorded [A3, A4, WP-098]" begin
    w = ka_rule_worker("cpu")
    @test w.ok && get(w.values, "done", "") == "true"
    w.ok && check_ka_rule_worker(w.values, "cpu")
    # the other two switches, through the drivers' options
    q = ka_rule_worker("cpu", "quick", "overwritten=enzyme", "kaconst=ka")
    @test q.ok && get(q.values, "done", "") == "true"
    q.ok && check_ka_rule_install(q.values, "cpu", "enzyme", "ka", "quick")
end

"""
    body_T1332(be)

On CUDA (gpu.jl): the worker's checks of T-1331, and one engine step, the 2D step with a laser
antenna in vacuum, whose reverse gradient with respect to the laser's a₀ through the patch (the
antenna's kernel takes the laser as an Active struct) equals a forward-mode dual's to `C·eps`.
"""
function body_T1332(be)
    w = ka_rule_worker("cuda")
    @test w.ok && get(w.values, "done", "") == "true"
    w.ok || return
    v = w.values
    check_ka_rule_worker(v, "cuda")
    C = emC("T-1332")
    for k in (1, 3)
        @test parse(Float64, v["step$(k)_J_gap"]) == 0                   # the dual's value is the plain run's
        @test abs(parse(Float64, v["step$(k)_fwd"])) > 0                 # the antenna radiates: a₀ reaches J
        @test record!("T-1332 k=$k", Float64, parse(Float64, v["step$(k)_rel"]) / eps(Float64)) <= C
        @test record!("T-1332 quadratic k=$k", Float64, parse(Float64, v["step$(k)_quadratic"]) / eps(Float64)) <= C   # J ∝ a₀² in vacuum
    end
end
