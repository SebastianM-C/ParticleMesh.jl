# The reverse rule for KernelAbstractions kernels that every reverse gradient of scripts/enzyme/
# runs through comes with the KernelAbstractions fork that this environment pins (#546; the rule's
# own tests are the fork's test/extensions/enzyme.jl), and scripts/enzyme/ka_reverse_rule.jl sets
# its options. T-1330 checks the options and that this environment has the fork's rule, without
# setting it up; T-1331 runs the worker (scripts/enzyme/test/ka_reverse_rule_worker.jl) in a
# subprocess on the CPU backend, since the options hold for every kernel of the process they are
# set in; T-1332's body runs the same worker on CUDA (gpu.jl), with one engine step against a
# forward-mode dual.

const KA_RULE_FILE = joinpath(REPO, "scripts", "enzyme", "ka_reverse_rule.jl")
const KA_RULE_WORKER = joinpath(REPO, "scripts", "enzyme", "test", "ka_reverse_rule_worker.jl")
"The rule's option functions, included into a module of their own, never set up in this process."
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

"The installation's checks of the worker on `where` with the options `ow`, `kc`, `tp`, `sy` (common.jl took them out of ARGS, `rest` is left)."
function check_ka_rule_install(v, where, ow, kc, tp, sy, rest = "")
    @test v["rule_from"] == "true"                       # this KernelAbstractions carries the rule (the fork)
    @test v["installed"] == "$ow;$kc;$tp;$sy" && v["same_options_again"] == "true" && v["other_options_refused"] == "true"
    @test v["args_left"] == strip("$where $rest")
    # under overwritten=all every non-Active argument counts as overwritten, under enzyme Enzyme's own (none here)
    @test v["modified_between"] == (ow == "all" ? "(true, false, true, false)" : "(false, false, false, false)")
    @test (v["constify_from"] == "EnzymeCore08Ext.jl") == (kc == "plain")
    @test v["manifest"] == join(("true", ow, kc, tp, sy, "true", "true"), ";")
end

"The checks of the worker's results that hold on every backend (#546's examples through the rule)."
function check_ka_rule_worker(v, where)
    check_ka_rule_install(v, where, "all", "plain", "columns", "host")
    @test v["mwe1_da"] == "10.0f0" && v["mwe1_dsb"] == "30.0f0"          # #546's expected adjoints, exactly
    @test parse(Float64, v["toy_da_rel"]) <= 1e-5 && parse(Float64, v["toy_dsb_rel"]) <= 1e-5
    @test v["toy_dsc"] == "3000.0f0"                     # Σ s.n·ȳ over 1000 threads
    @test v["toy_dsn"] == "0"                            # an integer field: no adjoint
    @test v["complex_dz"] == "10.0f0 + 30.0f0im"         # a complex field's adjoint summed, not the first thread's
    @test v["empty_launch"] == "(0.0f0, 0.0f0, 0.0f0)"    # no thread, zero adjoints
    @test v["mwe2_dv"] == "Float32[0.5, 0.5, 0.5, 0.5]"  # #546's second example: the array's adjoint c·ȳ
    # its scalar's adjoint (10 in #546) is dropped by the rule, and the manifest names the kernel
    @test v["mwe2_dc"] == "0.0f0"
    @test occursin("km!", v["dropped"]) && occursin(":: P", v["dropped"])
end

@testset "T-1330 this environment's KernelAbstractions is the fork with the reverse rule, whose options are driver options, and the old patch variables are refused [A4, WP-098, WP-107]" begin
    # the workspace's manifest takes KernelAbstractions from the fork, at the commit the test
    # environment's [sources] names, and its Enzyme extension has the rule's options
    src = KARule.ka_rule_source()
    @test get(src, "repo-url", "") == "https://github.com/SebastianM-C/KernelAbstractions.jl"
    pin = KARule.TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["KernelAbstractions"]
    @test get(src, "repo-rev", "") == pin["rev"]
    @test isdefined(KARule.ka_rule_ext(), :set_reverse_options!)
    # the options: taken out of the driver's arguments, defaults all, plain, columns and host, bad values refused
    args = ["grad", "ppl=16", "overwritten=enzyme", "kaconst=ka", "tape=records", "sync=each", "c=12"]
    @test KARule.ka_rule_options!(args; env = Dict{String,String}()) == (; overwritten = :enzyme, kaconst = :ka, tape = :records, sync = :each)
    @test args == ["grad", "ppl=16", "c=12"]
    @test KARule.ka_rule_options!(["fast", "4"]; env = Dict{String,String}()) == (; overwritten = :all, kaconst = :plain, tape = :columns, sync = :host)
    for bad in ("overwritten=some", "kaconst=yes", "tape=rows", "sync=never")
        @test_throws ArgumentError KARule.ka_rule_options!([bad]; env = Dict{String,String}())
    end
    for k in ("PM_ENZYME_PATCH", "PM_ENZYME_ALL_OVERWRITTEN", "PM_ENZYME_NO_CONST")
        @test_throws ErrorException KARule.ka_rule_options!(String[]; env = Dict(k => "1"))
    end
    @test_throws ArgumentError KARule.install_ka_reverse_rule!(; tape = :rows)
    @test KARule.KA_RULE_STATE[] === nothing
    # not set up here: the manifest says so
    @test KARule.ka_rule_manifest()["installed"] == false
    # no driver chooses a file through an environment variable any more
    for (dir, _, files) in walkdir(joinpath(REPO, "scripts", "enzyme")), f in joinpath.(dir, files)
        endswith(f, r"\.(jl|sh)") && f != KA_RULE_FILE || continue
        @test !occursin("PM_ENZYME_PATCH", read(f, String))
    end
end

@testset "T-1331 through the fork's reverse rule on the CPU backend, #546's Active scalar and struct get their exact adjoints, a struct of an array and a scalar keeps the array's and the dropped scalar is recorded [A3, A4, WP-098, WP-107]" begin
    w = ka_rule_worker("cpu")
    @test w.ok && get(w.values, "done", "") == "true"
    w.ok && check_ka_rule_worker(w.values, "cpu")
    # the other options, through the drivers' options
    q = ka_rule_worker("cpu", "quick", "overwritten=enzyme", "kaconst=ka", "tape=records", "sync=each")
    @test q.ok && get(q.values, "done", "") == "true"
    q.ok && check_ka_rule_install(q.values, "cpu", "enzyme", "ka", "records", "each", "quick")
end

"""
    body_T1332(be)

On CUDA (gpu.jl): the worker's checks of T-1331, and one engine step, the 2D step with a laser antenna in vacuum, whose reverse gradient with respect to the
laser's a₀ (the antenna's kernel takes the laser as an Active struct) equals a forward-mode dual's
to `C·eps`.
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
