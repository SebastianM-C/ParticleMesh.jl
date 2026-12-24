# Tests of WP-123's driver (T-1573, T-1574), included by runtests.jl and runnable alone:
#   julia +1.13 --project=scripts -t 4 scripts/optim/test/pulse3d_bayes.jl
using Test
include(joinpath(@__DIR__, "..", "pulse3d_bayes.jl"))

"A quadratic in place of the 3D case, with its maximum 1 at `BAYES3_TOP`: a plain run takes 2 s, one with the gradient 10 s by its record."
const BAYES3_TOP = [100.0; zeros(8); -0.05; zeros(2); 8.0; -10.0]
function bayes3_point(x; grad, directions = 1:14, kw...)
    q = (x .- BAYES3_TOP) ./ PULSE3_BOX.scale
    g = zeros(14)
    g[directions] = (-2 .* q ./ PULSE3_BOX.scale)[directions]
    return Dict{String,Any}("J" => 1 - sum(abs2, q), "free" => collect(Float64, x), "gradient" => grad ? g : nothing, "seconds" => grad ? 10.0 : 2.0)
end

@testset "T-1573 the 3D Bayesian driver: the gradient's starts and box, held parameters, a budget in the runs' seconds, and a search that continues from its records [WP-123]" begin
    options(a...) = first(parse_options(["backend=cpu", "starts=r1,r2", "budget=70", a...], PULSE3_BAYES_DEFAULTS))
    o = options("free=focus,z12,gdd,tod")
    asked = Any[]
    point(x; kw...) = (push!(asked, (; x = collect(x), kw...)); bayes3_point(x; kw...))
    dir = joinpath(mktempdir(), "run")
    main_pulse3_bayes(dir, o; point)
    grads = first(parse_options(["starts=r1,r2", "free=focus,z12,gdd,tod"], PULSE3_OPT_DEFAULTS))
    free = [1, 10, 13, 14]
    held = setdiff(1:14, free)
    for (k, name) in enumerate(("r1", "r2"))
        r = JSON.parsefile(joinpath(dir, name, "result.json"))
        @test r["start"] == opt_starts3(grads)[Symbol(name)] ≈ r["path"][1]["free"] && r["seed"] == k         # L-BFGS-B's start is the first point
        @test r["points_run"] == length(r["path"]) == 35 && r["path"][end]["seconds"] == 70.0                 # 35 runs of 2 s
        @test all(q -> q["free"][held] == collect(PCASE3.x0)[held] && all(PULSE3_BOX.lo .<= q["free"] .<= PULSE3_BOX.hi), r["path"])
        @test r["J"] == maximum(q["J"] for q in r["path"]) > 0.999 && r["free"] ≈ [q["free"] for q in r["path"]][argmax([q["J"] for q in r["path"]])]
        @test 0 < r["host_seconds"] && length(r["expected_improvement"]) == 35 - 9
    end
    @test asked[1].x == collect(PCASE3.x0) && all(a -> !a.grad && a.objective == "trapped" && a.ppl == 16, asked)
    @test length(asked) == 1 + 70 && length(readdir(joinpath(dir, "points"))) == 70                             # the warm-up run leaves no record
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))
    @test m["work_package"] == "WP-123" && m["parameters"]["budget"] == 70.0 && occursin("dimension", m["parameters"]["optimizer"])
    # stopped and continued: the same path, and only the missing points are run
    path(n) = [q["free"] for q in JSON.parsefile(joinpath(dir, n, "result.json"))["path"]]
    before = path("r2")
    rm(joinpath(dir, "r2", "result.json"))
    foreach(q -> rm(joinpath(dir, "points", point_key(q) * ".json")), before[31:end])
    empty!(asked)
    main_pulse3_bayes(dir, o; point)
    @test path("r2") == before && [a.x for a in asked[2:end]] == before[31:end]
    for (k, v) in ("budget" => 80.0, "free" => "all", "ppl" => 32)
        @test_throws "was run with $k" main_pulse3_bayes(dir, merge(o, Dict(k => v)); point)
    end
    @test_throws ArgumentError main_pulse3_bayes(joinpath(mktempdir(), "none"), options("budget=0"); point)
end

@testset "T-1574 the comparison: the best value so far against the records' seconds, every distinct point once, and the times to a share of the best value either method found [WP-123]" begin
    root = mktempdir()
    gdir, bdir, out = joinpath(root, "gradient"), joinpath(root, "bayes"), joinpath(root, "out")
    asked = Any[]
    point(x; kw...) = (push!(asked, kw); bayes3_point(x; kw...))
    main_pulse3_gradient(gdir, first(parse_options(["backend=cpu", "starts=r1,r2"], PULSE3_OPT_DEFAULTS)); point)
    result = JSON.parsefile(joinpath(gdir, "r1", "result.json"))
    main_pulse3_bayes(bdir, first(parse_options(["backend=cpu", "starts=r1,r2", "budget=64"], PULSE3_BAYES_DEFAULTS)); point)
    @test finished_starts(gdir) == finished_starts(bdir) == ["r1", "r2"]
    g, b = climb(gdir, "r1"), climb(bdir, "r1")
    @test g.points == length(unique(q["key"] for q in result["path"])) && g.seconds == 10.0 .* (1:g.points) && issorted(g.J) && g.J[end] == result["J"]
    @test b.seconds == 2.0 .* (1:32) && b.J[1] == g.J[1] == bayes3_point(random_start3(1); grad = false)["J"]
    c = (; seconds = [10.0, 20.0, 30.0], J = [0.1, 0.5, 0.9], points = 3)
    @test at_time(c, 20.0) == 0.5 && at_time(c, 29.0) == 0.5 && at_time(c, 99.0) == 0.9 && isnan(at_time(c, 9.0))
    @test time_to(c, 0.5) == 20.0 && time_to(c, 0.6) == 30.0 && time_to(c, 0.95) === nothing
    main_pulse3_compare(out, ["14=$gdir,$bdir"])
    rows = split(strip(read(joinpath(out, "pulse3d_bayes.md"), String)), '\n')
    @test length(rows) == 2 + 4 && startswith(rows[3], "| 14 | L-BFGS-B | r1 | $(g.points) | $(round(g.seconds[end] / 60; digits = 1)) |") && startswith(rows[5], "| 14 | Bayesian | r1 | 32 | 1.1 |")
    side = JSON.parsefile(joinpath(out, "pulse3d_bayes.json"))
    @test isfile(joinpath(out, "pulse3d_bayes.png")) && side["14, Bayesian"]["starts"]["r1"]["best_J"] == b.J
    @test side["14, L-BFGS-B"]["median"]["best_J"][end] ≈ (climb(gdir, "r1").J[end] + climb(gdir, "r2").J[end]) / 2
    @test_throws "a set is" main_pulse3_compare(out, ["14=$gdir"])
end
