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
        @test all(l -> all(>=(0.02 - 1e-9), l), r["lengthscales"])                                            # lengths, not their logarithms
    end
    @test asked[1].x == collect(PCASE3.x0) && all(a -> !a.grad && a.objective == "trapped" && a.ppl == 16, asked)
    @test length(asked) == 1 + 70 && length(readdir(joinpath(dir, "points"))) == 70                             # the warm-up run leaves no record
    m = TOML.parsefile(joinpath(dir, "manifest.toml"))
    @test m["work_package"] == "WP-123" && m["parameters"]["budget"] == 70.0 && all(occursin(m["parameters"]["optimizer"]), ("dimension", "1024"))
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
    # a finished start is not searched again
    empty!(asked)
    main_pulse3_bayes(dir, o; point)
    @test length(asked) == 1
    # a best point in a corner of the box: every run is a new point, and the budget pays for each
    corner = Dict{String,Any}[]
    store = PointStore(mktempdir(); run = x -> (push!(corner, Dict{String,Any}("free" => x)); Dict{String,Any}("J" => 1 + sum(x[free] ./ PULSE3_BOX.scale[free]), "free" => x, "gradient" => nothing, "seconds" => 2.0)))
    r = bayes_start(store, opt_starts3(grads).r1, mktempdir(); box = pulse3_box(o), free, budget = 80.0, seed = 1)
    @test r["free"][free] == PULSE3_BOX.hi[free] && allunique(q["key"] for q in r["path"]) && r["points_run"] == length(corner) == 40
    # the wall time outside the runs leaves the runs' own out
    slow = PointStore(mktempdir(); run = x -> (sleep(0.05); bayes3_point(x; grad = false)))
    wall = @elapsed r = bayes_start(slow, opt_starts3(grads).r1, mktempdir(); box = pulse3_box(o), free, budget = 24.0, seed = 1)
    @test r["host_seconds"] + 12 * 0.05 <= wall
    @test_throws ArgumentError main_pulse3_bayes(joinpath(mktempdir(), "none"), options("budget=0"); point)
end

"A run directory written by hand: each start's points as (name, seconds, J), in the path's order."
function bayes3_directory(starts; host = nothing, params...)
    d = mktempdir()
    mkpath(joinpath(d, "points"))
    for (n, points) in starts
        mkpath(joinpath(d, n))
        out = Dict{String,Any}("path" => [Dict("key" => "$n$k") for (k, _, _) in points])
        host === nothing || (out["host_seconds"] = host)
        write(joinpath(d, n, "result.json"), JSON.json(out))
        foreach(((k, t, J),) -> write(joinpath(d, "points", "$n$k.json"), JSON.json(Dict("seconds" => t, "J" => J))), points)
    end
    p = Dict{String,Any}(k => 1 for k in ("ppl", "nt", "float", "objective", "free", "wait", "tail", "length_wavelengths", "box", "pulse", "energy", "trapped", "start_points"))
    open(io -> TOML.print(io, Dict("commit" => "0", "cpu" => "a", "parameters" => merge(p, Dict(string(k) => v for (k, v) in params)))), joinpath(d, "manifest.toml"), "w")
    return d
end

@testset "T-1574 the comparison: the best value so far against the records' seconds, every distinct point once, the starts one after another, and only runs of the same case [WP-123]" begin
    root = mktempdir()
    gdir, bdir, out = joinpath(root, "gradient"), joinpath(root, "bayes"), joinpath(root, "out")
    asked = Any[]
    point(x; kw...) = (push!(asked, (; x = collect(x), kw...)); bayes3_point(x; kw...))
    main_pulse3_gradient(gdir, first(parse_options(["backend=cpu", "starts=r1,r2"], PULSE3_GRADIENT_DEFAULTS)); point)
    @test asked[1].grad && asked[1].x == collect(PCASE3.x0) && length(asked) == 1 + length(readdir(joinpath(gdir, "points")))      # the warm-up leaves no record
    result = JSON.parsefile(joinpath(gdir, "r1", "result.json"))
    main_pulse3_bayes(bdir, first(parse_options(["backend=cpu", "starts=r1,r2", "budget=64"], PULSE3_BAYES_DEFAULTS)); point)
    g, b = climb(gdir, "r1"), climb(bdir, "r1")
    @test g.points == length(unique(q["key"] for q in result["path"])) && g.seconds == 10.0 .* (1:g.points) && issorted(g.J) && g.J[end] == result["J"]
    @test b.seconds == 2.0 .* (1:32) && b.J[1] ≈ g.J[1] == bayes3_point(random_start3(1); grad = false)["J"]
    main_pulse3_compare(out, ["14=$gdir,$bdir"])
    side = JSON.parsefile(joinpath(out, "pulse3d_bayes.json"))
    @test isfile(joinpath(out, "pulse3d_bayes.png")) && side["14, Bayesian"]["starts"]["r1"]["best_J"] == b.J
    # by hand, with a point asked for twice, a value below the best and starts of unequal length
    h = bayes3_directory(["r2" => [("a", 60, 0.2), ("b", 60, 0.5), ("a", 60, 0.2), ("c", 60, 0.3)], "r3" => [("a", 60, 0.1)], "r10" => [("a", 60, 0.1), ("b", 60, 0.45)]])
    k = bayes3_directory(["r2" => [("a", 30, 0.9), ("b", 30, 1.0)], "r3" => [("a", 30, 0.2)], "r10" => [("a", 30, 0.3)]]; host = 12.0)
    @test finished_starts(h) == ["r2", "r3", "r10"]
    @test climb(h, "r2") == (; seconds = [60.0, 120.0, 180.0], J = [0.2, 0.5, 0.5], points = 3)
    c = climb(h, "r2")
    @test time_to(c, 0.5) == 120.0 && time_to(c, 0.6) === nothing
    main_pulse3_compare(out, ["4=$h,$k"])
    rows = split(strip(read(joinpath(out, "pulse3d_bayes.md"), String)), '\n')
    @test rows[3] == "| 4 | L-BFGS-B | r2 | 3 | 3.0 | 0.5 | 2.0 | — | — |" && rows[6] == "| 4 | L-BFGS-B | all | 6 | 6.0 | 0.5 |  |  | — |"
    @test rows[7] == "| 4 | Bayesian | r2 | 2 | 1.0 | 1.0 | 0.5 | 0.5 | 0.2 |" && rows[10] == "| 4 | Bayesian | all | 4 | 2.0 | 1.0 |  |  | 0.6 |"
    turn = JSON.parsefile(joinpath(out, "pulse3d_bayes.json"))["4, L-BFGS-B"]["in_turn"]
    @test turn["mean"][1] ≈ (0.2 + 0.1 + 0.1) / 3 && turn["low"][end] == turn["mean"][end] == turn["high"][end] == 0.5 && turn["seconds"][end] == 360.0
    # after 120 s: r2 alone (0.5), r10 alone (0.45), or r3 and then the first point of r2 (0.2) or r10 (0.1)
    cs = [climb(h, n) for n in ("r2", "r3", "r10")]
    at = in_turn(cs, 120.0)
    @test at.mean ≈ (2 * 0.5 + 2 * 0.45 + 0.2 + 0.1) / 6 && (at.low, at.high) == (0.1, 0.5)
    @test isnan(in_turn(cs, 59.0).mean) && length(unique(orders([1, 2, 3, 4]))) == 24
    @test_throws "differ in free" main_pulse3_compare(out, ["4=$h,$(bayes3_directory(["r2" => [("a", 1, 1.0)]]; free = 2))"])
    @test_throws "differ in rows" main_pulse3_compare(out, ["4=$h,$(bayes3_directory(["r2" => [("a", 1, 1.0)]]; rows = 160))"])
    @test_throws "the finished starts differ" main_pulse3_compare(out, ["4=$h,$(bayes3_directory(["r2" => [("a", 1, 1.0)]]))"])
    @test_throws "a set is" main_pulse3_compare(out, ["14=$gdir"])
end
