# The store of points and L-BFGS-B on it, on analytic objectives.

"Coordinates that bend: x₁ = z₁·(1 + z₂), x₂ = z₂."
struct Bent
    lo::Vector{Float64}
    hi::Vector{Float64}
end
CaseOptimization.free_of(::Bent, z) = [z[1] * (1 + z[2]), z[2]]
CaseOptimization.z_of(::Bent, x) = [x[1] / (1 + x[2]), x[2]]

"`f()` without its printed progress."
quietly(f) = redirect_stdout(f, devnull)

@testset "T-972 the store gives the value and the gradient of a point from one run, and a stopped optimization continues from its records on the same path [WP-068]" begin
    # a smooth objective in place of the case, with its exact gradient, counting its runs
    box = (lo = [4.0, 6.0, 60.0, 0.05], hi = [9.0, 14.0, 110.0, 0.1], scale = [6.0, 10.0, 80.0, 0.072])
    coords, scale = BoxCoords(box), box.scale
    first_start, second_start = [6.0, 10.0, 80.0, 0.072], [8.0, 12.0, 100.0, 0.06]
    c = [7.3, 11.0, 120.0, 0.065]                                  # the focus's maximum outside the box
    Jq(x) = 2.0 - sum(((x .- c) ./ scale) .^ 2)
    gq(x) = -2 .* (x .- c) ./ scale .^ 2
    ran = Ref(0)
    fake(free) = (ran[] += 1; Dict{String,Any}("J" => Jq(free), "gradient" => gq(free), "a0" => free[1] / 4, "ppl" => 8, "seconds" => -1.0))
    dir = mktempdir()
    store = PointStore(joinpath(dir, "points"); run = fake)
    calls = Dict{String,Any}[]
    prob = case_problem(stored_objective(store, calls), box, Tuple(first_start))
    J, g = value_gradient(prob, prob.u0)
    @test J == Jq(first_start) && g == gq(first_start) .* scale    # the chain rule in z through the record's gradient
    @test prob.f(prob.u0, prob.p) == J
    @test ran[] == 1 && store.made == 1                              # one run for the value and the gradient
    @test [c["asked"] for c in calls] == ["gradient", "value"] && [c["stored"] for c in calls] == [false, true]
    @test isfile(joinpath(dir, "points", point_key(first_start) * ".json"))
    @test point_key([1.0, 2.0]) == "3ff0000000000000-4000000000000000"
    @test point_key([2.0, 1.0]) == "4000000000000000-3ff0000000000000"          # in the parameters' order
    @test point_key([0.072, 80.0]) != point_key([nextfloat(0.072), 80.0]) != point_key([0.072, prevfloat(80.0)])
    # an optimization from a start, then again from the records only: the same path, no run
    wall = @elapsed r1 = optimize_start(store, second_start, joinpath(dir, "long"); coords, maxiters = 30, pgtol = 1e-8)
    @test r1["free"][3] == box.hi[3]                          # the focus on its bound
    @test r1["free"][[1, 2, 4]] ≈ c[[1, 2, 4]] rtol = 1e-6
    @test r1["projected_gradient"] <= 1e-8
    @test all(p -> p["J"] == Jq(free_of(coords, p["z"])), r1["path"]) && r1["fevals"] == length(r1["path"]) > r1["iterations"]
    @test all(endswith(".json"), readdir(store.dir))
    write(joinpath(store.dir, "cut.json.tmp"), "{")                # what a stopped process leaves is not a record
    n = ran[]
    again = PointStore(joinpath(dir, "points"); run = fake)
    @test length(again.records) == length(store.records)
    r2 = optimize_start(again, second_start, joinpath(dir, "long2"); coords, maxiters = 30, pgtol = 1e-8)
    @test ran[] == n && again.made == 0
    @test r2["path"] == [merge(p, Dict("seconds" => q["seconds"])) for (p, q) in zip(r1["path"], r2["path"])]
    @test r2["free"] == r1["free"] && r2["J"] == r1["J"]
    @test JSON.parsefile(joinpath(dir, "long", "result.json"))["free"] == r1["free"]
    @test all(p -> haskey(store.records, p["key"]), r1["path"])            # every point of the path has its record
    # stopped after one iteration, then continued from the records: the uninterrupted path, and
    # only the points past the stop are run
    sdir = mktempdir()
    stopped = PointStore(sdir; run = fake)
    rs = optimize_start(stopped, second_start, joinpath(sdir, "a"); coords, maxiters = 1, pgtol = 1e-8)
    @test rs["retcode"] == "MaxIters" && rs["iterations"] == 1 < r1["iterations"]
    n = ran[]
    resumed = PointStore(sdir; run = fake)
    rr = optimize_start(resumed, second_start, joinpath(sdir, "b"); coords, maxiters = 30, pgtol = 1e-8)
    @test [p["z"] for p in rr["path"]] == [p["z"] for p in r1["path"]] && rr["free"] == r1["free"]
    @test ran[] - n == resumed.made == r1["points_run"] - rs["points_run"] > 0
    # the stopped result's projected gradient is in z, the record's physical gradient times the scale
    gs = stopped.records[rs["key"]]["gradient"] .* scale
    @test rs["projected_gradient"] == projected_gradient(gs, Float64.(rs["u"]), prob.lb, prob.ub) > 1e-6
    # pgtol reaches the solver: a loose one stops before a tight one
    loose = optimize_start(PointStore(mktempdir(); run = fake), second_start, joinpath(dir, "loose"); coords, maxiters = 30, pgtol = 0.6)
    @test loose["iterations"] < r1["iterations"] && loose["retcode"] == "Success" && loose["projected_gradient"] <= 0.6
    # each distinct point ran once, and every point stayed in the box
    @test length(unique(c["key"] for c in r1["calls"])) == r1["points_run"]
    @test all(c -> all(box.lo .<= c["free"] .<= box.hi), r1["calls"])
    # the projected gradient drops the components that push out of the box at their bounds
    lb, ub = prob.lb, prob.ub
    @test projected_gradient([1.0, -2.0, 0.5, 0.1], ub, lb, ub) == 2.0
    @test projected_gradient([1.0, -2.0, 0.5, 0.1], [ub[1], lb[2], ub[3], 1.0], lb, ub) == 0.1
    @test projected_gradient([-1.0, 2.0, 0.0, 0.0], [ub[1], lb[2], 1.0, 1.0], lb, ub) == 2.0
    # the numbers of the optimum's record come along, and the result's own entries win over them
    opt = store.records[r1["key"]]
    @test r1["a0"] == opt["a0"] == r1["free"][1] / 4 && r1["J"] == opt["J"] && !haskey(r1, "gradient")
    @test r1["ppl"] === 8 && 0 <= r1["seconds"] <= wall
    @test JSON.parsefile(joinpath(dir, "long", "result.json"))["a0"] == r1["a0"]
end

@testset "T-1514 a run that fails or is not finite leaves no record and names its point, and a run gets its parameters as Float64 [WP-117]" begin
    seen = Any[]
    results = Dict(1.0 => () -> error("no run"), 2.0 => () -> (NaN, [1.0]), 3.0 => () -> (1.0, [Inf]), 4.0 => () -> (1.0, [1.0]))
    fake(x) = (push!(seen, x); (J, g) = results[x[1]](); Dict{String,Any}("J" => J, "gradient" => g))
    store = PointStore(mktempdir(); run = fake)
    @test_throws "no run" record!(store, [1.0])
    @test_throws "the run at [2.0] gave J = NaN" record!(store, [2.0])
    @test_throws "the run at [3.0]" record!(store, [3.0])
    @test isempty(store.records) && store.made == 0 && isempty(readdir(store.dir))
    @test record!(store, (4.0f0,))["key"] == point_key([4.0]) && store.made == 1
    @test all(x -> x isa Vector{Float64}, seen)
    # a value JSON cannot hold leaves an earlier file as it was
    file = joinpath(store.dir, "x.json")
    CaseOptimization.write_json(file, Dict("a" => 1))
    @test_throws ArgumentError CaseOptimization.write_json(file, Dict("a" => NaN))
    @test JSON.parsefile(file) == Dict("a" => 1) && readdir(store.dir) == [point_key([4.0]) * ".json", "x.json"]
end

@testset "T-1510 the coordinates of a box, and the gradient through coordinates that bend with another parameter [WP-117]" begin
    box = (lo = [4.0, 60.0], hi = [9.0, 130.0], scale = [6.0, 90.0])
    c = BoxCoords(box)
    @test BoxCoords((lo = [0.05], hi = [0.1], scale = [0.072])).scale == [0.072]
    @test c.lo == [4 / 6, 60 / 90] && c.hi == [1.5, 130 / 90]
    @test free_of(c, [1.0, 0.5]) == [6.0, 45.0] && z_of(c, [6.0, 45.0]) == [1.0, 0.5]
    @test grad_z(c, [1.0, 0.5], [2.0, -3.0]) == [12.0, -270.0]
    @test free_of(c, ForwardDiff.Dual.([1.0, 0.5], 1.0))[1] === ForwardDiff.Dual(6.0, 6.0)
    # x₁ = z₁·(1 + z₂), x₂ = z₂: ∂J/∂z₁ = g₁(1 + z₂), ∂J/∂z₂ = g₁z₁ + g₂
    @test grad_z(Bent([0.0, 0.0], [2.0, 2.0]), [0.5, 1.0], [2.0, -3.0]) ≈ [4.0, -2.0] rtol = 1e-15
end

@testset "T-1511 the starts share one store and one tolerance, set by the reference point, and a finished start is not run again [WP-117]" begin
    c = Bent([0.1, 0.1], [2.0, 2.0])
    m = [1.2, 0.5]                                                 # the maximum, at z = (0.8, 0.5)
    ran = Vector{Float64}[]
    fake(x) = (push!(ran, x); Dict{String,Any}("J" => 1 - sum(abs2, x .- m), "gradient" => -2 .* (x .- m), "label" => "x"))
    dir = mktempdir()
    reference = [1.8, 0.2]                                         # z and back moves its last bits, and its largest gradient component in z is negative
    starts = (; a = [0.5, 0.2], b = [2.0, 1.5])
    store = PointStore(joinpath(dir, "points"); run = fake)
    out = quietly(() -> optimize_starts(store, c, reference, starts, dir; maxiters = 40, pgtol = 1e-4))
    @test free_of(c, z_of(c, reference)) != reference
    @test out == dir && ran[1] == reference                        # the reference first, at its own bits
    g = grad_z(c, z_of(c, reference), -2 .* (reference .- m))
    @test maximum(g) < maximum(abs, g)
    results = [JSON.parsefile(joinpath(dir, string(n), "result.json")) for n in keys(starts)]
    for (r, s) in zip(results, values(starts))
        @test r["start"] == s
        @test r["free"] ≈ m atol = 1e-3
        @test r["pgtol"] == 1e-4 * maximum(abs, g) && r["projected_gradient"] <= r["pgtol"] && r["maxiters"] == 40
        @test !haskey(r, "label")                                  # only numbers come along from the record
    end
    @test length(ran) == store.made == length(store.records) == 1 + sum(r -> r["points_run"], results)
    # again: both starts are done; without one result, its path replays from the records
    n = length(ran)
    again() = (st = PointStore(joinpath(dir, "points"); run = fake); quietly(() -> optimize_starts(st, c, reference, starts, dir; maxiters = 40, pgtol = 1e-4)); st)
    before = read(joinpath(dir, "a", "result.json"))
    @test again().made == 0 && read(joinpath(dir, "a", "result.json")) == before
    rm(joinpath(dir, "b", "result.json"))
    @test again().made == 0 && length(ran) == n
    replayed = JSON.parsefile(joinpath(dir, "b", "result.json"))
    @test replayed["free"] == results[2]["free"] && replayed["points_run"] == 0
end

@testset "T-1572 the store keeps a record without a gradient, for a search on values, and still refuses a value or a gradient that is not finite [WP-123]" begin
    ran = Ref(0)
    result = Dict{String,Any}("J" => 2.0, "gradient" => nothing)
    store = PointStore(mktempdir(); run = x -> (ran[] += 1; copy(result)))
    @test record!(store, [1.0])["J"] == 2.0 && record!(store, [1.0])["gradient"] === nothing && ran[] == 1
    @test PointStore(store.dir; run = x -> error("read only")).records[point_key([1.0])]["gradient"] === nothing
    calls = Dict{String,Any}[]
    J = stored_objective(store, calls)
    @test J(1.0) == 2.0
    @test_throws MethodError J(ForwardDiff.Dual(1.0, 1.0))                  # it has no derivative to give
    for bad in (Dict{String,Any}("J" => NaN, "gradient" => nothing), Dict{String,Any}("J" => 1.0, "gradient" => [Inf]))
        s = PointStore(mktempdir(); run = x -> copy(bad))
        @test_throws "gave J" record!(s, [1.0])
        @test isempty(readdir(s.dir))
    end
end
