# Tests of the grid, particle and pusher studies' drivers (WP-094): gridppc.jl, gridppc3d.jl,
# born_orbits.jl and the report's tool. Included by scripts/optim/test/runtests.jl, which CI runs;
# each driver is loaded into a module of its own, as it is a script with names of its own.
using Test

module GridPPC
include(joinpath(@__DIR__, "..", "gridppc.jl"))
end
module GridPPC3
include(joinpath(@__DIR__, "..", "gridppc3d.jl"))
end
module BornOrbits
include(joinpath(@__DIR__, "..", "..", "pushers", "born_orbits.jl"))
end
module ResolutionReport
include(joinpath(@__DIR__, "..", "report.jl"))
end
module LawsReport
include(joinpath(@__DIR__, "..", "laws.jl"))
end

"The state after `n` steps of a problem with the numerics, as host arrays: the fields, the plasma's and the born electrons' momenta and weights."
function short_run(prob, numerics, n)
    st = GridPPC.EMState(prob, numerics; backend = GridPPC.CPU(), record = ())
    p = GridPPC.params(prob)
    GridPPC.initialize!(st, p)
    GridPPC.run!(st, p, n)
    e = GridPPC.ionization_electrons(st)
    return (; fields = map(f -> Array(getfield(st.fields, f)), propertynames(st.fields)), u = Array.(st.species[1].u), w = Array(st.species[1].w),
            born = Array.(e.u), wb = Array(e.w))
end

"Two problems (or numerics) of one type, the same in every field but the name."
same(a, b) = typeof(a) == typeof(b) && all(f -> f === :name || getfield(a, f) == getfield(b, f), fieldnames(typeof(a)))

"The ids of a campaign's jobs say what the jobs are: r<ppl>x<ny> their grid, a -grad suffix their duals."
function ids_encode_jobs(jobs, defaults)
    all(jobs) do j
        m = match(r"-r(\d+)x(\d+)(-|$)", j["id"])
        grid = m === nothing || (parse(Int, m[1]) == j["ppl"] && parse(Int, m[2]) == get(j, "ny", defaults["ny"]))
        grid && (endswith(j["id"], "-grad") == (get(j, "grad", false) == true))
    end
end

@testset "T-1280 at its defaults the study's problem is the trapped-beam case's, bit for bit [WP-094, WP-065]" begin
    # The study's driver builds the case itself so that it can change what the case fixes; at the case's own settings it must be
    # the case with WP-065's law and gather (the case's are Tong and Lin's and compensated since WP-101,
    # the study's defaults stay those of its runs). The run to t = 200 crosses the dopant's section (x from 108 to 132), so the ionization's births are in the bits compared.
    G = GridPPC
    q = G.job_problem(Dict{String,Any}("ppl" => 8))
    cap = q.capacity
    b = G.trapped_problem(G.TCASE.x0...; ppl = 8, capacity = cap, law = "adk")
    @test same(q.prob, b) && same(q.numerics, G.born_numerics(8; gather = nothing))
    n = ceil(Int, 200 / b.dt)
    ra, rb = short_run(q.prob, q.numerics, n), short_run(b, G.born_numerics(8; gather = nothing), n)
    @test sum(ra.wb) > 0                                   # electrons were born
    @test ra == rb
    # the transverse refinement: Δy, the rows, the dopant's rows and the PMLs scale with ny as the case's
    q2 = G.job_problem(Dict{String,Any}("ppl" => 16, "ny" => 2))
    @test same(q2.prob, G.trapped_problem(G.TCASE.x0...; ppl = 16, ny = 2, capacity = q2.capacity, law = "adk")) && same(q2.numerics, G.born_numerics(16, 2; gather = nothing))
    # every key a job may set reaches the problem or the numerics
    d = G.job_problem(Dict{String,Any}("ppl" => 16)).prob
    o = G.job_problem(Dict{String,Any}("ppl" => 16, "cfl" => 70, "ppc" => [3, 1], "ion_ppc" => [2, 1], "every" => 2, "law" => "tonglin",
                                       "a0_scale" => 1.1, "dopant_fraction" => 0.02, "extend" => 1, "shape" => 1, "mode" => "fast",
                                       "pusher" => "vay", "gather" => "compensated", "solver" => "m4", "capacity" => 12345))
    @test o.prob.dt ≈ d.dt * 70 / 95 rtol = 1e-14
    @test o.prob.species[1].ppc == (3, 1) && o.prob.ionization.ppc == (2, 1) && o.prob.ionization.every == 2
    @test o.prob.ionization.levels != d.ionization.levels && o.prob.ionization.capacity == 12345
    @test o.prob.lasers[1].a0 ≈ 1.1 * d.lasers[1].a0 rtol = 1e-14
    @test o.prob.ionization.density ≈ 2 * d.ionization.density rtol = 1e-14
    @test o.prob.cells == (15 * 16, d.cells[2])
    @test o.prob.window.start ≈ d.window.start + 2π rtol = 1e-14
    @test o.numerics.shape == G.Linear && o.numerics.mode isa G.Fast && o.numerics.pusher isa G.Vay && o.numerics.solver isa G.M4 &&
          o.numerics.gather isa G.CompensatedGather
    @test all(o.fade .≈ G.TCASE.fade .+ 2π)
    # the gradient's directions: all but the delay, each one partial
    @test G.GRAD_DIRS == G.TCASE.free
    gq = G.job_problem(Dict{String,Any}("ppl" => 16, "grad" => true))
    @test G.ForwardDiff.npartials(gq.prob.lasers[1].a0) == 4
    @test Tuple(G.ForwardDiff.partials(gq.prob.ionization.density)) == (0.0, 0.0, 0.0, G.TCASE.dopant_fraction)
    # the born electrons' slots: the dopant lattice of the window and room for the alive, as many as asked when a job names them
    cap_of(; kw...) = G.study_capacity(merge(G.JOB_DEFAULTS, Dict{String,Any}(string(k) => v for (k, v) in kw)))
    c = cap_of(ppl = 64)                                   # past the floor of 400,000, so linear in the lattice
    @test cap_of(ppl = 64, ny = 2) == 2c && cap_of(ppl = 64, ion_ppc = [2, 1]) == 2c && cap_of(ppl = 64, every = 2) < c
    # Float32 stays Float32, and a mismatch of the parameters' type is an error, not a silent promotion
    @test eltype(G.study_problem(Float32.(G.TCASE.x0), 1.9f0; T = Float32, ppl = 8, capacity = cap).dt) == Float32
    @test eltype(G.job_problem(Dict{String,Any}("ppl" => 8, "T" => "f32")).prob.dt) == Float32
    @test_throws ErrorException G.study_problem(G.TCASE.x0, 1.9; T = Float32, ppl = 8, capacity = cap)
end

@testset "T-1281 a job's pusher, gather and solver reach the numerics, and every campaign's jobs have unique ids and known keys [WP-094]" begin
    G = GridPPC
    for (k, P) in (("boris", G.Boris), ("vay", G.Vay), ("hc", G.HigueraCary), ("exact", G.BorisExactRotation), ("qu", G.QuadraticUnitary))
        @test G.study_numerics(16, 1; pusher = k).pusher isa P
    end
    @test length(G.PUSHERS) == 5
    # a time-series sample (the default series = true of a job) runs on a state of the study's problem and keeps every reading
    q = G.job_problem(Dict{String,Any}("ppl" => 8))
    st = G.EMState(q.prob, q.numerics; backend = G.CPU(), record = ())
    p = G.params(q.prob)
    G.initialize!(st, p)
    G.run!(st, p, 40)
    smp = G.sample(st, 40, q.prob.dt, 8)
    @test smp["step"] == 40 && smp["t"] ≈ 40 * q.prob.dt && all(k -> haskey(smp, k), ("J", "born_alive", "ahead_energy", "x_centroid"))
    @test G.study_numerics(16, 1).pusher isa G.Boris              # the case's pusher by default
    @test G.study_numerics(16, 1).shape == G.Quadratic && G.study_numerics(16, 1; shape = 1).shape == G.Linear
    @test G.study_numerics(16, 1).mode isa G.Reference && G.study_numerics(16, 1; mode = "fast").mode isa G.Fast
    @test G.study_numerics(16, 1; gather = "compensated").gather == G.CompensatedGather(; k = 1)
    @test G.study_numerics(16, 1; gather = "galerkin-compensated").gather == G.GalerkinGather(; compensate = G.CompensatedGather(; k = 1))
    @test G.study_numerics(16, 1).gather === nothing && G.study_numerics(16, 1; gather = "galerkin").gather == G.GalerkinGather()
    @test G.study_numerics(16, 1; solver = "m4").solver isa G.M4 && G.study_numerics(16, 1).solver isa G.Yee
    @test_throws ErrorException G.study_numerics(16, 1; pusher = "leapfrog")
    @test_throws ErrorException G.study_numerics(16, 1; gather = "sharp")
    @test_throws ErrorException G.study_numerics(16, 1; shape = 3)
    names = ("smoke", "smoke8", "grid", "ppc", "types", "numerics", "rough", "rough16", "fd", "comp", "cg", "v2", "v2-coarse", "v2-fine",
             "pusher", "pusher-coarse", "pusher-cg", "linear", "offdiag", "review", "timing", "timing2", "frames")
    for name in names
        jobs = G.campaign_jobs(name)
        ids = [j["id"] for j in jobs]
        @test !isempty(jobs) && allunique(ids)
        @test all(j -> all(k -> k == "id" || haskey(G.JOB_DEFAULTS, k) || k in ("direction", "offset", "power", "sign"), keys(j)), jobs)
        @test all(j -> haskey(G.PUSHERS, get(j, "pusher", "boris")) && haskey(G.GATHERS, get(j, "gather", "plain")) &&
                       haskey(G.SOLVERS, get(j, "solver", "yee")), jobs)
        @test ids_encode_jobs(jobs, G.JOB_DEFAULTS)
    end
    @test_throws ErrorException G.campaign_jobs("nonesuch")
    # the v2 campaign's ids name their solver and gather, and it is its coarse and fine halves
    v2 = G.campaign_jobs("v2")
    @test all(j -> occursin("-$(get(j, "solver", "yee"))-$(get(j, "gather", "plain"))", j["id"]), v2)
    coarse, fine = (Set(j["id"] for j in G.campaign_jobs(n)) for n in ("v2-coarse", "v2-fine"))
    @test Set(j["id"] for j in v2) == union(coarse, fine) && isempty(intersect(coarse, fine))
    @test all(j -> get(j, "gather", "plain") == "compensated", filter(j -> startswith(j["id"], "cg-grid-"), G.campaign_jobs("cg")))
    # the pusher campaigns: the five pushers on the study's grids, plain and with duals, with the grid's fields as the recorded study
    # ran them and with the compensated gather, and ids that are those of the recorded runs; pusher-coarse is pusher to λ₀/32
    for (name, g, n) in (("pusher", "plain", 5 * 5 * 2), ("pusher-cg", "compensated", 5 * 7))
        jobs = G.campaign_jobs(name)
        @test length(jobs) == n && all(j -> get(j, "gather", "plain") == g, jobs)
        @test Set(j["pusher"] for j in jobs) == Set(keys(G.PUSHERS))
    end
    P = G.campaign_jobs("pusher")
    @test G.campaign_jobs("pusher-coarse") == filter(j -> j["ppl"] <= 32, P)
    @test Set((j["ppl"], get(j, "ny", 1)) for j in P) == Set(((16, 1), (24, 1), (32, 2), (48, 3), (64, 4)))
    @test "pusher-r32x2-vay-grad" in [j["id"] for j in P]
    L = G.campaign_jobs("linear")
    @test all(j -> j["shape"] == 1, L) && Set(j["gather"] for j in L) == Set(("compensated", "plain"))
end

@testset "T-1282 the on-axis read-outs: a parabola's peak, and a carrier's envelope without the wake under it [WP-094]" begin
    G = GridPPC
    v = [-(i - 7.3)^2 + 5 for i in 1:12]
    i, m = G.parabolic_peak(v)
    @test i ≈ 7.3 && m ≈ 5
    @test G.parabolic_peak([3.0, 1.0, 0.0]) == (1.0, 3.0)       # at the edges, the entry itself
    @test G.parabolic_peak([0.0, 1.0, 3.0]) == (3.0, 3.0)
    # a carrier of 40 periods under a smooth envelope, on a line of 1000 points, with a slow "wake" and its offset added
    n, L = 1000, 1.0
    x = (0:(n - 1)) ./ n
    A = 0.5 .+ 0.3 .* sin.(2π .* x) .^ 2
    line = A .* cos.(2π * 40 .* x) .+ 0.2 .* sin.(2π * 2 .* x) .+ 0.1
    env = G.envelope(collect(line), 30, 50)
    @test maximum(abs.(env .- A)) < 1e-12
    # the band's edges are its own: the envelope's sidebands at 38 and 42 are kept by 38:42 and lost by 39:41
    @test maximum(abs.(G.envelope(collect(line), 38, 42) .- A)) < 1e-12
    @test maximum(abs.(G.envelope(collect(line), 39, 41) .- A)) > 0.1
end

@testset "T-1283 the 3D study's problem at the 3D case's settings is the 3D case's, bit for bit [WP-094, WP-084]" begin
    G = GridPPC3
    q = G.job3_problem(Dict{String,Any}("ppl" => 8, "ppc" => [2, 1, 1], "rows" => 64, "t_end" => 20.0))
    b = G.trapped3d_problem(G.TCASE.x0...; float = Float64, ppl = 8, rows = 64, capacity = q.capacity, t_end = 20.0)
    @test same(q.prob, b) && same(q.numerics, G.trapped3d_numerics(8))
    st(prob, num) = (s = G.EMState(prob, num; backend = G.CPU(), record = ()); p = G.params(prob); G.initialize!(s, p); G.run!(s, p, 10); s)
    sa, sb = st(q.prob, q.numerics), st(b, G.trapped3d_numerics(8))
    @test all(f -> Array(getfield(sa.fields, f)) == Array(getfield(sb.fields, f)), propertynames(sa.fields))
    @test Array.(sa.species[1].u) == Array.(sb.species[1].u)
    # the transverse refinement, the Courant number, the capacity and the solver as the case's; Float32 stays Float32
    q2 = G.job3_problem(Dict{String,Any}("ppl" => 8, "nt" => 2, "ppc" => [2, 1, 1], "rows" => 64, "t_end" => 20.0, "solver" => "m4", "cfl" => 90))
    @test same(q2.prob, G.trapped3d_problem(G.TCASE.x0...; float = Float64, ppl = 8, nt = 2, rows = 64, cfl = 90, capacity = q2.capacity, t_end = 20.0))
    @test same(q2.numerics, G.trapped3d_numerics(8, 2; solver = G.M4()))
    @test q.capacity == G.trapped3d_capacity(8) && q2.capacity == G.trapped3d_capacity(8; nt = 2)
    @test eltype(G.job3_problem(Dict{String,Any}("ppl" => 8, "rows" => 64, "T" => "f32")).prob.dt) == Float32
    @test_throws ErrorException G.study3d_problem(G.TCASE.x0, 1.9; T = Float32, ppl = 8, capacity = 1)
    @test G.job3_problem(Dict{String,Any}("ppl" => 8, "rows" => 64, "gather" => "plain")).numerics.gather === nothing
    for name in ("smoke3", "c16", "c24", "c32", "c48", "g3", "g3b", "t16")
        jobs = G.campaign3_jobs(name)
        @test !isempty(jobs) && allunique([j["id"] for j in jobs])
        @test all(j -> all(k -> k == "id" || haskey(G.JOB3_DEFAULTS, k) || k == "grad_dirs", keys(j)), jobs)
        @test all(j -> (m = match(r"-r(\d+)-", j["id"]); m === nothing || parse(Int, m[1]) == j["ppl"]), jobs)
        @test all(j -> (m = match(r"-p(\d+)x(\d+)x(\d+)", j["id"]);
                        m === nothing || Tuple(parse.(Int, (m[1], m[2], m[3]))) == Tuple(get(j, "ppc", G.JOB3_DEFAULTS["ppc"]))), jobs)
    end
    # the energy budget's π is the arguments' own type, so a Float32 problem stays Float32
    @test G.pulse_energy3(1.9f0, 6.0f0, 10.0f0) isa Float32
end

@testset "T-1284 the report's table is the one its tool prints from the committed summary, and its limits are second-order [WP-094]" begin
    R = ResolutionReport
    G = GridPPC
    # Richardson's limit and the observed order on an exactly second-order sequence
    Jx(p) = 0.0266 - 3.1 / p^2
    @test R.richardson(Jx(64), Jx(96), 64, 96) ≈ 0.0266 rtol = 1e-14
    @test R.observed_order(Jx(32), Jx(48), Jx(64), 32, 48, 64) ≈ 2 atol = 1e-9
    @test R.observed_order(1.0, 2.0, 4.0, 32, 48, 64) === nothing   # differences that grow
    # the elasticities: d ln J / d ln x of (duration, waist, focus, density), the delay left out
    r = Dict("J" => 2.0, "x" => [6.0, 10.0, 80.0, 54.0, 0.072], "gradient" => [1.0, 2.0, 0.5, 10.0])
    @test R.elasticities(r) ≈ [3.0, 10.0, 20.0, 0.36]
    # the cells and the ids, as literals
    @test R.cell("%", 0.0123) == "+1.23" && R.cell("rel", 0.0) == "0" && R.cell("rel", -4.1e-5) == "-4.1e-05" && R.cell("J", 0.0266) == "0.026600"
    @test R.v2id(64, 4, "yee", "compensated") == "v2-r64x4-yee-compensated"
    # every grid the table reads is one the campaigns ran
    v2 = Set(j["id"] for j in G.campaign_jobs("v2"))
    @test all(p -> R.v2id(p, R.DIAG[p], "m4", "compensated") in v2 && (p == 96 || R.v2id(p, R.DIAG[p], "yee", "plain") in v2), R.COLUMNS)
    @test Set((p, n) for (p, n) in R.PDIAG) == Set((j["ppl"], get(j, "ny", 1)) for j in G.campaign_jobs("pusher"))
    # the table on a summary of hand-made runs: the three limits and their orders, and the rows of what is there only
    runs = Dict{String,Any}()
    for (p, n) in ((32, 2), (48, 3), (64, 4), (96, 6)), (s, a, c) in (("yee", 0.0266, 3.1), ("m4", 0.02663, -5.0))
        runs[R.v2id(p, n, s, "compensated")] = Dict("J" => a - c / p^2)
    end
    runs[R.v2id(48, 3, "yee", "plain")] = Dict("J" => 0.0265 - 9.0 / 48^2)
    runs[R.v2id(64, 4, "yee", "plain")] = Dict("J" => 0.0265 - 9.0 / 64^2)
    runs["pusher-r32x2-boris"] = Dict("J" => 0.025)
    runs["pusher-r32x2-vay"] = Dict("J" => 0.0245)
    S = Dict{String,Any}("runs" => runs)
    L = R.limits(S)
    @test all(isapprox.((L.baseline, L.m4, L.plain), (0.0266, 0.02663, 0.0265); rtol = 1e-12))
    @test all(isapprox.((L.order, L.order_coarse, L.order_m4), 2; atol = 1e-9))
    t = R.table(S)
    @test occursin("J∞ = 0.026600 (Yee", t)
    @test occursin("| Yee, compensated gather, Δy = 2Δx | % | – | – | $(R.cell("%", -3.1 / 32^2 / 0.0266)) | $(R.cell("%", -3.1 / 48^2 / 0.0266)) |", t)
    @test occursin("| J, Yee, compensated gather, Δy = 2Δx | J | – | – | $(R.cell("J", Jx(32))) |", t)
    @test occursin("| Vay against Boris, grid's fields | % | – | – | -2.00 | – |", t)
    @test !occursin("Galerkin", t)
    # the elasticity column at λ₀/24 reads the diagonal grid (Δy = λ₀/16), not the pusher study's (Δy = λ₀/8)
    g(e) = Dict("J" => 1.0, "x" => [1.0, 1.0, 1.0, 1.0, 1.0], "gradient" => [e, 0.0, 0.0, 0.0])
    S2 = Dict{String,Any}("runs" => merge(runs, Dict("cg-grid-r24x2-grad" => g(-1.5), "cg-grid-r24x1-grad" => g(-9.0))))
    @test occursin("| d ln J / d ln duration, Yee, compensated | ratio | – | -1.5 | –", R.table(S2))
    # the rough scans' fit: exact on a quadratic, so on J = J₀(1 + e·u + 3u²) with u = ln(1 + s·2⁻¹⁰) its elasticity is e
    u = collect(-0.02:0.005:0.02)
    @test R.quadfit(u, 3.0 .- 2.0 .* u .+ 7.0 .* u .^ 2) ≈ [3.0, -2.0, 7.0] rtol = 1e-9
    rough = Dict{String,Any}("cg-rough-r32x2-p2x2-density-$k" => (u = log1p(k / 1024); Dict("J" => 0.026 * (1 + 4.6u + 3u^2))) for k in R.ROUGH)
    rough["cg-rough-r32x2-p2x2-density-0-grad"] = Dict("J" => 0.026, "x" => [1.0, 1.0, 1.0, 1.0, 0.5], "gradient" => [0.0, 0.0, 0.0, 0.0026])
    f = R.roughfit(Dict{String,Any}("runs" => rough), "r32x2", "density")
    @test f.elasticity ≈ 4.6 rtol = 1e-9
    @test f.residual < 1e-12 && f.dual ≈ 0.05
    @test R.roughfit(Dict{String,Any}("runs" => rough), "r24x1", "density") === nothing
    # the summary keeps each run once, and refuses an id met twice with different J
    mktempdir() do root
        w(dir, id, J) = (mkpath(joinpath(root, dir)); open(io -> R.JSON.print(io, Dict("id" => id, "J" => J)), joinpath(root, dir, id * ".json"), "w"))
        a, b = R.SOURCES[end].path, R.SOURCES[end - 1].path
        w(a, "x-r16x1", 0.5); w(b, "x-r16x1", 0.5); w(b, "y-r16x1", 0.25)
        s = R.summarize(root)
        @test Set(keys(s["runs"])) == Set(("x-r16x1", "y-r16x1")) && s["runs"]["y-r16x1"]["J"] == 0.25 && !haskey(s, "born")
        w(a, "y-r16x1", 0.2500001)
        @test_throws ErrorException R.summarize(root)
        # and with the same J but another gradient
        w(a, "y-r16x1", 0.25)
        open(io -> R.JSON.print(io, Dict("id" => "x-r16x1", "J" => 0.5, "gradient" => [1.0])), joinpath(root, a, "x-r16x1.json"), "w")
        @test_throws ErrorException R.summarize(root)
    end
    # the report holds the table its tool prints from the summary committed beside it
    rep = joinpath(@__DIR__, "..", "..", "..", "reports")
    S = R.JSON.parsefile(joinpath(rep, "wp-094-grid-particle-pusher", "summary.json"))
    @test occursin(R.table(S), read(joinpath(rep, "wp-094-grid-particle-pusher.md"), String))
end

@testset "T-1285 the test particles' exact orbit in the plane wave, and the five pushers converging to it at second order [WP-094, WP-016]" begin
    B = BornOrbits
    tab = B.exact_tables(1.9)
    # the pulse: a₀ at its peak, τ the case's duration, and A(∞) = −∫E dφ in closed form, −a₀·√π·τ·exp(−τ²/4)
    @test B.pulse_field(1.9, 0.0) == 1.9 && B.TAU == GridPPC.TCASE.x0[1]
    @test tab.A[end] ≈ -1.9 * sqrt(π) * B.TAU * exp(-B.TAU^2 / 4) rtol = 1e-6
    φb = 0.3
    for t in (2.0, 9.0, 30.0)
        e = B.exact_state(tab, φb, t)
        @test e.ux ≈ e.uy^2 / 2                               # γ − u_x = 1 for an electron born at rest
        φ = t - e.x                                           # its phase: the exact u_y is the vector potential's change since birth
        @test e.uy ≈ B.lin(tab, tab.A, φ) - B.lin(tab, tab.A, φb) atol = 1e-12
        # x = ∫ u_x/γ dt = ∫ u_x dφ (dt/dφ = γ when γ − u_x = 1), by a quadrature of its own
        ps = range(φb, φ; length = 20001)
        uy = [B.lin(tab, tab.A, s) - B.lin(tab, tab.A, φb) for s in ps]
        @test e.x ≈ sum((uy[1:(end - 1)] .^ 2 .+ uy[2:end] .^ 2) ./ 4) * step(ps) rtol = 1e-5
    end
    # after the pulse the residual u_y is A(∞) − A(φ_b), whatever the time
    @test B.exact_state(tab, φb, 60.0).uy ≈ B.exact_state(tab, φb, 80.0).uy atol = 1e-9
    # each pusher's leapfrog from a birth at a step time: the errors of the residual u_y (at nend − 1/2) and of x (at nend) fall as
    # Δt², a ratio near 4 per halving (3.9 to 4.0 for all five)
    function err(P, dt)
        nb, nend = round(Int, 1.0 / dt), round(Int, 30.0 / dt)
        x, u = B.leapfrog(P, 1.9, dt, nb, nend)
        return abs(u[2] - B.exact_state(tab, nb * dt, (nend - 1 / 2) * dt).uy), abs(x - B.exact_state(tab, nb * dt, nend * dt).x)
    end
    for (name, P) in B.BORN_PUSHERS
        e1, e2, e3 = err(P, 0.1), err(P, 0.05), err(P, 0.025)
        @test 3.5 < e1[1] / e2[1] < 4.5 && 3.5 < e2[1] / e3[1] < 4.5
        @test 3.5 < e1[2] / e2[2] < 4.5 && 3.5 < e2[2] / e3[2] < 4.5
    end
    # the study's pushers and time steps are the PIC study's
    P = Dict(B.BORN_PUSHERS)
    @test P["boris"] isa B.Boris && P["hc"] isa B.HigueraCary && P["vay"] isa B.Vay && P["exact"] isa B.BorisExactRotation && P["qu"] isa B.QuadraticUnitary
    @test B.grid_dt(32, 2) ≈ GridPPC.job_problem(Dict{String,Any}("ppl" => 32, "ny" => 2)).prob.dt rtol = 1e-14
end

@testset "T-1362 WP-101's table is the one laws.jl prints from the committed summary, every run it reads is a job of the laws campaign, and its release ratios are T-1361's [WP-101]" begin
    L = LawsReport
    G = GridPPC
    laws = Set(j["id"] for j in G.campaign_jobs("laws"))
    for (p, n) in L.LAW_GRIDS, (law, _) in L.LAW_NAMES
        @test "laws-r$(p)x$(n)-$law-compensated" in laws && "laws-r$(p)x$(n)-$law-compensated-grad" in laws
    end
    @test length(laws) == 2 * length(L.LAW_GRIDS) * length(L.LAW_NAMES)
    # each job is what its id says: the law, the compensated gather, the grid, and nothing else
    for j in G.campaign_jobs("laws")
        m = match(r"^laws-r(\d+)x(\d+)-(\w+)-compensated(-grad)?$", j["id"])
        @test m !== nothing && j["ppl"] == parse(Int, m[1]) && j["ny"] == parse(Int, m[2]) && j["law"] == m[3] && j["gather"] == "compensated"
        @test get(j, "grad", false) == (m[4] !== nothing) && issubset(keys(j), ("id", "ppl", "ny", "law", "gather", "grad"))
    end
    # and the summary reads the compensated runs from these ids
    @test Set(basename(v) for v in values(L.run_files(mktempdir()))) == Set(filter(!endswith("-grad"), laws))
    # the elasticities of a hand-made pair of runs
    dir = mktempdir()
    x = [6.0, 10.0, 80.0, 54.0, 0.072]
    write(joinpath(dir, "a.json"), L.JSON.json(Dict("J" => 2.0, "weight_born" => 0.1, "backend" => "cpu", "law" => "adk", "T" => "f64", "seconds" => 1.0)))
    write(joinpath(dir, "a-grad.json"), L.JSON.json(Dict("J" => 4.0, "x" => x, "gradient" => [1.0, 2.0, 0.5, 10.0], "gradient_names" => ["d", "w", "f", "n"],
                                                       "backend" => "cpu", "law" => "adk", "T" => "f64", "seconds" => 2.0)))
    r = L.run_record(joinpath(dir, "a"))
    @test r["elasticities"] ≈ [1.5, 5.0, 10.0, 0.18] && r["J"] == 2.0 && r["J_grad_run"] == 4.0 && r["gather"] == "plain" && r["seconds"] == 3.0
    @test L.run_record(joinpath(dir, "b")) === nothing
    # the committed summary: its table is the report's, and its release ratios are what T-1361 computes now
    rep = joinpath(@__DIR__, "..", "..", "..", "reports")
    S = L.JSON.parsefile(joinpath(rep, "wp-101-ionization-rate-fidelity", "summary.json"))
    @test occursin(L.table(S), read(joinpath(rep, "wp-101-ionization-rate-fidelity.md"), String))
    now = L.release_ratios()
    @test keys(S["release"]) == keys(now)
    for (k, v) in now
        @test Float64.(S["release"][k]) ≈ v rtol = 1e-12
    end
    @test length(S["runs"]) == 2 * length(L.LAW_GRIDS) * length(L.LAW_NAMES)
end
