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

@testset "T-1280 at its defaults the study's problem is the trapped-beam case's, bit for bit [WP-094, WP-065]" begin
    # The study's driver builds the case itself so that it can change what the case fixes; at the case's own settings it must be
    # the case. The run to t = 200 crosses the dopant's section (x from 108 to 132), so the ionization's births are in the bits compared.
    G = GridPPC
    job = merge(G.JOB_DEFAULTS, Dict{String,Any}("ppl" => 8, "id" => "t"))
    cap = G.study_capacity(job)
    a = G.study_problem(G.TCASE.x0, 1.9; ppl = 8, capacity = cap)
    b = G.trapped_problem(G.TCASE.x0...; ppl = 8, capacity = cap)
    @test a.dt == b.dt && a.nsteps == b.nsteps
    n = ceil(Int, 200 / a.dt)
    ra, rb = short_run(a, G.study_numerics(8, 1), n), short_run(b, G.born_numerics(8), n)
    @test sum(ra.wb) > 0                                   # electrons were born
    @test ra == rb
    # Float32 stays Float32, and a mismatch of the parameters' type is an error, not a silent promotion
    @test eltype(G.study_problem(Float32.(G.TCASE.x0), 1.9f0; T = Float32, ppl = 8, capacity = cap).dt) == Float32
    @test_throws ErrorException G.study_problem(G.TCASE.x0, 1.9; T = Float32, ppl = 8, capacity = cap)
end

@testset "T-1281 a job's pusher, gather and solver reach the numerics, and every campaign's jobs have unique ids and known keys [WP-094]" begin
    G = GridPPC
    for (k, P) in G.PUSHERS
        @test G.study_numerics(16, 1; pusher = k).pusher === P
    end
    @test G.study_numerics(16, 1).pusher isa G.Boris              # the case's pusher by default
    @test G.study_numerics(16, 1; gather = "compensated").gather isa G.CompensatedGather
    @test G.study_numerics(16, 1; solver = "m4").solver isa G.M4
    @test_throws ErrorException G.study_numerics(16, 1; pusher = "leapfrog")
    @test_throws ErrorException G.study_numerics(16, 1; gather = "sharp")
    names = ("smoke", "smoke8", "grid", "ppc", "types", "numerics", "rough", "rough16", "fd", "comp", "cg", "v2", "v2-coarse", "v2-fine",
             "pusher", "pusher-coarse", "pusher-cg", "linear", "timing", "timing2", "frames")
    for name in names
        jobs = G.campaign_jobs(name)
        ids = [j["id"] for j in jobs]
        @test !isempty(jobs) && allunique(ids)
        @test all(j -> all(k -> k == "id" || haskey(G.JOB_DEFAULTS, k) || k in ("direction", "offset", "power", "sign"), keys(j)), jobs)
        @test all(j -> haskey(G.PUSHERS, get(j, "pusher", "boris")) && haskey(G.GATHERS, get(j, "gather", "plain")) &&
                       haskey(G.SOLVERS, get(j, "solver", "yee")), jobs)
    end
    @test_throws ErrorException G.campaign_jobs("nonesuch")
    # the pusher campaigns: the five pushers on the study's grids, plain and with duals, with the grid's fields as the recorded study
    # ran them and with the compensated gather, and ids that are those of the recorded runs
    for (name, g, n) in (("pusher", "plain", 5 * 5 * 2), ("pusher-cg", "compensated", 5 * 7))
        jobs = G.campaign_jobs(name)
        @test length(jobs) == n && all(j -> get(j, "gather", "plain") == g, jobs)
        @test Set(j["pusher"] for j in jobs) == Set(keys(G.PUSHERS))
    end
    @test "pusher-r32x2-vay-grad" in [j["id"] for j in G.campaign_jobs("pusher")]
end

@testset "T-1282 the on-axis read-outs: a parabola's peak, and a carrier's envelope without the wake under it [WP-094]" begin
    G = GridPPC
    v = [-(i - 7.3)^2 + 5 for i in 1:12]
    i, m = G.parabolic_peak(v)
    @test i ≈ 7.3 && m ≈ 5
    @test G.parabolic_peak([3.0, 1.0, 0.0]) == (1.0, 3.0)       # at the edge, the entry itself
    # a carrier of 40 periods under a smooth envelope, on a line of 1000 points, with a slow "wake" and its offset added
    n, L = 1000, 1.0
    x = (0:(n - 1)) ./ n
    A = 0.5 .+ 0.3 .* sin.(2π .* x) .^ 2
    line = A .* cos.(2π * 40 .* x) .+ 0.2 .* sin.(2π * 2 .* x) .+ 0.1
    env = G.envelope(collect(line), 30, 50)
    @test maximum(abs.(env .- A)) < 1e-12
end

@testset "T-1283 the 3D study's problem at the 3D case's settings is the 3D case's, bit for bit [WP-094, WP-084]" begin
    G = GridPPC3
    job = merge(G.JOB3_DEFAULTS, Dict{String,Any}("ppl" => 8, "ppc" => [2, 1, 1], "id" => "t"))
    cap = G.study3d_capacity(job)
    a = G.study3d_problem(G.TCASE.x0, 1.9; ppl = 8, rows = 64, ppc = (2, 1, 1), capacity = cap, t_end = 20.0)
    b = G.trapped3d_problem(G.TCASE.x0...; float = Float64, ppl = 8, rows = 64, capacity = cap, t_end = 20.0)
    @test a.dt == b.dt && a.nsteps == b.nsteps
    st(prob, num) = (s = G.EMState(prob, num; backend = G.CPU(), record = ()); p = G.params(prob); G.initialize!(s, p); G.run!(s, p, 10); s)
    sa, sb = st(a, G.study3d_numerics(8, 1)), st(b, G.trapped3d_numerics(8))
    @test all(f -> Array(getfield(sa.fields, f)) == Array(getfield(sb.fields, f)), propertynames(sa.fields))
    @test Array.(sa.species[1].u) == Array.(sb.species[1].u)
    # the energy budget's π is the arguments' own type, so a Float32 problem stays Float32
    @test G.pulse_energy3(1.9f0, 6.0f0, 10.0f0) isa Float32
end

@testset "T-1284 the report's table is the one its tool prints from the committed summary, and its limits are second-order [WP-094]" begin
    R = ResolutionReport
    # Richardson's limit and the observed order on an exactly second-order sequence
    Jx(p) = 0.0266 - 3.1 / p^2
    @test R.richardson(Jx(64), Jx(96), 64, 96) ≈ 0.0266 rtol = 1e-14
    @test R.observed_order(Jx(32), Jx(48), Jx(64), 32, 48, 64) ≈ 2 atol = 1e-9
    @test R.observed_order(1.0, 2.0, 4.0, 32, 48, 64) === nothing   # differences that grow
    # the elasticities: d ln J / d ln x of (duration, waist, focus, density), the delay left out
    r = Dict("J" => 2.0, "x" => [6.0, 10.0, 80.0, 54.0, 0.072], "gradient" => [1.0, 2.0, 0.5, 10.0])
    @test R.elasticities(r) ≈ [3.0, 10.0, 20.0, 0.36]
    # the table on a summary of two hand-made runs: J∞ from them, and the rows of what is there only
    S = Dict{String,Any}("runs" => Dict{String,Any}(R.v2id(64, 4, "yee", "compensated") => Dict("J" => Jx(64)),
                                                    R.v2id(96, 6, "yee", "compensated") => Dict("J" => Jx(96)),
                                                    R.v2id(32, 2, "yee", "compensated") => Dict("J" => Jx(32))))
    t = R.table(S)
    @test occursin("J∞ = 0.026600 (Yee", t)
    @test occursin("| Yee, compensated gather, Δy = 2Δx | % | – | – | $(R.cell("%", Jx(32) / 0.0266 - 1)) |", t)
    @test !occursin("M4, compensated gather, Δy = 2Δx", t)
    # the report holds the table its tool prints from the summary committed beside it
    rep = joinpath(@__DIR__, "..", "..", "..", "reports")
    S = R.JSON.parsefile(joinpath(rep, "wp-094-grid-particle-pusher", "summary.json"))
    @test occursin(R.table(S), read(joinpath(rep, "wp-094-grid-particle-pusher.md"), String))
end

@testset "T-1285 the test particles' exact orbit in the plane wave, and Boris converging to it at second order [WP-094, WP-016]" begin
    B = BornOrbits
    tab = B.exact_tables(1.9)
    φb = 0.3
    for t in (2.0, 9.0, 30.0)
        e = B.exact_state(tab, φb, t)
        @test e.ux ≈ e.uy^2 / 2                               # γ − u_x = 1 for an electron born at rest
        φ = t - e.x                                           # its phase: the exact u_y is the vector potential's change since birth
        @test e.uy ≈ B.lin(tab, tab.A, φ) - B.lin(tab, tab.A, φb) atol = 1e-12
    end
    # after the pulse the residual u_y is A(∞) − A(φ_b), whatever the time
    @test B.exact_state(tab, φb, 60.0).uy ≈ B.exact_state(tab, φb, 80.0).uy atol = 1e-9
    # Boris's leapfrog from a birth at a step time: the error of the residual u_y falls as Δt² (a ratio near 4 per halving)
    err(dt) = (nb = round(Int, 1.0 / dt); nend = round(Int, 60.0 / dt); x, u = B.leapfrog(B.Boris(), 1.9, dt, nb, nend);
               abs(u[2] - B.exact_state(tab, nb * dt, nend * dt + dt / 2).uy))
    e1, e2, e3 = err(0.1), err(0.05), err(0.025)
    @test 3 < e1 / e2 < 5 && 3 < e2 / e3 < 5
end
