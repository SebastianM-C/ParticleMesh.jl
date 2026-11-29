# WP-101: a case names its dopant's rate law and its particles' gather, and the trapped case takes
# the law that follows the MCTDHF rates of N⁵⁺ (T-1360, T-1361). Included by runtests.jl after
# case.jl, whose `same`, `edited_case` and old builders it uses.
using Wakefields: case_levels, case_gather, CASE_LAWS, CASE_GATHERS, start_of, born_problem

@testset "T-1360 a case names its dopant's rate law and its particles' gather; without the keys it builds the earlier problem, with the gather compensated [A5, WP-101]" begin
    c, t = BORN_CASE, TRAPPED_CASE
    λ = c.laser.wavelength
    # the keys' defaults: a file without them reads as one with law = "adk" and gather = "compensated"
    @test CASE_LAWS == ("adk", "tong-lin") && keys(CASE_GATHERS) == (:compensated, :plain)
    explicit = read_case(edited_case(s -> replace(s, "element = \"N\"\n" => "element = \"N\"\nlaw = \"adk\"\n",
                                                  "back_pml_min_cells = 4 " => "gather = \"compensated\"\nback_pml_min_cells = 4 ")))
    @test same(explicit, c)
    # the born case keeps its ADK levels; the trapped case's are Tong and Lin's, the levels tong_lin_level builds
    pb, pt = EMProblem(c), EMProblem(t)
    @test same(pb.ionization.levels, (adk_level(Float64, :N, 6; wavelength = λ, cutoff = 24.0), adk_level(Float64, :N, 7; wavelength = λ, cutoff = 24.0)))
    tl = (tong_lin_level(Float64, :N, 6; wavelength = λ, cutoff = 24.0), tong_lin_level(Float64, :N, 7; wavelength = λ, cutoff = 24.0))
    @test same(pt.ionization.levels, tl) && all(l -> l isa TongLinLevel{Float64}, pt.ionization.levels)
    @test same(case_levels(Float32, t.dopant, λ), (tong_lin_level(Float32, :N, 6; wavelength = λ, cutoff = 24.0), tong_lin_level(Float32, :N, 7; wavelength = λ, cutoff = 24.0)))
    # only the levels differ between the two laws: the rest of the trapped problem is the same
    pa = EMProblem(@set t.dopant.law = "adk")
    @test !same(pa.ionization.levels, pt.ionization.levels)
    for g in fieldnames(typeof(pt.ionization))
        g === :levels || @test same(getfield(pa.ionization, g), getfield(pt.ionization, g))
    end
    @test all(f -> f === :ionization || same(getfield(pa, f), getfield(pt, f)), fieldnames(typeof(pt)))
    # a law the reader does not know, a gather it does not know: refused, with the file named
    refused(edit) = try
        read_case(edited_case(edit)); "read"
    catch err
        err isa ArgumentError ? sprint(showerror, err) : rethrow()
    end
    msg = refused(s -> replace(s, "element = \"N\"\n" => "element = \"N\"\nlaw = \"bsi\"\n"))
    @test occursin("case.toml", msg) && occursin("law = \"bsi\"", msg) && occursin("\"tong-lin\"", msg)
    msg = refused(s -> replace(s, "back_pml_min_cells = 4 " => "gather = \"galerkin\"\nback_pml_min_cells = 4 "))
    @test occursin("case.toml", msg) && occursin("gather = \"galerkin\"", msg) && occursin("\"plain\"", msg)
    @test_throws ArgumentError EMProblem(@set t.dopant.law = "ADK")
    @test_throws ArgumentError EMNumerics(@set c.numerics.gather = "none")
    # Tong and Lin's law needs an α per level: a level the table does not hold is refused when the problem is built
    @test_throws ArgumentError EMProblem(@set t.dopant.levels = (5, 6, 7))
    # the gather: the case's by default, compensated at the laser's wavenumber; plain on request; a keyword overrides it
    g = EMNumerics(c).gather
    @test g isa CompensatedGather && g.k == 1 && case_gather(c) === g
    @test EMNumerics(@set c.numerics.gather = "plain").gather === nothing
    @test EMNumerics(c; gather = nothing).gather === nothing
    @test same(EMNumerics(c), old_born_numerics(32; gather = CompensatedGather(; k = 1)))
    @test same(EMNumerics(@set c.numerics.gather = "plain"), old_born_numerics(32))
    @test born_numerics(16, 2).gather isa CompensatedGather && born_numerics(16, 2; gather = nothing).gather === nothing
    st, _, _ = start_of(born_problem(; ppl = 8, t_end = 1.0, capacity = 10); ppl = 8, ny = 1)
    @test st.numerics.gather isa CompensatedGather
    st, _, _ = start_of(born_problem(; ppl = 8, t_end = 1.0, capacity = 10); ppl = 8, ny = 1, gather = nothing)
    @test st.numerics.gather === nothing
    # the law as a keyword of the case's builders, and through duals
    @test same(trapped_problem(TCASE.x0...; law = "adk").ionization.levels, pa.ionization.levels)
    D = ForwardDiff.Dual{Nothing}(0.072, 1.0)
    pd = trapped_problem(6.0, 10.0, 80.0, 54.0, D)
    @test typeof(pd.ionization.levels[1].suppression) == typeof(D) && ForwardDiff.value(pd.ionization.levels[1].suppression) == tl[1].suppression
    @test case_levels(typeof(D), t.dopant, λ)[1] isa TongLinLevel{typeof(D)} && case_levels(typeof(D), c.dopant, λ)[1] isa ADKLevel{typeof(D)}
    # the levels follow the case's wavelength; the gather must be one of the names, not a symbol
    @test same(EMProblem(@set c.laser.wavelength = 1.0e-6).ionization.levels[1], adk_level(Float64, :N, 6; wavelength = 1.0e-6, cutoff = 24.0))
    @test_throws ArgumentError EMNumerics(@set c.numerics.gather = :plain)
    # the trapped case's run takes the compensated gather unless told otherwise
    @test trapped_state(TCASE.x0...; ppl = 8, t_end = 1.0, capacity = 60_000).numerics.gather isa CompensatedGather
    @test trapped_state(TCASE.x0...; ppl = 8, t_end = 1.0, capacity = 60_000, gather = nothing).numerics.gather === nothing
end

# --- T-1361 -----------------------------------------------------------------------------------

# Which law follows the reference over the fields the case's atoms see. The reference is the
# MCTDHF static-field rate of N⁵⁺ of Lötstedt, Ciappina and Yamanouchi (tong_lin.toml), at the
# scaled fields 0.2 to 0.6 (0.5 to 1.5 E_bs). The measure is the release of N⁵⁺ → N⁶⁺ on the axis
# of a vacuum pulse of the case's form, E(t) = a₀·exp(−t²/τ²)·cos t with τ = 6, at peak a₀ = 1.7
# to 2.2 (0.77 to 1.0 E_bs), `axis_release` of release.jl. The reference's rate is zero below the
# table's first field, 0.5 E_bs, and each law is integrated with the same cut; its release without
# the cut is held to within a relative 10⁻³ of the cut one (the release below 0.5 E_bs is that
# small for every law). Only N⁵⁺ is checked: the table has no hydrogen-like ion, so N⁶⁺'s
# Tong–Lin level (α = 6, hydrogen's) has no reference here.
include("release.jl")

@testset "T-1361 N⁵⁺'s release in a vacuum pulse of a₀ = 1.7 to 2.2 under each law against the MCTDHF rates: Tong and Lin's within 7 %, closer than ADK's, with either interpolant of the reference [A1, A7, WP-101]" begin
    A = ION_ATOMS
    λ = BORN_CASE.laser.wavelength
    R = mctdhf_reference(A, λ)
    E, Ebs = R.E, R.Ebs
    @test isapprox(E[1], 0.5 * Ebs; rtol = 0.01) && isapprox(E[end], 1.5 * Ebs; rtol = 0.01) && 2.15 < Ebs < 2.25
    @test isapprox(R.Wref(E[3]), R.W[3]; rtol = 1.0e-12) && R.Wref(0.99 * E[1]) == 0
    @test all(i -> isapprox(R.Wsmooth(E[i]), R.W[i]; rtol = 1.0e-9), eachindex(E)) && R.Wsmooth(0.99 * E[1]) == 0
    laws = release_laws(A, λ)
    @test same(laws.fit_without_factor, A.adk_level(Float64, :N, 6; wavelength = λ, lstar = 0, electrons = 2, cutoff = 1.0e6))
    # the case's levels are these with the case's cutoff, which acts only below 0.1 E_bs
    @test same(case_levels(Float64, TRAPPED_CASE.dopant, λ)[1], A.tong_lin_level(Float64, :N, 6; wavelength = λ, cutoff = 24.0))
    @test ionization_rate(case_levels(Float64, TRAPPED_CASE.dopant, λ)[1], E[1]) == ionization_rate(laws.tong_lin, E[1])
    @test ionization_rate(case_levels(Float64, BORN_CASE.dopant, λ)[1], E[1]) == ionization_rate(laws.adk, E[1])
    # the same measures against the reference's smooth interpolant (`Wsmooth`), which differs from the piecewise one by a few % between the table's points
    worst = Dict(ref => Dict(string(k) => 0.0 for k in keys(laws)) for ref in ("piecewise", "smooth"))
    ratios = Dict(ref => Dict(string(k) => Float64[] for k in keys(laws)) for ref in ("piecewise", "smooth"))
    for a0 in 1.7:0.1:2.2, (ref, Wr) in (("piecewise", R.Wref), ("smooth", R.Wsmooth))
        Pref = axis_release(Wr, a0; Ecut = E[1])
        @test 0.03 < Pref < 0.9
        for (k, l) in pairs(laws)
            W(e) = ionization_rate(l, e)
            P = axis_release(W, a0; Ecut = E[1])
            @test abs(axis_release(W, a0) / P - 1) < 1.0e-3
            push!(ratios[ref][string(k)], P / Pref)
            worst[ref][string(k)] = max(worst[ref][string(k)], abs(P / Pref - 1))
        end
    end
    @info "T-1361 N⁵⁺ release over the MCTDHF reference's at a₀ = 1.7:0.1:2.2" ratios worst
    MEASURED["T-1361 |P/P_ref − 1|, worst over a₀ = 1.7 to 2.2"] = worst["piecewise"]
    MEASURED["T-1361 |P/P_ref − 1|, worst over a₀ = 1.7 to 2.2, smooth reference"] = worst["smooth"]
    i19 = 3
    for ref in ("piecewise", "smooth")
        w, r = worst[ref], ratios[ref]
        @test w["tong_lin"] <= emC("T-1361", "tong_lin")
        @test w["tong_lin"] < w["adk"] < w["fit_without_factor"]
        @test w["fit_without_factor"] >= emC("T-1361", "fit_without_factor_min")
        # the integral is deterministic: the worst ratios are the recorded ones (the report's), to their three digits
        ref == "piecewise" && @test all(k -> isapprox(w[k], emC("T-1361", "measured")[k]; rtol = 0.01), keys(w))
        # at the case's a₀ = 1.9 ADK with FBPIC's conventions releases less than the reference, and Tong and Lin's is closer to it
        @test r["adk"][i19] < 1 - emC("T-1361", "adk_low_at_1.9") && abs(r["tong_lin"][i19] - 1) < abs(r["adk"][i19] - 1)
    end
end
