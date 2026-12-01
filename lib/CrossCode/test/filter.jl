# The matched binomial current filter in the generators (WP-038). Included by runtests.jl after
# picongpu.jl.

# The Smilei namelist of a case with its filter pass count replaced.
with_passes(case, p) = (c = deepcopy(case); c["numerics"]["filter_passes"] = p; c)

@testset "T-550 Smilei: the case's pass count becomes CurrentFilter, refused where Smilei cannot match it [A2, A5, WP-038]" begin
    for name in ("landau-oblique-2d-filter1", "landau-oblique-2d-filter2")
        case = load_case(name)
        p = case["numerics"]["filter_passes"]
        text = namelist(case)
        @test smilei_parameters(case).filter_passes == p
        # one block, binomial, the count along every axis (Params.cpp copies one entry to all axes)
        @test count("CurrentFilter(", text) == 1
        m = match(r"CurrentFilter\(\s*model = \"(\w+)\",\s*passes = \[(\d+)\],\s*\)", text)
        @test m !== nothing && m.captures[1] == "binomial" && parse(Int, m.captures[2]) == p
        # the filter is the only difference from the same case unfiltered, whose namelist has none
        plain = namelist(with_passes(case, 0))
        @test !occursin("CurrentFilter", plain)
        @test replace(text, SmileiDeck.current_filter_block(smilei_parameters(case)) => "") == plain
    end
    # the committed cases keep their namelists (zero passes write no block; T-270 checks the hashes)
    for name in ("landau", "two-stream", "two-stream-256", "landau-oblique-2d", "weibel-2d")
        @test !occursin("CurrentFilter", namelist(load_case(name)))
    end
    # schema 1 takes the same block
    l1 = with_passes(load_case("landau"), 3)
    @test occursin("CurrentFilter(\n    model = \"binomial\",\n    passes = [3],\n)", namelist(l1))
    # refusals: Smilei's filter has no GPU code path; counts must be non-negative integers
    f1 = load_case("landau-oblique-2d-filter1")
    @test_throws ErrorException namelist(f1; gpu = true)
    @test !occursin("CurrentFilter", namelist(with_passes(f1, 0); gpu = true))
    @test_throws ErrorException smilei_parameters(with_passes(f1, -1))
    @test_throws ErrorException smilei_parameters(with_passes(f1, 1.5))
    @test_throws ErrorException smilei_parameters(with_passes(load_case("landau"), -2))
end

@testset "T-551 PIConGPU: one pass becomes the binomial current interpolation, more are refused [A2, A5, WP-038]" begin
    f1 = load_case("landau-oblique-2d-filter1")
    p1 = picongpu_parameters(f1)
    @test p1.filter_passes == 1
    args = run_arguments(p1)
    @test occursin("--currentInterpolation binomial", args) && !occursin("--currentInterpolation none", args)
    @test occursin("--currentInterpolation none", run_arguments(picongpu_parameters(with_passes(f1, 0))))
    # PIConGPU refuses binomial with an activated current background; the generator never activates it
    @test occursin("static constexpr bool activated = false;",
                   match(r"class FieldBackgroundJ.*?};"s, param_files(f1)["fieldBackground.param"]).match)
    # a schema-1 case with one pass is matched too (the quasi-1D box filters k_y = 0 by 1 along y)
    @test occursin("--currentInterpolation binomial", run_arguments(picongpu_parameters(with_passes(load_case("landau"), 1))))
    for p in (2, 3)
        err = try picongpu_parameters(with_passes(f1, p)); nothing catch e; e end
        @test err isa ErrorException && occursin("one fixed pass", err.msg)
    end
    @test_throws ErrorException picongpu_parameters(load_case("landau-oblique-2d-filter2"))
    @test_throws ErrorException picongpu_parameters(with_passes(f1, -1))
    @test_throws ErrorException picongpu_parameters(with_passes(f1, 1.0))
    @test_throws ErrorException picongpu_parameters(with_passes(f1, 0.5))
end
