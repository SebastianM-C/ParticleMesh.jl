# The pulse-shape cases of WP-087 (src/pulses.jl, cases/pulse-2d.toml and pulse-3d.toml), WP-092:
# the case files hold the numbers the scripts' constants had, and every other value is the base
# case's. The builders moved verbatim and read the case only through these constants.
# Included by runtests.jl after cases3d.jl.
using Wakefields: PULSE_CASE, PULSE_3D_CASE, PCASE, PULSE_BOX, PCASE3, PULSE3_BOX, PULSE3_MODE_BOUND, budget, budget3, case_gather, parse_case,
                  TRAPPED_CASE, TRAPPED_3D_CASE

# The constants as they were before the case files (scripts/optim/pulse2d_case.jl and
# pulse3d_case.jl on main at 666f496, verbatim but for their names).
const OLD_PCASE = (a0_energy = 1.9, density = 0.072, delay = 54.0, duration = 6.0, na = 0.325556, radius = 0.75, order = 4, samples = 128,
                   spectral_samples = 512, modes = (3, 4),
                   x0 = (80.0, 0.0, 0.0, 0.0, 0.0), names = ("focus", "aberration3", "aberration4", "gdd", "tod"),
                   scale = (80.0, 0.25, 0.25, 10.0, 25.0))
const OLD_PULSE_BOX = (lo = [64.0, -0.3, -0.3, -12.0, -30.0], hi = [110.0, 0.3, 0.3, 12.0, 30.0], scale = collect(OLD_PCASE.scale))
const OLD_PCASE3 = (a0_energy = 1.9, density = 0.072, delay = 54.0, duration = 6.0, na = 0.371536, radius = 0.75, order = 4, radial = 64, angular = 256,
                    spectral_samples = 512, modes = (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                    x0 = (80.0, ntuple(_ -> 0.0, 11)..., 0.0, 0.0),
                    names = ("focus", ntuple(k -> "z" * string((3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)[k]), 11)..., "gdd", "tod"),
                    scale = (80.0, ntuple(_ -> 0.1, 11)..., 10.0, 25.0))
const OLD_PULSE3_MODE_BOUND = 0.1
const OLD_PULSE3_BOX = (lo = [64.0; fill(-OLD_PULSE3_MODE_BOUND, 11); -12.0; -30.0], hi = [110.0; fill(OLD_PULSE3_MODE_BOUND, 11); 12.0; 30.0],
                        scale = collect(OLD_PCASE3.scale))

# The keys at which two case files differ: `table.key`, or the table's name when one side lacks it.
function case_differences(a, b)
    out = String[]
    for k in union(keys(a), keys(b))
        haskey(a, k) && haskey(b, k) || (push!(out, k); continue)
        if a[k] isa AbstractDict && b[k] isa AbstractDict
            append!(out, ("$k.$j" for j in union(keys(a[k]), keys(b[k])) if !isequal(get(a[k], j, missing), get(b[k], j, missing))))
        else
            isequal(a[k], b[k]) || push!(out, k)
        end
    end
    return sort!(out)
end

# The same named tuple of vectors, to the bit and the element type.
same_box(a, b) = keys(a) == keys(b) && all(typeof(a[k]) === typeof(b[k]) && a[k] == b[k] && map(bitstring, a[k]) == map(bitstring, b[k]) for k in keys(a))

@testset "T-1248 the pulse-shape cases' files hold WP-087's constants, and every other value is their base case's [A3, WP-087, WP-092]" begin
    @test PULSE_CASE isa LWFACase{2} && PULSE_3D_CASE isa LWFACase{3}
    @test (PULSE_CASE.name, PULSE_3D_CASE.name) == ("pulse2d", "pulse3d")
    # the constants the builders read, identical to the scripts' literals
    @test PCASE === OLD_PCASE && PCASE3 === OLD_PCASE3 && PULSE3_MODE_BOUND === OLD_PULSE3_MODE_BOUND
    @test same_box(PULSE_BOX, OLD_PULSE_BOX) && same_box(PULSE3_BOX, OLD_PULSE3_BOX)
    # the fixed energy is the base Gaussian's budget, and the dopant the trapped case's fraction
    @test PULSE_CASE.laser.energy === budget(PCASE.a0_energy) && PULSE_3D_CASE.laser.energy === budget3(PCASE3.a0_energy)
    @test PULSE_CASE.dopant.fraction === TRAPPED_CASE.dopant.fraction && PULSE_CASE.objective.rise === TRAPPED_CASE.objective.rise
    @test case_gather(PULSE_CASE) === nothing && case_gather(PULSE_3D_CASE) === case_gather(TRAPPED_3D_CASE)
    @test PULSE_3D_CASE.pulse.balance == 12
    # every value but those the files' comments name is born-2d.toml's and trapped-3d.toml's
    @test case_differences(TOML.parsefile(case_file("pulse-2d")), TOML.parsefile(case_file("born-2d"))) ==
          ["description", "dopant.density", "dopant.fraction", "laser.a0", "laser.energy", "name", "numerics.gather", "objective.rise", "optimization", "pulse"]
    @test case_differences(TOML.parsefile(case_file("pulse-3d")), TOML.parsefile(case_file("trapped-3d"))) ==
          ["description", "name", "optimization.budgets", "optimization.free", "optimization.hi", "optimization.lo", "optimization.parameters",
           "optimization.scale", "pulse"]
    # a pulse case is built by its own builders, and its [pulse] table is checked against its dimensions
    @test_throws ArgumentError EMProblem(PULSE_CASE)
    @test_throws ArgumentError EMProblem(PULSE_3D_CASE)
    d2, d3 = TOML.parsefile(case_file("pulse-2d")), TOML.parsefile(case_file("pulse-3d"))
    with_pulse(d, kv...) = (e = deepcopy(d); merge!(e["pulse"], Dict(kv...)); e)
    without_pulse(d, k) = (e = deepcopy(d); delete!(e["pulse"], k); e)
    @test parse_case(d2) isa LWFACase{2} && parse_case(d3) isa LWFACase{3}
    @test_throws ArgumentError parse_case(with_pulse(d2, "profile" => "zernike"))
    @test_throws ArgumentError parse_case(with_pulse(d3, "profile" => "pupil"))
    @test_throws ArgumentError parse_case(with_pulse(d2, "radial" => 8))
    @test_throws ArgumentError parse_case(with_pulse(d3, "samples" => 8))
    @test_throws ArgumentError parse_case(without_pulse(d2, "samples"))
    @test_throws ArgumentError parse_case(without_pulse(d3, "angular"))
    @test_throws ArgumentError parse_case(without_pulse(d3, "gdd"))
    @test_throws ArgumentError parse_case(with_pulse(d2, "aberrations" => [0.0]))
    @test_throws ArgumentError parse_case(with_pulse(d3, "balance" => 4))
    @test_throws ArgumentError parse_case(with_pulse(d2, "colour" => "red"))
end
