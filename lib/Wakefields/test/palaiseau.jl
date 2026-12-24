# The case of the Palaiseau hydrogen experiment (cases/palaiseau-3d.toml, palaiseau-2d.toml) and the
# density table of a case's plasma, WP-124: T-1585 to T-1587.
using Accessors: @set
using ForwardDiff: ForwardDiff
using ParticleMeshElectromagnetic
using Wakefields
using Wakefields: parse_case

const PALAISEAU = TOML.parsefile(case_file("palaiseau-3d"))

"`PALAISEAU`'s dictionary with its plasma table changed by `f`."
function with_plasma(f)
    d = deepcopy(PALAISEAU)
    f(d["plasma"])
    return d
end

@testset "T-1585 a case's plasma through a density table: the problem holds the file's numbers in its element type, a dual in the table sets the type, and what is refused [A1, A3, A8, WP-124]" begin
    for name in ("palaiseau-2d", "palaiseau-3d"), F in (Float32, Float64)
        c = read_case(case_file(name))
        prob = EMProblem(c; float = F)
        x, y = c.plasma.profile
        @test prob isa EMProblem{ndims(prob),F} && ndims(prob) == (name == "palaiseau-2d" ? 2 : 3)
        @test prob.profile isa TabulatedProfile{F,30}
        @test prob.profile.values === F.(y) && prob.profile.start === F(x[1])
        @test all(k -> isapprox(prob.profile.start + prob.profile.offsets[k], x[k]; rtol = 2 * eps(F)), 1:30)
        @test params(prob).profile === prob.profile
        @test only(prob.species).density === F(c.plasma.density) && prob.ionization === nothing
    end
    # a dual value of the table carries through, in both dimensions
    for name in ("palaiseau-2d", "palaiseau-3d")
        c = read_case(case_file(name))
        v = c.plasma.profile.values
        d = ForwardDiff.Dual{Nothing}(Float32(v[12]), 1.0f0)
        prob = EMProblem((@set c.plasma.profile.values = Base.setindex(v, d, 12)); float = Float32)
        @test eltype(prob) === typeof(d) && prob.profile.values[12] === d && iszero(ForwardDiff.partials(prob.profile.values[11]))
        # and so do dual positions, all moved together: the start's partial is the shift's, the distances have none
        x = c.plasma.profile.positions
        prob = EMProblem((@set c.plasma.profile.positions = ForwardDiff.Dual{Nothing}.(Float32.(x), 1.0f0)); float = Float32)
        @test eltype(prob) === typeof(d) && ForwardDiff.partials(prob.profile.start, 1) === 1.0f0 &&
              all(o -> iszero(ForwardDiff.partials(o)), prob.profile.offsets)
    end
    # refusals, each naming the table
    @test_throws "exactly one of vacuum and profile" parse_case(with_plasma(p -> (p["vacuum"] = 1.0; p["ramp"] = 1.0)))
    @test_throws "exactly one of vacuum and profile" parse_case(with_plasma(p -> delete!(p, "profile")))
    @test_throws "exactly one of ramp and profile" parse_case(with_plasma(p -> p["ramp"] = 1.0))
    @test_throws "positions and values" parse_case(with_plasma(p -> delete!(p["profile"], "values")))
    @test_throws "positions and values" parse_case(with_plasma(p -> p["profile"]["ramp"] = 1.0))
    @test_throws "positions and values" parse_case(with_plasma(p -> p["profile"] = 3.0))
    @test_throws "arrays of numbers" parse_case(with_plasma(p -> p["profile"]["values"] = "none"))
    @test_throws "one value per position" parse_case(with_plasma(p -> pop!(p["profile"]["values"])))
    @test_throws "starts from vacuum" parse_case(with_plasma(p -> p["profile"]["values"][1] = 0.1))
    @test_throws "positions and values" parse_case(with_plasma(p -> p["profile"]["ramp"] = [1.0]))
    @test_throws "no keyword ramp" Wakefields.case_with(read_case(case_file("palaiseau-2d")); ramp = 500.0)
    @test_throws "other codes too has a vacuum" parse_case(merge(PALAISEAU, Dict{String,Any}("codes" => Dict{String,Any}("smilei_patches" => [1, 1]))))
end

# The case's numbers against what they are derived from: the paper's curve in data/palaiseau_gas.toml
# and the paper's laser, in SI, with the constants of the unit layer.
@testset "T-1586 the Palaiseau case is the paper's gas curve and laser in the units of A1, and its 2D file the 3D one's plane [A1, WP-124]" begin
    c = read_case(case_file("palaiseau-3d"))
    k = 2π / 0.8                                                       # c/ω₀ per µm
    gas = TOML.parsefile(joinpath(pkgdir(Wakefields), "data", "palaiseau_gas.toml"))
    z, n = Float64.(gas["z_um"]), Float64.(gas["density_1e20_cm3"])
    @test length(z) == length(n) && issorted(z) && 2.08 < maximum(n) < 2.10 && 5 < z[argmax(n)] < 11
    curve(zi) = (i = clamp(searchsortedlast(z, zi), 1, length(z) - 1); n[i] + (n[i + 1] - n[i]) * (zi - z[i]) / (z[i + 1] - z[i]))
    zt = c.plasma.profile.positions ./ k .- 90
    @test all(isapprox.(zt, [-78; -70:8:154]; atol = 1.0e-3))
    @test all(i -> isapprox(c.plasma.profile.values[i], curve(zt[i]); atol = 6.0e-4), 2:length(zt))
    profile = EMProblem(c).profile
    @test maximum(zi -> abs(density_factor(profile, (zi + 90) * k) - curve(zi)), -66:0.05:154) < 0.025
    # the density's unit: n_c = π/(r_e λ₀²) with r_e = α·ƛ_e, the reduced Compton wavelength ƛ_e = hc/(2π·mₑc²)
    re = FINE_STRUCTURE * HC_EV_M / ELECTRON_REST_ENERGY_EV / 2π
    nc = π / (re * c.laser.wavelength^2) * 1.0e-6                      # cm⁻³
    @test c.plasma.density * nc ≈ 1.0e20 rtol = 1.0e-5
    # the laser: the paper's vacuum curve along the axis with this a₀, focus and waist; focus, waist from the Rayleigh length, duration from the intensity's FWHM, and its energy
    L = c.laser
    vacuum = TOML.parsefile(joinpath(pkgdir(Wakefields), "data", "palaiseau_a0.toml"))["vacuum"]
    a(zi) = L.a0 / sqrt(1 + (((zi + 90) * k - L.focus) / (L.waist^2 / 2))^2)
    @test maximum(((zi, ai),) -> abs(a(zi) - ai), zip(vacuum["z_um"], vacuum["a0"])) < 3.0e-4
    @test L.focus / k - 90 ≈ 40 atol = 1.0e-3
    @test L.waist^2 / 2 / k ≈ 62.0 rtol = 1.0e-3
    ω = k * 1.0e6 * 299792458                                          # rad/s
    @test L.duration * sqrt(2 * log(2)) / ω ≈ 4.2e-15 rtol = 1.0e-4
    # pulse_energy3 in units of n_c·mₑc²·(c/ω₀)³
    joule = nc * 1.0e6 * ELECTRON_REST_ENERGY_EV * 1.602176634e-19 / (k * 1.0e6)^3
    @test pulse_energy3(L.a0, L.duration, L.waist) * joule ≈ 2.5e-3 rtol = 0.01
    # the window keeps the pulse: it leaves the antenna before the window moves, starts 40 behind the
    # front, and after falling back over the gas it is still 80 ahead of the window's back
    width = c.grid.length_wavelengths * 2π
    peak = c.window.start - L.delay + L.antenna.cells * 2π / L.antenna.cells_per_wavelength
    @test width - peak ≈ 40 atol = 1
    P = c.plasma.profile
    fallen = c.plasma.density / 2 * sum((P.positions[i + 1] - P.positions[i]) * (P.values[i] + P.values[i + 1]) / 2 for i in 1:(length(P.values) - 1))
    @test 70 < fallen < 80 && peak - fallen > 80
    # the run ends after the pulse has passed the table's last point, but for what the mesh adds; the pulse
    # fits the box where it is widest, at the antenna, within the PMLs
    xa = L.antenna.cells * 2π / L.antenna.cells_per_wavelength
    @test c.time.t_end - L.delay + xa - fallen > P.positions[end] + 40
    for (rows, per) in ((c.grid.rows, c.grid.y_cells_per_wavelength), (c.grid.z_rows, c.grid.z_cells_per_wavelength))
        @test (rows / 2 - c.numerics.pml_cells) * 2π / per > 2 * L.waist * sqrt(1 + ((L.focus - xa) / (L.waist^2 / 2))^2)
    end
    # the 2D file: every number but the ones it names is the 3D file's
    d2 = TOML.parsefile(case_file("palaiseau-2d"))
    drop(d, ks...) = filter(p -> !(p.first in ks), d)
    @test drop(d2, "name", "description", "dimensions", "grid", "plasma") == drop(PALAISEAU, "name", "description", "dimensions", "grid", "plasma")
    @test d2["grid"] == drop(PALAISEAU["grid"], "z_cells_per_wavelength", "z_rows")
    @test drop(d2["plasma"], "particles_per_cell") == drop(PALAISEAU["plasma"], "particles_per_cell")
end

@testset "T-1587 a case's laser takes its envelope's time from `envelope`, in 2D and 3D, the axis's without it, and none next to a shape [A1, WP-124]" begin
    for name in ("palaiseau-2d", "palaiseau-3d")
        c = read_case(case_file(name))
        @test only(EMProblem(c).lasers).envelope === WavefrontTime()
        bare = Wakefields.with_part(c, :laser, Base.structdiff(c.laser, NamedTuple{(:envelope,)}))
        @test only(EMProblem(bare).lasers).envelope === AxisTime()
        @test_throws "envelope" EMProblem(@set c.laser.envelope = "round")
        @test_throws "a shaped laser has no `envelope`" EMProblem(c; shape = (;))
    end
end
