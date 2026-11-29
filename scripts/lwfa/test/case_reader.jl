# The cross-code cases through Wakefields' case reader (WP-092), included by runtests.jl after
# ionization.jl: `parse_case` reads A5's and the ionization case files as they are, and
# `EMProblem(case)` gives the problems that the scripts' own builders gave before.

using Wakefields: parse_case, BORN_CASE

# The builders as they were before the case reader (main at 4472563, verbatim but for their names).
function old_pm_problem(case; plasma = true, T = Float64)
    d = derived(case)
    L, P = case["laser"], case["plasma"]
    laser = GaussianLaser(; a0 = T(L["a0"]), waist = T(L["waist"]), duration = T(L["duration"]), delay = T(L["delay"]),
                          focus = T(L["focus"] + d.xa), position = T(d.xa), center = T(d.yc),
                          polarization = T(polarization_angle(case)), envelope = laser_envelope(case))
    z = (zero(T), zero(T), zero(T))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P["density"]), zero(T), (1, 0),
                              Tuple(Int.(P["particles_per_cell"])), z, z, 1)
    n = (d.nx + d.na, d.ny)
    return EMProblem(String(case["name"]), (T(n[1] * d.dx), T(n[2] * d.dy)), n, T(d.dt), d.steps, plasma ? (e,) : (),
                     Int(P["seed"]), (1, 0); lasers = (laser,), boundaries = (:window, :periodic),
                     window = MovingWindow(; start = T(case["window"]["start"])),
                     profile = DensityRamp(; vacuum = T(P["vacuum"] + d.xa), ramp = T(P["ramp"])))
end
function old_pm_ion_problem(case; T = Float64, plasma = true, dopant = true, rates = "pm", envelope = laser_envelope(case))
    d = ion_derived(case)
    L, P, D = case["laser"], case["plasma"], case["dopant"]
    N = d.N
    z3 = (zero(T), zero(T), zero(T))
    center = N == 2 ? T(d.yc) : (T(d.yc), T(d.zc))
    pulse = GaussianLaser(; a0 = T(L["a0"]), waist = T(L["waist"]), duration = T(L["duration"]), delay = T(L["delay"]),
                          focus = T(L["focus"]), position = d.na * (T(2) * T(π) / T(round(Int, 2π / d.dx))), center,
                          polarization = T(polarization_angle(case)), envelope)
    ppc = Tuple(Int.(P["particles_per_cell"]))
    length(ppc) == N || error("plasma.particles_per_cell needs $N entries, got $ppc")
    kmode = ntuple(i -> i == 1 ? 1 : 0, N)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P["density"]), zero(T), kmode, ppc, z3, z3, 1)
    ion = nothing
    if plasma && dopant
        rows = (d.yc - d.rows, d.yc + d.rows)
        s = Float64.(D["section"])
        ion = FieldIonization(; density = T(D["density"]), levels = case_levels(T, case; rates), capacity = Int(get(D, "capacity", 400_000)),
                              every = 1, ppc = Tuple(Int.(D["particles_per_cell"])),
                              rows = N == 2 ? rows : (rows, (d.zc - d.rows_z, d.zc + d.rows_z)),
                              section = DopantSection(; start = T(s[1]), stop = T(s[2]), ramp = T(s[3])))
    end
    h = T.(d.h)
    box = ntuple(i -> d.cells[i] * h[i], N)
    boundaries = N == 2 ? (:window, :open) : (:window, :open, :open)
    return EMProblem(String(case["name"]), box, d.cells, T(d.dt), d.steps, plasma ? (e,) : (), Int(P["seed"]), kmode;
                     lasers = (pulse,), boundaries, window = MovingWindow(; start = T(case["window"]["start"])),
                     profile = DensityRamp(; vacuum = T(P["vacuum"]), ramp = T(P["ramp"])), ionization = ion)
end
old_pm_ion_numerics(case; mode = Reference()) =
    EMNumerics(; mode, absorber = PML(; cells = Int(case["grid"]["pml_cells"])), back_absorber = PML(; cells = Int(case["grid"]["back_pml_cells"])))

# The same value to the last bit: the same type, and for a bits type the same bits, else the same
# fields, elements or characters, all the way down.
same(a, b) = false
function same(a::T, b::T) where {T}
    isbitstype(T) && return a === b
    a isa AbstractString && return a == b
    a isa AbstractArray && return size(a) == size(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    fieldcount(T) == 0 && return a === b
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(T))
end

const LWFA_CASES = sort(filter(f -> startswith(f, "lwfa-2d"), readdir(joinpath(@__DIR__, "..", "cases"))))
const ION_CASES = ("ionization-2d.toml", "ionization-3d.toml")

@testset "T-1246 A5's and the ionization case files read into Wakefields' case, whose problem and numerics are the scripts' earlier builders' to the bit [A5, WP-092]" begin
    @test length(LWFA_CASES) == 6
    for f in LWFA_CASES
        d = TOML.parsefile(joinpath(@__DIR__, "..", "cases", f))
        c = read_case(joinpath(@__DIR__, "..", "cases", f))
        @test c isa LWFACase{2} && c.schema == "lwfa-proposal-1" && c.grid.origin == "injection_plane" && c.dopant === nothing
        @test c.laser.wavelength === d["lambda0_um"] * 1e-6 && c.grid.cells == Tuple(d["grid"]["cells"])
        @test c.diagnostics.map_outputs == Tuple(d["diagnostics"]["map_outputs"])
        for T in (Float64, Float32), plasma in (true, false)
            @test same(pm_problem(d; plasma, T), old_pm_problem(d; plasma, T))
        end
        @test same(EMNumerics(c), EMNumerics(; mode = Reference()))
    end
    for f in ION_CASES
        d = TOML.parsefile(joinpath(@__DIR__, "..", "cases", f))
        c = parse_case(d)
        N = length(d["grid"]["cells"])
        @test c isa LWFACase{N} && c.grid.origin == "box" && c.dopant.section === (start = 108.0, stop = 132.0, ramp = 4.0)
        @test c.comparison.picongpu_field_ratio == d["comparison"]["picongpu_field_ratio"]
        for T in (Float64, Float32), (plasma, dopant) in ((true, true), (true, false), (false, true)), rates in ("pm", "smilei", "picongpu")
            @test same(pm_ion_problem(d; T, plasma, dopant, rates), old_pm_ion_problem(d; T, plasma, dopant, rates))
        end
        @test same(pm_ion_problem(d; envelope = AxisTime()), old_pm_ion_problem(d; envelope = AxisTime()))
        @test same(pm_ion_numerics(d), old_pm_ion_numerics(d)) && same(pm_ion_numerics(d; mode = Fast()), old_pm_ion_numerics(d; mode = Fast()))
    end
    # the comparison sees a last bit and an element type
    d = TOML.parsefile(joinpath(@__DIR__, "..", "cases", "ionization-2d.toml"))
    @test !same(pm_ion_problem(d; T = Float32), old_pm_ion_problem(d))
    d2 = deepcopy(d); d2["laser"]["waist"] = nextfloat(d["laser"]["waist"])
    @test !same(pm_ion_problem(d2), old_pm_ion_problem(d))
    # a case of either schema refuses a key its builder does not take
    @test_throws ArgumentError EMProblem(parse_case(d); shape = (;))
    @test_throws ArgumentError EMProblem(BORN_CASE; plasma = false)
end
