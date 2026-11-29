# The cross-code cases in Wakefields' schema (WP-092), included by runtests.jl after
# ionization.jl: each case file of scripts/lwfa/cases/ is its file of the earlier layouts
# (`legacy/`, the layouts that published runs keep) through `upgrade_case`, and `EMProblem(case)`
# gives the problems that the scripts' own builders gave from the earlier files.

using Wakefields: parse_case, upgrade_case, case_with, BORN_CASE

# The builders as they were before the case reader (main at 4472563, verbatim but for their names
# and for the derived numbers, polarization, envelope and levels, which the helpers now take from
# the case read; the derived numbers are checked against the earlier files' below).
function old_pm_problem(case; plasma = true, T = Float64)
    d = derived(parse_case(case))
    L, P = case["laser"], case["plasma"]
    laser = GaussianLaser(; a0 = T(L["a0"]), waist = T(L["waist"]), duration = T(L["duration"]), delay = T(L["delay"]),
                          focus = T(L["focus"] + d.xa), position = T(d.xa), center = T(d.yc),
                          polarization = T(polarization_angle(parse_case(case))), envelope = laser_envelope(parse_case(case)))
    z = (zero(T), zero(T), zero(T))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P["density"]), zero(T), (1, 0),
                              Tuple(Int.(P["particles_per_cell"])), z, z, 1)
    n = (d.nx + d.na, d.ny)
    return EMProblem(String(case["name"]), (T(n[1] * d.dx), T(n[2] * d.dy)), n, T(d.dt), d.steps, plasma ? (e,) : (),
                     Int(P["seed"]), (1, 0); lasers = (laser,), boundaries = (:window, :periodic),
                     window = MovingWindow(; start = T(case["window"]["start"])),
                     profile = DensityRamp(; vacuum = T(P["vacuum"] + d.xa), ramp = T(P["ramp"])))
end
function old_pm_ion_problem(case; T = Float64, plasma = true, dopant = true, rates = "pm", envelope = laser_envelope(parse_case(case)))
    d = ion_derived(parse_case(case))
    L, P, D = case["laser"], case["plasma"], case["dopant"]
    N = d.N
    z3 = (zero(T), zero(T), zero(T))
    center = N == 2 ? T(d.yc) : (T(d.yc), T(d.zc))
    pulse = GaussianLaser(; a0 = T(L["a0"]), waist = T(L["waist"]), duration = T(L["duration"]), delay = T(L["delay"]),
                          focus = T(L["focus"]), position = d.na * (T(2) * T(π) / T(round(Int, 2π / d.dx))), center,
                          polarization = T(polarization_angle(parse_case(case))), envelope)
    ppc = Tuple(Int.(P["particles_per_cell"]))
    length(ppc) == N || error("plasma.particles_per_cell needs $N entries, got $ppc")
    kmode = ntuple(i -> i == 1 ? 1 : 0, N)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P["density"]), zero(T), kmode, ppc, z3, z3, 1)
    ion = nothing
    if plasma && dopant
        rows = (d.yc - d.rows, d.yc + d.rows)
        s = Float64.(D["section"])
        ion = FieldIonization(; density = T(D["density"]), levels = case_levels(T, parse_case(case); rates), capacity = Int(get(D, "capacity", 400_000)),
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

const CASES_DIR, LEGACY_DIR = joinpath(@__DIR__, "..", "cases"), joinpath(@__DIR__, "legacy")
const LWFA_CASES = sort(filter(f -> startswith(f, "lwfa-2d"), readdir(CASES_DIR)))
const ION_CASES = ("ionization-2d.toml", "ionization-3d.toml")

@testset "T-1246 A5's and the ionization case files are their earlier files in Wakefields' schema, whose problem and numerics are the scripts' earlier builders' to the bit [A5, WP-092]" begin
    @test length(LWFA_CASES) == 6 && sort(readdir(LEGACY_DIR)) == sort([LWFA_CASES; ION_CASES...])
    for f in LWFA_CASES
        old = TOML.parsefile(joinpath(LEGACY_DIR, f))
        @test upgrade_case(old) == TOML.parsefile(joinpath(CASES_DIR, f))
        c = read_case(joinpath(CASES_DIR, f))
        @test c isa LWFACase{2} && c.grid.origin == "injection_plane" && c.dopant === nothing && c.codes !== nothing
        g, t = old["grid"], old["time"]
        d = derived(c)
        @test (d.dx, d.dy, d.nx, d.ny, d.na, d.steps, d.every) === (g["dx"], g["dy"], g["cells"]..., g["antenna_cells"], t["steps"], t["fields_every"])
        @test c.laser.wavelength === old["lambda0_um"] * 1e-6 && c.diagnostics.map_outputs == Tuple(old["diagnostics"]["map_outputs"])
        for T in (Float64, Float32), plasma in (true, false)
            @test same(pm_problem(c; plasma, T), old_pm_problem(old; plasma, T))
        end
        @test same(EMNumerics(c), EMNumerics(; mode = Reference()))
    end
    for f in ION_CASES
        old = TOML.parsefile(joinpath(LEGACY_DIR, f))
        @test upgrade_case(old) == TOML.parsefile(joinpath(CASES_DIR, f))
        c = read_case(joinpath(CASES_DIR, f))
        g = old["grid"]
        N = length(g["cells"])
        @test c isa LWFACase{N} && get(c.grid, :origin, "box") == "box" && c.dopant.section === (ramp = 4.0, start = 108.0, stop = 132.0)
        @test c.comparison.picongpu_field_ratio == old["comparison"]["picongpu_field_ratio"]
        d = ion_derived(c)
        @test d.h === (N == 2 ? (g["dx"], g["dy"]) : (g["dx"], g["dy"], g["dz"])) && d.cells === Tuple(g["cells"]) && d.na === g["antenna_cells"]
        for T in (Float64, Float32), (plasma, dopant) in ((true, true), (true, false), (false, true)), rates in ("pm", "smilei", "picongpu")
            @test same(pm_ion_problem(c; T, plasma, dopant, rates), old_pm_ion_problem(old; T, plasma, dopant, rates))
        end
        @test same(pm_ion_problem(c; envelope = AxisTime()), old_pm_ion_problem(old; envelope = AxisTime()))
        @test same(pm_ion_numerics(c), old_pm_ion_numerics(old)) && same(pm_ion_numerics(c; mode = Fast()), old_pm_ion_numerics(old; mode = Fast()))
    end
    # a published run's case of the earlier layout reads as its rewrite
    @test same(read_case(joinpath(LEGACY_DIR, "lwfa-2d.toml")), read_case(joinpath(CASES_DIR, "lwfa-2d.toml")))
    # the comparison sees a last bit and an element type
    old = TOML.parsefile(joinpath(LEGACY_DIR, "ionization-2d.toml"))
    c = read_case(joinpath(CASES_DIR, "ionization-2d.toml"))
    @test !same(pm_ion_problem(c; T = Float32), old_pm_ion_problem(old))
    @test !same(pm_ion_problem(case_with(c; waist = nextfloat(c.laser.waist))), old_pm_ion_problem(old))
    # a case of three codes refuses a key of a case of ParticleMesh alone, and the other way round
    @test_throws ArgumentError EMProblem(c; shape = (;))
    @test_throws ArgumentError EMProblem(BORN_CASE; plasma = false)
end
