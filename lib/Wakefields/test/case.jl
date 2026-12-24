# The case type and its files (src/case.jl, cases/), WP-092: a case file reads into one value
# whose problem is the one the builders of WP-064 and WP-065 made before the case files.
using Accessors: @set
using ForwardDiff: ForwardDiff
using ParticleMeshCore
using ParticleMeshElectromagnetic
using Wakefields
using Wakefields: BORN_CASE, TRAPPED_CASE, BCASE, TCASE, TRAPPED_BOX, budget, case_with

# The constants and the builders as they were before the case files (main at e9ca586, verbatim
# but for their names), against which the case files' problems are compared field for field.
const OLD_BCASE = (waist = 10.0, delay = 54.0, focus = 80.0, vacuum = 64.0, ramp = 40.0, start = 108.0, a0 = 1.9,
                   duration = 6.0, density = 0.072, ppl = 32, length_wavelengths = 14, rows = 128, dy = π / 4, ppc = (2, 2),
                   t_end = 300.0, pml_y = 12, pml_x_wavelengths = 0.25,
                   dopant = 0.00072, section = (start = 108.0, stop = 132.0, ramp = 4.0), half_rows = 18, cutoff = 24.0,
                   every = 1, capacity = 400_000, wavelength = 0.8e-6, fade = (12.0, 24.0), u_fast = 5.0)
const OLD_TCASE = (a0_energy = 1.9, budgets = (1.9, 2.175, 2.4), dopant_fraction = 0.01, rise = (3.0, 5.0), fade = (12.0, 24.0),
                   x0 = (6.0, 10.0, 80.0, 54.0, 0.072), names = ("duration", "waist", "focus", "delay", "density"),
                   scale = (6.0, 10.0, 80.0, 54.0, 0.072), free = (1, 2, 3, 5))
const OLD_TRAPPED_BOX = (lo = [4.0, 6.0, 64.0, 0.05], hi = [9.0, 14.0, 110.0, 0.10], scale = [OLD_TCASE.scale[i] for i in OLD_TCASE.free])

function old_born_problem(a0 = OLD_BCASE.a0, dopant = OLD_BCASE.dopant; t_end = OLD_BCASE.t_end, ppl::Integer = OLD_BCASE.ppl, ny::Integer = 1, every::Integer = OLD_BCASE.every,
                          capacity::Integer = OLD_BCASE.capacity, section = OLD_BCASE.section, duration = OLD_BCASE.duration, density = OLD_BCASE.density, ramp = OLD_BCASE.ramp,
                          waist = OLD_BCASE.waist, delay = OLD_BCASE.delay, focus = OLD_BCASE.focus, extend::Integer = 0,
                          float::Type{<:AbstractFloat} = Float64, shape = nothing, rows::Integer = OLD_BCASE.rows)
    ppl % 8 == 0 || throw(ArgumentError("ppl must be a multiple of 8 to keep Δy = π/4, got $ppl"))
    ny >= 1 || throw(ArgumentError("ny must be at least 1, got $ny"))
    extend >= 0 || throw(ArgumentError("extend must be at least 0, got $extend"))
    base(x) = x isa AbstractFloat ? float : typeof(x)
    shaped = shape === nothing ? () : (PulseShapes.parameter_values(shape.profile)..., PulseShapes.parameter_values(shape.envelope)...)
    T = promote_type(base(a0), base(dopant), base(duration), base(density), base(waist), base(delay), base(focus), map(base, shaped)..., float)
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    hy = (ppl ÷ 8) * h / ny
    cells = ((OLD_BCASE.length_wavelengths + extend) * ppl, rows * ny)
    dt = T(95) / 100 / sqrt(1 / h^2 + 1 / hy^2)
    nsteps = ceil(Int, t_end / Float64(ForwardDiff.value(dt)))
    hy64 = Float64(ForwardDiff.value(hy))
    yc = cells[2] * hy64 / 2
    position, center = max(12, 192 ÷ ppl) * (2 * T(π) / 32), cells[2] * hy / 2
    pulse = shape === nothing ?
            GaussianLaser(; a0 = T(a0), waist = T(waist), duration = T(duration), delay = T(delay), focus = T(focus), position, center) :
            ShapedLaser(; a0 = T(a0), delay = T(delay), focus = T(focus), position, center, profile = PulseShapes.convert_eltype(T, shape.profile),
                        envelope = PulseShapes.convert_eltype(T, shape.envelope), phase = T(get(shape, :phase, 0)))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(density), zero(T), (1, 0), OLD_BCASE.ppc, z3, z3, 1)
    levels = (adk_level(T, :N, 6; wavelength = OLD_BCASE.wavelength, cutoff = OLD_BCASE.cutoff),
              adk_level(T, :N, 7; wavelength = OLD_BCASE.wavelength, cutoff = OLD_BCASE.cutoff))
    ion = FieldIonization(; density = T(dopant), levels, capacity, every, ppc = (1, 1),
                          rows = (yc - OLD_BCASE.half_rows * ny * hy64, yc + OLD_BCASE.half_rows * ny * hy64),
                          section = DopantSection(; start = T(section.start), stop = T(section.stop), ramp = T(section.ramp)))
    return EMProblem("born2d", (cells[1] * h, cells[2] * hy), cells, dt, nsteps, (e,), 1, (1, 0);
                     lasers = (pulse,), boundaries = (:window, :open), window = MovingWindow(; start = T(OLD_BCASE.start) + extend * 2 * T(π)),
                     profile = DensityRamp(; vacuum = T(OLD_BCASE.vacuum), ramp = T(ramp)), ionization = ion)
end

old_born_numerics(ppl::Integer = OLD_BCASE.ppl, ny::Integer = 1; gather = nothing) =
    EMNumerics(; mode = Reference(), absorber = PML(; cells = OLD_BCASE.pml_y * ny), back_absorber = PML(; cells = max(4, round(Int, OLD_BCASE.pml_x_wavelengths * ppl))), gather)

function old_trapped_problem(duration, waist, focus, delay, density; energy = budget(), ppl::Integer = OLD_BCASE.ppl, ny::Integer = 1,
                             capacity::Integer = trapped_capacity(ppl, ny), kw...)
    a0 = a0_for_energy(duration, waist; energy)
    fraction = convert(typeof(float(ForwardDiff.value(density))), OLD_TCASE.dopant_fraction)
    return old_born_problem(a0, fraction * density; duration, waist, focus, delay, density, ppl, ny, capacity, kw...)
end

# The same value to the last bit: the same type, and for a bits type the same bits (a dual's
# partials included), else the same fields, elements or characters, all the way down.
same(a, b) = false
function same(a::T, b::T) where {T}
    isbitstype(T) && return a === b
    a isa AbstractString && return a == b
    a isa AbstractArray && return size(a) == size(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    fieldcount(T) == 0 && return a === b
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(T))
end
# Problems of differently named cases: the same but for the name.
same_but_name(a::EMProblem, b::EMProblem) =
    all(f -> f === :name || same(getfield(a, f), getfield(b, f)), fieldnames(typeof(a))) && typeof(a) == typeof(b)

"A case file in a temporary directory: born-2d.toml with `edit` applied to its text."
function edited_case(edit)
    path = joinpath(mktempdir(), "case.toml")
    write(path, edit(read(case_file("born-2d"), String)))
    return path
end

@testset "T-1244 a case file reads into one value, every key checked, and holds the cases' constants to the bit [A5, WP-092]" begin
    c = read_case(case_file("born-2d"))
    @test c isa LWFACase{2} && same(c, BORN_CASE) && c.diagnostics === nothing && c.codes === nothing
    @test c.name == "born2d" && c.laser.a0 === 1.9 && c.grid.cells_per_wavelength === 32
    @test c.dopant.section === (ramp = 4.0, start = 108.0, stop = 132.0) && c.plasma.particles_per_cell === (2, 2)
    @test c.optimization === nothing && !haskey(c.objective, :rise)
    # the constants the scripts read are the case files', to the bit and in the same order
    @test same(BCASE, OLD_BCASE) && same(TCASE, OLD_TCASE) && same(TRAPPED_BOX, OLD_TRAPPED_BOX)
    # the trapped case is the born case but for what its file names: the energy in place of a₀,
    # the dopant's fraction in place of its density and its rate law (WP-101), the trapping
    # weight, the optimization
    t = TRAPPED_CASE
    @test t.laser.energy === budget() === pulse_energy(1.9, 6.0, 10.0) && !haskey(t.laser, :a0)
    @test same(Base.structdiff(t.laser, (; energy = 0)), Base.structdiff(c.laser, (; a0 = 0)))
    @test same(Base.structdiff(t.dopant, (; fraction = 0, law = 0)), Base.structdiff(c.dopant, (; density = 0, law = 0)))
    @test c.dopant.law == "adk" && t.dopant.law == "tong-lin" && c.numerics.gather == "compensated"
    @test t.dopant.fraction * t.plasma.density ≈ c.dopant.density rtol = 4eps()
    @test same(Base.structdiff(t.objective, (; rise = 0)), c.objective) && t.objective.rise === (3.0, 5.0)
    for part in (:grid, :time, :window, :plasma, :numerics)
        @test same(getfield(t, part), getfield(c, part))
    end
    @test t.name == "trapped2d" && t.optimization.free === ("duration", "waist", "focus", "density")
    # Accessors' @set changes a case, and the problem follows
    c2 = @set c.laser.duration = 7.5
    @test c2.laser.duration === 7.5 && c.laser.duration === 6.0
    @test same(EMProblem(c2), old_born_problem(; duration = 7.5))
    @test same(EMProblem(@set c.grid.cells_per_wavelength = 16), old_born_problem(; ppl = 16))
    c16 = @set c.grid.cells_per_wavelength = 16
    @test same(case_with(c; ppl = 16, a0 = 2.0), @set c16.laser.a0 = 2.0)
    @test_throws ArgumentError case_with(c; wavelength = 1.0)
    @test_throws ArgumentError case_with(read_case(edited_case(s -> replace(s, r"\[dopant\].*?\n\n"s => ""))); capacity = 10)
    # what the reader refuses, each with the file and the table named
    refused(edit) = try
        read_case(edited_case(edit)); "read"
    catch err
        err isa ArgumentError ? sprint(showerror, err) : rethrow()
    end
    @test occursin("schema", refused(s -> replace(s, "wakefields-1" => "wakefields-0")))
    @test occursin("[laser] has no key wasit", refused(s -> replace(s, "waist = 10.0" => "wasit = 10.0")))
    @test occursin("[plasma] takes exactly one of ramp and profile", refused(s -> replace(s, "ramp = 40.0" => "")))
    @test occursin("[laser] takes exactly one of a0 and energy", refused(s -> replace(s, "\na0 = 1.9\n" => "\na0 = 1.9\nenergy = 1.0\n")))
    @test occursin("[laser] takes exactly one of a0 and energy", refused(s -> replace(s, "\na0 = 1.9\n" => "\n")))
    @test occursin("[dopant] takes exactly one of density and fraction", refused(s -> replace(s, "density = 0.00072" => "")))
    @test occursin("the case needs the table [numerics]", refused(s -> replace(s, r"\[numerics\].*"s => "")))
    @test occursin("no top-level key or table objectives", refused(s -> replace(s, "[objective]" => "[objectives]")))
    @test occursin("dimensions = 4", refused(s -> replace(s, "dimensions = 2" => "dimensions = 4")))
    # the optional keys take their defaults, and a case without a dopant has no ionization
    d = read_case(edited_case(s -> replace(s, "y_refine = 1\n" => "", "extend_wavelengths = 0 " => "#")))
    @test same(d, c)
    nodopant = read_case(edited_case(s -> replace(s, r"\[dopant\].*?\n\n"s => "")))
    @test nodopant.dopant === nothing && EMProblem(nodopant).ionization === nothing
    @test_throws ArgumentError EMNumerics(@set c.numerics.mode = "fast")
end

@testset "T-1245 a case's problem and numerics are the earlier builders', field for field, in Float64, Float32 and duals [A3, A8, WP-092]" begin
    c = BORN_CASE
    D64 = ForwardDiff.Dual{Nothing}(1.9, 1.0, 0.0)
    D32 = ForwardDiff.Dual{Nothing}(1.9f0, 1.0f0)
    other = (; ppl = 16, ny = 2, extend = 2, rows = 64, t_end = 60.0, every = 2, capacity = 1000, section = (start = 100.0, stop = 120.0, ramp = 2.0),
             duration = 5.0, density = 0.08, ramp = 30.0, waist = 8.0, delay = 50.0, focus = 70.0)
    @test same(EMProblem(c), old_born_problem())
    @test same(born_problem(), old_born_problem())
    # the comparison sees a last bit, an element type and a dual's partial
    @test !same(born_problem(; duration = nextfloat(6.0)), old_born_problem())
    @test !same(born_problem(; float = Float32), old_born_problem())
    @test !same(born_problem(ForwardDiff.Dual{Nothing}(1.9, 1.0, 0.0)), old_born_problem(ForwardDiff.Dual{Nothing}(1.9, 0.0, 1.0)))
    for (args, kw) in (((), (;)), ((), (; float = Float32)), ((D64,), (;)), ((D32, 7.2f-4), (; float = Float32)),
                       ((2.1, 0.0005), other), ((2.1, 0.0005), merge(other, (; float = Float32))))
        @test same(born_problem(args...; kw...), old_born_problem(args...; kw...))
    end
    # a shaped pulse in place of the Gaussian (WP-087)
    shape = (; profile = PupilBeam(; na = 0.05, amplitude = SuperGaussianPupil(; radius = 1.0, order = 4), aberrations = (0.0, 0.0, 0.1), samples = 16),
             envelope = SpectralEnvelope(; duration = 6.0, gdd = 0.5, tod = 0.0, samples = 256), phase = 0.25)
    @test same(born_problem(; shape, ppl = 16), old_born_problem(; shape, ppl = 16))
    @test same(born_problem(; shape, ppl = 16, float = Float32), old_born_problem(; shape, ppl = 16, float = Float32))
    @test same(EMProblem(@set(c.grid.cells_per_wavelength = 16); shape), old_born_problem(; shape, ppl = 16))
    for (ppl, ny) in ((32, 1), (16, 2), (8, 1), (64, 1)), gather in (nothing, CompensatedGather())
        @test same(born_numerics(ppl, ny; gather), old_born_numerics(ppl, ny; gather))
        @test same(EMNumerics(case_with(c; ppl, ny); gather), old_born_numerics(ppl, ny; gather))
    end
    # the trapped case: the five parameters, a budget, a resolution, and Float32 duals of the free ones
    x0 = TCASE.x0
    # with the born case's rate law (WP-101 gave the trapped case Tong and Lin's) it is the earlier builder's
    @test same_but_name(EMProblem(@set TRAPPED_CASE.dopant.law = "adk"), old_trapped_problem(x0...)) && EMProblem(TRAPPED_CASE).name == "trapped2d"
    d(v, i) = ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32(i == j), 4)...)
    duals = (d(x0[1], 1), d(x0[2], 2), d(x0[3], 3), Float32(x0[4]), d(x0[5], 4))
    for (x, kw) in ((x0, (;)), ((7.0, 9.0, 90.0, 54.0, 0.08), (; energy = budget(2.4))), (x0, (; ppl = 64, ny = 2, t_end = 50.0)),
                    (duals, (; float = Float32)), (x0, (; float = Float32, extend = 4)))
        @test same_but_name(trapped_problem(x...; law = "adk", kw...), old_trapped_problem(x...; kw...))
    end
    @test_throws ArgumentError born_problem(; ppl = 12)
    for kw in ((; ppl = 16.0), (; ny = 1.5), (; rows = 64.0), (; extend = 1.0))
        @test_throws ArgumentError born_problem(; kw...)
    end
    @test_throws ArgumentError EMProblem(@set BORN_CASE.grid.y_cells_per_wavelength = 8.5)
    @test_throws ArgumentError trapped_problem(x0...; a0 = 2.0)
    # the numerics have the PMLs a case names, where a study's @set reaches them
    c = BORN_CASE
    @test EMNumerics(c).absorber.cells == 12 && EMNumerics(c).back_absorber.cells == 8
    @test EMNumerics(@set c.numerics.pml_cells = 40).absorber.cells == 40
    @test EMNumerics(@set c.numerics.back_pml_wavelengths = 0.5).back_absorber.cells == 16
    bare = Wakefields.with_part(c, :numerics, (; mode = "reference"))
    @test EMNumerics(bare).absorber === nothing && EMNumerics(bare).back_absorber === nothing
    # a case of ParticleMesh alone refuses what only a case run in other codes too takes
    @test_throws ArgumentError EMProblem(Wakefields.with_part(c, :time, merge(c.time, (; outputs = 12))))
    @test_throws ArgumentError EMProblem(Wakefields.with_part(c, :laser, merge(c.laser, (; polarization = "y"))))
    # and a case with [codes] and x = 0 on the injection plane refuses a dopant its builder would leave out
    x = Wakefields.with_part(c, :codes, (;))
    a5 = Wakefields.with_part(x, :grid, merge(x.grid, (; origin = "injection_plane")))
    @test_throws ArgumentError EMProblem(a5)
    @test_throws ArgumentError EMProblem(Wakefields.with_part(a5, :dopant, nothing); levels = ())
    @test_throws ArgumentError EMProblem(@set x.grid.y_refine = 2)
    @test_throws ArgumentError EMProblem(x; shape = (;))
end
