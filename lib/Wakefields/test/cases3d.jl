# The 3D trapped case (src/cases3d.jl, cases/trapped-3d.toml), WP-092: the case file holds WP-084's
# numbers, and its problem and numerics are the ones the script's builder made before the case file.
# Included by runtests.jl after case.jl, whose `same`, `OLD_BCASE` and `OLD_TCASE` it uses.
using Wakefields: TRAPPED_3D_CASE, budget3

# The builders as they were before the case file (scripts/optim/trapped3d_case.jl on main at
# 32d75f7, verbatim but for their names, the earlier constants `OLD_BCASE` and `OLD_TCASE`, and
# `value_of` as ForwardDiff.value).
old_pulse_energy3(a0, duration, waist) = (p = oftype(float(a0 * waist * duration), π); p * sqrt(p / 2) * a0^2 * waist^2 * duration / 4)
old_budget3(a0E = OLD_TCASE.a0_energy) = old_pulse_energy3(a0E, OLD_TCASE.x0[1], OLD_TCASE.x0[2])
old_a0_for_energy3(duration, waist; energy = old_budget3()) = sqrt(energy / old_pulse_energy3(one(duration), duration, waist))
function old_trapped3d_capacity(ppl::Integer; nt::Integer = 1, ion_ppc = (1, 1, 1), every::Integer = 1, factor = 1)
    atoms = OLD_BCASE.length_wavelengths * ppl * (2 * OLD_BCASE.half_rows * nt)^2 * prod(ion_ppc)
    return atoms + round(Int, Float64(factor) * max(400_000, 6 * atoms * (ppl / 16) / every))
end
function old_trapped3d_problem(duration, waist, focus, delay, density; float::Type{<:AbstractFloat} = Float32, energy = old_budget3(),
                               ppl::Integer = 16, nt::Integer = 1, rows::Integer = OLD_BCASE.rows, ppc = (2, 1, 1), ion_ppc = (1, 1, 1), cfl::Integer = 95,
                               every::Integer = OLD_BCASE.every, capacity::Integer = old_trapped3d_capacity(ppl; nt, ion_ppc, every), t_end = OLD_BCASE.t_end,
                               shape = nothing, a0 = nothing)
    ppl % 8 == 0 || throw(ArgumentError("ppl must be a multiple of 8, got $ppl"))
    (shape === nothing) == (a0 === nothing) || throw(ArgumentError("a shaped pulse takes its a0, a Gaussian one takes it from the energy: pass both or neither"))
    base(x) = x isa AbstractFloat ? float : typeof(x)
    shaped = shape === nothing ? () : (a0, PulseShapes.parameter_values(shape.profile)..., PulseShapes.parameter_values(shape.envelope)...)
    T = promote_type(base(duration), base(waist), base(focus), base(delay), base(density), map(base, shaped)..., float)
    R(x) = x isa AbstractFloat ? T(x) : convert(T, x)
    a0 = shape === nothing ? old_a0_for_energy3(R(duration), R(waist); energy = convert(T, energy)) : R(a0)
    dopant = convert(T, OLD_TCASE.dopant_fraction) * R(density)
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    ht = T(π) / (4 * nt)
    cells = (OLD_BCASE.length_wavelengths * ppl, rows * nt, rows * nt)
    dt = T(cfl) / 100 / sqrt(1 / h^2 + 2 / ht^2)
    nsteps = ceil(Int, t_end / Float64(ForwardDiff.value(dt)))
    yc = cells[2] * Float64(ForwardDiff.value(ht)) / 2
    hw = OLD_BCASE.half_rows * π / 4
    position, center = max(12, 192 ÷ ppl) * (2 * T(π) / 32), (cells[2] * ht / 2, cells[3] * ht / 2)
    pulse = shape === nothing ?
            GaussianLaser(; a0, waist = R(waist), duration = R(duration), delay = R(delay), focus = R(focus), position, center) :
            ShapedLaser(; a0, delay = R(delay), focus = R(focus), position, center, profile = PulseShapes.convert_eltype(T, shape.profile),
                        envelope = PulseShapes.convert_eltype(T, shape.envelope), phase = R(get(shape, :phase, 0)))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), R(density), zero(T), (1, 0, 0), Tuple(ppc), z3, z3, 1)
    levels = (adk_level(T, :N, 6; wavelength = OLD_BCASE.wavelength, cutoff = OLD_BCASE.cutoff),
              adk_level(T, :N, 7; wavelength = OLD_BCASE.wavelength, cutoff = OLD_BCASE.cutoff))
    ion = FieldIonization(; density = dopant, levels, capacity, every, ppc = Tuple(ion_ppc), rows = ((yc - hw, yc + hw), (yc - hw, yc + hw)),
                          section = DopantSection(; start = T(OLD_BCASE.section.start), stop = T(OLD_BCASE.section.stop), ramp = T(OLD_BCASE.section.ramp)))
    return EMProblem("trapped3d", (cells[1] * h, cells[2] * ht, cells[3] * ht), cells, dt, nsteps, (e,), 1, (1, 0, 0);
                     lasers = (pulse,), boundaries = (:window, :open, :open), window = MovingWindow(; start = T(OLD_BCASE.start)),
                     profile = DensityRamp(; vacuum = T(OLD_BCASE.vacuum), ramp = T(OLD_BCASE.ramp)), ionization = ion)
end
old_trapped3d_numerics(ppl::Integer, nt::Integer = 1; solver = Yee(), gather = CompensatedGather(; k = 1)) =
    EMNumerics(; mode = Reference(), solver, gather, absorber = PML(; cells = OLD_BCASE.pml_y * nt),
               back_absorber = PML(; cells = max(4, round(Int, OLD_BCASE.pml_x_wavelengths * ppl))))

@testset "T-1247 the 3D trapped case's file holds WP-084's numbers, and its problem and numerics are the earlier builder's, field for field, in Float32, Float64 and duals [A3, A8, WP-084, WP-092]" begin
    c = TRAPPED_3D_CASE
    @test c isa LWFACase{3} && c.codes === nothing && c.name == "trapped3d"
    # every value is trapped-2d.toml's but those its comments name
    d2, d3 = TOML.parsefile(case_file("trapped-2d")), TOML.parsefile(case_file("trapped-3d"))
    named = Dict("grid" => ("cells_per_wavelength", "z_cells_per_wavelength", "z_rows"), "laser" => ("energy",),
                 "plasma" => ("particles_per_cell",), "dopant" => ("law", "particles_per_cell", "capacity"))
    @test sort!(collect(keys(d3))) == sort!(collect(keys(d2)))
    for (k, v) in d3
        k in ("name", "description", "dimensions") && continue
        v isa AbstractDict || (@test v == d2[k]; continue)
        @test Dict(a => b for (a, b) in v if !(a in get(named, k, ()))) == Dict(a => b for (a, b) in d2[k] if !(a in get(named, k, ())))
    end
    @test (d3["grid"]["cells_per_wavelength"], d3["grid"]["z_cells_per_wavelength"], d3["grid"]["z_rows"]) == (16, 8, 128)
    @test (d3["plasma"]["particles_per_cell"], d3["dopant"]["particles_per_cell"], d3["dopant"]["law"]) == ([2, 1, 1], [1, 1, 1], "adk")
    @test c.laser.energy === old_budget3() === budget3() && c.dopant.capacity == old_trapped3d_capacity(16) && c.numerics.gather == "compensated"
    for (a, w, t) in ((1.9, 10.0, 6.0), (2.4f0, 8.0f0, 5.0f0))
        @test pulse_energy3(a, t, w) === old_pulse_energy3(a, t, w) && a0_for_energy3(t, w) === old_a0_for_energy3(t, w)
    end
    @test all(trapped3d_capacity(p; nt, ion_ppc, every) == old_trapped3d_capacity(p; nt, ion_ppc, every)
              for p in (8, 16, 32), nt in (1, 2), ion_ppc in ((1, 1, 1), (2, 1, 1)), every in (1, 2))
    # the problem: the file as it stands, and the builder at the five parameters across its keywords
    x0 = OLD_TCASE.x0
    @test same(EMProblem(c), old_trapped3d_problem(x0...; float = Float64))
    @test same(EMProblem(c; float = Float32), old_trapped3d_problem(x0...))
    d(v, i) = ForwardDiff.Dual{Nothing}(Float32(v), ntuple(j -> Float32(i == j), 4)...)
    duals32 = (d(x0[1], 1), d(x0[2], 2), d(x0[3], 3), Float32(x0[4]), d(x0[5], 4))
    duals64 = (ForwardDiff.Dual{Nothing}(x0[1], 1.0, 0.0), x0[2], x0[3], x0[4], ForwardDiff.Dual{Nothing}(x0[5], 0.0, 1.0))
    small = (; ppl = 8, rows = 32, t_end = 20.0)
    for (x, kw) in ((x0, (;)), (x0, (; float = Float64)), ((7.0, 9.0, 90.0, 54.0, 0.08), (; energy = budget3(2.4), ppl = 8)),
                    (x0, (; ppl = 24, nt = 2, rows = 64, cfl = 90, every = 2, t_end = 50.0)), (x0, (; ppl = 32, ppc = (1, 2, 2), ion_ppc = (2, 1, 1), capacity = 1000)),
                    (x0, merge(small, (; float = Float64, energy = Float32(budget3(2.2))))), (duals32, small), (duals64, merge(small, (; float = Float64))))
        @test same(trapped3d_problem(x...; kw...), old_trapped3d_problem(x...; kw...))
    end
    # a shaped pulse at its a₀ in place of the Gaussian (WP-087)
    shape = (; profile = ZernikeBeam(; na = 0.05, amplitude = SuperGaussianPupil(; radius = 0.75, order = 4), aberrations = (0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.1),
                                     radial = 6, angular = 12),
             envelope = SpectralEnvelope(; duration = 6.0, gdd = 0.5, tod = 0.0, samples = 256), phase = 0.25)
    for kw in ((; a0 = 1.9), (; a0 = 1.9, float = Float64), (; a0 = ForwardDiff.Dual{Nothing}(1.9f0, 1.0f0)))
        @test same(trapped3d_problem(x0...; small..., shape, kw...), old_trapped3d_problem(x0...; small..., shape, kw...))
    end
    # the comparison sees a last bit, an element type and a dual's partial
    @test !same(trapped3d_problem(x0[1], nextfloat(x0[2]), x0[3:end]...; float = Float64), old_trapped3d_problem(x0...; float = Float64))
    @test !same(trapped3d_problem(x0...), old_trapped3d_problem(x0...; float = Float64))
    @test !same(trapped3d_problem(duals32...; small...), old_trapped3d_problem(d(x0[1], 2), duals32[2:end]...; small...))
    # the numerics
    for (ppl, nt) in ((16, 1), (8, 2), (32, 1), (64, 1)), solver in (Yee(), M4()), gather in ((;), (; gather = nothing))
        @test same(trapped3d_numerics(ppl, nt; solver, gather...), old_trapped3d_numerics(ppl, nt; solver, gather...))
    end
    @test same(EMNumerics(c), old_trapped3d_numerics(16))
    # refusals
    @test_throws ArgumentError trapped3d_problem(x0...; ppl = 12)
    @test_throws ArgumentError trapped3d_problem(x0...; shape)
    @test_throws ArgumentError trapped3d_problem(x0...; a0 = 1.9)
    @test_throws ArgumentError EMProblem(@set c.grid.extend_wavelengths = 1)
    @test_throws ArgumentError EMProblem(@set c.grid.z_rows = 64.0)
    @test_throws ArgumentError EMProblem(Wakefields.with_part(c, :grid, Base.structdiff(c.grid, (; z_rows = 0))))
    @test_throws ArgumentError EMProblem(Wakefields.with_part(TRAPPED_CASE, :grid, merge(TRAPPED_CASE.grid, (; z_rows = 128))))
    @test_throws ArgumentError case_with(c; a0 = 1.9, energy = 1.0)
    # setting a0 drops the energy, and the other way round
    @test !haskey(case_with(c; a0 = 1.9).laser, :energy) && !haskey(case_with(BORN_CASE; energy = 1.0).laser, :a0)
end
