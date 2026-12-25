# WP-125, half a box with a mirror plane (`:mirror`, `MirrorEdges`, src/mirror.jl): T-1593 to T-1596; T-1597
# reruns T-1593 and T-1594 on CUDA (gpu.jl). The reference is the whole box. The two differ in one place, the open face
# of the half box against the seam of the whole one, behind the absorbing layers; so where no wave
# has come back from there they are the same to roundoff, fields, currents and particles. Hence the short runs of a
# narrow pulse in a wide box, compared on the rows next to the plane, half of them in 2D and 8 of 20 layers in 3D. The electrons near the plane start with a
# speed towards it, so that some go through it in every run (`mirror_kick!`). The case files' helpers only.

using ParticleMeshElectromagnetic: ionization_frame, window_charge!, window_background!, ionization_charge!, gather_layout, zernike_odd,
    PulseShapes, launched_energy, tabulate, mirror_edges, mirror_axis, open_absorber, PMLFields, FarSide, antenna_planes, Antenna, incident_row

const MIRROR_FIELDS = (:Ex, :Ey, :Ez, :Bx, :By, :Bz, :Jx, :Jy, :Jz)

"""
    mirror_problem_2d(T; half, plasma...) -> EMProblem{2}

A pulse polarized along z (a₀ 3/2, waist 4; it and the density with partials in a dual) on 96 × 128 cells of π/8 × π/4, through a ramp into a cold plasma of two by
two particles per cell with a moving window that starts at t = 24, 104 steps, on the whole box or, with `half`, on the
`rows` rows above its axis with the mirror plane there.
"""
function mirror_problem_2d(::Type{T}; half::Bool, rows = 64, waist = 4, nsteps = 104, polarization = T(π) / 2, center = nothing, a0 = seeded(T, 3 / 2), density = seeded(T, 1 / 20), laser = nothing) where {T}
    h, hy = T(π) / 8, T(π) / 4
    n = half ? rows : 2rows
    c = center === nothing ? (half ? zero(T) : rows * hy) : center
    dt = T(9 // 10) / sqrt(1 / h^2 + 1 / hy^2)
    pulse = laser === nothing ? GaussianLaser(; a0, waist = T(waist), duration = T(2), delay = T(11), focus = T(15), position = 6h, center = c, polarization) :
            laser(T, 6h, c)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), density, zero(T), (1, 0), (2, 2), ZERO3(T), ZERO3(T), 1)
    return EMProblem("mirror-2d", (96h, n * hy), (96, n), dt, nsteps, (e,), 1, (1, 0); lasers = (pulse,),
                     boundaries = (:window, half ? :mirror : :open), window = MovingWindow(; start = T(24)),
                     profile = DensityRamp(; vacuum = T(12), ramp = T(4)))
end

"""
    mirror_problem_3d(T; half, axis = 3, laser) -> EMProblem{3}

The same in 3D on 40 × 40 × 40 cells (`half`: 20 layers in z) of π/4: a pulse polarized along y (waist 5/2) through a
plasma of one electron per cell with a dopant of a tunnelling level about the axis, whose electrons are born every 2 steps,
and a window that starts at t = 11. With `axis = 2` the box is turned about x: the plane is across y and the pulse polarized along z.
`laser(T, position, center)` makes another pulse.
"""
function mirror_problem_3d(::Type{T}; half::Bool, axis::Int = 3, nsteps = 33, laser = nothing) where {T}
    h = T(π) / 4
    n = 40
    dt = T(9 // 10) / sqrt(3 / h^2)
    turned(a, b) = axis == 3 ? (a, b) : (b, a)                    # (along the polarization, across the plane) as (y, z)
    center = turned(n * h / 2, half ? zero(T) : n * h / 2)
    m = half ? n ÷ 2 : n
    pulse = laser === nothing ? GaussianLaser(; a0 = seeded(T, 1), waist = T(5 // 2), duration = one(T), delay = T(11 // 2), focus = 9h, position = 7h, center, polarization = axis == 3 ? zero(T) : T(π) / 2) :
            laser(T, 7h, center)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), seeded(T, 1 / 20), zero(T), (1, 0, 0), (1, 1, 1), ZERO3(T), ZERO3(T), 1)
    r = 4 * π / 4 + 0.01
    yc = n * π / 8
    ion = FieldIonization(; density = seeded(T, 1 / 100), levels = (ADKLevel(one(T) / 2, T(3) / 5, one(T)),), capacity = half ? 20_000 : 40_000, ppc = (1, 1, 1), every = 2,
                          rows = turned((yc - r, yc + r), half ? (0.0, r) : (yc - r, yc + r)), section = DopantSection(; start = T(7), stop = T(14), ramp = T(2)))
    return EMProblem("mirror-3d", (n * h, turned(n * h, m * h)...), (n, turned(n, m)...), dt, nsteps, (e,), 1, (1, 0, 0); lasers = (pulse,),
                     boundaries = (:window, turned(:open, half ? :mirror : :open)...), window = MovingWindow(; start = T(11)),
                     profile = DensityRamp(; vacuum = T(6), ramp = T(3)), ionization = ion)
end

"A pulse of a pupil with aberrations even across the plane of axis `d`, at the antenna's `position` and `center`: a [`PupilBeam`](@ref) in 2D, a [`ZernikeBeam`](@ref) in 3D."
function mirror_shaped(::Type{T}, position, center; d = 2) where {T}
    amplitude = SuperGaussianPupil(; radius = T(3 // 4), order = 2)
    in3d = center isa Tuple
    profile = in3d ? PulseShapes.ZernikeBeam(; na = T(1 // 2), amplitude, radial = 24, angular = 64, aberrations = T.((0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 3) .// 100)) :
              PupilBeam(; na = T(1 // 4), amplitude, aberrations = T.((0, 5, 0, 3) .// 100), samples = 96)
    return ShapedLaser(; a0 = one(T), delay = T(in3d ? 11 // 2 : 11), focus = 2 * position, position, center, polarization = d == 3 ? zero(T) : T(π) / 2, profile,
                       envelope = GaussianEnvelope(; duration = T(in3d ? 1 : 2)))
end

mirror_numerics(; cells = 6, kw...) = EMNumerics(; absorber = PML(; cells), back_absorber = PML(; cells = 4), gather = CompensatedGather(; k = 1), kw...)

"""
    mirror_kick!(st, d; half)

Gives the plasma's electrons in the cells next to the plane of axis `d` a momentum of up to 1/2 along `d` towards it: the
same in the half box and, as each other's images, on both sides of the whole box.
"""
function mirror_kick!(st, d; half)
    n, reach = ncells(st.grid)[d], length(ncells(st.grid)) == 2 ? 16 : 3
    c0 = half ? 0 : n ÷ 2
    for s in st.species
        T = eltype(s.w)
        cell, offset, u = Array(s.cell[d]), Array(s.offset[d]), Array(s.u[d])
        for i in eachindex(u)
            y = cell[i] - 1 - c0 + offset[i]                      # in cells above the plane
            abs(y) < reach && (u[i] = -sign(value(y)) * (1 - abs(y) / reach) / 2)
        end
        copyto!(s.u[d], T.(u))
    end
    return st
end

"The state after the run of `prob` with `num` on `be` from a start with [`mirror_kick!`](@ref) across axis `d`, `each(st, p, k)` called after every step."
function mirror_run(prob, num, be; each = nothing, d = length(prob.cells))
    st = EMState(prob, num; backend = be, record = ())
    p = params(prob)
    any(l -> l isa ShapedLaser, p.lasers) && (p = tabulate(st, p))
    initialize!(st, p)
    mirror_kick!(st, d; half = mirror_copies(st) == 2)
    for k in 1:prob.nsteps
        step!(st, p, k; observer = nothing)
        each === nothing || each(st, p, k)
    end
    return st
end

"""
The largest differences of the half box's fields and currents from the whole box's on the half's `rows` next to the plane of axis
`axis`: of the values over the whole's largest value of its kind (E, B, J), and of the partials over its largest partial (zero without partials).
"""
function mirror_errors(H, F, axis, rows)
    g, n = guards(H.grid), ncells(H.grid)
    inner = CartesianIndices(ntuple(d -> (g + 1):(g + (d == axis ? rows : n[d])), length(n)))
    shift = CartesianIndex(ntuple(d -> d == axis ? n[axis] : 0, length(n)))
    kinds = (MIRROR_FIELDS[1:3], MIRROR_FIELDS[4:6], MIRROR_FIELDS[7:9])
    slopes(x) = x isa Dual ? Tuple(partials(x)) : (zero(x),)
    return map((x -> (value(x),), slopes)) do part
        size(x) = Float64(maximum(abs, part(x)))
        maximum(kinds) do kind
            pairs = [(Array(getfield(H.fields, k)), Array(getfield(F.fields, k))) for k in kind]
            worst = maximum(((a, b),) -> maximum(I -> size(a[I] - b[I + shift]), inner), pairs)
            worst == 0 ? 0.0 : worst / maximum(((_, b),) -> maximum(size, b), pairs)
        end
    end
end
mirror_error(args...) = first(mirror_errors(args...))

"The kinetic energy Σ w(γ − 1), summed in Float64 (γ − 1 = u²/(γ + 1)), the weight and the number of the alive particles of a species whose cells along axis `d` lie in `cells`, and how many of them move away from the plane faster than 1/10."
function mirror_sums(s, cells, d)
    alive = (Array(s.status) .== ParticleMeshCore.ALIVE) .& in(cells).(Array(s.cell[d]))
    wide(x) = x isa Dual ? Dual{Nothing}(Float64(value(x)), Float64.(Tuple(partials(x)))...) : Float64(x)
    u, w = map(a -> wide.(Array(a)[alive]), s.u), wide.(Array(s.w)[alive])
    u2 = u[1] .^ 2 .+ u[2] .^ 2 .+ u[3] .^ 2
    return (; energy = sum(w .* u2 ./ (sqrt.(1 .+ u2) .+ 1)), weight = sum(w), n = count(alive), up = count(>(0.1), u[d]))
end

function check_mirror_run(id, H, F, d, T, be; rows = length(ncells(H.grid)) == 2 ? 32 : 8)
    worst, slopes = mirror_errors(H, F, d, rows) ./ base_eps(T)
    record!(id, T, worst, be)
    @test worst <= emC(id)
    if T <: Dual
        record!("$id partials", T, slopes, be)
        @test 0 < slopes <= emC(id, "C_partials")
    end
    @test mirror_copies(H) == 2 && mirror_copies(F) == 1 && mirror_axis(mirror_edges(H)) == d
    species(st) = st.aux.ionization === nothing ? st.species : (st.species..., ionization_electrons(st))
    n = ncells(H.grid)[d]
    @test mirror_sums(first(H.species), 1:rows, d).up > 100                 # they came through the plane: all started towards it
    for (sh, sf) in zip(species(H), species(F))
        a, b = mirror_sums(sh, 1:rows, d), mirror_sums(sf, (n - rows + 1):(n + rows), d)
        @test 2 * a.n == b.n > 100
        T <: Dual && @test all(!iszero, partials(b.energy))
        for k in (:energy, :weight)
            r = absdiff(2 * a[k], b[k]) / absmax(b[k]) / base_eps(T)
            record!("$id particles", T, r, be)
            @test r <= emC(id, "C_particles")
        end
    end
    return nothing
end

# --- T-1593 ---------------------------------------------------------------------------------

# The 2D run in the element types, and in Float64 with each part of the step that treats the axis' edges: both field solvers,
# the filter, both modes, the tiles, the sort's bins and period, the plain, the Galerkin and the compensated gather; and with M4 a pupil's
# pulse, over 60 steps: its wings reach the open face, and later what comes back from there.
const MIRROR_VARIANTS = ((;), (; solver = M4()), (; filter = BinomialFilter(2)), (; mode = Fast(), sort_every = 0), (; tile = 8), (; node_bins = false),
                         (; gather = nothing, shape = Linear), (; gather = GalerkinGather()))

function body_T1593(be)
    # Dual{Float64,3} too: its partials are held to a limit that is as many eps(Float64), so what the Float32 partials are allowed is roundoff
    for T in (TYPES..., Dual{Nothing, Float64, 3})
        F, H = (mirror_run(mirror_problem_2d(T; half), mirror_numerics(; cells = 8), be) for half in (false, true))
        check_mirror_run("T-1593", H, F, 2, T, be)
        @test maximum(absmax, Array(H.fields.Jy)) > 1 // 1000
    end
    for v in MIRROR_VARIANTS[2:end]
        F, H = (mirror_run(mirror_problem_2d(Float64; half), mirror_numerics(; cells = 8, v...), be) for half in (false, true))
        @testset "$v" begin
            check_mirror_run("T-1593", H, F, 2, Float64, be)
        end
    end
    @testset "a pupil's pulse, M4" begin
        F, H = (mirror_run(mirror_problem_2d(Float64; half, nsteps = 60, laser = mirror_shaped), mirror_numerics(; cells = 8, solver = M4()), be) for half in (false, true))
        check_mirror_run("T-1593", H, F, 2, Float64, be)
    end
end

@testset "T-1593 half a 2D box with a mirror plane is the whole box to roundoff: fields, currents, particles, for every solver, filter, mode and bin [A2, A4, A8, WP-125]" begin
    body_T1593(CPU())
end

# --- T-1594 ---------------------------------------------------------------------------------

# The 3D run with a dopant's births, an open y axis whose PML meets the plane, and the window's shifts, in every
# type, and in Float64 with M4; with the plane across y and the pulse polarized along z; and a Zernike pulse
# with M4 at either plane, over 14 steps: its wings reach the open face, and later what comes back from there.
function body_T1594(be)
    for (T, v) in ((Float32, (;)), (Float64, (;)), (D3, (;)), (Float64, (; solver = M4())))
        F, H = (mirror_run(mirror_problem_3d(T; half), mirror_numerics(; v...), be) for half in (false, true))
        check_mirror_run("T-1594", H, F, 3, T, be)
        @test window_shifts(H, 33) >= 2 && ionization_lost(H) == 0
    end
    @testset "the plane across y" begin
        F, H = (mirror_run(mirror_problem_3d(Float64; half, axis = 2), mirror_numerics(; solver = M4()), be; d = 2) for half in (false, true))
        check_mirror_run("T-1594", H, F, 2, Float64, be)
    end
    @testset "a Zernike pulse, plane $d" for d in (2, 3)
        laser(T, x, c) = mirror_shaped(T, x, c; d)
        F, H = (mirror_run(mirror_problem_3d(Float64; half, axis = d, nsteps = 14, laser), mirror_numerics(; solver = M4()), be; d) for half in (false, true))
        worst = mirror_error(H, F, d, 8) / eps()
        record!("T-1594", Float64, worst, be)
        @test worst <= emC("T-1594") && maximum(abs, Array(F.fields[d == 3 ? :Ey : :Ez])) > 1 // 100
    end
end

@testset "T-1594 half a 3D box with a mirror plane is the whole box to roundoff, with a dopant's births, a PML that meets the plane and a moving window [A2, A3, A8, WP-125]" begin
    body_T1594(CPU())
end

# --- T-1595 ---------------------------------------------------------------------------------

# Gauss's law on the half box, at every node outside the layers and on the plane's nodes: D⁻·E = ρ − ρ₀ after every eighth
# step, E's guards below the plane from the mirror. A particle that is lost, counted twice or folded with the wrong sign at the plane leaves
# a charge there. Then the open face: a wider pulse that reaches the layers of a narrower box. Its
# half box differs from a box of twice the width (which no wave has crossed) no more than the whole
# narrow box does.
"""
The largest residual of Gauss's law of a 2D half box at the nodes of `rows` and the columns past the back layer, over the largest
|ρ|. The columns that were the box's front until the window moved are left out: the kicked plasma moves across them, and the part of
its current in the x-guards is dropped there, in the whole box as in the half.
"""
function mirror_gauss(st, p, k, rows)
    grid, T = st.grid, eltype(st.ρ)
    ρ, ρ0 = field(CPU(), T, grid), field(CPU(), T, grid)
    window_charge!(ρ, st)
    window_background!(ρ0, st, p, window_shifts(st, k))
    g, n, h = guards(grid), ncells(grid), cellsize(grid)
    Ex, Ey = st.fields.Ex, st.fields.Ey
    res(i, j) = absmax((Ex[i, j] - Ex[i - 1, j]) / h[1] + (Ey[i, j] - Ey[i, j - 1]) / h[2] - (ρ[i, j] - ρ0[i, j]))
    return maximum(res(i, j) for i in (g + 8):(g + n[1] - 4), j in g .+ rows if abs(i - g - n[1] + window_shifts(st, k)) > 3) / maximum(absmax, ρ), res
end

@testset "T-1595 Gauss's law holds on the mirror plane's nodes after every step, and the half box's open face absorbs as the whole box's layers do [A2, A4, A8, WP-125]" begin
    for (T, v) in ((Float32, (;)), (Float64, (;)), (D3, (;)), (Float64, (; solver = M4())))
        prob, worst = mirror_problem_2d(T; half = true), 0.0
        mirror_run(prob, mirror_numerics(; cells = 8, v...), CPU(); each = (st, p, k) -> k % 8 == 0 && (worst = max(worst, first(mirror_gauss(st, p, k, 1:54)))))
        ratio = worst / base_eps(T)
        record!("T-1595", T, ratio)
        @test ratio <= emC("T-1595")
    end
    narrow(half, rows) = mirror_problem_2d(Float64; half, rows, nsteps = 156, waist = 5 // 2)
    numerics = mirror_numerics(; cells = 8)
    wide = mirror_run(narrow(true, 128), numerics, CPU())
    F, H = mirror_run(narrow(false, 32), numerics, CPU()), mirror_run(narrow(true, 32), numerics, CPU())
    g, r = guards(H.grid), 1:20
    E(st, row0) = Array(st.fields.Ez)[(g + 8):(end - g), g .+ row0 .+ r]
    scale = maximum(abs, E(wide, 0))
    eF, eH = maximum(abs, E(F, 32) .- E(wide, 0)) / scale, maximum(abs, E(H, 0) .- E(wide, 0)) / scale
    @info "T-1595 the waves back from the layers, over the largest Ez" whole = eF half = eH
    @test 1.0e-6 < eH <= 2 * eF < 0.02
end

# --- T-1596 ---------------------------------------------------------------------------------

"A profile that does not say whether it is even: a tilted plane wave."
struct UnknownBeam{T} <: PulseShapes.TransverseProfile
    tilt::T
end
PulseShapes.parameter_values(b::UnknownBeam) = (b.tilt,)
PulseShapes.with_parameter_values(::UnknownBeam, v) = UnknownBeam(v...)

"A 3D problem with two mirror planes."
mirror_two_planes() = (p = mirror_problem_3d(Float64; half = true);
                       EMProblem(p.name, p.length, p.cells, p.dt, p.nsteps, p.species, p.seed, p.kmode; boundaries = (:window, :mirror, :mirror), window = p.window, profile = p.profile))

# Which pulses are their own image: a mode counts as odd exactly when the beam's field changes under the reflection
# of the axis, evaluated on both sides of it; and a problem that the plane cannot stand for is an error that says why.
@testset "T-1596 the modes that a mirror plane refuses are those whose beam is not its own image, and so are the polarizations, centres, drifts and numerics it cannot stand for [A2, WP-125]" begin
    beam(j) = PulseShapes.ZernikeBeam(; na = 0.5, amplitude = SuperGaussianPupil(; radius = 0.6, order = 2), radial = 16, angular = 32,
                                      aberrations = ntuple(i -> i == j ? 0.1 : 0.0, 14))
    U(b, y, z) = first(PulseShapes.profile(b, 2.0, y, z))
    for j in 1:14, d in (2, 3)
        a, b = U(beam(j), 4.3, 2.9), d == 2 ? U(beam(j), -4.3, 2.9) : U(beam(j), 4.3, -2.9)
        @test (abs(a - b) > 1.0e-4 * abs(a)) == zernike_odd(j, d)
        @test zernike_odd(j, d) || abs(a - b) < 1.0e-11 * abs(a)
        l = ShapedLaser(; a0 = 1.0, delay = 6.0, focus = 9.0, position = 3.0, center = (0.0, 0.0), polarization = d == 3 ? 0.0 : π / 2, profile = beam(j),
                        envelope = GaussianEnvelope(; duration = 1.0))
        @test (mirror_asymmetry(l, d) === nothing) == !zernike_odd(j, d)
    end
    gauss(; kw...) = GaussianLaser(; a0 = 1.0, waist = 4.0, duration = 2.0, delay = 11.0, focus = 15.0, position = 2.0, kw...)
    @test mirror_asymmetry(gauss(; center = 0.0, polarization = π / 2), 2) === nothing
    @test occursin("center", mirror_asymmetry(gauss(; center = 1.0, polarization = π / 2), 2))
    @test occursin("polarization", mirror_asymmetry(gauss(; center = 0.0, polarization = 0.0), 2))
    @test occursin("polarization", mirror_asymmetry(gauss(; center = (3.0, 0.0), polarization = 0.1), 3))
    # an odd parameter at zero with a derivative: the half box has no such derivative
    @test mirror_asymmetry(gauss(; center = Dual{Nothing}(0.0, 1.0), polarization = π / 2), 2) !== nothing
    pupil(ab) = ShapedLaser(; a0 = 1.0, delay = 11.0, focus = 15.0, position = 2.0, center = 0.0, polarization = π / 2, profile = PupilBeam(; na = 0.2, aberrations = ab),
                            envelope = GaussianEnvelope(; duration = 2.0))
    @test mirror_asymmetry(pupil((0.0, 0.1, 0.0, 0.1)), 2) === nothing && occursin("modes 1, 3", mirror_asymmetry(pupil((0.1, 0.0, 0.1)), 2))
    tilted = ShapedLaser(; a0 = 1.0, delay = 11.0, focus = 15.0, position = 2.0, center = 0.0, polarization = π / 2, profile = UnknownBeam(0.2), envelope = GaussianEnvelope(; duration = 2.0))
    @test occursin("UnknownBeam", mirror_asymmetry(tilted, 2))
    # what a problem and its numerics may not have
    ok = mirror_problem_2d(Float64; half = true)
    remake(; boundaries = ok.boundaries, lasers = ok.lasers, species = ok.species, window = ok.window, profile = ok.profile, kw...) =
        EMProblem(ok.name, ok.length, ok.cells, ok.dt, ok.nsteps, species, ok.seed, ok.kmode; lasers, boundaries, window, profile, kw...)
    @test remake() isa EMProblem
    @test_throws "polarization" mirror_problem_2d(Float64; half = true, polarization = 0.0)
    @test_throws "center" mirror_problem_2d(Float64; half = true, center = 3.0)
    drifting = SpeciesDescription{Float64}(:electron, -1.0, 1.0, 0.05, 0.0, (1, 0), (2, 2), (0.0, 0.1, 0.0), (0.0, 0.0, 0.0), 1)
    @test_throws "mirror plane on axis 2 needs species without a drift" remake(; species = (drifting,), window = MovingWindow(; start = 0.0))
    bunch = WitnessBunch(; inject = 3, region = ((8, 10), (1, 3)), ppc = (1, 1), momentum = (3.0, 0.0, 0.0), center = (9.0, 2.0), length = 1.0, width = 1.0, charge = -1, mass = 1)
    @test_throws "a witness bunch in half a box" remake(; witness = bunch)
    @test_throws "one mirror plane at most" mirror_two_planes()
    @test_throws "mirror" remake(; boundaries = (:periodic, :mirror), window = nothing, profile = nothing, lasers = ())
    @test_throws ArgumentError remake(; boundaries = (:mirror, :open), window = nothing, profile = nothing, lasers = ())
    @test_throws "absorber = PML" EMState(ok, EMNumerics(; absorber = AbsorbingLayer(; cells = 6, strength = 1.0), back_absorber = PML(; cells = 4)); backend = CPU(), record = ())
    for group in (:field_energy, :modes)
        @test_throws "record" EMState(ok, mirror_numerics(); backend = CPU(), record = (group,))
    end
    @test EMState(ok, mirror_numerics(; cells = 40); backend = CPU(), record = (:kinetic,)) isa EMState     # one layer, not two, with its profile below
    st = EMState(ok, mirror_numerics(); backend = CPU(), record = ())
    @test_throws "polarization" initialize!(st, params(mirror_problem_2d(Float64; half = false, polarization = 0.0, center = 0.0)))
    # a recorder made for the state is refused as the state's own is; an open box's state does not run the half box's problem, nor the other way round
    @test_throws "record" HistoryRecorder(ok, st)
    @test HistoryRecorder(ok, st; record = :kinetic) isa HistoryRecorder
    open_box = remake(; boundaries = (:window, :open))
    st_open = EMState(open_box, mirror_numerics(); backend = CPU(), record = ())
    @test_throws "axis 2 is open" initialize!(st, open_box)
    @test_throws "axis 2 is mirror" initialize!(st_open, ok)

    # The parts of a state that only some runs use.
    @testset "the parts of a half box that its step does not show: the antenna past the open face, a PML over other arrays, the launched energy and the dopant's charge" begin
        st = EMState(mirror_problem_2d(Float64; half = true), mirror_numerics(; solver = M4()); backend = CPU(), record = ())
        initialize!(st, params(mirror_problem_2d(Float64; half = true)))
        a, g = Antenna(only(mirror_problem_2d(Float64; half = true).lasers), only(antenna_planes(st))), Int32(guards(st.grid))
        row(k) = incident_row(a, 2, g + Int32(1 + k))      # of the row k cells above the plane
        @test row(0) == (g + 1, true) && row(-2) == (g + 3, true) && row(63) == (g + 64, true) && !row(64)[2] && !row(65)[2]
        L = open_absorber(st, 2)
        @test on_arrays(L, map(copy, evolved_arrays(L))).side === L.side
        # the one layer has the profile of the whole box's upper one, also where it takes more than half of the half box's rows
        for T in TYPES, (n, axis) in (((16, 64), 2), ((16, 64, 12), 2), ((12, 16, 64), 3)), cells in (6, 32, 40, 63)
            h = T.((1 // 4, 3 // 8, 1 // 2)[1:length(n)])
            layer = PML(; cells, kappa_max = 2, alpha_max = 1 // 10)
            one_sided = PMLFields(layer, PeriodicGrid(n, h, 3), T(1 // 8); axis, backend = CPU(), side = FarSide())
            both = PMLFields(layer, PeriodicGrid(ntuple(d -> d == axis ? 2n[d] : n[d], length(n)), h, 3), T(1 // 8); axis, backend = CPU())
            upper(v) = v[(cells + 1):(2cells)]
            @test all(map((a, b) -> same_bits(a, upper(b)), (one_sided.node..., one_sided.center...), (both.node..., both.center...)))
        end
        thick = mirror_numerics(; cells = 44)
        runs = (mirror_run(mirror_problem_2d(Float64; half), thick, CPU()) for half in (true, false))
        @test mirror_error(runs..., 2, 20) <= emC("T-1593") * eps()
        laser(d) = (T, x, c) -> mirror_shaped(T, x, c; d)
        for d in (2, 3)
            W = map((true, false)) do half
                prob = mirror_problem_3d(Float64; half, axis = d, laser = laser(d))
                t = only(tabulate(EMState(prob, mirror_numerics(); backend = CPU(), record = ()), params(prob)).lasers)
                half || (selectdim(t.profile.values, d - 1, 1) .= 0)      # the whole box's lowest nodes, which have no image in it
                launched_energy(t)
            end
            @test W[1] ≈ W[2] rtol = 1.0e-12
        end
        F, H = (mirror_run(mirror_problem_3d(Float64; half), mirror_numerics(), CPU()) for half in (false, true))
        ρF, ρH = (ionization_charge!(similar(s.ρ), s) for s in (F, H))
        g3 = guards(H.grid)
        @test ρH[:, (g3 + 1):(g3 + 40), g3 .+ (1:20)] ≈ ρF[:, (g3 + 1):(g3 + 40), g3 .+ (21:40)] rtol = 1.0e-12
        @test maximum(abs, ρH[:, :, g3 + 1]) > 1.0e-6
    end
end
