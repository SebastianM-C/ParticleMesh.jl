# WP-125, half a box with a mirror plane (`:mirror`, `MirrorEdges`, src/mirror.jl): T-1593 to T-1596; T-1597
# reruns T-1593 and T-1594 on CUDA (gpu.jl). The reference is the whole box. The two differ in one place, the open face
# of the half box against the seam of the whole one, behind the absorbing layers; so where no wave
# has come back from there they are the same to roundoff, fields, currents and particles. Hence the short runs of a
# narrow pulse in a wide box, compared on the rows next to the plane, half of them in 2D and 8 of 20 layers in 3D. The case files' helpers only.

using ParticleMeshElectromagnetic: ionization_frame, window_charge!, window_background!, ionization_charge!, gather_layout, zernike_odd,
    PulseShapes, launched_energy, tabulate

const MIRROR_FIELDS = (:Ex, :Ey, :Ez, :Bx, :By, :Bz, :Jx, :Jy, :Jz)

"""
    mirror_problem_2d(T; half, plasma...) -> EMProblem{2}

A pulse polarized along z (a₀ 3/2, waist 4; it and the density with partials in a dual) on 96 × 128 cells of π/8 × π/4, through a ramp into a warm plasma of two by
two particles per cell with a moving window that starts at t = 24, 104 steps, on the whole box or, with `half`, on the
`rows` rows above its axis with the mirror plane there.
"""
function mirror_problem_2d(::Type{T}; half::Bool, rows = 64, waist = 4, nsteps = 104, polarization = T(π) / 2, center = nothing, a0 = seeded(T, 3 / 2), density = seeded(T, 1 / 20)) where {T}
    h, hy = T(π) / 8, T(π) / 4
    n = half ? rows : 2rows
    c = center === nothing ? (half ? zero(T) : rows * hy) : center
    dt = T(9 // 10) / sqrt(1 / h^2 + 1 / hy^2)
    pulse = GaussianLaser(; a0, waist = T(waist), duration = T(2), delay = T(11), focus = T(15), position = 6h, center = c, polarization)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), density, zero(T), (1, 0), (2, 2), ZERO3(T), ZERO3(T), 1)
    return EMProblem("mirror-2d", (96h, n * hy), (96, n), dt, nsteps, (e,), 1, (1, 0); lasers = (pulse,),
                     boundaries = (:window, half ? :mirror : :open), window = MovingWindow(; start = T(24)),
                     profile = DensityRamp(; vacuum = T(12), ramp = T(4)))
end

"""
    mirror_problem_3d(T; half, laser) -> EMProblem{3}

The same in 3D on 40 × 40 × 40 cells (`half`: 20 layers in z) of π/4: a pulse polarized along y (waist 5/2) through a
plasma of one electron per cell with a dopant of a tunnelling level about the axis, whose electrons are born every 2 steps,
and a window that starts at t = 11.
"""
function mirror_problem_3d(::Type{T}; half::Bool, nsteps = 33, laser = nothing) where {T}
    h = T(π) / 4
    n = 40
    dt = T(9 // 10) / sqrt(3 / h^2)
    axis = (n * h / 2, half ? zero(T) : n * h / 2)
    pulse = laser === nothing ? GaussianLaser(; a0 = seeded(T, 1), waist = T(5 // 2), duration = one(T), delay = T(11 // 2), focus = 9h, position = 7h, center = axis) :
            laser(T, 7h, axis)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), seeded(T, 1 / 20), zero(T), (1, 0, 0), (1, 1, 1), ZERO3(T), ZERO3(T), 1)
    r = 4 * π / 4 + 0.01
    yc = n * π / 8
    ion = FieldIonization(; density = seeded(T, 1 / 100), levels = (ADKLevel(one(T) / 2, T(3) / 5, one(T)),), capacity = half ? 20_000 : 40_000, ppc = (1, 1, 1), every = 2,
                          rows = ((yc - r, yc + r), half ? (0.0, r) : (yc - r, yc + r)), section = DopantSection(; start = T(7), stop = T(14), ramp = T(2)))
    return EMProblem("mirror-3d", (n * h, n * h, (half ? n ÷ 2 : n) * h), (n, n, half ? n ÷ 2 : n), dt, nsteps, (e,), 1, (1, 0, 0); lasers = (pulse,),
                     boundaries = (:window, :open, half ? :mirror : :open), window = MovingWindow(; start = T(11)),
                     profile = DensityRamp(; vacuum = T(6), ramp = T(3)), ionization = ion)
end

mirror_numerics(; cells = 6, kw...) = EMNumerics(; absorber = PML(; cells), back_absorber = PML(; cells = 4), gather = CompensatedGather(; k = 1), kw...)

"The state after the run of `prob` with `num` on `be`, `each(st, p, k)` called after every step."
function mirror_run(prob, num, be; each = nothing)
    st = EMState(prob, num; backend = be, record = ())
    p = params(prob)
    any(l -> l isa ShapedLaser, p.lasers) && (p = tabulate(st, p))
    initialize!(st, p)
    for k in 1:prob.nsteps
        step!(st, p, k; observer = nothing)
        each === nothing || each(st, p, k)
    end
    return st
end

"The largest difference of the half box's fields and currents from the whole box's on the half's `rows` next to the plane, each over the whole's largest of its kind (E, B, J)."
function mirror_error(H, F, N, rows)
    g, n = guards(H.grid), ncells(H.grid)
    inner = CartesianIndices(ntuple(d -> (g + 1):(g + (d == N ? rows : n[d])), N))
    shift = CartesianIndex(ntuple(d -> d == N ? n[N] : 0, N))
    worst = 0.0
    for kind in (MIRROR_FIELDS[1:3], MIRROR_FIELDS[4:6], MIRROR_FIELDS[7:9])
        pairs = [(Array(getfield(H.fields, k)), Array(getfield(F.fields, k))) for k in kind]
        scale = maximum(((_, b),) -> maximum(absmax, b), pairs)
        worst = max(worst, maximum(((a, b),) -> maximum(I -> absdiff(a[I], b[I + shift]), inner), pairs) / scale)
    end
    return worst
end

"The kinetic energy Σ w(γ − 1), summed in Float64 (γ − 1 = u²/(γ + 1)), the weight and the number of the alive particles of a species whose cells along axis `N` lie in `cells`."
function mirror_sums(s, cells, N)
    alive = (Array(s.status) .== ParticleMeshCore.ALIVE) .& in(cells).(Array(s.cell[N]))
    wide(x) = x isa Dual ? Dual{Nothing}(Float64(value(x)), Float64.(Tuple(partials(x)))...) : Float64(x)
    u, w = map(a -> wide.(Array(a)[alive]), s.u), wide.(Array(s.w)[alive])
    u2 = u[1] .^ 2 .+ u[2] .^ 2 .+ u[3] .^ 2
    return (; energy = sum(w .* u2 ./ (sqrt.(1 .+ u2) .+ 1)), weight = sum(w), n = count(alive))
end

function check_mirror_run(id, H, F, N, T, be)
    C = emC(id)
    rows = N == 2 ? 32 : 8
    worst = mirror_error(H, F, N, rows) / base_eps(T)
    record!(id, T, worst, be)
    @test worst <= C
    @test mirror_copies(H) == 2 && mirror_copies(F) == 1
    species(st) = st.aux.ionization === nothing ? st.species : (st.species..., ionization_electrons(st))
    n = ncells(H.grid)[N]
    for (sh, sf) in zip(species(H), species(F))
        a, b = mirror_sums(sh, 1:rows, N), mirror_sums(sf, (n - rows + 1):(n + rows), N)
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
# the filter, both modes, the tiles, the sort's bins and period, the plain and the Galerkin gather.
const MIRROR_VARIANTS = ((;), (; solver = M4()), (; filter = BinomialFilter(2)), (; mode = Fast(), sort_every = 0), (; tile = 8), (; node_bins = false),
                         (; gather = nothing, shape = Linear))

function body_T1593(be)
    for T in TYPES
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
end

@testset "T-1593 half a 2D box with a mirror plane is the whole box to roundoff: fields, currents, particles, for every solver, filter, mode and bin [A2, A4, A8, WP-125]" begin
    body_T1593(CPU())
end

# --- T-1594 ---------------------------------------------------------------------------------

# The 3D run with a dopant's births, an open y axis whose PML meets the plane, and the window's shifts, in every
# type, and in Float64 with M4.
function body_T1594(be)
    for (T, v) in ((Float32, (;)), (Float64, (;)), (D3, (;)), (Float64, (; solver = M4())))
        F, H = (mirror_run(mirror_problem_3d(T; half), mirror_numerics(; v...), be) for half in (false, true))
        check_mirror_run("T-1594", H, F, 3, T, be)
        @test window_shifts(H, 33) >= 2 && ionization_lost(H) == 0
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
"The largest residual of Gauss's law of a 2D half box at the nodes of `rows` and the columns past the back layer, over the largest |ρ|."
function mirror_gauss(st, p, k, rows)
    grid, T = st.grid, eltype(st.ρ)
    ρ, ρ0 = field(CPU(), T, grid), field(CPU(), T, grid)
    window_charge!(ρ, st)
    window_background!(ρ0, st, p, window_shifts(st, k))
    g, n, h = guards(grid), ncells(grid), cellsize(grid)
    Ex, Ey = st.fields.Ex, st.fields.Ey
    res(i, j) = absmax((Ex[i, j] - Ex[i - 1, j]) / h[1] + (Ey[i, j] - Ey[i, j - 1]) / h[2] - (ρ[i, j] - ρ0[i, j]))
    return maximum(res(i, j) for i in (g + 8):(g + n[1] - 4), j in g .+ rows) / maximum(absmax, ρ), res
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
    # what a problem and its numerics may not have
    ok = mirror_problem_2d(Float64; half = true)
    remake(; boundaries = ok.boundaries, lasers = ok.lasers, species = ok.species, window = ok.window, profile = ok.profile) =
        EMProblem(ok.name, ok.length, ok.cells, ok.dt, ok.nsteps, species, ok.seed, ok.kmode; lasers, boundaries, window, profile)
    @test remake() isa EMProblem
    @test_throws "polarization" mirror_problem_2d(Float64; half = true, polarization = 0.0)
    @test_throws "center" mirror_problem_2d(Float64; half = true, center = 3.0)
    drifting = SpeciesDescription{Float64}(:electron, -1.0, 1.0, 0.05, 0.0, (1, 0), (2, 2), (0.0, 0.1, 0.0), (0.0, 0.0, 0.0), 1)
    @test_throws "drift" remake(; species = (drifting,))
    @test_throws "mirror" remake(; boundaries = (:periodic, :mirror), window = nothing, profile = nothing, lasers = ())
    @test_throws ArgumentError remake(; boundaries = (:mirror, :open), window = nothing, profile = nothing, lasers = ())
    @test_throws "absorber" EMState(ok, EMNumerics(; back_absorber = PML(; cells = 4)); backend = CPU(), record = ())
    @test_throws "record" EMState(ok, mirror_numerics(); backend = CPU(), record = (:field_energy,))
    @test EMState(ok, mirror_numerics(; cells = 40); backend = CPU(), record = (:kinetic,)) isa EMState     # one layer, not two
    st = EMState(ok, mirror_numerics(); backend = CPU(), record = ())
    @test_throws "polarization" initialize!(st, params(mirror_problem_2d(Float64; half = false, polarization = 0.0, center = 0.0)))
end
