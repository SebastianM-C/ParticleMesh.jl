# WP-112: one pair of Yee antenna kernels over N for every laser (the GaussianLaser at N = 2 and
# N = 3, the 2D ShapedLaser, the tabulated 3D ShapedLaser of a ZernikeBeam). Its digests are those
# of the three kernel pairs it replaced (the PR's before and after); this file checks the indexing
# of the one pair against the per-row functions on every row and layer, guards included.

using ParticleMeshElectromagnetic: Antenna, AntennaPlane, antenna_planes, antenna_b_rows, antenna_e_rows, b_source!, e_source!,
                                   b_time, e_time, tabulate, convert_laser, ShapedLaser, GaussianBeam, SpectralEnvelope, GaussianEnvelope,
                                   ZernikeBeam, SuperGaussianPupil, PulseShapes

# The four antennas of T-1450 on the CPU, each with its state, the time at which its pulse crosses
# the plane and the time step.
function t1450_antennas(::Type{T}) where {T}
    p2 = antenna_problem(T; length = (60, 40), tend = 20, polarization = 3 // 5)
    s2 = EMState(p2, EMNumerics())
    a2 = only(antenna_planes(s2))
    g2 = only(params(p2).lasers)
    sh = ShapedLaser(; a0 = one(T), delay = g2.delay, focus = g2.focus, position = g2.position, center = g2.center,
                     polarization = T(3 // 5), profile = GaussianBeam(; waist = T(6)),
                     envelope = SpectralEnvelope(; duration = T(8), gdd = T(6), tod = T(20), samples = 256))
    p3 = antenna3d_problem(T; ncx = 8, nct = (6, 5), length = (16, 12, 12), waist = 3, duration = 2, position = 4, focus = 8,
                           polarization = 3 // 5, tend = 1)
    s3 = EMState(p3, EMNumerics())
    a3 = only(antenna_planes(s3))
    g3 = only(params(p3).lasers)
    zb = ZernikeBeam(; na = 0.5, amplitude = SuperGaussianPupil(; radius = 0.6, order = 2),
                     aberrations = (0, 0, 0.03, 0, 0.05, 0, 0.04, 0, 0, 0, 0, 0.05), radial = 12, angular = 32)
    zl = ShapedLaser(; a0 = one(T), delay = g3.delay, focus = g3.focus, position = g3.position, center = g3.center,
                     polarization = T(3 // 5), profile = PulseShapes.convert_eltype(T, zb), envelope = GaussianEnvelope(; duration = T(2)))
    return (("gaussian 2D", Antenna(g2, a2), s2, g2.delay, p2.dt), ("shaped 2D", Antenna(convert_laser(T, sh), a2), s2, g2.delay, p2.dt),
            ("gaussian 3D", Antenna(g3, a3), s3, g3.delay, p3.dt), ("zernike 3D", Antenna(tabulate(zl, a3, CPU()), a3), s3, g3.delay, p3.dt))
end

# The numbers of an array: its values, and for duals the value and the partials of each.
t1450_numbers(A::AbstractArray{<:Real}) = vec(A)
t1450_numbers(A::AbstractArray{<:Dual}) = [x for d in A for x in (value(d), partials(d)...)]

# A number in [0, 1) of type T, a dual with partials in [0, 1); and the factor c of T-1450, with
# partials for a dual, so that the kernels' partials are compared and not only zeros.
t1450_rand(rng, ::Type{T}) where {T<:Real} = T(rand(rng))
t1450_rand(rng, ::Type{D}) where {V,N,D<:Dual{<:Any,V,N}} = D(rand(rng, V), ForwardDiff.Partials(ntuple(_ -> rand(rng, V), N)))
t1450_c(::Type{T}) where {T<:Real} = T(1 // 3)
t1450_c(::Type{D}) where {V,N,D<:Dual{<:Any,V,N}} = D(V(1 // 3), ForwardDiff.Partials(ntuple(i -> V(1 // (i + 4)), N)))

# b_source! and e_source! of the antenna `a` into random fields of the state's shape, against c
# times its rows added on the host to the column the kernel writes, at every row (and layer):
# every other column kept bit for bit, and the written columns equal to 8 ulp of their largest
# number (the rows compiled into a kernel and on the host differ in the last bit, as T-1141 found;
# a row or layer out of place differs by the field's change across a cell, and a kernel that
# overwrites rather than adds by the fields' values). `defect = :row` (or `:layer`) shifts the
# host's rows by one row (or layer): a check that the comparison sees an indexing error.
function t1450_check(a, st, t, c, wgs; defect = nothing)
    T = typeof(c)
    rng = Xoshiro(1450)
    f = map(k -> map(_ -> t1450_rand(rng, T), Array(getfield(st.fields, k))), (; By = :By, Bz = :Bz, Ey = :Ey, Ez = :Ez))
    h = map(copy, f)
    b_source!(a, f, c, t, wgs)
    e_source!(a, f, c, t, wgs)
    ib, ie = a.g + a.ia - Int32(1), a.g + a.ia
    for J in CartesianIndices(Base.tail(size(h.Bz)))
        q = map(Int32, Tuple(J))
        q = defect === :row ? (max(q[1] - Int32(1), Int32(1)), Base.tail(q)...) :
            defect === :layer ? (q[1], max(q[2] - Int32(1), Int32(1))) : q
        bz, by = antenna_b_rows(a, q..., b_time(a, t), T)
        ey, ez = antenna_e_rows(a, q..., e_time(a, t), T)
        h.Bz[ib, J] += c * bz
        h.By[ib, J] -= c * by
        h.Ey[ie, J] += c * ey
        h.Ez[ie, J] += c * ez
    end
    ok = true
    for k in keys(f)
        i = k in (:By, :Bz) ? ib : ie
        rest = [s for s in axes(f[k], 1) if s != i]
        xi, yi = t1450_numbers(selectdim(f[k], 1, i)), t1450_numbers(selectdim(h[k], 1, i))
        ok &= bits(selectdim(f[k], 1, rest)) == bits(selectdim(h[k], 1, rest)) && maximum(abs, xi .- yi) <= 8 * eps(maximum(abs, yi))
    end
    return ok
end

@testset "T-1450 one antenna kernel pair over N adds c times the rows on every row and layer, for every laser [A8, WP-112]" begin
    for T in TYPES, (label, a, st, t, dt) in t1450_antennas(T)
        for wgs in (nothing, 32)
            @testset "$T $label wgs=$wgs" begin
                @test t1450_check(a, st, t, t1450_c(T), wgs)
            end
        end
        # on an M4 plane the B source is M4's own kernel (m4_antenna.jl), not this pair
        a4 = Antenna(a.laser, AntennaPlane(a.laser.position, st.grid, dt, M4()))
        @test a4.stencil isa ParticleMeshElectromagnetic.M4Stencil
        @test endswith(string(which(b_source!, Tuple{typeof(a4),Any,Any,Any,Any}).file), "m4_antenna.jl")
        @test endswith(string(which(b_source!, Tuple{typeof(a),Any,Any,Any,Any}).file), "antenna.jl") &&
              !endswith(string(which(b_source!, Tuple{typeof(a),Any,Any,Any,Any}).file), "m4_antenna.jl")
    end
    # the check sees a kernel that writes a row's values one row on, and in 3D one layer on
    a2, _, a3, _ = t1450_antennas(Float64)
    @test !t1450_check(a2[2], a2[3], a2[4], 1 / 3, nothing; defect = :row)
    @test !t1450_check(a3[2], a3[3], a3[4], 1 / 3, nothing; defect = :row)
    @test !t1450_check(a3[2], a3[3], a3[4], 1 / 3, nothing; defect = :layer)
end
