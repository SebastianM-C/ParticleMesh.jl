# WP-112: one pair of Yee antenna kernels over N for every laser (the GaussianLaser at N = 2 and
# N = 3, the 2D ShapedLaser, the tabulated 3D ShapedLaser of a ZernikeBeam). Its digests are those
# of the three kernel pairs it replaced (the PR's before and after); this file checks the indexing
# of the one pair against the per-row functions on every row and layer, guards included.

using ParticleMeshElectromagnetic: Antenna, AntennaPlane, antenna_planes, antenna_b_rows, antenna_e_rows, b_source!, e_source!,
                                   b_time, e_time, tabulate, convert_laser, ShapedLaser, GaussianBeam, SpectralEnvelope, GaussianEnvelope,
                                   ZernikeBeam, SuperGaussianPupil, PulseShapes

# The four antennas of T-1450 on the CPU, each with the time at which its pulse crosses the plane.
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
    return (("gaussian 2D", Antenna(g2, a2), s2, g2.delay), ("shaped 2D", Antenna(convert_laser(T, sh), a2), s2, g2.delay),
            ("gaussian 3D", Antenna(g3, a3), s3, g3.delay), ("zernike 3D", Antenna(tabulate(zl, a3, CPU()), a3), s3, g3.delay))
end

# The numbers of an array: its values, and for duals the value and the partials of each.
t1450_numbers(A::AbstractArray{<:Real}) = vec(A)
t1450_numbers(A::AbstractArray{<:Dual}) = [x for d in A for x in (value(d), partials(d)...)]

# b_source! and e_source! of the antenna `a` into zero fields of the state's shape, against c times
# its rows added on the host to the column the kernel writes, at every row (and layer): every other
# column exactly zero in both, and the written columns equal to 8 ulp of their largest value (the
# rows compiled into a kernel and on the host may differ in the last bit, as T-1141 found; a row
# or layer out of place differs by the field's variation across a cell). With `defect`, the host's
# sum takes the rows of the layer before (a check that the comparison sees an indexing error).
function t1450_check(a, st, t, c, wgs; defect = false)
    T = typeof(c)
    f = (; By = zero(Array(st.fields.By)), Bz = zero(Array(st.fields.Bz)), Ey = zero(Array(st.fields.Ey)), Ez = zero(Array(st.fields.Ez)))
    b_source!(a, f, c, t, wgs)
    e_source!(a, f, c, t, wgs)
    h = map(zero, f)
    ib, ie = a.g + a.ia - Int32(1), a.g + a.ia
    for J in CartesianIndices(Base.tail(size(h.Bz)))
        q = map(Int32, Tuple(J))
        q = defect && length(q) == 2 ? (q[1], max(q[2] - Int32(1), Int32(1))) : q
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
        x, y = t1450_numbers(f[k]), t1450_numbers(h[k])
        rest = [s for s in axes(f[k], 1) if s != i]
        xi, yi = t1450_numbers(selectdim(f[k], 1, i)), t1450_numbers(selectdim(h[k], 1, i))
        m = maximum(abs, yi)
        ok &= m > 0 && all(iszero, t1450_numbers(selectdim(f[k], 1, rest))) && all(iszero, t1450_numbers(selectdim(h[k], 1, rest))) &&
              maximum(abs, xi .- yi) <= 8 * eps(m)
    end
    return ok
end

@testset "T-1450 one antenna kernel pair over N adds c times the rows on every row and layer, for every laser [A8, WP-112]" begin
    for T in TYPES, (label, a, st, t) in t1450_antennas(T), wgs in (nothing, 32)
        @testset "$T $label wgs=$wgs" begin
            @test t1450_check(a, st, t, T(1 // 3), wgs)
        end
    end
    # the check sees a kernel that writes one layer's values into the next
    _, _, (_, a, st, t), _ = t1450_antennas(Float64)  # the 3D GaussianLaser
    @test !t1450_check(a, st, t, 1 / 3, nothing; defect = true)
end
