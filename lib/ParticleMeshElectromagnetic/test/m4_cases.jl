# WP-079: the M4 solver's discrete theory, written from the formulas of Lu et al. (2020) and not
# from the kernels, for m4.jl and m4_step.jl. After yee_nd.jl's helpers (bigΔ, pshift, the mode
# fields) and antenna_cases.jl.

"""
    m4_coefficients(Δ, dt) -> (δ, β)

M4's coefficients for the cell sizes `Δ` and the step `dt` in BigFloat (Lu et al. 2020, appendix
C; Smilei's MF_Solver2D_M4): δ_d = ((Δt/Δ_d)² − 1)/12 and β_dj = (Δt/Δ_j)²/12 for j ≠ d (zero on
the diagonal).
"""
function m4_coefficients(Δ, dt)
    bdt = big(Float64(value_of(dt)))
    N = length(Δ)
    δ = [((bdt / Δ[d])^2 - 1) / 12 for d in 1:N]
    β = [j == d ? big(0) : (bdt / Δ[j])^2 / 12 for d in 1:N, j in 1:N]
    return δ, β
end

"M4's symbol A_d of the difference along d at the angles θ_j = k_jΔ_j, so that D̃_d = D⁺_d·A_d on a mode."
m4_symbol(δ, β, θ, d) = 1 - 2 * δ[d] * (1 - cos(θ[d])) - sum(2 * β[d, j] * (1 - cos(θ[j])) for j in eachindex(θ); init = big(0))

"""
    m4_mode(grid, m, pol, dt) -> (; m, Ê, B̂, ω, κ)

The discrete eigenmode of the M4 scheme of integer wave numbers `m`, in the shape of `yee_mode`:
with κ_d = 2 sin(k_dΔ_d/2)/Δ_d the Yee symbol and κ̃_d = κ_d·A_d M4's, the leapfrog gives
Ω·B̂½ = κ̃×Ê and −Ω·Ê = κ×B̂½, Ω = 2 sin(ωΔt/2)/Δt, so for κ·Ê = 0 (Gauss's law)
κ×(κ̃×Ê) = −(κ·κ̃)·Ê and Ω² = κ·κ̃ = Σ_d κ_d²A_d: every Ê across κ is a mode. Ê is `yee_mode`'s
(polarization 1 in the x–y plane, 2 the other), B̂½ = κ̃×Ê/Ω and the integer-time B̂ = cos(ωΔt/2)·B̂½.
"""
function m4_mode(grid, m, pol, dt)
    N = length(grid.n)
    Δ = bigΔ(grid)
    θ = [2 * big(π) * m[d] / grid.n[d] for d in 1:N]
    κ = ntuple(d -> 2 * sin(θ[d] / 2) / Δ[d], N)
    δ, β = m4_coefficients(Δ, dt)
    κ̃ = ntuple(d -> κ[d] * m4_symbol(δ, β, θ, d), N)
    pad(v) = (v[1], N >= 2 ? v[2] : big(0), N >= 3 ? v[3] : big(0))
    k3, k̃3 = pad(κ), pad(κ̃)
    Ω = sqrt(sum(k3 .* k̃3))
    bdt = big(Float64(value_of(dt)))
    ω = 2 / bdt * asin(bdt * Ω / 2)
    nκ = sqrt(sum(abs2, k3))
    κp = sqrt(k3[1]^2 + k3[2]^2)
    o = big(0)
    inplane = (-k3[2] / κp, k3[1] / κp, o)
    other = ((o - k3[1] * k3[3]) / (κp * nκ), (o - k3[2] * k3[3]) / (κp * nκ), κp / nκ)
    Ê = pol == 1 ? inplane : other
    cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
    B̂ = cos(ω * bdt / 2) .* cross3(k̃3, Ê) ./ Ω
    return (; m, Ê, B̂, ω, κ)
end

"""
    m4_diff_big(a, d, Δ, δ, β) -> array

M4's forward difference of the BigFloat interior `a` along d on the periodic grid, divided by
Δ_d: D⁺_d a + δ_d·Δ³_d a/Δ_d + Σ_{j≠d} β_dj·Δ²_j D⁺_d a, written with circular shifts.
"""
function m4_diff_big(a, d, Δ, δ, β)
    sh(x, ax, s) = pshift(x, ax, s)
    d1 = sh(a, d, -1) .- a                                   # a[i+1] − a[i]
    d3 = (sh(a, d, -2) .- sh(a, d, 1)) .- 3 .* d1            # third difference
    r = d1 .+ δ[d] .* d3
    for j in eachindex(Δ)
        j == d && continue
        r = r .+ β[d, j] .* (sh(d1, j, -1) .+ sh(d1, j, 1) .- 2 .* d1)
    end
    return r ./ Δ[d]
end

"The divergence Σ_c D̃_c B_c that M4 keeps (`m4.jl`), on the cell centres, of the BigFloat interiors `F`."
m4_div(F, Δ, δ, β) = sum(m4_diff_big(F[d], d, Δ, δ, β) for d in eachindex(Δ))

"""
    m4_kx(ω, ky, kz, dx, dy, dz, dt) -> complex k_x

The wavenumber along x of the M4 mode of frequency ω and transverse wavenumbers (k_y, k_z) on
the branch that travels or decays along +x. With u = sin²(k_xΔx/2) the relation
Σ_d κ_d²A_d = Ω² is the quadratic −(16δ_x/Δx²)u² + (4a/Δx² − 4β_yxκ_y² − 4β_zxκ_z²)u +
(κ_y²b + κ_z²c − Ω²) = 0, a, b, c the parts of A_x, A_y, A_z without u; its small root is the
branch of `yee_kx` (δ, β → 0). At N = 2, kz = 0 (dz is then unused).
"""
function m4_kx(ω, ky, kz, dx, dy, dz, dt)
    r2(h) = (dt / h)^2
    δx, δy, δz = (r2(dx) - 1) / 12, (r2(dy) - 1) / 12, (r2(dz) - 1) / 12
    βxy, βxz, βyx, βyz, βzx, βzy = r2(dy) / 12, r2(dz) / 12, r2(dx) / 12, r2(dz) / 12, r2(dx) / 12, r2(dy) / 12
    cy, cz = 1 - cos(ky * dy), 1 - cos(kz * dz)
    κy2, κz2 = (2 * sin(ky * dy / 2) / dy)^2, (2 * sin(kz * dz / 2) / dz)^2
    Ω2 = (2 * sin(ω * dt / 2) / dt)^2
    a = 1 - 2βxy * cy - 2βxz * cz
    b = 1 - 2δy * cy - 2βyz * cz
    c = 1 - 2δz * cz - 2βzy * cy
    A = -16δx / dx^2
    B = 4a / dx^2 - 4βyx * κy2 - 4βzx * κz2
    C = κy2 * b + κz2 * c - Ω2
    u = -2C / (B + sqrt(complex(B^2 - 4A * C)))
    kx = 2 / dx * asin(sqrt(complex(u)))
    return imag(kx) < 0 ? conj(kx) : kx
end
m4_kx(ω, ky, dx, dy, dt) = m4_kx(ω, ky, 0.0, dx, dy, 1.0, dt)

using ParticleMeshElectromagnetic: incident_e, b_source!, time_factor

"""
    tfsf_operator_error(st, prob, t; h = Δt/2, laser = the problem's) -> (; scattered, total)

The M4 antenna's B corrections as an operator, independent of any run (WP-079): put the incident
E of the state's antenna at the time `t` on the E columns ia − 1, ia and ia + 1 (from the
antenna's own `incident_e`, every row, guards included), once as it is (`full`) and once with
the scattered column ia − 1 zeroed (`masked`, what the total-field/scattered-field split stores),
B = 0. One M4 B half step of `h` on each, and the antenna's B source on `masked`: the scattered
region's B must then be zero (it sees no incident wave) and the total region's B that of the
full field. `scattered` and `total` are the largest violations on the interior over the largest
|B| of the full field (`source_solver` applies the B source of an antenna placed for that
solver instead, the Yee antenna in an M4 step). This checks every column, row, stagger, coefficient and region flag of
the B corrections against the solver's own half step; the time of the incident wave enters both
sides alike, so the plane-wave tests check that. `laser` is the laser on the plane, the
problem's unless given (a 3D ShapedLaser tabulated on the state's plane).
"""
function tfsf_operator_error(st, prob, t; h = st.dt / 2, source_solver = nothing, laser = only(params(prob).lasers))
    a = Antenna(laser, only(antenna_planes(st)))
    # the antenna whose B source is applied: the state's, or one placed for `source_solver` (Yee's two corrections in an M4 step)
    as = source_solver === nothing ? a : Antenna(laser, AntennaPlane(only(prob.lasers).position, st.grid, prob.dt, source_solver))
    T = typeof(a.xa)
    grid = st.grid
    g, n = guards(grid), ncells(grid)
    i0 = Int(a.g + a.ia)
    l = a.laser
    src = l isa ShapedLaser ? ntuple(i -> time_factor(l, T(t) - l.delay - T(i - 2) * 2 * a.ht), 3) : T(t)
    full, masked = em_fields(CPU(), T, grid), em_fields(CPU(), T, grid)
    for (C, name) in ((2, :Ey), (3, :Ez)), i in (i0 - 1):(i0 + 1)
        A, M = getfield(full, name), getfield(masked, name)
        for J in CartesianIndices(Base.tail(size(A)))
            v = incident_e(l, a, src, Int32(i - i0), Val(C), Int32.(Tuple(J)))
            A[i, Tuple(J)...] = v
            i >= i0 && (M[i, Tuple(J)...] = v)
        end
    end
    m4_b_half!(full, grid, T(h), a.stencil)
    m4_b_half!(masked, grid, T(h), a.stencil)
    b_source!(as, masked, T(h) / a.dx[1], T(t), nothing)
    rows = ntuple(d -> (g + 1):(g + n[d + 1]), length(n) - 1)
    scat, tot = (g + 1):(i0 - 1), i0:(g + n[1])
    B(f, c) = getfield(f, c)
    scale = maximum(c -> Float64(maximum(absmax, B(full, c)[(g + 1):(g + n[1]), rows...])), (:Bx, :By, :Bz))
    s = maximum(c -> Float64(maximum(absmax, B(masked, c)[scat, rows...])), (:Bx, :By, :Bz))
    d = maximum(c -> Float64(maximum(absmax, B(masked, c)[tot, rows...] .- B(full, c)[tot, rows...])), (:Bx, :By, :Bz))
    return (; scattered = s / scale, total = d / scale)
end

using ParticleMeshElectromagnetic: antenna_d, laser_field, shaped_field

"""
    incident_column_error(st, prob, t; laser = the problem's, reference = laser) -> max relative difference

The incident E that the M4 antenna's B corrections read on the columns ia + m (m = −1, 0, 1),
against the beam written out here from its definition: the laser's field at x_a + mΔx (its
distance from the focus shifted by mΔx) a time m·kΔx later, k M4's wavenumber of ω₀
(`m4_wavenumber`, not the antenna's stored half-step phase), Ey on the rows' centres and Ez on
their nodes, polarized by cos θ and sin θ. Over every array row (and layer), both components,
relative to the largest |E| of each column. `laser` is the laser on the plane and `reference` the
one whose field is written out (for a tabulated 3D ShapedLaser the untabulated laser, whose
`laser_field` is the pupil sum at the point). The reference is the field of one image, so for a
tabulated laser the plane must hold no row on a seam's antipode, where the table has the mean of
two images (`image_mean`; T-1266 holds those numbers against the pupil sum itself).
"""
function incident_column_error(st, prob, t; laser = only(params(prob).lasers), reference = laser)
    a = Antenna(laser, only(antenna_planes(st)))
    l = a.laser
    T = typeof(a.xa)
    dx, dt = a.dx[1], T(prob.dt)
    k = m4_wavenumber(dt, dx)
    src = l isa ShapedLaser ? ntuple(i -> time_factor(l, T(t) - l.delay - T(i - 2) * 2 * a.ht), 3) : T(t)
    N = length(a.dx)
    rows = ntuple(d -> 1:Int(a.n[d + 1] + 2 * a.g), N - 1)
    worst = 0.0
    for m in -1:1, C in 2:3
        ξ = a.xa + m * dx - l.focus
        s = T(t) - l.delay - m * k * dx
        pol = C == 2 ? cos(l.polarization) : sin(l.polarization)
        h = one(T) / 2
        got, ref = T[], T[]
        for J in CartesianIndices(rows)
            j = Int32.(Tuple(J))
            push!(got, incident_e(l, a, src, Int32(m), Val(C), j))
            e = if N == 3
                dy = antenna_d(a, 2, l.center[1], j[1], C == 2 ? h : zero(T))
                dz = antenna_d(a, 3, l.center[2], j[2], C == 3 ? h : zero(T))
                laser_field(reference, ξ, dy, dz, s)[1]
            elseif l isa ShapedLaser
                shaped_field(l, ξ, antenna_dy(a, j[1], C == 2 ? h : zero(T)), time_factor(l, s))[1]
            else
                laser_field(l, ξ, antenna_dy(a, j[1], C == 2 ? h : zero(T)), s)[1]
            end
            push!(ref, e * pol)
        end
        scale = maximum(x -> Float64(absmax(x)), ref)
        scale > 0 && (worst = max(worst, maximum(Float64 ∘ absmax, got .- ref) / scale))
    end
    return worst
end

"`n` with the field solver `solver`, every other choice kept (a case's numerics, which name no solver, run with M4)."
with_solver(n::EMNumerics, solver) = EMNumerics(n.shape, n.mode, n.pusher, solver, n.workgroupsize, n.current, n.filter, n.absorber,
                                                n.back_absorber, n.headroom, n.resort, n.node_bins, n.gather, n.checks, n.sort_every, n.tile)

using ParticleMeshElectromagnetic: faraday_stencil

"`conserved_energy_3d` of M4 (m4_3d.jl, m4_zernike_3d.jl): the half steps of B by M4's difference."
function conserved_energy_m4_3d(f, grid, dt; cols)
    g, n, h = guards(grid), ncells(grid), cellsize(grid)
    st = faraday_stencil(M4(), grid, dt)
    fp, fm = map(copy, f), map(copy, f)
    m4_b_half!(fp, grid, dt / 2, st)
    m4_b_half!(fm, grid, -dt / 2, st)
    I = (g .+ cols, (g + 1):(g + n[2]), (g + 1):(g + n[3]))
    W = sum(c -> sum(abs2, Array(c)[I...]), (f.Ex, f.Ey, f.Ez))
    W += sum(k -> sum(Array(getfield(fp, k))[I...] .* Array(getfield(fm, k))[I...]), (:Bx, :By, :Bz))
    return W * prod(h) / 2
end

# --- the M4 step's Reference digests (T-1091, T-1097) ---------------------------------------

# Reference mode with M4 is bitwise across reruns and launch shapes: the laser–plasma run in the
# moving window with the back-edge PML (120 steps, past the window's start) and the open plasma
# with the PML, the 2D plasma with two passes of the current filter and the 1D Landau case with
# three (T-443's runs), per element type; and the two modes agree to roundoff in the fields (T-474's
# comparison, Float64).
function m4_digests(; workgroupsize = nothing, be = CPU())
    out = Tuple{String,DataType,UInt64}[]
    for T in TYPES
        prob = back_lwfa(T; nsteps = 120)
        st = back_state(prob; back = PML(; cells = 6, alpha_max = 0.2), workgroupsize, solver = M4(), be)
        run!(st, params(prob), prob.nsteps)
        push!(out, ("window", T, state_digest(st)))
        prob, _ = open_plasma_2d(T; amplitude = seeded(T, 1 / 10))
        st = open_state(prob, PML(; cells = 4, kappa_max = 2, alpha_max = 0.1); workgroupsize, solver = M4(), be)
        run!(st, params(prob), prob.nsteps)
        push!(out, ("open", T, state_digest(st)))
        prob = plasma_step_2d(T; nsteps = 20)
        st = EMState(prob, EMNumerics(; workgroupsize, filter = BinomialFilter(2), solver = M4()); backend = be)
        initialize!(st, prob)
        run!(st, params(prob), prob.nsteps)
        push!(out, ("filtered", T, state_digest(st)))
        case = load_case("landau")
        case["numerics"]["filter_passes"] = 3
        prob = problem_from_case(case, T; ppc = 64, t_end = DETERMINISM_T_END)
        st = EMState(prob, with_solver(numerics_from_case(case; workgroupsize), M4()); backend = be)
        initialize!(st, prob)
        run!(st, params(prob), prob.nsteps)
        push!(out, ("1d filtered", T, state_digest(st)))
    end
    return out
end

"T-1097: the 3D M4 step with the antenna, the PML on y and z and a drifting plasma, per element type."
function m4_3d_digests(; workgroupsize = nothing, be = CPU())
    out = Tuple{DataType,UInt64}[]
    for T in TYPES
        tenth = one(T) / 10
        sp = (SpeciesDescription{T}(:electron, -one(T), one(T), tenth, zero(T), (1, 0, 0), (1, 2, 2), (3tenth, tenth, -tenth),
                                    (tenth / 2, tenth / 2, tenth / 2), 1),)
        prob = antenna3d_problem(T; ncx = 8, nct = 6, length = (16, 12, 12), waist = 3, duration = 2, position = 4, focus = 8,
                                 polarization = 3 // 5, a0 = 1 // 2, tend = 15, species = sp, boundaries = (:periodic, :open, :open))
        st = EMState(prob, EMNumerics(; workgroupsize, current = Esirkepov(), absorber = PML(; cells = 4, kappa_max = 2, alpha_max = 0.1),
                                      solver = M4()); backend = be)
        initialize!(st, prob)
        run!(st, params(prob), prob.nsteps)
        push!(out, (T, state_digest(st)))
    end
    return out
end
