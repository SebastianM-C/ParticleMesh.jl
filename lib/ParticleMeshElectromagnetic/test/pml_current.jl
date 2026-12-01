# WP-105: the PML's current in its layer and its frequency shift at the layer's outer face, T-1380 to
# T-1386. In the layer the E step takes the stretched-coordinate current, the components along the
# layer J/s (the layer's own recursive convolution, `pml_j!`), so that a steady current there has a
# steady field (#343); the frequency shift is α_min > 0 at the layer's outer face by default, so that
# no node of the layer keeps a static field that drives the mean of the field beside it (#357).

using ParticleMeshElectromagnetic: PMLFields, BackPMLFields, pml_profile, pml_sigma_max

# --- T-1380 ---------------------------------------------------------------------------------

# A charge-conserving current loop around one cell, held fixed, in the open box: in free space its
# field is a static magnetic dipole. Inside the y layer, with the stretched current, the field
# energy settles as it does with the loop in the interior; with the plain current it grew as N²
# (2.4·10⁵ at 2¹⁰ steps to 6.2·10⁷ at 2¹⁴, α = 0), at every α. The same in the y layer of a
# box with the profile's frequency shift and a uniform one, and on the back edge of a static window
# (Jy along that layer, Jx normal to it), and with κ_max = 3, where the E step's current J/κ + ψ_J
# has both parts. 2¹⁴ steps; the report's run holds the 10⁵ of the work package.
@testset "T-1380 a static current loop inside the PML settles like one in the interior: the y layer at three α profiles and κ_max = 3, the window's back edge [A2, A7, WP-105]" begin
    C = emC("T-1380")
    marks = (2^12, 2^14)
    for (name, pml) in (("α = 0", PML(; cells = 6)), ("α_max = 0.2", PML(; cells = 6, alpha_max = 0.2)),
                        ("α = 0.2 uniform", PML(; cells = 6, alpha_max = 0.2, alpha_order = 0)),
                        ("κ_max = 3, α_max = 0.2", PML(; cells = 6, kappa_max = 3, alpha_max = 0.2)))
        w = Dict{String,Vector{Float64}}()
        for (where, j0) in (("layer", 2), ("interior", 12))
            prob, st = open_vacuum(Float64, (6, 24); absorber = pml, nsteps = last(marks))
            w[where] = loop_energies(prob, st, current_loop(st, (2, j0)), marks)
        end
        settle = w["layer"][2] / w["layer"][1]
        ratio = w["layer"][2] / w["interior"][2]
        @info "T-1380" name layer = w["layer"] interior = w["interior"] settle ratio
        @test abs(settle - 1) < C["settle"]
        @test ratio < C["ratio"]
    end
    # the back edge of a static window, the loop on columns 2 and 3 of its 8
    prob = back_lwfa(Float64; plasma = false, laser = false, nsteps = last(marks), start = Inf)
    w = Dict{String,Vector{Float64}}()
    for (where, i0) in (("layer", 2), ("interior", 40))
        st = back_state(prob; back = PML(; cells = 8, alpha_max = 0.2))
        w[where] = loop_energies(prob, st, current_loop(st, (i0, 6)), marks)
    end
    settle = w["layer"][2] / w["layer"][1]
    ratio = w["layer"][2] / w["interior"][2]
    @info "T-1380 back edge" layer = w["layer"] interior = w["interior"] settle ratio
    @test abs(settle - 1) < C["settle"]
    @test ratio < C["ratio"]
end

# --- T-1381 ---------------------------------------------------------------------------------

# #343's run: two drifting species fill the box and its 4-cell y layers for 6000 steps. With the
# plain current the largest field energy off the layer reached 238 at α = 0 and 3.5 at α_max = 0.2
# (the matched absorbing layer's: 1.3); with the stretched current it stays below the matched layer's.
@testset "T-1381 a drifting plasma inside the y PML keeps the field off the layer below the matched layer's, α = 0 and α_max = 0.2 (#343) [A2, WP-105]" begin
    C = emC("T-1381")
    ref = plasma_layer_run(AbsorbingLayer(; cells = 4, strength = 1, order = 2))
    for pml in (PML(; cells = 4), PML(; cells = 4, alpha_max = 0.2))
        r = plasma_layer_run(pml)
        @info "T-1381" pml.alpha_max free = r.free layer = r.layer matched_free = ref.free
        @test maximum(r.free) < C * maximum(ref.free)
    end
end

# --- T-1382 ---------------------------------------------------------------------------------

# #357: random fields in back_lwfa's empty window that never moves, with an 8-cell back edge at
# α_max = 0.2 and 1. With α = 0 at the outer face (alpha_min = 0) the energy keeps rising (2.5 and
# 8.3 times its start at 8000 steps); with the default α_min = α_max/10 it stays near its start and
# ends at 0.4 of it.
@testset "T-1382 the back-edge PML with α_max > 0 in a static window stays bounded with α_min > 0, and grows with α_min = 0 (#357) [A2, WP-105]" begin
    C = emC("T-1382")
    n = 8000
    for am in (0.2, 1.0)
        floor = back_long_run(PML(; cells = 8, alpha_max = am); start = Inf, nsteps = n)
        bare = back_long_run(PML(; cells = 8, alpha_max = am, alpha_min = 0); start = Inf, nsteps = n)
        @info "T-1382" am peak = maximum(floor.w) floor_end = last(floor.w) bare_end = last(bare.w)
        @test maximum(floor.w) < C["peak"]
        @test last(bare.w) > C["without"]
    end
end

# --- T-1383 ---------------------------------------------------------------------------------

# The current correction alone, on a state with random fields and convolution fields: with no
# current on the layer rows it changes no bit of E or J and leaves ψ_J at zero; with current there it
# changes only the components along the layer (Ex, Ez on the y layer) and only on their layer rows,
# E and J alike (J then holds the current the E step took), so Gauss's law off the layer and the
# normal component are untouched.
@testset "T-1383 the current correction changes no bit without current in the layer, and only the layer rows of the components along it with current [A2, A4, A8, WP-105]" begin
    for T in TYPES
        prob, st = open_vacuum(T, (6, 24); absorber = PML(; cells = 6, kappa_max = 2, alpha_max = 0.2), nsteps = 1)
        L = only(filter(m -> m isa PMLFields, collect(st.modifiers)))
        g, n = guards(st.grid), ncells(st.grid)
        layer = vcat((g + 1):(g + 6), (g + n[2] - 5):(g + n[2]))
        off = (g + 7):(g + n[2] - 6)                # the interior rows between the layers
        I1 = (g + 1):(g + n[1])
        rng = Xoshiro(5)
        foreach(a -> (a .= T.(randn(rng, size(a)))), (values(st.fields)..., values(L.ψ)[1:4]...))
        for J in (st.fields.Jx, st.fields.Jy, st.fields.Jz)
            J[:, layer] .= zero(T)
        end
        foreach(a -> fill_guards!(a, st.grid), values(st.fields))     # E's guards are refilled after the correction
        before = map(copy, st.fields)
        pml_j!(L, st.fields, prob.dt, nothing, st.grid)
        @test all(c -> bits(Array(getfield(st.fields, c))) == bits(Array(getfield(before, c))), (:Ex, :Ey, :Ez, :Jx, :Jy, :Jz))
        @test all(a -> all(iszero, Array(a)) && bits(Array(a)) == bits(zero(Array(a))), (L.ψ.Jx, L.ψ.Jz))
        # with current on every row
        foreach(J -> (J .= T.(randn(rng, size(J)))), (st.fields.Jx, st.fields.Jy, st.fields.Jz))
        before = map(copy, st.fields)
        pml_j!(L, st.fields, prob.dt, nothing, st.grid)
        @test bits(Array(st.fields.Ey)) == bits(Array(before.Ey))
        @test bits(Array(st.fields.Jy)) == bits(Array(before.Jy))
        for c in (:Ex, :Ez, :Jx, :Jz)
            a, b = Array(getfield(st.fields, c)), Array(getfield(before, c))
            @test bits(a[I1, off]) == bits(b[I1, off])
            @test any(a[I1, layer] .!= b[I1, layer])
        end
    end
end

# --- T-1384 ---------------------------------------------------------------------------------

# The convolution's closed form: under a constant current J on a layer row the E step takes
# J/κ + ψ_J with ψ_J after m steps c(1 − bᵐ)/(1 − b)·J, which tends to J/s(0) = J·α/(σ + κα), the
# static stretched current (zero at α = 0, where the static stretch is infinite). Measured as the
# current the correction writes into J (J set back to 1 before each call), and as the change of Ex
# per call, against the profile's b, c, q.
@testset "T-1384 under a constant current the layer's current is J/κ + c(1 − bᵐ)/(1 − b)·J, tending to J·α/(σ + κα) [A2, A7, WP-105]" begin
    C = emC("T-1384")
    for T in (Float64, Float32), am in (0.0, 0.2)
        pml = PML(; cells = 6, kappa_max = 2, alpha_max = am)
        prob, st = open_vacuum(T, (6, 24); absorber = pml, nsteps = 1)
        L = only(filter(m -> m isa PMLFields, collect(st.modifiers)))
        g = guards(st.grid)
        dt = prob.dt
        fill!(st.fields.Jx, zero(T))
        row = 3                                    # interior row j₀ = 2, layer row k = 3
        sm = pml_sigma_max(pml, Float64(cellsize(st.grid)[2]))
        σ, κ, α = pml_profile(sm, 2.0, am, am / 10, (pml.order, pml.kappa_order, pml.alpha_order), 2 * (row - 1), 24, 6)
        b, c = exp(-(σ / κ + α) * Float64(dt)), σ * (exp(-(σ / κ + α) * Float64(dt)) - 1) / (κ * (σ + κ * α))
        err_j, err_e = 0.0, 0.0
        for m in 1:400
            st.fields.Jx[:, g + row] .= one(T)
            e0 = Float64(st.fields.Ex[g + 3, g + row])
            pml_j!(L, st.fields, dt, nothing, st.grid)
            want = 1 / κ + c * (1 - b^m) / (1 - b)
            took_j = Float64(st.fields.Jx[g + 3, g + row])
            took_e = 1 - (Float64(st.fields.Ex[g + 3, g + row]) - e0) / Float64(dt)     # J + (q·J + ψ) from E's change
            err_j = max(err_j, abs(took_j - want) / (eps(T) * 400))
            err_e = max(err_e, abs(took_e - want) / (eps(T) * 400))
        end
        static = 1 / κ + c / (1 - b)
        @info "T-1384" T am err_j err_e static closed = α / (σ + κ * α)
        @test err_j < C
        @test err_e < C
        @test isapprox(static, α / (σ + κ * α); atol = 1e-12)
    end
end

# --- T-1385 ---------------------------------------------------------------------------------

@testset "T-1385 α_min: the shift at the layer's outer face, α_max/10 by default, in the profile and the case file, refused outside 0 to α_max [A2, WP-105]" begin
    @test PML(; cells = 4).alpha_min == 0
    @test PML(; cells = 4, alpha_max = 0.3).alpha_min ≈ 0.03
    @test PML(; cells = 4, alpha_max = 0.3, alpha_min = 0).alpha_min == 0
    @test_throws ArgumentError PML(; cells = 4, alpha_max = 0.2, alpha_min = 0.3)
    @test_throws ArgumentError PML(; cells = 4, alpha_max = 0.2, alpha_min = -0.1)
    for T in TYPES
        sm, km, am, a0 = T(3), T(2), T(1) / 2, T(1) / 20
        # the outer face (p = 0, r = 1) takes α_min, the inner edge's next half row nearly α_max, off the layer zero
        @test pml_profile(sm, km, am, a0, (4, 4, 1), 0, 24, 6)[3] == a0
        @test pml_profile(sm, km, am, a0, (4, 4, 1), 11, 24, 6)[3] ≈ a0 + (am - a0) * (1 - one(T) / 12)
        @test pml_profile(sm, km, am, a0, (4, 4, 1), 12, 24, 6)[3] == zero(T)
    end
    case = Dict{String,Any}("grid" => Dict{String,Any}("boundaries" => ["periodic", "open"]),
                            "numerics" => Dict{String,Any}("pml" => Dict{String,Any}("cells" => 6, "alpha_max" => 0.4)))
    @test numerics_from_case(case).absorber.alpha_min ≈ 0.04
    case["numerics"]["pml"]["alpha_min"] = 0.1
    @test numerics_from_case(case).absorber.alpha_min == 0.1
end

# --- T-1386 ---------------------------------------------------------------------------------

# The 3D box open along y and z, the loop in the corner where the two layers cross: each layer
# divides the components along it by its own stretch, the second the current the first stretched, so
# Jx in the corner takes J/(s_y s_z), the stretched coordinates' current. A loop in the x–y plane (Jx
# along both layers, Jy along the z layer) and one in the x–z plane (Jz along the y layer) settle
# like loops in the interior; with the two corrections added (J(1/s_y + 1/s_z − 1)) the x–y loop's
# energy grew as N² (2.4·10⁴ at 2⁹ steps to 3.9·10⁵ at 2¹¹, α_max = 0.2). The same in the corner
# of a static window's back edge and the y and z layers, where each component lies along two layers.
@testset "T-1386 static current loops in the corners of the 3D box's PMLs, y and z and a static window's back edge with them, settle like ones in the interior [A2, A7, WP-105]" begin
    C = emC("T-1380")
    marks = (2^10, 2^12)
    pml = PML(; cells = 4, alpha_max = 0.2)
    for (name, cells, back, corner, inside, planes) in (("y, z", (6, 14, 14), nothing, (2, 1, 1), (2, 6, 6), ((1, 2), (1, 3))),
                                                        ("back, y, z", (10, 12, 12), pml, (1, 1, 1), (5, 6, 6), ((1, 2), (1, 3), (2, 3))))
        for plane in planes
            w = Dict{String,Vector{Float64}}()
            for (where, at) in (("corner", corner), ("interior", inside))
                prob, st = open_vacuum(Float64, cells; absorber = pml, back, nsteps = last(marks))
                w[where] = loop_energies(prob, st, current_loop(st, at; plane), marks)
            end
            settle = w["corner"][2] / w["corner"][1]
            ratio = w["corner"][2] / w["interior"][2]
            @info "T-1386" name plane corner = w["corner"] interior = w["interior"] settle ratio
            @test abs(settle - 1) < C["settle"]
            @test ratio < C["ratio"]
        end
    end
end
