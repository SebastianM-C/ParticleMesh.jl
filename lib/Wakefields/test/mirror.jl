# WP-125, the 3D pulse case in half its box, above the mirror plane through the pulse's axis (`grid.mirror = "z"` of a
# case, `mirror = true` of the builders): T-1598 the problem, its refusals and every reading of the state, which are the
# whole box's; T-1599 J and its gradient after a run. That the step itself is the whole box's is
# ParticleMeshElectromagnetic's T-1593 and T-1594.
# Included by runtests.jl after pulses.jl.
using Wakefields: PULSE_3D_CASE, PCASE3, PULSE3_MODE_BOUND, TRAPPED_3D_CASE, TRAPPED_CASE, BORN_CASE, budget3, pulse3_even, pulse3_nparams, pulse3_start,
                  pulse3_problem, launched_share3, trapped3d_problem, trapped3d_capacity, trapped_parts3, trapped_summary, beam_quality, case_with, run_to_end, born_energy, born_summary, plasma_fast_weight, plasma_fast_energy, launched_fraction
using ParticleMeshElectromagnetic: mirror_copies, ionization_electrons
using ParticleMeshCore: ALIVE, ncells
using ForwardDiff: ForwardDiff

"The small 3D box of these tests: λ₀/8, 48 × 48 rows (`mirror`: 24 layers), one electron per cell, Float64."
const MIRROR3 = (; ppl = 8, rows = 48, ppc = (1, 1, 1), float = Float64, quadrature = (24, 96))

"""
Gives the plasma's electrons of a start a beam's momenta, functions of the place (u_z odd in z), and `n` born electrons places
and momenta in the half box; the whole box gets each of these and its image. `c` is the plane's layer: 0 in the half box.
"""
function mirror_beam!(st, c; n = 50)
    s = st.species[1]
    hx, hy, hz = cellsize(st.grid)
    at(d, h) = (s.cell[d] .- 1 .+ s.offset[d]) .* h
    x, y, z = at(1, hx), at(2, hy) .- 24 * hy, at(3, hz) .- c * hz
    s.u[1] .= 4 .* exp.(.-(y .^ 2 .+ z .^ 2) ./ 20) .* (1 .+ sin.(x))
    s.u[2] .= y ./ 50 .+ z .^ 2 ./ 200
    s.u[3] .= z ./ 30
    s.w .= 0.07 .* (1 .+ abs.(z) ./ 10)
    b = ionization_electrons(st)
    k = 0
    for i in 1:n, side in (c == 0 ? (1,) : (1, -1))
        k += 1
        layer, o = 1 + i % 7, mod(0.37 * i, 1)
        b.status[k] = ALIVE
        b.cell[1][k], b.cell[2][k], b.cell[3][k] = 45 + i, 18 + i % 11, side == 1 ? c + layer : c + 1 - layer
        b.offset[1][k], b.offset[2][k], b.offset[3][k] = mod(0.61 * i, 1), mod(0.23 * i, 1), side == 1 ? o : 1 - o
        b.u[1][k], b.u[2][k], b.u[3][k] = 1 + i / 20, 0.01 * i, side * 0.02 * i
        b.w[k] = 0.01 * (1 + i / 9)
    end
    return st
end

@testset "T-1598 half the 3D pulse case with a mirror plane: the problem, what it refuses, and J, the summary, the beam metric and the launched share of its state are the whole box's [A2, A3, WP-125]" begin
    x = collect(Float64, PCASE3.x0)
    foreach(i -> i in 2:12 && (x[i] = 0.02), pulse3_even())
    whole, half = (pulse3_problem(x; MIRROR3..., mirror) for mirror in (false, true))
    @test half.cells == (whole.cells[1], 48, 24) && whole.cells[3] == 48 && half.length[1:2] == whole.length[1:2] && half.length[3] == whole.length[3] / 2
    @test half.dt == whole.dt && half.nsteps == whole.nsteps && half.boundaries == (:window, :open, :mirror)
    lh, lw = only(half.lasers), only(whole.lasers)
    @test iszero(lh.center[2]) && lh.center[1] == lw.center[1] == lw.center[2] && lh.a0 == lw.a0
    rh, rw = half.ionization.rows, whole.ionization.rows
    @test rh[1] == rw[1] && rh[2][1] == 0
    @test rh[2][2] ≈ (rw[2][2] - rw[2][1]) / 2 rtol = 4eps()
    @test trapped3d_capacity(16; mirror = true) == cld(trapped3d_capacity(16), 2) == trapped3d_problem(PCASE3.duration, 10.0, 80.0, 54.0, 0.07; mirror = true).ionization.capacity

    # the parameters that keep the symmetry, and a pulse that breaks it, by value or by derivative alone
    @test pulse3_even() == [1, 3, 6, 7, 10, 11, 12, 13, 14]
    for i in 1:pulse3_nparams()
        d = [ForwardDiff.Dual{Nothing}(v, Float64(i == j)) for (j, v) in enumerate(PCASE3.x0)]
        i in pulse3_even() ? (@test pulse3_problem(d; MIRROR3..., mirror = true) isa EMProblem{3}) :
            (@test_throws "odd in axis 3" pulse3_problem(d; MIRROR3..., mirror = true))
    end
    x3 = copy(x); x3[2] = 0.01
    @test_throws "odd in axis 3" pulse3_problem(x3; MIRROR3..., mirror = true)
    # a case file's `mirror`: along z only, of an open 3D box with an even number of layers
    @test EMProblem(case_with(TRAPPED_3D_CASE; mirror = "z")).boundaries == (:window, :open, :mirror)
    @test_throws "mirror" EMProblem(case_with(TRAPPED_3D_CASE; mirror = "y"))
    @test_throws "even number" EMProblem(case_with(TRAPPED_3D_CASE; mirror = "z", z_rows = 127))
    @test_throws "open" EMProblem(Wakefields.with_part(TRAPPED_3D_CASE, :grid, merge(TRAPPED_3D_CASE.grid, (; mirror = "z", transverse = "periodic"))))
    @test_throws ArgumentError EMProblem(Wakefields.with_part(BORN_CASE, :grid, merge(BORN_CASE.grid, (; mirror = "z"))))
    @test_throws "other codes too has no `mirror`" EMProblem(Wakefields.with_part(case_with(TRAPPED_3D_CASE; mirror = "z"), :codes, (;)))
    @test_throws "half one with a mirror plane" launched_fraction(half)

    # the readings of the same electrons in the two boxes
    (F, pf), (H, ph) = (pulse3_start(x; MIRROR3..., mirror, capacity = 1000)[1:2] for mirror in (false, true))
    @test mirror_copies(H) == 2 && mirror_copies(F) == 1 && 2 * count(==(ALIVE), H.species[1].status) == count(==(ALIVE), F.species[1].status) > 1000
    mirror_beam!(F, 24); mirror_beam!(H, 0)
    read = (; fade = (66.0, 74.0), rise = (0.5, 1.5))
    a, b = trapped_parts3(H; read...), trapped_parts3(F; read...)
    @test all(k -> isapprox(a[k], b[k]; rtol = 1e-12), keys(b)) && all(>(0), values(b))
    s, t = trapped_summary(H; read...), trapped_summary(F; read...)
    @test all(k -> k === :particles ? 2 * s[k] == t[k] : isapprox(s[k], t[k]; rtol = 1e-12), keys(t))
    @test all(>(0), t)
    for plasma in (true, false)
        q, r = beam_quality(H; read..., plasma), beam_quality(F; read..., plasma)
        @test all(k -> isapprox(q[k], r[k]; rtol = 1e-11), keys(r)) && r.S > 0
    end
    fade = read.fade
    @test born_energy(H; fade) ≈ born_energy(F; fade) rtol = 1e-12
    @test all(f -> isapprox(f(H; from = fade[1], energy = 1.0), f(F; from = fade[1], energy = 1.0); rtol = 1e-12) && f(H; from = fade[1], energy = 1.0) > 0, (plasma_fast_weight, plasma_fast_energy))
    s, t = born_summary(H; fade, u_fast = 1.5), born_summary(F; fade, u_fast = 1.5)
    @test all(k -> k === :particles ? 2 * s[k] == t[k] : isapprox(s[k], t[k]; rtol = 1e-12), keys(t)) && t.counted > 0
    # the launched share: the whole box's nodes have one layer more below the plane than above it, at the
    # lower face; without it, and without the interior's like it, the table's sums are the half's
    for (k, layer) in ((:box, 1), (:interior, 1 + 12))
        l = deepcopy(pf.lasers[1])
        view(l.profile.values, :, layer, :) .= 0
        @test launched_share3(ph.lasers[1])[k] ≈ launched_share3(l)[k] rtol = 1e-12
        @test 0.3 < launched_share3(ph.lasers[1])[k] < 1
    end
end

# J and its gradient in the focus and the balanced spherical mode after a run through the plasma, against the
# whole box's. What is left between them is the open face behind the absorbers of this narrow box, against the whole box's
# seam: some 1e-3, where widening the box from 48 rows to 72 moves J by a sixth (measured for the PR).
@testset "T-1599 J of the 3D pulse case and its gradient by duals in half the box are the whole box's to what its absorbers let through [A2, A3, WP-125]" begin
    d(v, i) = ForwardDiff.Dual{Nothing}(v, Float64(i == 1), Float64(i == 2))
    x = [d(v, 0) for v in PCASE3.x0]
    x[1], x[3], x[10] = d(44.0, 1), d(0.02, 0), d(0.02, 2)
    F, H = (run_to_end(pulse3_start(x; MIRROR3..., mirror, capacity = mirror ? 100_000 : 200_000, t_end = 90.0, energy = 8 * budget3(PCASE3.a0_energy))) for mirror in (false, true))
    read = (; fade = (8.0, 12.0), rise = (0.5, 1.5))
    a, b = trapped_parts3(H; read...).plasma, trapped_parts3(F; read...).plasma
    rel(u, v) = abs(u / v - 1)
    ga, gb = ForwardDiff.partials(a), ForwardDiff.partials(b)
    @info "T-1599 half against whole" J = rel(ForwardDiff.value(a), ForwardDiff.value(b)) gradient = map(rel, Tuple(ga), Tuple(gb)) whole = b
    @test ForwardDiff.value(b) > 0.1 && all(!iszero, gb)
    @test rel(ForwardDiff.value(a), ForwardDiff.value(b)) < 2e-3
    @test all(map(rel, Tuple(ga), Tuple(gb)) .< 1e-2)
end
