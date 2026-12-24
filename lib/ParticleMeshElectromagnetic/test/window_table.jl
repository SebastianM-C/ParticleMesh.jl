# WP-124: the window's plasma from a table of measured densities (`TabulatedProfile`), T-1580 to
# T-1584 (T-1584 is their rerun on CUDA, in gpu.jl). The window's problems are in window_cases.jl
# and em3d_cases.jl; after window_vacuum.jl, whose helpers this file reuses.

using Enzyme: Enzyme

"The window problem `p` with the density profile `profile`."
with_profile(p::EMProblem, profile) =
    EMProblem(p.name, p.length, p.cells, p.dt, p.nsteps, p.species, p.seed, p.kmode; p.lasers, p.boundaries, p.window, profile, p.witness, p.ionization)

"A table with a sharp rise, a flat stretch, a gap of zeros inside, a drop and points at uneven distances, from `start` on."
table_points(start = 0) = (positions = start .+ (0, 2, 3, 7, 8, 11, 12, 15), values = (0, 2, 5 // 2, 5 // 2, 0, 0, 1, 3 // 4))

"""
The table's factor at `x` as a sum over its corners: a corner whose slope changes by Δ adds
Δ·s(x − xₖ), with s the smoothed ramp of half width r (zero before −r, (u + r)²/(4r) within, u after).
In BigFloat, a second formula for `density_factor`, which looks up the segment instead.
"""
function table_reference(x, positions, values)
    X, Y, K = big.(positions), big.(values), length(positions)
    h = diff(collect(X))
    δ = [0; diff(collect(Y)) ./ h; 0]
    return sum(1:K) do k
        r = k == 1 ? h[1] / 2 : k == K ? h[K - 1] / 2 : min(h[k - 1], h[k]) / 2
        u = big(x) - X[k]
        (δ[k + 1] - δ[k]) * (u <= -r ? zero(u) : u >= r ? u : (u + r)^2 / (4r))
    end
end

# --- T-1580 ---------------------------------------------------------------------------------

# The factor against the second formula above and the derivatives against its closed forms: zero in
# every bit up to half a segment before the first point, the last value after the last point, C¹
# at every place where the formula changes, linear in the values (the derivative by a value is the factor of the
# table that is one at that point and zero elsewhere, also at points of value zero), and between the
# neighbouring values where it is not on a corner. Its integral is the trapezoid rule's plus Δ·r²/6 per corner.
@testset "T-1580 a density table's factor: the corners' closed form, C¹, exact zeros in the vacuum, linear in its values, its integral, and what is refused [A2, A3, A8, WP-124]" begin
    pts = table_points(5)
    K = length(pts.positions)
    corners = [k == 1 ? 1.0 : k == K ? 1.5 : min(pts.positions[k] - pts.positions[k - 1], pts.positions[k + 1] - pts.positions[k]) / 2 for k in 1:K]
    for T in (Float32, Float64)
        p = TabulatedProfile(; positions = T.(pts.positions), values = T.(pts.values))
        @test p isa TabulatedProfile{T,K} && isbits(p) && p.start === T(5)
        worst, dworst = 0.0, 0.0
        for x in range(T(3), T(22); length = 3801)
            f = density_factor(p, x)
            @test f isa T && 0 <= f <= T(5) / 2
            worst = max(worst, Float64(abs(f - table_reference(x, pts.positions, pts.values)) / (eps(T) * 5 / 2)))
            # by x and by the start, which move opposite ways; by a value, its basis function; under Enzyme as under ForwardDiff
            dx = ForwardDiff.derivative(z -> density_factor(p, z), x)
            z = T[p.start; collect(p.values)[2:end]]
            g = ForwardDiff.gradient(v -> density_factor(TabulatedProfile{eltype(v),K}(v[1], p.offsets, (zero(eltype(v)), v[2:end]...)), x), z)
            @test g[1] ≈ -dx atol = 64 * eps(T)
            for k in 2:K
                e = ntuple(j -> Int(j == k), K)
                dworst = max(dworst, Float64(abs(g[k] - table_reference(x, pts.positions, e)) / eps(T)))
            end
            ē = Enzyme.autodiff(Enzyme.Reverse, density_factor, Enzyme.Active, Enzyme.Active(p), Enzyme.Active(x))[1]
            @test ē[2] ≈ dx atol = 64 * eps(T)
            @test all(k -> isapprox(ē[1].values[k], g[k]; atol = 64 * eps(T)), 2:K)
        end
        @info "T-1580 a table's factor and its derivatives by the values against the corners' sum" T factor = worst derivative = dworst
        @test record!("T-1580", T, worst) <= emC("T-1580")
        @test record!("T-1580 derivative", T, dworst) <= emC("T-1580", "C_derivative")
        # exactly zero, with its derivatives, up to the start of the first rounding, and positive right after it
        for x in (T(-100), T(0), T(4))
            @test density_factor(p, x) === zero(T)
            d = density_factor(ParticleMeshElectromagnetic.convert_profile(D3, p), mkdual(x, 1, 0, 0))
            T === Float32 && @test all(iszero, components(d))
        end
        @test density_factor(p, T(4) + T(1) / 64) > 0
        @test density_factor(p, T(100)) === T(3) / 4
    end
    # C¹: across every point where the formula changes, the value and the slope are continuous (Float64)
    p = TabulatedProfile(; positions = Float64.(pts.positions), values = Float64.(pts.values))
    slope(x) = ForwardDiff.derivative(z -> density_factor(p, z), x)
    for k in 1:K, x in (pts.positions[k] .+ (-corners[k], 0.0, corners[k]))
        ε = 1.0e-9
        @test density_factor(p, x - ε) ≈ density_factor(p, x + ε) atol = 1.0e-8
        @test slope(x - ε) ≈ slope(x + ε) atol = 1.0e-7
    end
    @test maximum(x -> abs(slope(x)), 4:0.01:22) > 2                       # the drop's own slope, −5/2, is reached
    # the integral from the vacuum to x = 20 (the last value 3/4 from 20 on, its corner's half still to come): Simpson on
    # stretches within which the factor is one parabola
    cuts = sort!(unique!(vcat([pts.positions[k] .+ [-corners[k], 0, corners[k]] for k in 1:K]...)))
    simpson = sum((b - a) / 6 * (density_factor(p, a) + 4 * density_factor(p, (a + b) / 2) + density_factor(p, b)) for (a, b) in zip(cuts, cuts[2:end]))
    X, Y = Float64.(pts.positions), Float64.(pts.values)
    δ = [0; diff(collect(Y)) ./ diff(collect(X)); 0]
    lines = sum((X[k + 1] - X[k]) * (Y[k] + Y[k + 1]) / 2 for k in 1:(K - 1)) + (cuts[end] - X[K]) * Y[K]
    @test simpson ≈ lines + sum((δ[k + 1] - δ[k]) * corners[k]^2 / 6 for k in 1:K) rtol = 1.0e-14
    # what is no table
    @test_throws "starts from vacuum" TabulatedProfile(; positions = (0, 1), values = (1, 1))
    @test_throws "must increase" TabulatedProfile(; positions = (0, 1, 1), values = (0, 1, 1))
    @test_throws "must not be negative" TabulatedProfile(; positions = (0, 1, 2), values = (0, 1, -1))
    @test_throws "one value per position" TabulatedProfile(; positions = (0, 1, 2), values = (0, 1))
    @test_throws "at least two points" TabulatedProfile(; positions = (0,), values = (0,))
    @test_throws "at least two points" TabulatedProfile(; positions = (), values = ())
    @test_throws "must be finite" TabulatedProfile(; positions = (0, Inf), values = (0, 1))
    @test_throws "must be finite" TabulatedProfile(; positions = (0, 1), values = (0, NaN))
    plasma = window_plasma(Float64)
    @test_throws "a DensityRamp or a TabulatedProfile" with_profile(plasma, 1.0)
    @test_throws "needs the window's edges" EMProblem("periodic", plasma.length, plasma.cells, plasma.dt, 1, plasma.species, 1, (1, 0); profile = p)
end

# --- T-1581 ---------------------------------------------------------------------------------

# The window's loader with a table: at any position of the window it loads the static quiet start's
# particles past the vacuum's end bit for bit and leaves the vacuum's slots free, as T-1540 has it for
# the ramp, and a particle's weight is the density times the factor at its place, its partials
# (by the start, a value and the density) the closed form's.
function body_T1581(be)
    # the loader is the plain cosine loader times the factor, the amplitude's derivative included
    for T in (Float32, Float64), (x, k) in (((T(6), T(2)), (T(1), T(1) / 2)), ((T(6), T(2), T(3)), (T(1), T(1) / 2, -T(1) / 4)))
        table = TabulatedProfile(; positions = T.((4, 7, 9)), values = T.((0, 2, 1)))
        loaded(a) = ParticleMeshElectromagnetic.TabulatedCosine()(x, (T(3), a, k..., table))
        plain(a) = CosineProfile()(x, (T(3), a, k...)) * density_factor(table, x[1])
        a = T(1) / 5
        @test loaded(a) ≈ plain(a) && ForwardDiff.derivative(loaded, a) ≈ ForwardDiff.derivative(plain, a) != 0
    end
    for T in TYPES, N in (2, 3)
        d(x, seeds...) = T === D3 ? mkdual(x, seeds...) : T(x)
        # the vacuum ends at 3.75, half a segment before the start at 4.75
        table = TabulatedProfile{T,4}(d(19 // 4, 1, 0, 0), T.((0, 2, 3, 9 // 2)), (zero(T), d(3 // 2, 0, 1, 0), T(1 // 2), T(1)))
        ε = one(T) / 20
        kw = (; density = d(2, 0, 0, 1), thermal = (ε, ε, ε))
        prob = with_profile(N == 2 ? window_plasma(T; kw...) : window_plasma_3d(T; kw...), table)
        st = EMState(prob, EMNumerics(); backend = be)
        load = window_load(st, params(prob), 1)
        origin, ncol = 3, 20                                          # global columns 4 … 23, x from 1.5 to 11.5
        per_column = prod(Base.tail(ncells(st.grid))) * prod(load.ppc)
        sc = Species(be, T, ncol * per_column; q = -one(T), m = one(T), N)
        lost = KernelAbstractions.zeros(be, Int32, 1)
        load_window_columns!(sc, st.grid, load, lost, 1, ncol, origin)
        sb = static_load(st, load, origin + ncol, prob.seed)
        x = (Array(sb.cell[1]) .- 1 .+ value_of.(Array(sb.offset[1]))) .* value_of(cellsize(st.grid)[1])
        there = Array(sb.cell[1]) .> origin
        past = x .> 15 // 4
        alive = Array(sc.status) .== ParticleMeshCore.ALIVE
        @test 0 < count(alive) < length(alive)
        @test placed(sc, alive) == placed(sb, there .& past, origin)
        @test all(weightless, Array(sb.w)[.!past]) && !any(weightless, Array(sb.w)[past])
        X, Y = (19 // 4, 27 // 4, 31 // 4, 37 // 4), (0, 3 // 2, 1 // 2, 1)
        for (xi, w) in zip(x[past], Array(sb.w)[past])
            f = table_reference(xi, X, Y)
            c = components(w) .* prod(load.ppc)
            @test abs(c[1] - 2f) <= 32 * base_eps(T)
            if T === D3
                h = big(1) / 2^40
                dfdx = (table_reference(xi + h, X, Y) - table_reference(xi - h, X, Y)) / 2h
                @test abs(c[2] + 2dfdx) <= 64 * base_eps(T)
                @test abs(c[3] - 2 * table_reference(xi, X, (0, 1, 0, 0))) <= 32 * base_eps(T)
                @test abs(c[4] - f) <= 32 * base_eps(T)
            end
        end
    end
end

@testset "T-1581 the window loads a density table's plasma as the static quiet start does, the table's numbers entering through the weights alone, N = 2 and 3, all three types [A3, A4, A8, WP-124]" begin
    body_T1581(CPU())
end

# --- T-1582 ---------------------------------------------------------------------------------

# A table whose first rise the initial load holds, while the sharp drop from 56 to 59 and the second rise to 68 come from
# the window's refills, which begin at x = 48 in 2D and 54 in 3D; the pulse is past 68 at the end.
DRIVEN_TABLE = (start = 28, offsets = (0, 8, 28, 31, 40), values = (0, 1, 2, 1, 5 // 4))

# A laser drives that table's plasma through a moving window: Gauss's law
# against the table's own immobile background holds to roundoff on every node past the back edge's
# (`window_back_band`), all partials included, and the wake is there.
function body_T1582(be)
    C = emC("T-1582")
    for T in TYPES, N in (2, 3)
        table = TabulatedProfile{T,5}(seeded(T, DRIVEN_TABLE.start), T.(DRIVEN_TABLE.offsets), T.(DRIVEN_TABLE.values))
        prob = with_profile(N == 2 ? window_lwfa(T; nsteps = 160) : window_lwfa_3d(T; nsteps = 150), table)
        st = N == 2 ? window_state(prob; be) : window_state_3d(prob; be)
        p = params(prob)
        run!(st, p, prob.nsteps)
        s = window_shifts(st, prob.nsteps)
        g = N == 2 ? window_gauss(st, p, s) : window_gauss_3d(st, p, s)
        inner = selectdim(g.res, 1, (window_back_band(st) + 1):ncells(st.grid)[1])
        worst = maximum(inner) / (base_eps(T) * g.scale / value_of(cellsize(st.grid)[1]))
        @info "T-1582 Gauss's law of a laser-driven density table" T N shifts = s worst
        record!("T-1582 N = $N", T, worst, be)
        @test s > 5 && window_lost(st) == (0,)
        @test maximum(abs ∘ value_of, Array(st.species[1].u[1])) > 1 / 50
        @test worst <= C
    end
end

@testset "T-1582 Gauss's law of a laser-driven plasma from a density table in the moving window, N = 2 and 3, all three types [A2, A3, A7, A8, WP-124]" begin
    body_T1582(CPU())
end

# --- T-1583 ---------------------------------------------------------------------------------

# The gradient of a run's wake with respect to a table: Σ E_x² past the back band of a laser-driven
# plasma whose table the window's refills load during the run (`DRIVEN_TABLE`), by the start and every value,
# against the finite-difference floor of A7 (`fd_scan`, Float64).
@testset "T-1583 the gradient of a wake by a density table's start and values against the finite-difference floor [A3, A7, WP-124]" begin
    base = window_lwfa(Float64; nsteps = 160)
    function wake(v::AbstractVector{S}) where {S}
        table = TabulatedProfile{S,5}(v[1], S.(DRIVEN_TABLE.offsets), (zero(S), v[2:5]...))
        T = S
        prob = with_profile(window_lwfa(T; nsteps = base.nsteps), table)
        st = window_state(prob)
        run!(st, params(prob), prob.nsteps)
        g, n = guards(st.grid), ncells(st.grid)
        ex = Array(st.fields.Ex)[(g + window_back_band(st) + 1):(g + n[1]), (g + 1):(g + n[2])]
        return sum(abs2, ex)
    end
    x0 = Float64[DRIVEN_TABLE.start; DRIVEN_TABLE.values[2:5]...]
    ad = ForwardDiff.gradient(wake, x0)
    for (i, name) in enumerate(("start", "value2", "value3", "value4", "value5"))
        r = fd_scan((xi, mode, seed) -> wake([j == i ? xi : x0[j] for j in 1:5]), x0[i], x0[i] .* 2.0 .^ (-6:-2:-16); seed = 1, ad = ad[i])
        ratio = r.rel[r.istar] / r.floor_rel
        @info "T-1583 $name" ad = ad[i] fd = r.fd[r.istar] rel = r.rel[r.istar] floor = r.floor_rel ratio
        get!(MEASURED, "T-1583 rel/floor", Dict{String,Float64}())[name] = ratio
        @test isfinite(ad[i]) && ad[i] != 0
        @test ratio <= emC("T-1583")
        @test r.floor_rel <= emC("T-1583", "floor_max")
    end
end
