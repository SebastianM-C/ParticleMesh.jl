# WP-125, the mirror plane at the lower face of an axis (`src/mirror.jl`): T-1590 to T-1592. The half box
# is checked against the whole one it stands for, built here from its definition: a field value at the
# distance z from the plane stands also for the one at −z, a particle at (z, u_d) for one at (−z, −u_d).

using ParticleMeshCore: mirrored_place, FREE, advance

"q·w·u₃, the current across the axes of a 1D or 2D grid, which no mirror plane of the grid turns."
struct ChargeU3 end
@inline (::ChargeU3)(s, i) = s.q * s.w[i] * s.u[3][i]

"The distance from the plane, in half cells, of the array index `i` along the mirrored axis."
half_cells(::Node, i, g) = 2 * (i - g - 1)
half_cells(::Center, i, g) = 2 * (i - g - 1) + 1
index_at(::Node, z2, g) = z2 ÷ 2 + g + 1
index_at(::Center, z2, g) = (z2 - 1) ÷ 2 + g + 1
parity(::Node) = 1
parity(::Center) = -1

"A number in Float64, a dual with its partials."
wide(x::Real) = Float64(x)
wide(x::Dual) = Dual{Nothing}(Float64(value(x)), Float64.(Tuple(partials(x)))...)

all_staggers(N) = vec(collect(Iterators.product(ntuple(_ -> (Node(), Center()), N)...)))
mirror_grid(::Type{T}, N; g = 3) where {T} = PeriodicGrid((7, 9, 8)[1:N], T.((1 // 4, 3 // 8, 1 // 2)[1:N]), g)

# --- T-1590 ---------------------------------------------------------------------------------

# The fill gives every guard along the axis the interior's value at the mirrored place with the parity of the
# stagger, and zero past the open face, over the guards of the other axes too, and leaves the interior.
# The fold is the fill's transpose with the plane's nodes doubled: Σ fill(a)·b = Σ a·fold(b)/m over
# the whole arrays, m = 2 on the plane and 1 elsewhere, in small integers exactly.
function body_T1590(be)
    for T in TYPES, N in 1:3, d in 1:N, st in all_staggers(N)
        grid = mirror_grid(T, N)
        g, n = guards(grid), grid.n[d]
        next = let k = Ref(UInt32(7)); () -> (k[] = k[] * 0x0019660d + 0x3c6ef35f; Int(k[] >> 24) - 128) end
        a0, b0 = field(backend, T, grid), field(backend, T, grid)
        foreach(i -> (a0[i] = seeded(T, next()); b0[i] = T(next())), eachindex(a0))
        a = on(be, fill_mirror!, copy(a0), grid, Val(d), st)
        ok = true
        for I in CartesianIndices(a)
            z2 = half_cells(st[d], I[d], g)
            image = CartesianIndex(ntuple(e -> e == d ? index_at(st[d], -z2, g) : I[e], N))
            want = I[d] <= g ? parity(st[d]) * a0[image] : I[d] > g + n ? zero(T) : a0[I]
            ok &= same_bits([a[I] + zero(T)], [want + zero(T)])
        end
        @test ok
        b = on(be, fold_mirror!, copy(b0), grid, Val(d), st)
        inside(I) = g < I[d] <= g + n
        m(I) = st[d] isa Node && I[d] == g + 1 ? 2 : 1
        lhs = sum(I -> wide(a[I]) * wide(b0[I]), CartesianIndices(a))
        rhs = sum(I -> inside(I) ? wide(a0[I]) * wide(b[I]) / m(I) : zero(wide(a0[I])), CartesianIndices(a))
        @test absdiff(lhs, rhs) == 0
        @test all(I -> inside(I) || absmax(b[I]) == 0, CartesianIndices(b))
    end
end

@testset "T-1590 the mirror fill is the image with the stagger's parity on every axis, and the fold its transpose with the plane's nodes doubled [A2, A8, WP-125]" begin
    body_T1590(CPU())
end

# --- T-1591 ---------------------------------------------------------------------------------

# Particles that move across the faces of an axis (dyadic numbers, so every place is exact): one that went below the
# plane is its image, place, old place and momentum along the axis mirrored and the rest untouched;
# one past the open face is free; the others keep their bits.
@testset "T-1591 a particle through the mirror plane is its image, its old place included, and one through the open face is retired [A2, A8, WP-125]" begin
    for T in TYPES, N in 1:3, d in 1:N
        grid = mirror_grid(T, N)
        n = grid.n[d]
        place(c, δ) = Float64(value_of(δ)) + c - 1
        for (x0, Δ) in ((1 // 4, -1 // 2), (1 // 4, -1 // 4), (3 // 4, -7 // 8), (0 // 1, -1 // 2), (1 // 8, -1 // 1024), (5 // 4, -1 // 2), (2 // 1, 1 // 4),
                        (n - 1 // 4, 1 // 2), (n - 1 // 2, 1 // 2), (n - 1 // 2, 1 // 4))
            s = Species(backend, T, 2; N = N, q = -1, m = 1, extras = flux_extras(T, N))
            for e in 1:N
                s.cell[e][1], s.offset[e][1] = e == d ? (Int32(floor(x0)) + Int32(1), seeded(T, x0 - floor(x0))) : (Int32(2), seeded(T, 1 // 4))
            end
            foreach(k -> (s.u[k][1] = seeded(T, k)), 1:3)
            s.w[1], s.status[1] = seeded(T, 1 // 2), ParticleMeshCore.ALIVE
            fill!(s.count, Int32(1))
            store_old!(s)
            c, δ = advance(ntuple(e -> s.cell[e][1], N), ntuple(e -> s.offset[e][1], N), ntuple(e -> e == d ? T(Δ) : zero(T), N), Int32.(grid.n))
            foreach(e -> (s.cell[e][1] = c[e]; s.offset[e][1] = δ[e]), 1:N)
            before = deepcopy(s)
            mirror_species!(s, grid, Val(d))
            x = x0 + Δ
            if x >= n
                @test s.status[1] == FREE
                continue
            end
            @test s.status[1] == ParticleMeshCore.ALIVE
            σ = x < 0 ? -1 : 1
            @test place(s.cell[d][1], s.offset[d][1]) == σ * x && 0 <= value_of(s.offset[d][1]) < 1
            @test place(ParticleMeshCore.old_cells(s)[d][1], ParticleMeshCore.old_offsets(s)[d][1]) == σ * x0
            @test 0 <= value_of(ParticleMeshCore.old_offsets(s)[d][1]) < 1
            T === D3 && @test Tuple(partials(s.offset[d][1])) == σ .* Tuple(partials(before.offset[d][1]))
            @test all(k -> same_bits(s.u[k], k == d && σ < 0 ? [-before.u[k][1], before.u[k][2]] : before.u[k]), 1:3)
            @test same_bits(s.w, before.w) && all(e -> e == d || same_bits(s.cell[e], before.cell[e]) && same_bits(s.offset[e], before.offset[e]), 1:N)
        end
    end
    @test_throws ArgumentError mirror_species!(Species(backend, Float64, 1; N = 1, q = 1, m = 1, extras = flux_extras(Float64, 1)), PeriodicGrid(2, 1.0, 1), Val(1))
end

# --- T-1592 ---------------------------------------------------------------------------------

# The flux and the charge of particles about the plane: a half box whose particles are mirrored, deposited and folded holds
# on its rows what the whole box of twice the length holds there, with every particle and its image in it; and on the
# half box the charge is conserved at every node, the plane's too: (ρ₁ − ρ₀)/Δt + ∇·J = 0
# with the current's images below the plane. Both to roundoff, in both modes.
function body_T1592(be)
    C, Cc = tolC("T-1592"), tolC("T-1592", "C_continuity")
    for T in TYPES, N in 1:3, d in 1:N, mode in (Reference(), Fast())
        shape = Quadratic
        st = ntuple(_ -> Node(), N)
        g = maximum(flux_guard_width(shape, st))
        n = (8, 9, 10)[1:N]
        h = T.((1 // 4, 3 // 8, 1 // 2)[1:N])
        grid = PeriodicGrid(n, h, g)
        whole = PeriodicGrid(ntuple(e -> e == d ? 2n[e] : n[e], N), h, g)
        np, dt = 90, T(1 // 4)
        half = Species(backend, T, np; N = N, q = -1, m = 1, extras = flux_extras(T, N))
        full = Species(backend, T, 2np; N = N, q = -1, m = 1, extras = flux_extras(T, N))
        state = Ref(UInt64(31 + d))
        r() = (state[] = state[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state[] >> 11) / 2.0^53)
        moves = [ntuple(e -> seeded(T, 1.8 * r() - 0.9), N) for _ in 1:np]
        for i in 1:np
            for e in 1:N
                c, δ = e == d ? (1 + i % 3, i == 1 ? 0.0 : r()) : (1 + floor(Int, n[e] * r()), r())       # along d within 3 cells of the plane, far from the open face
                half.cell[e][i], half.offset[e][i] = Int32(c), seeded(T, δ)
                full.cell[e][i], full.offset[e][i] = Int32(e == d ? c + n[e] : c), half.offset[e][i]
                c2, δ2 = e == d ? mirrored_place(Int32(c), half.offset[e][i]) : (Int32(c), half.offset[e][i])
                full.cell[e][np + i], full.offset[e][np + i] = Int32(e == d ? c2 + n[e] : c2), δ2
            end
            half.w[i] = full.w[i] = full.w[np + i] = seeded(T, 0.5 + r())
            foreach(k -> (half.u[k][i] = full.u[k][i] = T(1 + k); full.u[k][np + i] = k == d ? -T(1 + k) : T(1 + k)), 1:3)
        end
        for s in (half, full)
            fill!(s.status, ParticleMeshCore.ALIVE)
            fill!(s.count, Int32(capacity(s)))
        end
        J_stagger(k) = ntuple(e -> e == k ? Center() : Node(), N)
        function charge(s, gr)
            s = deepcopy(s)
            ws = Workspace(s, gr)
            on(be, sort_by_cell!, s, gr, ws)
            ρ = on(be, deposit!, mode, field(backend, T, gr), s, shape, st, gr, ws)
            gr === grid && on(be, fold_mirror!, ρ, gr, Val(d), st)
            return on(be, fold_guards!, ρ, gr)
        end
        ρh, ρf = charge(half, grid), charge(full, whole)
        for (s, gr) in ((half, grid), (full, whole))
            store_old!(s)
            for i in 1:capacity(s)
                Δ = s === full && i > np ? ntuple(e -> e == d ? -moves[i - np][e] : moves[i - np][e], N) : moves[i]
                c, δ = advance(ntuple(e -> s.cell[e][i], N), ntuple(e -> s.offset[e][i], N), Δ, Int32.(gr.n))
                foreach(e -> (s.cell[e][i] = c[e]; s.offset[e][i] = δ[e]), 1:N)
            end
        end
        crossed = count(i -> half.cell[d][i] > n[d] ÷ 2 + 2, 1:np)
        on(be, mirror_species!, half, grid, Val(d))
        @test crossed > 2 && all(==(ParticleMeshCore.ALIVE), half.status)
        q = N == 1 ? (; quantity_y = ChargeUy2(), quantity_z = ChargeU3()) : N == 2 ? (; quantity_z = ChargeU3()) : (;)
        flux(s, gr) = on(be, deposit_flux!, mode, fields3(T, gr)..., s, shape, st, gr, Workspace(s, gr; flux = true); dt, q...)
        Jh, Jf = flux(half, grid), flux(full, whole)
        stag(k) = k <= N ? J_stagger(k) : ntuple(_ -> Node(), N)
        foreach(k -> on(be, fold_guards!, on(be, fold_mirror!, Jh[k], grid, Val(d), stag(k)), grid), 1:3)
        foreach(k -> on(be, fold_guards!, Jf[k], whole), 1:3)
        ρh1, ρf1 = charge(half, grid), charge(full, whole)
        inner = CartesianIndices(ntuple(e -> (g + 1):(g + n[e]), N))
        up(I) = CartesianIndex(ntuple(e -> e == d ? I[e] + n[e] : I[e], N))
        worst = maximum(maximum(I -> absdiff(a[I], b[up(I)]), inner) / absmax(b[argmax(absmax.(b))]) for (a, b) in ((ρh, ρf), (ρh1, ρf1), zip(Jh, Jf)...))
        record!("T-1592", T, worst / base_eps(T), be)
        @test worst <= C * base_eps(T)
        # continuity on the half box, the plane's row included
        J = ntuple(k -> (fill_guards!(Jh[k], grid); fill_mirror!(Jh[k], grid, Val(d), stag(k))), 3)
        back(I, k) = CartesianIndex(ntuple(e -> e == k ? I[e] - 1 : I[e], N))
        res(I) = (ρh1[I] - ρh[I]) / dt + sum((J[k][I] - J[k][back(I, k)]) / h[k] for k in 1:N)
        scale = maximum(absmax, ρh1) / Float64(value_of(dt))
        worst = maximum(I -> absmax(res(I)), inner) / scale / base_eps(T)
        record!("T-1592 continuity", T, worst, be)
        @test worst <= Cc
    end
end

@testset "T-1592 the mirrored half box holds the whole box's charge and flux and conserves the charge at the plane, in 1D to 3D, both modes [A2, A4, A8, WP-125]" begin
    body_T1592(CPU())
end
