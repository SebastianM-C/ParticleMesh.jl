# WP-116, the integer sums of the Reference() flux: T-1494 to T-1499, and WP-131's T-1650. T-1310 (flux_n.jl) compares
# them with the exact sum of the particles' values; here are the identities that hold bit for bit and
# the bound that keeps the sums from overflowing. The species are those of flux_n.jl.

"A function that returns the next number of a sequence in [0, 1) that `seed` fixes."
function sequence(seed)
    state = UInt64(seed) * 0x9e3779b97f4a7c15 + 0x2545f4914f6cdd1d
    return () -> (state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state >> 11) / 2.0^53)
end

"The slots `p` of `s` in the order of `p`, in a species of `cap` slots; the slots past them are free."
function reordered(s::Species{N,T}, p; cap = length(p)) where {N,T}
    a = Species(backend, T, cap; q = s.q, m = s.m, N, extras = flux_extras(T, N))
    for (x, y) in zip(species_arrays(a), species_arrays(s))
        length(y) == capacity(s) && copyto!(x, y[p])
    end
    fill!(a.count, Int32(length(p)))
    return a
end

"The Reference() flux of `s` on `grid` (by default `flux_case_n`'s) into zeros, on `be`: the three components and the workspace."
function reference_flux(s::Species{N,T}; be = CPU(), ws = nothing, st = staggers(Val(N), Node()), dt = T(basetype(T)(1 // 4)),
                        grid = flux_grid_n(Val(N), T), shape = Quadratic, kw...) where {N,T}
    ws === nothing && (ws = Workspace(s, grid; flux = true))
    J = ntuple(_ -> field(backend, T, grid), 3)
    on(be, deposit_flux!, Reference(), J..., s, shape, st, grid, ws; dt, flux_keywords(Val(N))..., kw...)
    return J, ws
end
same_flux(a, b) = all(map(same_bits, a, b))

# --- T-1494: the order of the additions -----------------------------------------------------------

function body_T1494(be)
    for N in 1:3, T in TYPES
        s = flux_species_n(Val(N), T, flux_grid_n(Val(N), T))
        cap = capacity(s)
        J, _ = reference_flux(s; be)
        @test all(j -> any(!iszero, j), J)
        @test same_flux(first(reference_flux(s; be)), J)
        for wgs in WG_SIZES
            @test same_flux(first(reference_flux(s; be, workgroupsize = wgs)), J)
        end
        next = sequence(1)
        for _ in 1:3
            @test same_flux(first(reference_flux(reordered(s, sortperm(map(_ -> next(), 1:cap))); be)), J)
        end
        @test same_flux(first(reference_flux(reordered(s, cap:-1:1); be)), J)
        # sorted, and in a buffer without the free slots or with more of them, up to the next power of two
        sorted = deepcopy(s)
        grid = flux_grid_n(Val(N), T)
        sort_by_cell!(sorted, grid, Workspace(sorted, grid))
        @test same_flux(first(reference_flux(sorted; be)), J)
        alive = findall(==(ParticleMeshCore.ALIVE), s.status)
        @test length(alive) < cap && nextpow(2, length(alive)) == nextpow(2, cap)
        @test same_flux(first(reference_flux(reordered(s, alive); be)), J)
        @test same_flux(first(reference_flux(reordered(s, 1:cap; cap = nextpow(2, cap)); be)), J)
    end
end

@testset "T-1494 the Reference flux has the same bits for any order of the slots, sorted or not, with free slots or without, at every workgroup size, at N = 1, 2 and 3, Float32, Float64 and Dual{Float32,3} [A4, WP-116]" begin
    body_T1494(CPU())
end

# --- T-1495: no sum overflows ----------------------------------------------------------------------

"""
    hard_species(T, Val(N); seed) -> Species

`flux_species_n`'s particles in 512 slots, those past 400 free, with displacements of up to one cell and, for a
`Dual`, partials of the offsets, the old offsets, the weights and the momenta between 1e-3 and 1e6 in
size, different for each particle and quantity: a value's partials are then far larger than the value.
"""
function hard_species(::Type{T}, vN::Val{N}; seed = 5) where {N,T}
    s = reordered(flux_species_n(vN, T, flux_grid_n(vN, T)), 1:400; cap = 512)
    rng = sequence(seed)
    hard(x::AbstractFloat) = x
    hard(x::Dual{Tag,V,P}) where {Tag,V,P} = Dual{Tag}(value_of(x), ntuple(_ -> V((rng() < 0.5 ? -1 : 1) * 10^(9rng() - 3)), Val(P)))
    for a in (s.offset..., old_offsets(s)..., s.u..., s.w), i in 1:400
        a[i] = hard(a[i])
    end
    return s
end

"The time step 1/4 of the flux tests, for a `Dual` with large and small partials."
hard_dt(::Type{T}) where {T<:AbstractFloat} = T(1 // 4)
hard_dt(::Type{Dual{Tag,V,P}}) where {Tag,V,P} = Dual{Tag}(V(1 // 4), ntuple(k -> V((-1)^k * 10.0^(4 - 3k)), Val(P)))

"`grid` with cells 1, 16 and 1/8 times as long along its axes."
stretched(grid::PeriodicGrid) = PeriodicGrid(grid.n, map((h, f) -> h * f, grid.dx, map(eltype(grid.dx), (1, 16, 1 // 8))[1:length(grid.n)]), guards(grid))

function body_T1495(be)
    # Δx/Δt about 2, and between 2^10 and 2^17, different along each axis
    for N in 1:3, T in TYPES, (grid, dt, tries) in ((flux_grid_n(Val(N), T), hard_dt(T), 40), (stretched(flux_grid_n(Val(N), T)), hard_dt(T) / basetype(T)(2^11), 10))
        vN = Val(N)
        s = hard_species(T, vN)
        h = 9                                       # 512 slots
        @test capacity(s) == 2^h
        st = staggers(vN, Node())
        flux_of(p) = begin
            d = todev(be, reordered(s, p; cap = 2^h))
            ws = Workspace(d, grid; flux = true)
            J = ntuple(_ -> field(be, T, grid), 3)
            deposit_flux!(Reference(), J..., d, Quadratic, st, grid, ws; dt, flux_keywords(vN)...)
            return map(Array, J), map(q -> map(a -> Float64(maximum(x -> abs(Int128(x)), Array(a))), q), ws.flux.q)
        end
        S = ParticleMeshCore.scalar_count(T)
        largest = zeros(3, S)
        copies_ok, fits = true, true
        for i in 1:tries
            one_of, q = flux_of([i])
            all_of, _ = flux_of(fill(i, 2^h))
            # What one particle adds to a node, and 2^h of them: no overflow at any number of particles.
            # A bound is below 2^(62 - h) in the sums' unit. A number is at most half of it, a partial
            # at most all of it, and a rounding remainder at most 2^(61 - h).
            for C in 1:3, k in 1:S
                largest[C, k] = max(largest[C, k], q[C][k])
            end
            fits &= all(q -> all(((k, x),) -> x <= 2.0^((1 < k <= S ? 62 : 61) - h), enumerate(q)), q)
            copies_ok &= same_flux(all_of, map(j -> j .* basetype(T)(2^h), one_of))
        end
        @test fits
        @test copies_ok
        # nor is the scale too small: the largest adds come within a factor 2^4.3 of what fits
        # (a value is at most half its bound, a power of two above that costs one more digit)
        tries == 40 && @test all(x -> x >= 2.0^(62 - h - 6), largest)
        # a power of two on every weight comes out of the sums as it went in: the scale follows the bound
        J, _ = reference_flux(s; be, grid, dt)
        times(f) = (t = deepcopy(s); t.w .*= f; first(reference_flux(t; be, grid, dt)))
        for k in (-60, -7, 1, 40)
            f = basetype(T)(2.0^k)
            @test same_flux(times(f), map(j -> j .* f, J))
        end
        # near the smallest normal number the scale is limited, and the current keeps fewer digits, not none
        f = basetype(T) === Float32 ? 2.0f0^-95 : 2.0^-960
        parts(j) = map(ParticleMeshCore.scalars, vec(j))
        for (a, b) in zip(times(f), J), k in 1:S
            x, y = map(v -> v[k] / f, parts(a)), map(v -> v[k], parts(b))
            @test maximum(abs.(x .- y)) <= 1e-4 * maximum(abs, y)
        end
    end
end

@testset "T-1495 the integer sums of the Reference flux do not overflow: a full buffer of copies of one particle gives that many times its current, bit for bit, also with partials far larger than the values and with Δx/Δt far from one and different per axis; a power of two on the weights comes out of it as it went in [A3, A4, A8, WP-116]" begin
    body_T1495(CPU())
end

# --- T-1496: one set of sums for several species ---------------------------------------------------

@testset "T-1496 two species that share one set of integer sums deposit what they deposit with a set each, N = 1, 2 and 3 [A4, WP-116]" begin
    for N in 1:3, T in (Float32, D3)
        vN = Val(N)
        grid, st, dt = flux_grid_n(vN, T), staggers(vN, Node()), T(basetype(T)(1 // 4))
        a, b = flux_species_n(vN, T, grid), hard_species(T, vN)
        b.w .*= 100
        both(wa, wb) = (J = ntuple(_ -> field(backend, T, grid), 3);
                        foreach(((s, w),) -> deposit_flux!(Reference(), J..., s, Quadratic, st, grid, w; dt, flux_keywords(vN)...), ((a, wa), (b, wb), (a, wa)));
                        J)
        sums = FluxSums(a, grid)
        shared = Workspace(a, grid; flux = sums), Workspace(b, grid; flux = sums)
        @test shared[1].flux === shared[2].flux === sums
        @test same_flux(both(shared...), both(Workspace(a, grid; flux = true), Workspace(b, grid; flux = true)))
    end
end

# --- T-1650: the current written over what the fields held ------------------------------------------

function body_T1650(be)
    for N in 1:3, T in TYPES, mode in (Reference(), Fast())
        vN = Val(N)
        grid, st, dt = flux_grid_n(vN, T), staggers(vN, Node()), T(basetype(T)(1 // 4))
        s = flux_species_n(vN, T, grid)
        # Fast() adds floats in no fixed order, so one particle per species has to do
        fast = effective_mode(mode, T) isa Fast
        s, s2 = fast ? (reordered(s, [7]), reordered(s, [8])) : (s, reordered(s, 1:20))
        junk = seeded(T, 3)                                         # with partials in a Dual
        function flux(held, species; kw...)
            fields = ntuple(_ -> fill!(field(be, T, grid), T(held)), 3)
            ds = todev(be, deepcopy(species))
            ws = species isa Tuple ? map(x -> Workspace(x, grid; flux = true), ds) : Workspace(ds, grid; flux = true)
            deposit_flux!(mode, fields..., ds, Quadratic, st, grid, ws; dt, flux_keywords(vN)..., kw...)
            return map(Array, fields)
        end
        J = flux(0, (s,))
        @test any(!iszero, J[1])
        # bit for bit, the zeros and their signs included, whatever the fields held
        @test all(held -> same_flux(flux(held, (s,); overwrite = true), J), (junk, NaN, -0.0))
        @test !same_flux(flux(3, (s,)), J)                          # without it the current is added
        @test same_flux(flux(junk, s; overwrite = true), J)         # the species by itself, not in a tuple
        two = flux(0, (s, s2))
        @test !same_flux(two, J) && same_flux(flux(junk, (s, s2); overwrite = true), two)
        # no species, and one with no particle alive: +0 on every node
        @test same_flux(flux(junk, (); overwrite = true), flux(0, ())) && all(j -> all(==(junk), j), flux(junk, ()))
        fill!(s.status, ParticleMeshCore.FREE)
        @test same_flux(flux(3, (s,); overwrite = true), flux(0, ()))
    end
end

@testset "T-1650 deposit_flux! with overwrite = true leaves the bits of zeroed fields it adds to, whatever they held, in both modes, N = 1, 2 and 3, for one species, two and none [A4, A8, WP-131]" begin
    body_T1650(CPU())
end

# --- T-1497: a differentiated time step --------------------------------------------------------------

@testset "T-1497 the partial of the Reference flux to the time step, the positions held: -J/Δt along a resolved axis, zero for the module's quantities [A3, A8, WP-116]" begin
    C = tolC("T-1497")
    for N in 1:3, V in (Float32, Float64)
        T = Dual{Nothing,V,1}
        vN = Val(N)
        grid = flux_grid_n(vN, V)
        s = flux_species_n(vN, V, grid)
        d = Species(backend, T, capacity(s); q = s.q, m = s.m, N, extras = flux_extras(T, N))
        foreach((x, y) -> x .= y, species_arrays(d), species_arrays(s))
        dt = V(3 // 10)
        J, _ = reference_flux(d; dt = Dual{Nothing}(dt, one(V)))
        H = flux_by_hand(s, Quadratic, staggers(vN, Node()), grid, dt, stencil_quantities(vN))
        u = integer_step(s, grid, dt, stencil_quantities(vN))
        worst = maximum(1:3) do k
            @test any(!iszero, J[k])
            maximum(eachindex(J[k])) do I
                v, p = value_of(J[k][I]), ForwardDiff.partials(J[k][I], 1)
                r = abs(p + (k <= N ? v / dt : zero(V)))
                # the roundoff of the values, and of the integers: half a unit each for J, a unit for its partial, bounded by 4|x|/Δt
                iszero(r) ? 0.0 : Float64(r / ((eps(V) * H.A[k][I] + 3 * H.K[k][I] * u[k] / 2) / dt))
            end
        end
        @test record!("T-1497", V, worst) <= C
    end
end

# --- T-1498: a time step without partials ---------------------------------------------------------------

@testset "T-1498 a plain time step on a species of duals gives the bits of the same time step as a dual without partials, N = 1, 2 and 3 [A3, A8, WP-116]" begin
    for N in 1:3, T in (D3, Dual{Nothing,Float64,2})
        s = hard_species(T, Val(N))
        dt = basetype(T)(1 // 4)
        J, _ = reference_flux(s; dt)
        @test all(j -> any(x -> any(!iszero, ForwardDiff.partials(x)), j), J)
        @test same_flux(J, first(reference_flux(s; dt = T(dt))))
    end
end

# --- T-1499: the scale of many particles -----------------------------------------------------------------

# More slots than the bound pass has work items, so that each takes several.
function body_T1499(be)
    m = ParticleMeshCore.BOUND_ITEMS
    np = 3m - 5
    s = reordered(flux_species_n(Val(1), Float32, flux_grid_n(Val(1), Float32)), mod1.(1:np, 100))
    fill!(s.w, 1)
    free = np - 7
    s.status[free] = ParticleMeshCore.FREE
    s.w[free] = 2.0f0^40
    exponent_of(t) = last(reference_flux(t; be)).flux.exponents[1]
    light = exponent_of(s)
    @test light == ParticleMeshCore.biased_exponent(2.0f0)
    for heavy in (1, m, m + 1, 2m + 9, np - 1, np)
        t = deepcopy(s)
        t.w[heavy] = 2.0f0^20
        @test exponent_of(t) == light + 20
    end
end

@testset "T-1499 the Reference flux takes its scale from the largest particle in any slot, first or last, when a work item takes several, and not from free slots [A4, WP-116]" begin
    body_T1499(CPU())
end

# --- T-1634: several species in one call (WP-129) -------------------------------------------------------

"One species with the slots of `a` and then those of `b`."
function joined(a::Species{N,T}, b::Species{N,T}) where {N,T}
    c = Species(backend, T, capacity(a) + capacity(b); q = a.q, m = a.m, N, extras = flux_extras(T, N))
    arrays(s) = ParticleMeshCore.flat_arrays(ParticleMeshCore.species_data(s))
    foreach((z, x, y) -> copyto!(z, vcat(x, y)), arrays(c), arrays(a), arrays(b))
    return c
end

function body_T1634(be)
    for N in 1:3, T in TYPES
        vN = Val(N)
        grid, st, dt = flux_grid_n(vN, T), staggers(vN, Node()), T(basetype(T)(1 // 4))
        a, b = flux_species_n(vN, T, grid), hard_species(T, vN)
        b.w .*= 100                                    # the scale of the sums is b's
        all_of = joined(a, b)
        function flux(mode, species; J = ntuple(_ -> field(be, T, grid), 3), bins = map(_ -> CellBins(), species), kw...)
            s = map(x -> todev(be, deepcopy(x)), species)
            ws = map((x, y) -> (w = Workspace(x, grid; flux = true, bins = y); y isa TiledBins && sort_by_cell!(x, grid, w); w), s, bins)
            deposit_flux!(mode, J..., s, Quadratic, st, grid, ws; dt, flux_keywords(vN)..., kw...)
            return map(Array, J)
        end
        J = flux(Reference(), (all_of,))
        @test all(j -> any(!iszero, j), J)
        # one species with all the particles, in any order of the species and of the launches
        @test same_flux(flux(Reference(), (a, b)), J) && same_flux(flux(Reference(), (b, a)), J)
        @test all(wgs -> same_flux(flux(Reference(), (a, b); workgroupsize = wgs), J), WG_SIZES)
        # a species with the opposite charge at the same places takes every bit of the first's away
        c = Species(a.cell, a.offset, a.u, a.w, a.status, a.count, -a.q, a.m, a.extras)
        @test all(j -> all(iszero, j), flux(Reference(), (a, c)))
        # added to what the fields hold, once
        base = basetype(T)(3)
        J1 = flux(Reference(), (a, b); J = ntuple(_ -> fill!(field(be, T, grid), T(base)), 3))
        @test same_flux(J1, map(j -> j .+ T(base), J))
        # Fast() adds both, too
        size_of(x) = maximum(v -> maximum(abs, ParticleMeshCore.scalars(v)), x)
        F = flux(Fast(), (a, b))
        @test all(map((x, y) -> size_of(x .- y) <= 1000 * eps(basetype(T)) * size_of(y), F, J))
        # tile by tile, each species with its own order (a device may fuse the multiply-adds of the two kernels differently)
        if N > 1 && T !== D3
            tiles = flux(Reference(), (a, b); bins = (TiledBins(NodeBins(Quadratic, st), 2), CellBins()))
            @test be isa CPU ? same_flux(tiles, J) : all(map((x, y) -> size_of(x .- y) <= 1000 * eps(basetype(T)) * size_of(y), tiles, J))
        end
        # no species, no current
        @test all(j -> all(iszero, j), flux(Reference(), ())) && all(j -> all(iszero, j), flux(Fast(), ()))
    end
end

@testset "T-1634 the Reference flux of several species in one call is that of one species with all their particles, bit for bit, in any order, by particles or by tiles, and opposite charges cancel to zero; Fast() adds them all, N = 1, 2 and 3 [A3, A4, WP-129]" begin
    body_T1634(CPU())
end
