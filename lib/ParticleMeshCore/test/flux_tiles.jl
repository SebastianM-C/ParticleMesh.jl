# WP-122, the Reference() flux tile by tile (`TiledBins`): T-1560 to T-1564; its reverse pass is T-1565
# (pullbacks.jl), its rerun on CUDA T-1568 (gpu.jl). The species, grids and the plain flux are those of
# flux_n.jl and integer_sums.jl (`flux_species_n`, `flux_grid_n`, `reference_flux`, `reordered`), whose
# files this one comes after.

const PMCT = ParticleMeshCore

"A workspace of `s` for the flux by tiles of `B` bins, node bins of `shape` and `st` unless `cells`."
tile_workspace(s::Species{N}, grid, B; shape = Quadratic, st = staggers(Val(N), Node()), cells = false) where {N} =
    Workspace(s, grid; flux = true, bins = TiledBins(cells ? CellBins() : NodeBins(shape, st), B))

"`s` with its last `k` alive particles taken out, and a function that puts them into the first free slots of the species it is given."
function held_back(s::Species, k)
    rest = deepcopy(s)
    alive = findall(==(PMCT.ALIVE), s.status)
    out = alive[(end - k + 1):end]
    rest.status[out] .= PMCT.ALIVE + 0x01
    function put!(r)
        free = findall(!=(PMCT.ALIVE), r.status)[1:k]
        foreach((a, b) -> length(b) == capacity(s) && (a[free] = b[out]), PMCT.species_arrays(r), PMCT.species_arrays(s))
        return r
    end
    return rest, put!
end

# --- T-1560: the same bits as the plain kernel, whatever the tiles hold --------------------------

# On the CPU backend the flux by tiles is the plain kernel's, bit for bit; a device may fuse a kernel's
# multiply-adds in another way than the other kernel's, so there it agrees to roundoff, and the bits are those of
# the first flux by tiles.
function body_T1560(be)
    C = tolC("T-1560")
    # the boxes of 3 components fit one launch but for Dual{Float32,3} at N = 3 and B = 4
    cases = Any[(N, T, B, (;)) for T in TYPES for (N, B) in ((1, 4), (2, 4), (3, 4))]
    append!(cases, [(2, Float32, 1, (;)), (3, D3, 2, (;)), (2, Float64, 3, (; cells = true)), (2, Float32, 64, (;)),
                    (3, Float32, 3, (; shape = Linear, st = (Center(), Node(), Center())))])
    for (N, T, B, kw) in cases
        grid = flux_grid_n(Val(N), T)
        s = flux_species_n(Val(N), T, grid)
        fkw = haskey(kw, :st) ? (; kw.st, kw.shape) : (;)
        plain = first(reference_flux(s; be, fkw...))
        @test all(j -> any(!iszero, j), plain)
        flux(s, ws; k...) = first(reference_flux(s; be, ws, fkw..., k...))
        # sorted by tiles
        sorted = deepcopy(s)
        ws = tile_workspace(sorted, grid, B; kw...)
        never = flux(sorted, ws)                                   # every slot is behind the sorted ones, none is in a tile
        on(be, sort_by_cell!, sorted, grid, ws)
        ref = be isa CPU ? plain : never
        worst = maximum(map((a, b) -> Float64(maximum(absmax.(a .- b)) / maximum(absmax, b)), ref, plain)) / base_eps(T)
        record!("T-1560", T, worst, be)
        @test worst <= C
        @test same_flux(never, ref)
        @test same_flux(flux(sorted, ws), ref)
        # the bounds of a sort before the particles moved: other slots, each once
        next = sequence(2)
        @test same_flux(flux(reordered(sorted, sortperm(map(_ -> next(), 1:capacity(s)))), ws), ref)
        # the tiles moved along axis 1, as by a window's shifts
        note_shift!(ws, 2)
        @test same_flux(flux(sorted, ws), ref)
        # particles that came behind the sorted ones since
        rest, put! = held_back(s, 60)
        wr = tile_workspace(rest, grid, B; kw...)
        on(be, sort_by_cell!, rest, grid, wr)
        @test !same_flux(flux(rest, wr), ref)
        @test same_flux(flux(put!(rest), wr), ref)
        T === Float32 && B == 4 && for wgs in (1, 7, 64)
            @test same_flux(flux(sorted, ws; workgroupsize = wgs), ref)
        end
    end
end

@testset "T-1560 the flux by tiles is the Reference flux: the same bits sorted, never sorted, in another order than the sort's, with shifted tiles, with particles behind the sorted ones and at any workgroup size, N = 1, 2 and 3, Float32, Float64 and Dual{Float32,3} [A4, A8, WP-122]" begin
    body_T1560(CPU())
end

# --- T-1561, T-1562: which slots a tile takes ----------------------------------------------------

@testset "T-1561 the tiles' slots cover every slot once, whatever the bounds: full and empty tiles, no slot or every slot behind the sorted ones [A4, WP-122]" begin
    next = sequence(4)
    draw(n) = floor(Int, next() * (n + 1))
    for cap in (1, 7, 64, 301), nt in (1, 2, 5, 40), used in unique((0, 1, cap ÷ 2, cap))
        cuts = sort([draw(used) for _ in 1:(nt - 1)])
        start = Int32[1; cuts .+ 1; used + 1]
        taken = zeros(Int, cap)
        for t in 1:nt
            r = PMCT.tile_slots(start, t, cap)
            foreach(k -> taken[PMCT.tile_slot(r, k)] += 1, 1:r.count)
            @test all(k -> start[t] <= PMCT.tile_slot(r, k) < start[t + 1], 1:r.nown)
        end
        @test all(==(1), taken)
    end
end

function body_T1562(be)
    for N in 1:3, B in (1, 3, 4)
        T = Float64
        grid = flux_grid_n(Val(N), T)
        plain = NodeBins(Quadratic, staggers(Val(N), Node()); open = ntuple(==(1), N))
        bins = TiledBins(plain, B)
        nb = PMCT.nbins(bins, grid.n)
        nt = PMCT.ntiles(bins, nb)
        # the numbering: every bin another number, a tile's bins next to each other
        L = [PMCT.linear_bin(bins, Tuple(b), nb) for b in CartesianIndices(nb)]
        @test allunique(L) && all(l -> 1 <= l <= PMCT.bin_count(bins, nb), L)
        @test all(b -> (L[b] - 1) ÷ B^N + 1 == linear_cell(cld.(Tuple(b), B), nt), CartesianIndices(nb))
        # the sort: by tile, within it by bin, and the bounds are those of the sorted slots
        s, a = flux_species_n(Val(N), T, grid), flux_species_n(Val(N), T, grid)
        ws, wa = Workspace(s, grid; bins), Workspace(a, grid; bins = plain)
        @test all(==(1), ws.tiles.start) && length(ws.tiles.start) == prod(nt) + 1        # never sorted: every slot is behind the tiles
        B == 1 && @test PMCT.scratch_bytes(ws) == PMCT.scratch_bytes(wa) + sizeof(ws.tiles.start)
        on(be, sort_by_cell!, s, grid, ws)
        on(be, sort_by_cell!, a, grid, wa)
        n = Int(s.count[1])
        l = [PMCT.linear_bin(bins, map(Int, PMCT.particle_bin(bins, s, i, Int32.(nb))), nb) for i in 1:n]
        @test n == a.count[1] == count(==(PMCT.ALIVE), s.status) && issorted(l)
        @test ws.tiles.start == [searchsortedfirst(l, (t - 1) * B^N + 1) for t in 1:(prod(nt) + 1)]
        # the charge reads the same particles bin by bin in the same order: the same bits
        ρ, ρa = field(backend, T, grid), field(backend, T, grid)
        on(be, deposit!, Reference(), ρ, s, Quadratic, staggers(Val(N), Node()), grid, ws)
        on(be, deposit!, Reference(), ρa, a, Quadratic, staggers(Val(N), Node()), grid, wa)
        @test any(!iszero, ρ) && same_bits(ρ, ρa)
    end
end

@testset "T-1562 TiledBins numbers the bins tile by tile, the sort follows it and finds where each tile starts, and the Reference charge has the bits of the plain bins, N = 1, 2 and 3 [A4, WP-122]" begin
    body_T1562(CPU())
    # a diagnostic's sort leaves the tiles as the step's sort left them
    grid = flux_grid_n(Val(2), Float64)
    s = flux_species_n(Val(2), Float64, grid)
    ws = tile_workspace(s, grid, 3)
    sort_by_cell!(s, grid, ws)
    note_shift!(ws)
    start = copy(ws.tiles.start)
    s.status[1:50] .= PMCT.ALIVE + 0x01
    with_sorted_by_cell(_ -> (@test ws.tiles.start != start && ws.tiles.shift[] == 0), s, grid, ws)
    @test ws.tiles.start == start && ws.tiles.shift[] == 1
end

# --- T-1563: the particles add to their tile's box -----------------------------------------------

"The alive particles of `s` whose stencil lies in the box of the tile that takes their slot, and those whose bin the sort did not wrap."
function boxed(s::Species{N}, grid, ws, shape, st) where {N}
    n, g = Int32.(grid.n), guards(grid)
    origin, W = PMCT.tile_box(ws.bins, shape, st, g, ws.tiles.shift[])
    B = typeof(ws.bins).parameters[1]
    nt = PMCT.ntiles(ws.bins, PMCT.nbins(ws.bins, grid.n))
    inside, whole = Int[], Int[]
    for t in 1:prod(nt)
        box = PMCT.box_origin(t, nt, origin, B)
        r = PMCT.tile_slots(ws.tiles.start, t, capacity(s))
        for k in 1:r.count
            i = PMCT.tile_slot(r, k)
            s.status[i] == PMCT.ALIVE || continue
            c, δ = PMCT.particle_cell(s, i, Val(N)), PMCT.particle_offset(s, i, Val(N))
            b = map((c, a) -> Int(c + a[1]) + g, c, PMCT.particle_axes(s, i, shape, st, n))
            PMCT.in_box(b, PMCT.particle_full(s, i, shape, st, n), box, W, PMCT.order(shape)) && push!(inside, i)
            all(d -> c[d] + PMCT.bin_shift(ws.bins, d, δ[d]) <= n[d], 1:N) && push!(whole, i)
        end
    end
    return inside, whole
end

# The box is what makes the tiles worth their sort, and a wrong one costs time, not bits: after the sort every
# particle fits its tile's box but those whose bin wrapped to the other end of an axis, also after the particles
# moved back with a window that the workspace was told of.
@testset "T-1563 after the sort every particle adds to its tile's box but those of a wrapped bin, for both shapes and staggers, node bins and cells, and still after a window's shift [A4, WP-122]" begin
    both = ((Node(), Node(), Node()), (Center(), Center(), Center()), (Center(), Node(), Center()), (Node(), Center(), Node()))
    for N in 1:3, shape in (Quadratic, Linear), stagger in both, cells in (false, true), B in (2, 4)
        grid = flux_grid_n(Val(N), Float64)
        s = flux_species_n(Val(N), Float64, grid)
        st = stagger[1:N]
        ws = tile_workspace(s, grid, B; shape, st, cells)
        sort_by_cell!(s, grid, ws)
        inside, whole = boxed(s, grid, ws, shape, st)
        @test length(whole) > 100 && whole ⊆ inside
        # one cell back, as a window's shift moves them (those of the first cell leave)
        back = filter(i -> s.cell[1][i] > 1 && old_cells(s)[1][i] > 1, whole)
        s.cell[1] .-= Int32(1)
        old_cells(s)[1] .-= Int32(1)
        lost, _ = boxed(s, grid, ws, shape, st)
        note_shift!(ws)
        kept, _ = boxed(s, grid, ws, shape, st)
        @test back ⊆ kept && !(back ⊆ lost)
    end
end

# --- T-1564: what is refused ---------------------------------------------------------------------

@testset "T-1564 a tile below one bin, a tile too large for a workgroup's shared memory, the resort's scratch and a workspace of another species are refused by name [A4, WP-122]" begin
    @test_throws ArgumentError TiledBins(CellBins(), 0)
    @test_throws ArgumentError TiledBins{2.0}(CellBins())
    grid = flux_grid_n(Val(3), Float64)
    s = flux_species_n(Val(3), Float64, grid)
    @test_throws "append" Workspace(s, grid; bins = TiledBins(CellBins(), 4), append = 10)
    @test_throws "bins" Workspace(s, grid; bins = TiledBins(NodeBins(Quadratic, Node()), 4))
    # past the shared memory by its bins alone before anything is allocated for them, else at the first deposit
    @test_throws "smaller tile" tile_workspace(s, grid, 16)
    @test_throws "smaller tile" tile_workspace(s, grid, 2^22)                    # B^N past Int64
    @test_throws "smaller tile" reference_flux(s; ws = tile_workspace(s, grid, 10))
    W = last(PMCT.tile_box(TiledBins(NodeBins(Quadratic, staggers(Val(3), Node())), 10), Quadratic, staggers(Val(3), Node()), 0, 0))
    @test PMCT.component_bytes(prod(W), 10, Float32) == 8 * prod(W) < PMCT.TILE_BYTES < 16 * prod(W)       # Float64 takes two integers
    @test PMCT.component_bytes(64, 4, D3) == 4 * 8 * 64
    other = reordered(s, 1:capacity(s); cap = capacity(s) + 1)
    @test_throws "capacity" reference_flux(other; ws = tile_workspace(s, grid, 4))
    # bins without tiles have no bounds, and note_shift! leaves them alone
    plain = Workspace(s, grid; flux = true)
    @test plain.tiles === nothing && note_shift!(plain) === plain
end
