# WP-122, the Reference() flux tile by tile (`TiledBins`): T-1560 to T-1564; its reverse pass is T-1565
# (pullbacks.jl), its rerun on CUDA T-1568 (gpu.jl). WP-127, tiles of many particles over several workgroups:
# T-1611, T-1612, T-1614 and T-1615 (T-1613 on CUDA). The species, grids and the plain flux are those of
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

# --- T-1561, T-1562: which slots a workgroup takes -----------------------------------------------

@testset "T-1561 the workgroups' slots cover every slot once, at most K each of one tile and as many of those behind the sorted ones, whatever the bounds: full and empty tiles, tiles of many workgroups, no slot or every slot sorted [A4, WP-122, WP-127]" begin
    next = sequence(4)
    draw(n) = floor(Int, next() * (n + 1))
    for cap in (1, 7, 64, 301), nt in (1, 2, 5, 40), used in unique((0, 1, cap ÷ 2, cap)), K in (1, 3, 8, 64, 1024)
        cuts = sort([draw(used) for _ in 1:(nt - 1)])
        start = Int32[1; cuts .+ 1; used + 1]
        taken = zeros(Int, cap)
        for q in 1:PMCT.tile_groups(nt, cap, K)
            r = PMCT.group_slots(start, Int32(q), Int32(cap), Int32(K))
            slots = [PMCT.group_slot(r, Int32(k)) for k in 1:r.count]
            taken[slots] .+= 1
            t = r.tile
            own, late = slots[1:r.nown], slots[(r.nown + 1):end]
            @test r.nown <= K && r.count <= (K == 1 ? 1 : 2K) && all(>=(start[end]), late)
            @test t == 0 ? isempty(own) : !isempty(own) && own ⊆ start[t]:(start[t + 1] - 1)
            # the pieces of a tile are of one size but for the last, so none is short beside a full one
            t > 0 && q <= nt && @test r.nown == cld(start[t + 1] - start[t], cld(start[t + 1] - start[t], K))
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

"The alive particles of `s` whose stencil lies in the box of the workgroup that takes their slot, and those whose bin the sort did not wrap."
function boxed(s::Species{N}, grid, ws, shape, st) where {N}
    n, g = Int32.(grid.n), guards(grid)
    origin, W = PMCT.tile_box(ws.bins, shape, st, g, ws.tiles.shift[])
    B = typeof(ws.bins).parameters[1]
    nt = PMCT.ntiles(ws.bins, PMCT.nbins(ws.bins, grid.n))
    inside, whole = Int[], Int[]
    cap = capacity(s)
    K = PMCT.piece_slots(first(PMCT.group_size(cap)))
    for q in 1:PMCT.tile_groups(prod(nt), cap, K)
        r = PMCT.group_slots(ws.tiles.start, Int32(q), Int32(cap), Int32(K))
        box = PMCT.group_box(r, nt, origin, B)
        for i in (PMCT.group_slot(r, Int32(k)) for k in 1:r.count)
            s.status[i] == PMCT.ALIVE || continue
            c, δ = PMCT.particle_cell(s, i, Val(N)), PMCT.particle_offset(s, i, Val(N))
            b = map((c, a) -> Int(c + a[1]) + g, c, PMCT.particle_axes(s, i, shape, st, n))
            r.tile > 0 && PMCT.in_box(b, PMCT.particle_full(s, i, shape, st, n), box, W, PMCT.order(shape)) && push!(inside, i)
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

# --- T-1611, T-1612: many particles in one tile ---------------------------------------------------

@testset "T-1611 a workgroup's pair of 32-bit sums holds its slots' integers exactly: as many as it may take of the largest ones in size, of either sign and of any others, at every capacity [A4, WP-127]" begin
    next = sequence(6)
    for cap in unique([1:300; [2^h + d for h in 9:30 for d in (-1, 0, 1)]])
        K, low = PMCT.group_size(cap)
        h = Base.top_set_bit(cap - 1)
        @test 1 <= K <= PMCT.TILE_SLOTS && ispow2(K) && 1 <= low <= 32
        largest = Int64(1) << (62 - h)
        for r in (largest, -largest, largest - 1, 1 - largest, Int64(-1), round(Int64, largest * (2next() - 1)), round(Int64, largest * (2next() - 1)))
            a, b = PMCT.shared_parts(r, Int32(low))
            sums = (Int64((K % UInt32 * b) % Int32) << 32) | Int64(K % UInt32 * a)        # K wrapping adds of each part, in memory's order
            @test PMCT.shared_sum(sums, Int32(low)) == K * r
        end
    end
    # the most slots a workgroup takes at the sizes of a run
    @test first(PMCT.group_size(2^20)) == first(PMCT.group_size(10^7)) == PMCT.TILE_SLOTS
end

"The most slots that a workgroup takes of a species with `cap` slots whose tiles lie at `start`."
function fullest(start, cap)
    K = PMCT.piece_slots(first(PMCT.group_size(cap)))
    return maximum(q -> Int(PMCT.group_slots(start, Int32(q), Int32(cap), Int32(K)).count), 1:PMCT.tile_groups(length(start) - 1, cap, K))
end

function body_T1612(be)
    for N in 1:3, T in TYPES, h in (N == 1 ? (9, 12, 20) : (9, 12))
        vN = Val(N)
        grid, dt = flux_grid_n(vN, T), hard_dt(T)
        s = hard_species(T, vN)
        slots = first(PMCT.group_size(2^h))
        flux_of(i, copies, late = 0) = begin
            a, put! = held_back(reordered(s, fill(i, copies); cap = 2^h), late)
            ws = tile_workspace(a, grid, N == 3 ? 2 : 4)
            on(be, sort_by_cell!, a, grid, ws)
            first(reference_flux(put!(a); be, grid, dt, ws)), Array(ws.tiles.start)
        end
        alive = findall(==(PMCT.ALIVE), s.status)
        for i in alive[1:(h == 20 ? 2 : 6)]
            one_of, _ = flux_of(i, 1)
            all_of, start = flux_of(i, 2^h)
            # a tile holds them all, sixteen workgroups' worth or more
            @test maximum(diff(start)) == 2^h >= 16slots
            @test any(j -> any(!iszero, j), one_of) && same_flux(all_of, map(j -> j .* basetype(T)(2^h), one_of))
            # a quarter of them sorted, the others added since: some workgroups take a full piece of the tile and others behind it
            late_of, start = flux_of(i, 2^h, 2^h - 2^(h - 2))
            @test maximum(diff(start)) == 2^(h - 2) && slots ÷ 2 < fullest(start, 2^h) <= slots
            @test same_flux(late_of, all_of)
        end
    end
end

@testset "T-1612 a tile that holds a whole species is split over workgroups whose sums do not overflow: a full buffer of copies of one particle gives that many times its current, bit for bit, N = 1, 2 and 3, also with partials far larger than the values and with particles added since the sort in every workgroup [A4, A8, WP-127]" begin
    body_T1612(CPU())
end

# Workgroups that take nearly 512 slots, of different particles: that each is added once does not show with copies of one,
# as in T-1612, nor with few slots per workgroup, as in T-1560.
function body_T1614(be)
    for (N, T) in ((1, Float32), (1, Float64), (1, D3), (2, Float32), (3, Float32))
        grid = flux_grid_n(Val(N), T)
        s = flux_species_n(Val(N), T, grid)
        s = reordered(s, mod1.(1:(2^18), capacity(s)))
        plain = first(reference_flux(s; be))
        rest, put! = held_back(s, count(==(PMCT.ALIVE), s.status) - 2^14)
        ws = tile_workspace(rest, grid, 4)
        never = first(reference_flux(s; be, ws = tile_workspace(s, grid, 4)))           # at most 256 slots per workgroup
        on(be, sort_by_cell!, rest, grid, ws)
        @test fullest(Array(ws.tiles.start), 2^18) > 480
        @test any(j -> any(!iszero, j), plain) && same_flux(first(reference_flux(put!(rest); be, ws)), be isa CPU ? plain : never)
    end
end

@testset "T-1614 workgroups with nearly as many slots as they may take, of different particles, add each particle once: the bits of the plain Reference flux, N = 1, 2 and 3 [A4, WP-127]" begin
    body_T1614(CPU())
end

function body_T1615(be)
    for (N, T) in ((1, Float64), (2, Float32), (3, D3)), cap in 1:9
        grid = flux_grid_n(Val(N), T)
        s = flux_species_n(Val(N), T, grid)
        s = reordered(s, findall(==(PMCT.ALIVE), s.status)[1:cap])
        plain = first(reference_flux(s; be))
        ws = tile_workspace(s, grid, 4)
        never = first(reference_flux(s; be, ws))
        on(be, sort_by_cell!, s, grid, ws)
        sorted = first(reference_flux(s; be, ws))
        @test any(j -> any(!iszero, j), plain) && same_flux(sorted, never) && (!(be isa CPU) || same_flux(never, plain))
    end
end

@testset "T-1615 the flux by tiles of a species with 1 to 9 slots is the plain Reference flux, sorted and never sorted, N = 1, 2 and 3 [A4, WP-127]" begin
    body_T1615(CPU())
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
