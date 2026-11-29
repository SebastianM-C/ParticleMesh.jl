# WP-100, the engine's precondition flags: T-1350 to T-1353 (T-1354 is their rerun on CUDA, gpu.jl).
# The species, grids and quantities are those of the flux tests per N (flux_n.jl's `flux_grid_n`,
# `flux_species_n`, `flux_keywords`, whose files this one comes after), and the resort's (resort.jl).

"The flux of the flux tests at `N` in `mode` into fresh fields from a species sorted by `bins` (`break!` runs on it after the sort); with the workspace."
function checked_flux_n(vN::Val, ::Type{T}, mode, shape, st; be = CPU(), bins = CellBins(), checks = true, break! = identity) where {T}
    grid = flux_grid_n(vN, T)
    s = flux_species_n(vN, T, grid)
    ws = Workspace(s, grid; flux = (shape, st), bins, checks)
    sort_by_cell!(s, grid, ws)
    break!(s)
    J = ntuple(_ -> field(backend, T, grid), 3)
    on(be, deposit_flux!, mode, J..., s, shape, st, grid, ws; dt = T(basetype(T)(1 // 4)), flux_keywords(vN)...)
    return (; J, ws, s, grid)
end

"The first alive slot of `s` (host arrays)."
first_alive(s) = findfirst(==(ParticleMeshCore.ALIVE), s.status)

"Put slot `i` `k` cells on axis `d` from its old position's cell, periodically (the cell alone)."
function from_old!(s, i, k, grid; d = 1)
    s.cell[d][i] = mod1(old_cells(s)[d][i] + k, ncells(grid)[d])
    return s
end

"Move slot `i` by `k` cells on axis `d`, periodically (the cell alone)."
function jump!(s, i, k, grid; d = 1)
    s.cell[d][i] = mod1(s.cell[d][i] + k, ncells(grid)[d])
    return s
end

"`np` alive particles in random cells of `n` per axis, slots past `np` free, in a species of capacity `cap` (as resort.jl's species, without its extras)."
function flagged_species(n::NTuple{N,Int}, cap, np; seed = 2) where {N}
    state = UInt64(seed) * 0x9e3779b97f4a7c15 + 0x2545f4914f6cdd1d
    nextu() = (state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state >> 11) / 2.0^53)
    s = Species(backend, Float64, cap; q = -1, m = 1, N)
    for i in 1:np
        for d in 1:N
            s.cell[d][i] = Int32(1 + floor(Int, n[d] * nextu()))
            s.offset[d][i] = nextu()
        end
        s.w[i] = 1.0
        s.status[i] = ParticleMeshCore.ALIVE
    end
    fill!(s.count, Int32(np))
    return s
end

function body_T1350(be)
    for N in 1:3, T in TYPES
        vN = Val(N)
        shape, st = Quadratic, staggers(vN, Node())
        for bins in (CellBins(), NodeBins(shape, st))
            # sorted, and every particle within one cell of its old one: nothing flagged, in both modes
            for mode in MODES_N
                c = checked_flux_n(vN, T, mode, shape, st; be, bins)
                @test flagged(c.ws) == ()
            end
            # a slot of a segment that left its bin after the sort (the cell moved by one, within the
            # flux's reach), on the first axis and on the last: the Reference deposit flags :sorted, the
            # Fast one, which needs no sort, nothing
            for d in unique((1, N))
                leave!(s) = (i = first_alive(s); from_old!(s, i, s.cell[d][i] == old_cells(s)[d][i] ? 1 : 0, flux_grid_n(vN, T); d))
                @test flagged(checked_flux_n(vN, T, Reference(), shape, st; be, bins, break! = leave!).ws) == (:sorted,)
            end
            # a slot freed after the sort: the Reference deposit flags :sorted
            free!(s) = (s.status[first_alive(s)] = ParticleMeshCore.FREE; s)
            @test flagged(checked_flux_n(vN, T, Reference(), shape, st; be, bins, break! = free!).ws) == (:sorted,)
            # a cell two cells from the old one, then sorted, on the first axis forward and on the last
            # backward: both modes flag :short_move (Fast for a Dual is its fallback to Reference)
            for (d, k) in ((1, 2), (N, -2)), mode in MODES_N
                far!(s) = from_old!(s, first_alive(s), k, flux_grid_n(vN, T); d)
                grid = flux_grid_n(vN, T)
                s = flux_species_n(vN, T, grid)
                far!(s)
                ws = Workspace(s, grid; flux = (shape, st), bins)
                sort_by_cell!(s, grid, ws)
                J = ntuple(_ -> field(backend, T, grid), 3)
                on(be, deposit_flux!, mode, J..., s, shape, st, grid, ws; dt = T(basetype(T)(1 // 4)), flux_keywords(vN)...)
                @test flagged(ws) == (:short_move,)
            end
            # checks off: no flags, and the Reference deposit's bits are the checked one's
            on_ = checked_flux_n(vN, T, Reference(), shape, st; be, bins)
            off = checked_flux_n(vN, T, Reference(), shape, st; be, bins, checks = false)
            @test off.ws.flags === nothing && flagged(off.ws) == ()
            @test all(map(same_bits, on_.J, off.J))
        end
    end
end

@testset "T-1350 the flux deposit flags an unsorted segment (Reference) and a move past one cell (both modes), at N = 1, 2, 3, and checks off give the same bits [A4, WP-100]" begin
    body_T1350(CPU())
end

function body_T1351(be)
    # add `m` particles behind the count, in the slots after it, at particle 1's place
    function add!(s, m)
        k = Int(Array(s.count)[1])
        for i in (k + 1):(k + m)
            foreach(d -> (s.cell[d][i] = s.cell[d][1]; s.offset[d][i] = s.offset[d][1]), eachindex(s.cell))
            s.status[i] = ParticleMeshCore.ALIVE
        end
        s.count[1] = k + m
        return s
    end
    # the species and its workspace live on `be` (a workspace's order of the last sort does not
    # survive `on`'s copies); the edits are made on a host copy and written back
    edit!(f, s) = be isa CPU ? f(s) : (h = tohost(s); f(h); copyback!(s, h); s)
    for N in (1, 2, 3)
        n = ntuple(_ -> 6, N)
        grid = PeriodicGrid(n, ntuple(_ -> 1.0, N), 2)
        sh = flagged_species(n, 4 * prod(n) + 8, 3 * prod(n))
        s = be isa CPU ? sh : todev(be, sh)
        ws = Workspace(s, grid; append = 4)
        sort_by_cell!(s, grid, ws)
        # a move of one cell and `append` particles added: within the precondition, nothing flagged
        edit!(h -> add!(jump!(h, first_alive(h), 1, grid), 4), s)
        resort_by_cell!(s, grid, ws)
        @test flagged(ws) == ()
        # a move of two cells since the last sort: :resort
        edit!(h -> jump!(h, first_alive(h), 2, grid), s)
        resort_by_cell!(s, grid, ws)
        @test flagged(ws) == (:resort,)
        # two cells back on the last axis: :resort
        clear_preconditions!(ws)
        sort_by_cell!(s, grid, ws)
        edit!(h -> jump!(h, first_alive(h), -2, grid; d = N), s)
        resort_by_cell!(s, grid, ws)
        @test flagged(ws) == (:resort,)
        # more particles behind the sorted count than `append`: :resort
        clear_preconditions!(ws)
        sort_by_cell!(s, grid, ws)
        edit!(h -> add!(h, 5), s)
        resort_by_cell!(s, grid, ws)
        @test flagged(ws) == (:resort,)
        @test ws.resort.resorts[] == 4          # each a sort from the last order, not the full sort
    end
end

@testset "T-1351 resort_by_cell! flags a move of more than one bin and particles past its append, and nothing within its precondition [A4, WP-041, WP-100]" begin
    body_T1351(CPU())
end

function body_T1352(be)
    for N in 1:3, T in (Float32, Float64)
        vN = Val(N)
        shape, st = Quadratic, staggers(vN, Node())
        grid = flux_grid_n(vN, T)
        E = ntuple(_ -> field(backend, T, grid), 3)
        out() = ntuple(_ -> zeros(T, 400), 3)
        dt = T(basetype(T)(1 // 4))
        s = flux_species_n(vN, T, grid)
        flags = precondition_flags(be)       # on the device: `on` copies back the positional arguments only
        on(be, gather_flux!, out()..., E..., s, shape, st, grid; dt, flags)
        @test flagged(flags) == ()
        from_old!(s, first_alive(s), 2, grid)
        on(be, gather_flux!, out()..., E..., s, shape, st, grid; dt, flags)
        @test flagged(flags) == (:short_move,)
        # two cells back on the last axis
        clear_preconditions!(flags)
        from_old!(s, first_alive(s), 0, grid)
        from_old!(s, first_alive(s), -2, grid; d = N)
        on(be, gather_flux!, out()..., E..., s, shape, st, grid; dt, flags)
        @test flagged(flags) == (:short_move,)
        # without flags, nothing is checked; flags of another length are refused
        @test on(be, gather_flux!, out()..., E..., s, shape, st, grid; dt) isa Tuple
        @test_throws ArgumentError gather_flux!(out()..., E..., s, shape, st, grid; dt, flags = zeros(Int32, 1))
    end
end

@testset "T-1352 gather_flux! with flags flags a move past one cell, and checks nothing without [A4, WP-071, WP-100]" begin
    body_T1352(CPU())
end

@testset "T-1353 check_preconditions throws a PreconditionError that names every set flag; clear_preconditions! and checks off leave none [WP-100]" begin
    flags = precondition_flags(backend)
    @test check_preconditions(flags) === nothing
    flags[2] = 1
    flags[3] = 1
    err = try
        check_preconditions(flags; name = "species electrons")
        nothing
    catch e
        e
    end
    @test err isa PreconditionError
    msg = sprint(showerror, err)
    @test startswith(msg, "PreconditionError: species electrons: ") && occursin("old position", msg) && occursin("append", msg) &&
          !occursin("segment", msg)
    @test flagged(flags) == (:short_move, :resort)
    clear_preconditions!(flags)
    @test flagged(flags) == () && check_preconditions(flags) === nothing
    grid = flux_grid_n(Val(2), Float64)
    s = flux_species_n(Val(2), Float64, grid)
    off = Workspace(s, grid; checks = false)
    @test off.flags === nothing && check_preconditions(off) === nothing && clear_preconditions!(off) === off
    @test length(precondition_flags(backend)) == length(PRECONDITIONS) == 3
end
