# The engine's precondition flags: T-1350 to T-1353 (WP-100) and T-1491 (WP-116); T-1354 is their rerun on CUDA (gpu.jl).
# The species, grids and quantities are those of the flux tests per N (flux_n.jl's `flux_grid_n`,
# `flux_species_n`, `flux_keywords`, whose files this one comes after), and the resort's (resort.jl).

"The flux of the flux tests at `N` in `mode` into fresh fields (`break!` runs on the species before); with the workspace."
function checked_flux_n(vN::Val, ::Type{T}, mode, shape, st; be = CPU(), checks = true, bins = CellBins(), break! = identity) where {T}
    grid = flux_grid_n(vN, T)
    s = flux_species_n(vN, T, grid)
    ws = Workspace(s, grid; flux = true, checks, bins)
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
function flagged_species(n::NTuple{N,Int}, cap, np; seed = 2, T = Float64) where {N}
    state = UInt64(seed) * 0x9e3779b97f4a7c15 + 0x2545f4914f6cdd1d
    nextu() = (state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f; Float64(state >> 11) / 2.0^53)
    s = Species(backend, T, cap; q = -1, m = 1, N)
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
        finite_J(c) = map(J -> all(x -> all(isfinite, ParticleMeshCore.scalars(x)), J), c.J)
        for mode in MODES_N
            # every particle within one cell of its old one: nothing flagged, whatever moved or was freed since the sort
            c = checked_flux_n(vN, T, mode, shape, st; be)
            @test flagged(c.ws) == () && all(finite_J(c))
            for d in unique((1, N))
                leave!(s) = (i = first_alive(s); from_old!(s, i, s.cell[d][i] == old_cells(s)[d][i] ? 1 : 0, flux_grid_n(vN, T); d))
                @test flagged(checked_flux_n(vN, T, mode, shape, st; be, break! = leave!).ws) == ()
            end
            free!(s) = (s.status[first_alive(s)] = ParticleMeshCore.FREE; s)
            @test flagged(checked_flux_n(vN, T, mode, shape, st; be, break! = free!).ws) == ()
            # a cell two cells from the old one, on the first axis forward and on the last backward: both modes flag :short_move
            for (d, k) in ((1, 2), (N, -2))
                far!(s) = from_old!(s, first_alive(s), k, flux_grid_n(vN, T); d)
                @test flagged(checked_flux_n(vN, T, mode, shape, st; be, break! = far!).ws) == (:short_move,)
            end
        end
        # a value that is not finite: the Reference current is NaN in the components it enters, and flagged
        for bad in (NaN, Inf, -Inf), (name, a, comps) in (("w", s -> s.w, 1:3), ("offset", s -> s.offset[N], 1:3), ("old offset", s -> old_offsets(s)[1], 1:3))
            spoil!(s) = (a(s)[first_alive(s)] = T(bad); s)
            c = checked_flux_n(vN, T, Reference(), shape, st; be, break! = spoil!)
            @test flagged(c.ws) == (:finite,)
            @test all(C -> all(x -> isnan(value_of(x)), c.J[C]), comps)
        end
        if N < 3                           # the quantity of the components out of space alone: q·w·u
            spoil_u!(s) = (s.u[2][first_alive(s)] = T(NaN); s)
            c = checked_flux_n(vN, T, Reference(), shape, st; be, break! = spoil_u!)
            @test flagged(c.ws) == (:finite,)
            k = N + 1                                                                    # Jy at N = 1, Jz at N = 2: q·w·u₂
            @test all(x -> isnan(value_of(x)), c.J[k]) && all(finite_J(c)[1:N])
        end
        # a free slot's values are not read
        junk!(s) = (i = first_alive(s); s.status[i] = ParticleMeshCore.FREE; s.w[i] = T(NaN); s.offset[1][i] = T(Inf); s)
        c = checked_flux_n(vN, T, Reference(), shape, st; be, break! = junk!)
        @test flagged(c.ws) == () && all(finite_J(c))
        # checks off: no flags, and the Reference deposit's bits are the checked one's
        on_ = checked_flux_n(vN, T, Reference(), shape, st; be)
        off = checked_flux_n(vN, T, Reference(), shape, st; be, checks = false)
        @test off.ws.flags === nothing && flagged(off.ws) == ()
        @test all(map(same_bits, on_.J, off.J))
    end
    # tile by tile (WP-122): the same flags and the same NaN
    for (N, T) in ((1, Float64), (2, Float32), (3, Float32))
        vN = Val(N)
        st = staggers(vN, Node())
        run(break!) = checked_flux_n(vN, T, Reference(), Quadratic, st; be, break!, bins = TiledBins(NodeBins(Quadratic, st), 4))
        @test flagged(run(identity).ws) == ()
        @test flagged(run(s -> from_old!(s, first_alive(s), 2, flux_grid_n(vN, T))).ws) == (:short_move,)
        for a in (s -> s.w, s -> s.offset[N]), bad in (NaN, Inf)
            c = run(s -> (a(s)[first_alive(s)] = T(bad); s))
            @test flagged(c.ws) == (:finite,) && all(J -> all(isnan, J), c.J)
        end
    end
    # a partial that is not finite: that partial of the current is NaN, the value and the other partials are the ones without it
    for N in 1:3
        vN = Val(N)
        run(break!) = checked_flux_n(vN, D3, Reference(), Quadratic, staggers(vN, Node()); be, break!)
        good = run(identity)
        c = run(s -> (i = first_alive(s); s.w[i] = mkdual(value(s.w[i]), partials(s.w[i])[1], NaN, partials(s.w[i])[3]); s))
        @test flagged(c.ws) == (:finite,)
        @test all(x -> isnan(partials(x)[2]), c.J[1])
        @test all(((a, b),) -> all(k -> same_bits(getindex.(ParticleMeshCore.scalars.(a), k), getindex.(ParticleMeshCore.scalars.(b), k)), (1, 2, 4)), zip(c.J, good.J))
    end
end

@testset "T-1350 the flux deposit flags a move past one cell (both modes) and a value that is not finite, which makes the Reference current NaN, by particles and by tiles, at N = 1, 2, 3; it needs no sort, and checks off give the same bits [A4, WP-100, WP-116, WP-122]" begin
    body_T1350(CPU())
end

# Species deposited in one call share the scales, so a value that is not finite makes the whole current NaN; the flag
# is that of the species that has it, wherever it stands, by particles and by tiles (WP-129).
function body_T1635(be)
    for N in 1:3, T in (Float32, D3), tiles in (false, true)
        tiles && (N == 1 || T === D3) && continue
        vN = Val(N)
        grid, st = flux_grid_n(vN, T), staggers(vN, Node())
        for a in (s -> s.w, s -> s.offset[N], s -> old_offsets(s)[1]), bad in 0:2
            species = ntuple(2) do k
                s = flux_species_n(vN, T, grid)
                k == bad && (a(s)[first_alive(s)] = T(NaN))
                todev(be, s)
            end
            ws = map(s -> Workspace(s, grid; flux = true, bins = tiles ? TiledBins(NodeBins(Quadratic, st), 2) : CellBins()), species)
            J = ntuple(_ -> field(be, T, grid), 3)
            deposit_flux!(Reference(), J..., species, Quadratic, st, grid, ws; dt = T(basetype(T)(1 // 4)), flux_keywords(vN)...)
            @test map(flagged, ws) == ntuple(k -> k == bad ? (:finite,) : (), 2)
            @test all(j -> all(x -> isnan(value_of(x)) == (bad > 0), Array(j)), J)
        end
    end
end

@testset "T-1635 of several species deposited in one call the one with a value that is not finite is flagged, and the whole current is NaN, by particles and by tiles [A4, WP-100, WP-129]" begin
    body_T1635(CPU())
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

# The Reference charge deposit reads the segments of the last sort: a particle that has left its bin since is
# flagged, wherever it went and whatever the bins, and a sort makes the same species deposit in order again.
function body_T1491(be)
    for N in 1:3, bins in (CellBins(), NodeBins(Quadratic, ntuple(_ -> Node(), N))), T in (Float32, D3)
        n = ntuple(d -> 7 - d, N)
        grid = PeriodicGrid(n, ntuple(_ -> one(T), N), 2)
        s = flagged_species(n, 3 * prod(n) + 5, 3 * prod(n); T)
        ws = Workspace(s, grid; bins)
        shape, st = Quadratic, ntuple(_ -> Node(), N)
        dep() = on(be, deposit!, Reference(), field(backend, T, grid), s, shape, st, grid, ws)
        on(be, sort_by_cell!, s, grid, ws)
        ρ = dep()
        @test flagged(ws) == () && any(!iszero, ρ)
        for d in 1:N, k in (1, -1, 2)
            i = first_alive(s)
            c = s.cell[d][i]
            jump!(s, i, k, grid; d)
            dep()
            @test flagged(ws) == (:sorted,)
            clear_preconditions!(ws)
            s.cell[d][i] = c
        end
        @test same_bits(dep(), ρ) && flagged(ws) == ()
        jump!(s, first_alive(s), 1, grid)
        on(be, sort_by_cell!, s, grid, ws)
        dep()
        @test flagged(ws) == ()
        off = Workspace(s, grid; bins, checks = false)
        on(be, sort_by_cell!, s, grid, off)
        @test same_bits(on(be, deposit!, Reference(), field(backend, T, grid), s, shape, st, grid, off), dep())
    end
end

@testset "T-1491 the Reference deposit! flags a particle that has left its bin since the last sort, with cell and node bins at N = 1, 2, 3, and gives the same bits with the checks off [A4, WP-100, WP-116]" begin
    body_T1491(CPU())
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
          !occursin("finite", msg)
    @test flagged(flags) == (:short_move, :resort)
    clear_preconditions!(flags)
    @test flagged(flags) == () && check_preconditions(flags) === nothing
    grid = flux_grid_n(Val(2), Float64)
    s = flux_species_n(Val(2), Float64, grid)
    off = Workspace(s, grid; checks = false)
    @test off.flags === nothing && check_preconditions(off) === nothing && clear_preconditions!(off) === off
    @test length(precondition_flags(backend)) == length(PRECONDITIONS) == 4
end
