# WP-041: the step's sort from the order of the last sort (`EMNumerics(; resort)`), T-852 to T-855;
# the sort by nearest-node bins (`EMNumerics(; node_bins)`), T-865. WP-116: the sort period with a
# moving window and a dopant, T-1492 and T-1493. WP-129: what the sort before the push leaves, T-1633.

"""
    resort_run_state(T; resort, mode, nsteps) -> (; st, sets, nborn)

`ion_window`'s run (the window's refills behind the count after every shift, the dopant's births
behind the electrons' count, retirements at the back edge) with `EMNumerics(; resort)`: the state, the digest of
the fields and the particles in every tenth step whatever their slots, and the most electrons born. The run that resorts has
`checks = :step`, which compares every sort from the last order with the full sort of the same particles.
"""
function resort_run_state(::Type{T}; resort, mode = Reference(), nsteps = 150) where {T}
    prob = ion_window(T; nsteps)
    st = EMState(prob, EMNumerics(; mode, resort, sort_every = 1, checks = resort ? :step : :run); backend = CPU())
    initialize!(st, prob)
    p = params(prob)
    sets = UInt64[]
    nborn = 0
    for k in 1:nsteps
        step!(st, p, k)
        k % 10 == 0 && push!(sets, hash((map(particle_set, depositing(st)[1]), map(bits, map(Array, values(st.fields))))))
        nborn = max(nborn, born(st).n)
    end
    return (; st, sets, nborn)
end

# With `resort` the sort comes behind the push, by the cells the particles are in, and without it before the push, by the
# cells they are about to reach (WP-129): the slots differ, the particles and the fields do not.
@testset "T-852 the step's sort from the last order is the full sort of the same particles at every step, and gives the particles and fields of the run with full sorts bit for bit, with window refills and ionization births [A4, WP-041, WP-129]" begin
    for (T, mode) in ((Float32, Reference()), (Float64, Reference()), (D3, Reference()), (D3, Fast()))
        inc = resort_run_state(T; resort = true, mode)
        full = resort_run_state(T; resort = false, mode)
        ws = depositing(inc.st)[2]
        @test all(w -> w.resort.ordered[] && w.resort.resorts[] > 150, ws)        # every step's sort and the shifts' (208 and 207 measured)
        @test all(w -> w.resort === nothing, depositing(full.st)[2])
        @test window_shifts(inc.st, 150) > 40 && inc.nborn > 0                     # the run refills and gives births
        @test allunique(full.sets) && inc.sets == full.sets
    end
end

@testset "T-853 without a periodic sort the species are sorted anew at the window's shift, and the fresh column goes behind them [A4, WP-041, WP-116]" begin
    prob = ion_window(Float32; nsteps = 150)
    p = params(prob)
    column = ParticleMeshElectromagnetic.column_cells(EMState(prob, EMNumerics()).grid) * prod(prob.species[1].ppc)
    for mode in (Reference(), Fast())
        st = EMState(prob, EMNumerics(; mode, sort_every = 0); backend = CPU())
        initialize!(st, prob)
        fr = st.aux.ionization
        ok, checked, nborn = true, 0, 0
        for k in 1:150
            step!(st, p, k)
            nborn = max(nborn, born(st).n)
            window_shifts(st, k) > window_shifts(st, k - 1) || continue
            checked += 1
            s = st.species[1]
            ok &= sorted_state(s, st.ws[1], st.grid.n, Int(s.count[1]) - column) && Int(s.count[1]) == alive_count(s)
            ok &= sorted_state(fr.electrons, fr.electrons_ws, st.grid.n)
        end
        @test checked > 40 && nborn > 0
        @test ok
    end
end

@testset "T-854 a restart into a used state, or a state over saved arrays, sorts anew and continues the run's bits [A4, WP-041]" begin
    # the snapshot after step 100: the laser is in the plasma, the window shifts and the dopant
    # gives births, so the particles change cells between that step and the state's step 150
    nsteps, k0 = 150, 100
    prob = ion_window(Float32; nsteps)
    p = params(prob)
    new_state() = (st = EMState(prob, EMNumerics(; mode = Reference(), resort = true, sort_every = 1); backend = CPU()); initialize!(st, prob); st)
    ref = new_state()
    local snap
    nborn = 0
    for k in 1:nsteps
        step!(ref, p, k)
        k == k0 && (snap = snapshot(ref, k))
        k > k0 && (nborn = max(nborn, born(ref).n))
    end
    @test window_shifts(ref, nsteps) - window_shifts(ref, k0) > 10 && nborn > 0
    want = evolved_digest(ref)
    # restore! into the state that ran on to step 150, and into a new one
    for st in (ref, new_state())
        restore!(st, snap)
        for k in (k0 + 1):nsteps
            step!(st, p, k)
        end
        @test evolved_digest(st) == want
    end
    # a state over copies of the saved arrays, from a state that ran to the end
    used = new_state()
    for k in 1:nsteps
        step!(used, p, k)
    end
    view = ParticleMeshElectromagnetic.state_view(used, map(copy, snap.arrays))
    for k in (k0 + 1):nsteps
        step!(view, p, k)
    end
    @test evolved_digest(view) == want
end

# The status, the count and the bits of the alive slots of every species (the plasma, the atoms
# and the born electrons), and the fields' bits: what a state initialized again must repeat (its
# free slots keep what the run before left).
function alive_record(st)
    fr = ParticleMeshElectromagnetic.ionization_frame(st)
    sp = (st.species..., fr.atoms, fr.electrons)
    rec(s) = (alive = Array(s.status) .== ParticleMeshCore.ALIVE;
              (Array(s.status), Array(s.count), map(a -> bits(Array(a)[alive]), (s.cell..., s.offset..., s.u..., s.w))...))
    return (map(rec, sp), map(a -> bits(Array(a)), values(st.fields)))
end

@testset "T-855 a used state initialized again, and a state and a state over other arrays stepping in turn, keep the run's bits with the sort from the last order [A4, WP-041]" begin
    # initialize! on a state that ran, with births from the first steps on: the born electrons'
    # workspace holds an order of electrons that initialize! removes
    prob = ion_in_E(Float32; plasma = true, nsteps = 20)
    p = params(prob)
    st = EMState(prob, EMNumerics(; mode = Reference(), resort = true, sort_every = 1); backend = CPU())
    initialize!(st, prob)
    foreach(k -> step!(st, p, k), 1:20)
    want = alive_record(st)
    @test Int(ParticleMeshElectromagnetic.ionization_frame(st).electrons.count[1]) > 0   # electrons alive at the end
    initialize!(st, prob)
    foreach(k -> step!(st, p, k), 1:20)
    @test alive_record(st) == want
    # a state and a view over a copy of its earlier arrays share the workspaces: the view's steps
    # leave them with the view's order, and the state's next sort is the full one
    prob = ion_window(Float32; nsteps = 150)
    p = params(prob)
    mk() = (s = EMState(prob, EMNumerics(; mode = Reference(), resort = true, sort_every = 1); backend = CPU()); initialize!(s, prob); s)
    ref, st = mk(), mk()
    foreach(k -> step!(ref, p, k), 1:150)
    local snap
    for k in 1:100
        step!(st, p, k)
        k == 50 && (snap = snapshot(st, k))
    end
    view = ParticleMeshElectromagnetic.state_view(st, map(copy, snap.arrays))
    foreach(k -> step!(view, p, k), 51:60)
    foreach(k -> step!(st, p, k), 101:150)
    @test evolved_digest(st) == evolved_digest(ref)
end

# The run of `prob` in every state of `sts` (tuples of `EMNumerics` keywords), the most electrons born and the window's shifts.
function run_states(prob, kws; be = CPU())
    p = params(prob)
    sts = map(kws) do kw
        st = EMState(prob, EMNumerics(; kw...); backend = be)
        initialize!(st, prob)
        st
    end
    nborn = 0
    for k in 1:prob.nsteps
        foreach(st -> step!(st, p, k), sts)
        nborn = max(nborn, born(sts[1]).n)
    end
    return sts, nborn, window_shifts(sts[1], prob.nsteps)
end

@testset "T-865 the step's fields and particles do not depend on the bins of its sort, bit for bit through the window's shifts and the births, and node bins do not wrap the window's x axis [A2, A4, WP-041, WP-116]" begin
    for T in TYPES
        (on, off), nborn, shifts = run_states(ion_window(T; nsteps = 150), ((; node_bins = true), (; node_bins = false)))
        @test shifts > 40 && nborn > 0                   # the run refills and gives births
        @test any(!iszero, off.fields.Jx) && same_state(on, off)
        @test Array(on.ws[1].perm) != Array(off.ws[1].perm)      # another order
    end
    # On the window's x axis the bins are open (not wrapped). Before the window starts its front is a
    # fixed edge that the plasma reaches, and a particle past the middle of the last column keeps its
    # charge in that column, in the bin past it; a periodic node bin would move it to the back columns
    # (found by the PR's breaker).
    prob = window_lwfa(Float64; start = 1000, nsteps = 2)
    cols = map((false, true)) do nb
        st = EMState(prob, EMNumerics(; node_bins = nb))
        initialize!(st, prob)
        s, n1, g = st.species[1], st.grid.n[1], guards(st.grid)
        i = findfirst(k -> s.status[k] == ParticleMeshCore.ALIVE && s.w[k] > 0, 1:capacity(s))
        s.cell[1][i], s.offset[1][i] = n1, 3 / 4
        ρ, ρ0 = field(CPU(), Float64, st.grid), field(CPU(), Float64, st.grid)
        window_charge!(ρ, st)
        j = findfirst(k -> s.status[k] == ParticleMeshCore.ALIVE && s.cell[1][k] == n1 && s.offset[1][k] == 3 / 4, 1:capacity(s))
        s.w[j] = 0
        window_charge!(ρ0, st)
        d = (ρ .- ρ0)[(g + 1):(g + n1), :]
        (findall(c -> any(!iszero, d[c, :]), 1:n1), sum(d), n1)
    end
    @test cols[1][1] == cols[2][1] == [cols[1][3]]
    @test cols[2][2] ≈ cols[1][2] rtol = 1e-12
    # Every sorted workspace of a state carries the numerics' bins: the species of a 1D and a 2D
    # state, and a window's species and born electrons (open on x); cells with the flag off. The
    # atoms keep cells either way. (Bits alone cannot show a workspace that ignores the flag: the two
    # runs agree to roundoff.)
    for nb in (true, false)
        num = EMNumerics(; mode = Reference(), node_bins = nb)
        one_d = EMState(beams_1d(Float64), num)
        two_d = EMState(plasma_step_2d(Float64), num)
        win = EMState(ion_window(Float64), num)
        ion = win.aux.ionization
        shape = num.shape
        want1 = nb ? NodeBins(shape, (Node(),)) : CellBins()
        want2 = nb ? NodeBins(shape, (Node(), Node())) : CellBins()
        wantw = nb ? NodeBins(shape, (Node(), Node()); open = (true, false)) : CellBins()
        @test all(w -> w.bins == want1, one_d.ws)
        @test all(w -> w.bins == want2, two_d.ws)
        @test all(w -> w.bins == wantw, (win.ws..., ion.electrons_ws))
        @test ion.atoms_ws.bins == CellBins()
    end
end

# --- T-1492, T-1493: the sort period with a window and a dopant (WP-116) -----------------------

# From a period of 2 on, the refills and the births between two sorts go behind the slots in use, among
# slots that retired particles and births not taken leave free. In Reference() that changes neither the
# particles nor the fields, not by a bit, at any period: the slots the state adds leave the species'
# capacities together between the same powers of two here (the scale of the integer sums). In Fast() the fields
# agree with the run sorted in every step to the roundoff of the atomic adds. At N = 2 with births
# every 2 steps and in every step, and at N = 3.
function body_T1492(be)
    C = emC("T-1492")
    twod(T, every) = (ion_window(T; every, capacity = 5000 * (3 - every)), (1, 0, 2, 3, 4, 8))
    threed(T) = (ion_window_3d_small(T; nsteps = 110, capacity = 20000), (1, 4))
    for T in TYPES, (prob, periods) in (twod(T, 2), twod(T, 1), threed(T))
        sts, nborn, shifts = run_states(prob, map(K -> (; sort_every = K), periods); be)
        @test nborn > 0 && shifts > 10
        @test allequal(map(st -> nextpow(2, sum(capacity, depositing(st)[1])), sts))
        @test all(st -> same_state(st, sts[1]), sts[2:end])
        @test all(st -> ionization_lost(st) == 0 && all(==(0), window_lost(st)), sts)
        T === D3 && continue                # Fast() is Reference() there
        fast, _, _ = run_states(prob, map(K -> (; mode = Fast(), sort_every = K), periods); be)
        for st in fast[2:end], (a, b) in zip(values(st.fields), values(fast[1].fields))
            m = Float64(maximum(absmax, Array(b)))
            worst = m == 0 ? 0.0 : Float64(maximum(absdiff.(Array(a), Array(b)))) / (base_eps(T) * m)
            record!("T-1492", T, worst, be)
            @test worst <= C
        end
    end
end

@testset "T-1492 with a window, its refills and a dopant's births, Reference() gives the same particles and fields bit for bit at every sort period, and Fast() the same fields to roundoff, in 2D and 3D [A2, A4, WP-116]" begin
    body_T1492(CPU())
end

"The smallest integer in `lo:hi` for which the monotone `f` holds (`f(hi)` does)."
function least(f, lo, hi)
    while lo < hi
        mid = (lo + hi) ÷ 2
        f(mid) ? (hi = mid) : (lo = mid + 1)
    end
    return lo
end

# The slots a state adds for a sort period are enough: with the smallest buffers in which the run that
# sorts in every step loses no birth and no fresh particle, no run with another period does either. The
# plasma begins at 8, close ahead of the antenna, so that the vacuum, whose slots stay free (WP-120),
# has left the window well before the end.
@testset "T-1493 in the smallest buffers in which no birth and no refill is lost with a sort in every step, none is lost at any sort period [A2, WP-116]" begin
    cells = 64 * 16 * 4                      # the plasma's particles in the window
    lost(; capacity, slots, K, every) = (st = run_states(ion_window(Float32; every, capacity, vacuum = 8),
                                                         ((; sort_every = K, headroom = slots / cells),))[1][1];
                                         (; births = ionization_lost(st), refills = only(window_lost(st))))
    for every in (1, 2, 3)
        capacity = least(c -> lost(; capacity = c, slots = cells, K = 1, every).births == 0, 1, 10000)
        slots = least(n -> lost(; capacity = 10000, slots = n, K = 1, every).refills == 0, 0, cells)
        @test capacity > 500 && slots > 0
        for K in (0, 1, 2, 3, 4, 8)
            @test lost(; capacity, slots, K, every) == (; births = 0, refills = 0)
        end
        @test lost(; capacity = capacity - 1, slots, K = 1, every).births > 0
        @test lost(; capacity, slots = slots - 1, K = 1, every).refills > 0
    end
end

# --- T-1633: what the sort before the push leaves behind (WP-129) ------------------------------

# The sort does not carry the old positions, and the arrays it gathers into held another order of the particles, or
# nothing yet. Neither may reach a result: a run whose old positions and spare arrays are overwritten with junk before
# every step has the bits of the run without, in every slot, free or not.
function body_T1633(be)
    for T in TYPES, K in (1, 4)
        prob = ion_window(T; nsteps = 150)
        p = params(prob)
        a, b = map(_ -> (st = EMState(prob, EMNumerics(; sort_every = K); backend = be); initialize!(st, prob); st), (1, 2))
        same, nborn = true, 0
        for k in 1:prob.nsteps
            for (s, ws) in zip(depositing(b)...), x in (values(s.extras)..., ParticleMeshCore.flat_arrays(ws.spare[])...)
                fill!(x, eltype(x) === UInt8 ? ParticleMeshCore.ALIVE : eltype(x) === Int32 ? Int32(3) : eltype(x)(NaN))
            end
            foreach(st -> step!(st, p, k), (a, b))
            nborn = max(nborn, born(a).n)
            k % 10 == 0 && (same &= evolved_digest(a) == evolved_digest(b))
        end
        @test same && nborn > 0 && window_shifts(a, prob.nsteps) > 40
    end
end

@testset "T-1633 no step reads an old position from before its push or what a sort's buffers held: junk in them changes no bit of a slot, with a window and a dopant [A4, WP-129]" begin
    body_T1633(CPU())
end
