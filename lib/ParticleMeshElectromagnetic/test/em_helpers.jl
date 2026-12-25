# Test support of the module's step: case runs, the Gauss residual and bitwise digests. The state
# lives on the backend it was built for (`be`, CPU by default; CUDA in gpu.jl, WP-013); the host-side
# analysis reads copies (`Array`, `collect`), which on the CPU are plain copies of the same values.

"""
    case_state(name, T; mode = Reference(), workgroupsize = nothing, be = CPU(), momenta_at = :t0, density_at = :particle,
               gather = nothing, kw...) -> (state, params, problem, case)

The state of a case file on the backend `be`, initialized with `momenta_at` and `density_at`:
`problem_from_case(case, T; kw...)` with the case's numerics in `mode`, the particles reading
through `gather`.
"""
function case_state(name, ::Type{T}; mode = Reference(), workgroupsize = nothing, be = CPU(), momenta_at = :t0,
                    density_at = :particle, gather = nothing, kw...) where {T}
    case = load_case(name)
    prob = problem_from_case(case, T; kw...)
    st = EMState(prob, numerics_from_case(case; mode, workgroupsize, gather); backend = be)
    initialize!(st, prob; momenta_at, density_at)
    return st, params(prob), prob, case
end

"The integer sums of the Reference current that a workspace holds, as a tuple of arrays to overwrite (`()` without them)."
flux_scratch(ws) = ws.flux === nothing ? () : (ws.flux.q, ws.flux.exponents)

"""
    add_charge!(ρ, state, s, ws) -> ρ

Add the charge of the state's species `s` with its workspace `ws` to the primal nodes of `ρ`, in the
state's mode: for `Reference()` the species is sorted and put back, since a step sorts only every
few steps and retired particles stay in their segments.
"""
function add_charge!(ρ, st::EMState{N}, s, ws) where {N}
    (; mode, shape) = st.numerics
    dep(s) = deposit!(mode, ρ, s, shape, ntuple(_ -> Node(), Val(N)), st.grid, ws)
    return mode isa Reference ? with_sorted_by_cell(dep, s, st.grid, ws) : dep(s)
end

"""
    gauss_residual(state) -> (; res, scale, species_scale)

The discrete Gauss law of the layout: `res = max_j |(Ex[j] − Ex[j−1])/Δx − (ρ[j] − mean ρ)|`
with ρ deposited now (`add_charge!`), `scale = max|ρ|` and `species_scale` the sum over
the species of max|ρₛ| (the scale where the species' charges cancel, as in the Weibel case).
"""
function gauss_residual(st::EMState)
    (; grid) = st
    T = eltype(st.ρ)
    ρd = field(get_backend(st.ρ), T, grid)
    species_scale = 0.0
    for (s, ws) in zip(st.species, st.ws)
        add_charge!(ρd, st, s, ws)
        ρs = fold_guards!(add_charge!(field(get_backend(st.ρ), T, grid), st, s, ws), grid)
        species_scale += Float64(maximum(absmax, interior_view(Array(ρs), grid)))
    end
    fold_guards!(ρd, grid)
    ρ, Ex = Array(ρd), Array(st.fields.Ex)
    g, n, dx = guards(grid), ncells(grid), cellsize(grid)
    ρ̄ = sum(interior_view(ρ, grid)) / n
    res = maximum(j -> absmax((Ex[g + j] - Ex[g + j - 1]) / dx - (ρ[g + j] - ρ̄)), 1:n)
    return (; res, scale = maximum(absmax, interior_view(ρ, grid)), species_scale)
end

"""
    state_digest(state) -> UInt64

The one digest of a state at any N and with any modifier: `fnv_digest` (ParticleMeshCore's
test/digest.jl) of the bits of everything the state evolves (`evolved`: the species, the fields,
the absorbers' and the window's arrays, the witness bunch, the ionization), `K` and the histories.
`-0.0` and the partials of duals count. The species' extras do not: the old positions are the push's
scratch, and where no push has written since the last sort they hold what the sort's buffers held.
"""
state_digest(st::EMState) = fnv_digest(digest_arrays(st)...)

digest_arrays(st::EMState) = (evolved(st)..., st.K, values(st.recorder.hist)...)

"`fnv_digest` of the state's evolved arrays alone, for a state whose observers (`K`, the histories) differ by construction."
evolved_digest(st::EMState) = fnv_digest(evolved(st)...)

"The particles of the species `s`, a row of its arrays' values each (`components`), in sorted order: equal for the same particles in any slots."
function particle_set(s)
    alive = findall(==(ParticleMeshCore.ALIVE), Array(s.status))
    cols = map(a -> Array(a)[alive], (s.cell..., s.offset..., s.u..., s.w))
    return sort!([map(c -> components(c[i]), cols) for i in eachindex(alive)])
end

"The species that deposit in a state, with their workspaces: the problem's, then the dopant's electrons."
depositing(st) = (ParticleMeshElectromagnetic.deposited_species(st), ParticleMeshElectromagnetic.deposited_workspaces(st))

"The hash of the particles that deposit in a state, in any slots (`particle_set`), and of the bits of its fields."
particles_and_fields(st) = hash((map(particle_set, depositing(st)[1]), map(a -> bits(Array(a)), values(st.fields))))

"Whether two states hold the same particles, in any slots, and the same fields bit for bit."
same_state(a, b) = all(map((s, t) -> particle_set(s) == particle_set(t), depositing(a)[1], depositing(b)[1])) &&
                   all(map((x, y) -> same_bits(Array(x), Array(y)), values(a.fields), values(b.fields)))

"""
    sorted_state(s, ws, n, m = the count) -> Bool

Whether the slots `1:m` of `s` hold alive particles, each inside the segment of its bin.
"""
function sorted_state(s, ws, n, m = Int(Array(s.count)[1]))
    nb = ParticleMeshCore.nbins(ws.bins, Int32.(n))   # one more than the cells on an open axis
    h, lo, hi = tohost(s), Array(ws.seg_start), Array(ws.seg_stop)
    return all(1:m) do i
        L = ParticleMeshCore.linear_cell(ParticleMeshCore.particle_bin(ws.bins, h, i, nb), nb)
        h.status[i] == ParticleMeshCore.ALIVE && lo[L] <= i <= hi[L]
    end
end

"Times of the history entries: entry k at t = (k − 1)Δt."
history_times(prob) = (0:(prob.nsteps - 1)) .* Float64(value_of(prob.dt))

"True when every entry of `a` is `+0.0` (of its element type) bit for bit."
all_plus_zero(a) = all(x -> bits([x]) == bits([zero(x)]), Array(a))

"The key of a case's results in `PHYSICS` (physics.jl) and `PHYSICS_2D` (em2d_step.jl): the name on the CPU, the name and the backend elsewhere."
physics_key(name, be) = be isa CPU ? name : "$name on $(backend_label(be))"

"""
    step_bytes!(st, p) -> bytes

The bytes of step 3 of the state `st` after two warm-up steps, a step without a sort at the default
`sort_every`: the measurement of the allocation checks per step (the sort's own is the engine's).
"""
function step_bytes!(st::EMState, p)
    step!(st, p, 1)
    step!(st, p, 2)
    return @allocated step!(st, p, 3)
end
