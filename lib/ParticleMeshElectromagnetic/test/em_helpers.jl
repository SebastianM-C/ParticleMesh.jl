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

"""
    gauss_residual(state) -> (; res, scale, species_scale)

The discrete Gauss law of the layout: `res = max_j |(Ex[j] − Ex[j−1])/Δx − (ρ[j] − mean ρ)|`
with ρ deposited now in the state's mode (the species are sorted by their current cells after
a step, as `deposit!`'s Reference mode needs), `scale = max|ρ|` and `species_scale` the sum over
the species of max|ρₛ| (the scale where the species' charges cancel, as in the Weibel case).
"""
function gauss_residual(st::EMState)
    (; grid, numerics) = st
    T = eltype(st.ρ)
    ρd = field(get_backend(st.ρ), T, grid)
    species_scale = 0.0
    for (s, ws) in zip(st.species, st.ws)
        deposit!(numerics.mode, ρd, s, numerics.shape, RHO_STAGGER, grid, ws)
        ρs = fold_guards!(deposit!(numerics.mode, field(get_backend(st.ρ), T, grid), s, numerics.shape, RHO_STAGGER, grid, ws), grid)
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
the absorbers' and the window's arrays, the witness bunch, the ionization), the species' extras,
`K` and the histories. `-0.0` and the partials of duals count.
"""
state_digest(st::EMState) = fnv_digest(digest_arrays(st)...)

digest_arrays(st::EMState) = (evolved(st)..., (a for s in st.species for a in values(s.extras))..., st.K, values(st.recorder.hist)...)

"`state_digest` continued over the order of the workspaces `ws`: the permutation and the segments of each."
order_digest(st::EMState, ws) = fnv_digest(digest_arrays(st)..., (a for w in ws for a in (w.perm, w.seg_start, w.seg_stop))...)

"`fnv_digest` of the state's evolved arrays alone, for a state whose observers (`K`, the histories) differ by construction."
evolved_digest(st::EMState) = fnv_digest(evolved(st)...)

"Times of the history entries: entry k at t = (k − 1)Δt."
history_times(prob) = (0:(prob.nsteps - 1)) .* Float64(value_of(prob.dt))

"True when every entry of `a` is `+0.0` (of its element type) bit for bit."
all_plus_zero(a) = all(x -> bits([x]) == bits([zero(x)]), Array(a))

"The key of a case's results in `PHYSICS` (physics.jl) and `PHYSICS_2D` (em2d_step.jl): the name on the CPU, the name and the backend elsewhere."
physics_key(name, be) = be isa CPU ? name : "$name on $(backend_label(be))"

"""
    step_bytes!(st, p) -> (bytes, sorts)

The bytes of step 3 of the state `st` after two warm-up steps, and the number of species the
state sorts: the measurement of the allocation checks T-220, T-445, T-548 and T-956.
"""
function step_bytes!(st::EMState, p)
    step!(st, p, 1)
    step!(st, p, 2)
    bytes = @allocated step!(st, p, 3)
    return bytes, count(s -> ParticleMeshElectromagnetic.sorts(st, s), st.species)
end
