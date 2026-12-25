# The module's step: composed here from engine pieces, in the module's own order. The engine owns
# no System, State or step! (architecture-draft.md §0.7); this file is where the electromagnetic
# step order lives. `initialize!` and `step!` are one method each over the number N of resolved
# axes, the 1D case being the case of one axis (WP-057); `step!`'s documentation names what is
# per N.

"The current density's y component per particle, `q·w·u_y/γ` (a `deposit_flux!` quantity)."
struct CurrentY end
"The current density's z component per particle, `q·w·u_z/γ`."
struct CurrentZ end
"The kinetic energy density per particle, `m·w·(γ − 1)`, written `m·w·|u|²/(γ + 1)` (no cancellation for small u)."
struct KineticEnergy end

@inline particle_gamma(s, i) = @inbounds lorentz_factor(s.u[1][i], s.u[2][i], s.u[3][i])
@inline (::CurrentY)(s, i) = @inbounds s.q * s.w[i] * s.u[2][i] / particle_gamma(s, i)
@inline (::CurrentZ)(s, i) = @inbounds s.q * s.w[i] * s.u[3][i] / particle_gamma(s, i)
@inline function (::KineticEnergy)(s, i)
    @inbounds begin
        u1, u2, u3 = s.u[1][i], s.u[2][i], s.u[3][i]
        u² = u1 * u1 + u2 * u2 + u3 * u3
        return s.m * s.w[i] * u² / (lorentz_factor(u1, u2, u3) + 1)
    end
end

# The pullbacks of the deposited quantities (`ParticleMeshCore.pullback_quantity!`, WP-077): the
# adjoint of q̄ times the quantity with respect to the weight and the momentum, added at slot i.
# With γ = √(1 + |u|²), ∂(u_k/γ)/∂u_l = δ_kl/γ − u_k·u_l/γ³ and ∂(γ − 1)/∂u_l = u_l/γ.
@inline function pullback_current!(s̄, s, i, q̄, ::Val{K}) where {K}
    @inbounds begin
        u = (s.u[1][i], s.u[2][i], s.u[3][i])
        γ = lorentz_factor(u)
        a = s.q * q̄ / γ                          # ∂(q·w·u_K/γ)/∂w · q̄ / u_K
        b = s.w[i] * a                           # q·w·q̄/γ
        c = b * u[K] / (γ * γ)                   # q·w·q̄·u_K/γ³
        # ∂(u_K/γ)/∂u_K = (1 + Σ_{l≠K} u_l²)/γ³, summed without the cancelling γ² - u_K²
        o = ntuple(l -> ifelse(l == K, zero(b), u[l] * u[l]), Val(3))
        d = b * (one(b) + o[1] + o[2] + o[3]) / (γ * γ)
        s̄.w[i] += a * u[K]
        s̄.u[1][i] += ifelse(K == 1, d, -c * u[1])
        s̄.u[2][i] += ifelse(K == 2, d, -c * u[2])
        s̄.u[3][i] += ifelse(K == 3, d, -c * u[3])
    end
    return nothing
end
@inline ParticleMeshCore.pullback_quantity!(s̄, ::CurrentY, s, i, q̄) = pullback_current!(s̄, s, i, q̄, Val(2))
@inline ParticleMeshCore.pullback_quantity!(s̄, ::CurrentZ, s, i, q̄) = pullback_current!(s̄, s, i, q̄, Val(3))
@inline function ParticleMeshCore.pullback_quantity!(s̄, ::KineticEnergy, s, i, q̄)
    @inbounds begin
        u1, u2, u3 = s.u[1][i], s.u[2][i], s.u[3][i]
        u² = u1 * u1 + u2 * u2 + u3 * u3
        γ = lorentz_factor(u1, u2, u3)
        s̄.w[i] += s.m * u² / (γ + 1) * q̄
        a = s.m * s.w[i] * q̄ / γ
        s̄.u[1][i] += a * u1
        s̄.u[2][i] += a * u2
        s̄.u[3][i] += a * u3
    end
    return nothing
end

"""
E and B of the layout at offset `δ` of cell `c` (one entry per resolved axis; guards filled), each
on its own stagger, read with `shape` (a `Shape`, or a [`GalerkinRead`](@ref), which reads each
component with its [`component_shape`](@ref)).
"""
@inline function fields_at(f, c::NTuple{N,Int32}, δ::NTuple{N,Any}, shape, g::Int32) where {N}
    L = gather_layout(Val(N))
    E = (gather_at(f.Ex, c, δ, component_shape(shape, L.Ex), L.Ex, g), gather_at(f.Ey, c, δ, component_shape(shape, L.Ey), L.Ey, g),
         gather_at(f.Ez, c, δ, component_shape(shape, L.Ez), L.Ez, g))
    B = (gather_at(f.Bx, c, δ, component_shape(shape, L.Bx), L.Bx, g), gather_at(f.By, c, δ, component_shape(shape, L.By), L.By, g),
         gather_at(f.Bz, c, δ, component_shape(shape, L.Bz), L.Bz, g))
    return E, B
end

# The particle's cell and offset after a move by Δt·u_d/γ along each resolved axis.
@inline function moved(c::NTuple{N}, δ::NTuple{N}, u, dt_dx, n) where {N}
    γ = lorentz_factor(u)
    return advance(c, δ, ntuple(d -> (@inline; u[d] / γ * dt_dx[d]), Val(N)), n)
end

"""
    PushedPosition(dt_dx, n)

Where a push of `dt_dx = Δt/Δx` per axis on `n` cells is about to put a particle, from the momentum it has
before that push (an engine's `position`, see `sort_by_cell!`). The push changes the momentum first, so a
few particles end in another cell than this; the order they are sorted into affects no result.
"""
struct PushedPosition{N,T}
    dt_dx::NTuple{N,T}
    n::NTuple{N,Int32}
end
@inline (p::PushedPosition{N})(s, i) where {N} =
    @inbounds moved(particle_cell(s, i, Val(N)), particle_offset(s, i, Val(N)), (s.u[1][i], s.u[2][i], s.u[3][i]), p.dt_dx, p.n)

@inline function set_position!(s, i, c::NTuple{N}, δ::NTuple{N}) where {N}
    ntuple(d -> (@inbounds s.cell[d][i] = c[d]; @inbounds s.offset[d][i] = δ[d]; nothing), Val(N))
    return nothing
end

# Store the old position per axis (the engine's `store_old_position!`, where deposit_flux! reads
# it), push the momentum in Eⁿ, Bⁿ at xⁿ, and move the particle by Δt·u_d/γ along each resolved axis
# (less than one cell per axis below the Courant limit, as deposit_flux! requires). One kernel over
# N: at N = 1 the cell, the offset, `dt_dx` and `n` are 1-tuples.
@kernel function push_kernel!(s, f, pusher, shape, g::Int32, qm_h, dt_dx::NTuple{N}, n::NTuple{N,Int32}) where {N}
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        c = particle_cell(s, i, Val(N))
        δ = particle_offset(s, i, Val(N))
        store_old_position!(s, i, c, δ)
        E, B = fields_at(f, c, δ, shape, g)
        u = push_momentum(pusher, (s.u[1][i], s.u[2][i], s.u[3][i]), E, B, qm_h)
        s.u[1][i] = u[1]
        s.u[2][i] = u[2]
        s.u[3][i] = u[3]
        c′, δ′ = moved(c, δ, u, dt_dx, n)
        set_position!(s, i, c′, δ′)
    end
end

# The momentum update alone (no move): the half step back of initialize!, with qm_h = −(q/m)Δt/4.
@kernel function kick_kernel!(s, f, pusher, shape, g::Int32, qm_h)
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        vN = Val(length(s.cell))
        E, B = fields_at(f, particle_cell(s, i, vN), particle_offset(s, i, vN), shape, g)
        u = push_momentum(pusher, (s.u[1][i], s.u[2][i], s.u[3][i]), E, B, qm_h)
        s.u[1][i] = u[1]
        s.u[2][i] = u[2]
        s.u[3][i] = u[3]
    end
end

# The loader draws velocities; the module's u is the momentum γv (per unit mass, in c).
@kernel function velocity_to_momentum_kernel!(s)
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        T = eltype(s.w)
        v1, v2, v3 = s.u[1][i], s.u[2][i], s.u[3][i]
        γ = one(T) / sqrt(one(T) - (v1 * v1 + v2 * v2 + v3 * v3))
        s.u[1][i] = γ * v1
        s.u[2][i] = γ * v2
        s.u[3][i] = γ * v3
    end
end

"""
    check_subluminal(s, species) -> s

Refuse a load of `species` (anything with a `name`: a description, or a state's setup of it) into `s` in which a drawn speed reaches c, before the velocities
become momenta (γ = 1/√(1 − v²) is not finite there; #257). The loader draws each velocity
component as `drift + thermal·z` with `z` standard normal, in velocity, so the Gaussian tail
passes c with a probability that grows with the thermal speed. One device reduction, the
largest |v|² over the alive slots, then one host comparison of that scalar (§0.4); an
`ArgumentError` names the species, the largest drawn |v| and the cause. A NaN velocity is
refused too. Called by `initialize!` at N = 1 and 2, never inside `step!`.
"""
function check_subluminal(s, d)
    T = eltype(s.w)
    z = zero(T)   # a value, not the type, in the closure: a Type field is not isbits on the device
    v2 = mapreduce((a, b, c, st) -> ifelse(st == ALIVE, a * a + b * b + c * c, z), max, s.u[1], s.u[2], s.u[3],
                   s.status; init = zero(T))
    v2 < one(T) ||
        throw(ArgumentError("species $(d.name): a loaded speed reaches c, the largest drawn |v| is $(sqrt(v2)) (in c); " *
                            "the thermal spread is drawn in velocity, drift + thermal·z with z standard normal, " *
                            "so its Gaussian tail can pass c: lower the thermal speed or the drift"))
    return s
end

"""
    load_species!(s, grid, ps::SpeciesParams, setup, seed; density_at, workgroupsize) -> s

The quiet start of a species into `s`, at N = 1 and 2, from its parameters `ps` (the
[`CosineProfile`](@ref)'s density, amplitude and wave vector through the weights, A3; the drift
and the thermal speeds through the momenta) and the state's `setup` of it (particles per cell,
Philox stream, kind of momentum distribution): `load_quiet!` with the species'
[`momentum_distribution`](@ref), keyed by `seed` and the stream. A Gaussian-velocity load is
checked ([`check_subluminal`](@ref)) and its velocities converted to `u = γv`; the two momentum
draws write `u` directly and need neither. A Maxwell–Jüttner load counts the particles whose
rejection tries all ran out (they keep their last, finite proposal), one device counter read once
on the host, and warns when there are any; the probability is near 1e−22 per particle. Called by
`initialize!`, never inside `step!`.
"""
function load_species!(s, grid, ps::SpeciesParams, setup, seed; density_at, workgroupsize)
    dist = momentum_distribution(setup.momentum, setup.name, ps.drift, ps.thermal)
    exhausted = dist isa MaxwellJuttner ? KernelAbstractions.zeros(get_backend(s), Int32, 1) : nothing
    load_quiet!(s, grid, CosineProfile(), density_params(ps), setup.ppc, dist; seed, stream = setup.stream, density_at, exhausted,
                workgroupsize)
    if !draws_momentum(dist)
        check_subluminal(s, setup)
        launcher(velocity_to_momentum_kernel!, get_backend(s), workgroupsize)(s; ndrange = capacity(s))
    end
    if exhausted !== nothing
        n = Int(only(Array(exhausted)))
        n > 0 && @warn "species $(setup.name): $n Maxwell–Jüttner draws ran out of rejection tries and keep their last proposal"
    end
    return s
end

"""
    EMState{N}

What a run evolves, with the cache, the scratch and the configuration a step needs next to it,
allocated once from a problem and its numerics; no parameter of [`EMParams`](@ref) is kept in it.

- Evolved by `initialize!` and `step!`, and nothing else is ([`evolved`](@ref) is the list, as a
  tuple of arrays): the `species` (the engine's `Species`, a tuple; of each the cells, offsets,
  momenta, weights, status and count), the `fields` of [`field_layout`](@ref)`(Val(N))` with
  guards, and at N = 2 and 3 the convolution fields of a PML (in `modifiers`) and in `aux` the
  window's counters `lost` and `fast` and a dopant's atoms, populations and electrons, and the witness bunch's particles. With the
  step index and the parameters they are a complete restart ([`snapshot`](@ref),
  [`restore!`](@ref)).
- The cache: the kinetic energy buffer `K` for the next observation (the kinetic energy of fixed
  chunks of particle slots, in order), a
  function of the evolved momenta, weights and status, and `fresh`, a host flag that says
  whether `K` is that of the evolved arrays as they are. A step leaves `K` current where its
  observer reads it at the next step ([`reads_kinetic`](@ref)) and stale otherwise;
  `refresh_caches!` rebuilds it, and [`observe!`](@ref) does so first for an observer that reads
  a stale `K`.
- Scratch, written before it is read within a call: the species' workspaces `ws` and extras (the
  old position the push stores), the field `ρ` (the charge for the initial field, then the scratch
  of the current filter and of the window's shift), `sharpened`, the copy of E and B that the
  particles read with a [`CompensatedGather`](@ref) (`nothing` without one; [`particle_fields`](@ref)),
  and at N = 2 and 3 in `aux` the spectral workspace
  and the potential `φ` of the initial solve and the refill's `flags`, and the PMLs' shift scratch.
- Configuration: the `numerics`, the `grid` (`PeriodicGrid{N}`), the time step `dt` (to time what
  the cell size is to space: the Courant check, the absorbers' tables, the antenna's half-cell
  delay, the window's shift count and the witness's injection step are made for it), the `setup`
  of each species (name, particles per cell, Philox stream, kind of momentum distribution), each
  species' charge and mass, and at N = 2 and 3 in `aux` the [`WindowFrame`](@ref) and of the
  [`IonizationFrame`](@ref) the lattice, the birth cadence and the capacity, and the
  [`WitnessFrame`](@ref) (each `nothing` where the problem has none). `aux`
  is empty at N = 1.
- `modifiers`: the tuple of [`FieldModifier`](@ref)s that the mesh solve walks
  ([`solve_fields!`](@ref)), in the order [`field_modifiers`](@ref) gives them: the placed
  absorber of an open axis (a PML's coefficient tables and convolution fields, or an absorbing
  layer's factors), the PML of a moving window's back edge, the antenna planes
  ([`AntennaPlanes`](@ref)) and the window's x edges. Each is held here and nowhere else in the
  state (`open_absorber`, `back_absorber` and `antenna_planes` find them). Empty for a periodic
  box without lasers, and at N = 1.
- `recorder`: the state's default observer, a [`HistoryRecorder`](@ref) for the problem's
  diagnostic `kmode` and `nsteps`. A step does not read it; `step!` hands it to
  [`observe!`](@ref) unless another observer is given.
"""
struct EMState{N,T,NU<:EMNumerics,G<:PeriodicGrid{N},SP<:Tuple,WS<:Tuple,F<:NamedTuple,GF,A,KB,R,SU<:Tuple,MD<:Tuple{Vararg{FieldModifier}},X<:NamedTuple}
    numerics::NU
    grid::G
    dt::T
    species::SP
    ws::WS
    fields::F
    sharpened::GF
    ρ::A
    K::KB
    recorder::R
    setup::SU
    modifiers::MD
    aux::X
    fresh::Base.RefValue{Bool}
end

"""
    open_absorber(state, d = 2)

The placed absorber of the state's open axis `d` (a [`LayerFactors`](@ref) or a
[`PMLFields`](@ref) of that axis), or `nothing` where the axis is not open.
"""
open_absorber(st::EMState) = open_absorber(st, Val(2))
open_absorber(st::EMState, d::Integer) = open_absorber(st, Val(d))
open_absorber(st::EMState, ::Val{d}) where {d} = pick_open_absorber(st.modifiers, Val(d))
"The placed absorbers of every open axis of a state, in the order of its tuple of modifiers (`()` for a periodic box)."
open_absorbers(st::EMState) = pick_modifiers(OpenAbsorber, st.modifiers)
"The placed PML of a moving window's back edge (a [`BackPMLFields`](@ref)), or `nothing`."
back_absorber(st::EMState) = pick_modifier(BackPMLFields, st.modifiers)
"The antenna planes of a state, one [`AntennaPlane`](@ref) per laser; `()` without lasers."
antenna_planes(st::EMState) = antenna_planes(pick_modifier(AntennaPlanes, st.modifiers))
antenna_planes(::Nothing) = ()

"""
    with_modifiers(state, modifiers::Tuple) -> EMState

`state` with another tuple of [`FieldModifier`](@ref)s, which its steps then walk, and everything
else the same arrays (no copy: the two states are one run, use one of them). How a modifier that
the state's constructor does not know joins a state, at the place in the tuple its order in the
solve asks for: `with_modifiers(state, (state.modifiers..., m))`. A state finds its open axis'
absorber, its back edge's PML and its antenna planes by their type (`open_absorber`,
`back_absorber`, `antenna_planes`: the evolved list, the particles' retirement and the checks of
the parameters go by them), so a tuple with two of one of them is an `ArgumentError`.
"""
function with_modifiers(st::EMState, modifiers::Tuple)
    check_modifiers(modifiers)
    return EMState(st.numerics, st.grid, st.dt, st.species, st.ws, st.fields, st.sharpened, st.ρ, st.K, st.recorder, st.setup, modifiers, st.aux,
                   st.fresh)
end

# At most one of each modifier that a state finds by its type (a host check of the tuple's types).
function check_modifiers(modifiers::Tuple)
    for (what, M) in (("absorber of the open axis 2 (an absorbing layer or a PML)", OpenAbsorberOf{2}),
                      ("absorber of the open axis 3 (an absorbing layer or a PML)", OpenAbsorberOf{3}), ("PML of the window's back edge", BackPMLFields),
                      ("AntennaPlanes (it holds every plane)", AntennaPlanes))
        n = count(m -> m isa M, modifiers)
        n <= 1 || throw(ArgumentError("a state has one $what, which it finds by its type; the tuple of modifiers has $n"))
    end
    return modifiers
end

Base.ndims(::EMState{N}) where {N} = N
Base.eltype(::EMState{N,T}) where {N,T} = T

"""
    EMState(problem, numerics; backend = CPU(), every = 1, record = RECORD_GROUPS)

Allocate the state of `problem` (an [`EMProblem`](@ref)) for `numerics`: the grid with
[`em_guard_width`](@ref) guards, one species per [`SpeciesDescription`](@ref) at capacity
`cells·ppc` with the extras `flux_extras(T, 1)` that `deposit_flux!` reads, the workspaces (which
share the integer sums of the `Reference()` flux deposition), the fields, and the default [`HistoryRecorder`](@ref) for `problem.kmode` and
`problem.nsteps` steps, recording every `every` steps the groups of `record`
([`RECORD_GROUPS`](@ref); `record = ()` records nothing). The particles are loaded by [`initialize!`](@ref). Throws an
`ArgumentError` naming the limit unless `problem.dt < courant_limit(numerics.solver, grid)`
([`check_courant`](@ref)): the solver is then stable and every particle moves less than one cell
per step, as `deposit_flux!` needs. The current is [`Esirkepov`](@ref)`()` or
[`NoCurrent`](@ref)`()`; an absorber is refused, since the 1D box has no transverse axis to open
and no moving window.
"""
function EMState(problem::EMProblem{1,T}, numerics::EMNumerics; backend = CPU(), every::Integer = 1, record = RECORD_GROUPS) where {T}
    numerics.current isa Union{Esirkepov,NoCurrent} ||
        throw(ArgumentError("a 1D state takes current = Esirkepov() or NoCurrent() in EMNumerics, got $(numerics.current)"))
    numerics.absorber === nothing || throw(ArgumentError("the 1D box is periodic: EMNumerics takes no absorber at N = 1"))
    numerics.back_absorber === nothing ||
        throw(ArgumentError("the 1D box is periodic: EMNumerics takes no back_absorber at N = 1 (it belongs to the moving window, which is 2D and 3D)"))
    n = problem.cells
    grid = PeriodicGrid(n, problem.length / n, em_guard_width(numerics.shape, numerics.solver))
    check_courant(numerics.solver, grid, problem.dt)
    species = map(problem.species) do d
        Species(backend, T, n * d.ppc; q = d.charge, m = d.mass, extras = flux_extras(T, 1))
    end
    flux = flux_sums(numerics, backend, T, grid)
    ws = map(s -> Workspace(s, grid; flux, append = sort_append(numerics, 0), bins = sort_bins(numerics, Val(1)), checks = checks_on(numerics)), species)
    recorder = HistoryRecorder(backend, T, grid, problem.length, problem.kmode, problem.nsteps; workgroupsize = numerics.workgroupsize, every,
                               record)
    check_gather(numerics.gather, numerics.shape, grid)
    fields = em_fields(backend, T, grid)
    nK = sum(s -> cld(capacity(s), KINETIC_CHUNK), species; init = 0)
    return EMState(numerics, grid, problem.dt, species, ws, fields, gather_scratch(numerics.gather, fields), field(backend, T, grid),
                   KernelAbstractions.zeros(backend, T, nK), recorder, map(species_setup, problem.species), (), NamedTuple(), Ref(false))
end

# The mode the depositions of `s` run in: `Fast()` on a type without atomics is `Reference()`.
deposit_mode(st::EMState, s) = effective_mode(st.numerics.mode, eltype(s))

# The integer sums of the `Reference()` current, one set for all species (`current!` adds them all
# into it at once), or `false` where no deposit of the state reads them.
flux_sums(numerics::EMNumerics, backend, ::Type{T}, grid) where {T} =
    numerics.current isa Esirkepov && effective_mode(numerics.mode, T) isa Reference && FluxSums(backend, T, grid)

# The `append` of a species' workspace: the most particles added behind its count between two
# sorts (`resort_by_cell!`'s tail), or `nothing` for the full sort of every step.
sort_append(numerics::EMNumerics, k::Integer) = numerics.resort ? Int(k) : nothing
# Whether the state's kernels carry the precondition flags (`EMNumerics`' `checks`, WP-100), and
# whether the step checks the sort from the last order against the full sort (`:step`).
checks_on(numerics::EMNumerics) = numerics.checks !== :off
resort_check(st::EMState) = st.numerics.checks === :step

# The bins of a species' sort (`EMNumerics(; node_bins)`): the first node of the particles' stencil
# with the numerics' shape and ρ's stagger, or the cell. A node bin is wrapped periodically, which
# moves a particle near the last node of an axis to the first bin; the window's x axis is not
# periodic (its edges are dropped, not folded), so there the axis is open (`NodeBins`' `open`):
# its bins run to the node past the last cell, and nothing wraps; so is the axis `mirror` of a
# mirror plane. `EMNumerics(; tile)` numbers them tile by tile.
function sort_bins(numerics::EMNumerics, ::Val{N}; window::Bool = false, mirror = nothing) where {N}
    bins = numerics.node_bins ? NodeBins(numerics.shape, ntuple(_ -> RHO_STAGGER, Val(N)); open = ntuple(d -> d == 1 && window || d === mirror, Val(N))) :
           CellBins()
    return numerics.tile == 0 ? bins : TiledBins(bins, numerics.tile)
end
# Whether the charge deposits of `s`, all outside the step, need it sorted.
sorts(st::EMState, s) = deposit_mode(st, s) isa Reference

# The steps between two sorts of the species that deposit (`EMNumerics(; sort_every)`), 0 for none:
# without a current nothing gains from the order. From 2 on the buffers fill between two sorts:
# a window's refills and a dopant's births go behind the slots in use without a sort first
# (`appends`), and the state allocates the slots for that (`refill_slots`, `electron_slots`).
sort_period(numerics::EMNumerics) = numerics.current isa Esirkepov ? numerics.sort_every : 0
appends(numerics::EMNumerics) = sort_period(numerics) >= 2
# A shift needs one column of slots after its own sort; without it the back column's slots are not
# free yet, nor are those of the shifts since the last sort, at most one per step.
refill_slots(numerics::EMNumerics, column::Integer) = appends(numerics) ? sort_period(numerics) * column : 0

# The uniform background fields of the problem, added to every entry (guards included, so they
# stay filled) of each component whose background is nonzero; a zero background leaves the
# component's bits as they are (−0.0 + 0.0 would be +0.0). The test is on host values.
function add_background!(f, E0, B0)
    for (a, v) in ((f.Ex, E0[1]), (f.Ey, E0[2]), (f.Ez, E0[3]), (f.Bx, B0[1]), (f.By, B0[2]), (f.Bz, B0[3]))
        iszero(v) || (a .+= v)
    end
    return f
end

"The values of `initialize!`'s `momenta_at`; anything else is an `ArgumentError` (a host keyword, not device data, §0.4)."
check_momenta_at(m::Symbol) = m in (:t0, :t_minus_half) ? m :
    throw(ArgumentError("momenta_at must be :t0 or :t_minus_half, got :$m"))

"""
    check_params(state, params) -> params

Whether `params` fit `state` (an `ArgumentError` naming the misfit otherwise): the same element
type, one [`SpeciesParams`](@ref) per species, and at N = 2 and 3 one laser per antenna plane, each
within half a cell of its plane's column (the column is fixed when the state is built), with a
moving window every pulse over before the window passes its plane, a witness's parameters exactly
when the state has a bunch, and a profile only with a window; and what an [`EMProblem`](@ref)
refuses of the same numbers: a thermal spread that is not isotropic and positive for a species
the state loads as Maxwell–Jüttner, and in a moving window a perturbation amplitude, background
fields, or, when the window starts later than t = 0, a drift or a thermal speed. `initialize!` and `step!` call it
first, so parameters that were made for another state stop the run instead of giving another
run silently. The checks are host comparisons of host scalars and of types (no device data,
§0.4 rule 2), a few per step; a compiler that traces the parameters would hoist them out of the
step, which is why they are one function.
"""
function check_params(st::EMState{N,T}, p::EMParams) where {N,T}
    eltype(p) === T ||
        throw(ArgumentError("the parameters have element type $(eltype(p)), the state $T: build the state from a problem of the parameters' element type"))
    length(p.species) == length(st.species) ||
        throw(ArgumentError("$(length(p.species)) species in the parameters, $(length(st.species)) in the state"))
    all(ps -> ps isa SpeciesParams{T,N}, p.species) ||
        throw(ArgumentError("the species' parameters must be SpeciesParams{$T,$N}, got $(map(typeof, p.species))"))
    foreach(check_species_params, p.species, st.setup)
    check_aux_params(st, p)
    return p
end

# A species the state loads as Maxwell–Jüttner takes one positive thermal speed (the loader reads
# the first component only), as `SpeciesDescription` requires.
function check_species_params(ps::SpeciesParams, setup)
    th = ps.thermal
    setup.momentum === :maxwell_juttner && !(th[1] == th[2] == th[3] && th[1] > 0) &&
        throw(ArgumentError("species $(setup.name): the state loads it as Maxwell–Jüttner, which takes the same nonzero thermal speed in every component, got $th"))
    return nothing
end

function check_aux_params(st::EMState, p::EMParams)
    antennas, window = antenna_planes(st), window_frame(st)
    length(p.lasers) == length(antennas) ||
        throw(ArgumentError("$(length(p.lasers)) lasers in the parameters, $(length(antennas)) antenna planes in the state$(ndims(st) == 1 ? " (laser antennas are implemented at N = 2 and 3 only)" : "")"))
    foreach((l, a) -> check_plane(a, l), p.lasers, antennas)
    window === nothing || check_window_antennas(window, back_absorber(st), map(Antenna, p.lasers, antennas))
    (p.witness === nothing) == (witness_frame(st) === nothing) ||
        throw(ArgumentError("the parameters $(p.witness === nothing ? "have no" : "have a") witness bunch, the state $(witness_frame(st) === nothing ? "has none" : "has one")"))
    check_ionization_params(ionization_frame(st), p.ionization)
    p.profile === nothing || window !== nothing ||
        throw(ArgumentError(PROFILE_NEEDS_WINDOW))
    window === nothing || check_window_params(window, p)
    check_mirror(mirror_axis(mirror_edges(st)), p.species, p.lasers)
    return nothing
end

"""
    check_setup(state, problem) -> problem

Whether `state` has the configuration of `problem` (an `ArgumentError` otherwise), what a state
takes from the problem it is built for besides the parameters: the cells and the cell sizes, the
time step, per species the name, the particles per cell, the Philox stream, the kind of momentum
distribution, the charge and the mass (as the state holds them, converted to its element type:
a description in another type than the problem's is the state's own problem), and at N = 2 and 3 which
boundaries are open or a window, the
window's start and the witness bunch's placement, charge and mass; and the diagnostic mode of
the state's own recorder, whose histories would otherwise be of another mode than the problem's. Called by
`initialize!(state, problem)`; the problem's parameters are checked by [`check_params`](@ref)
(the lasers' planes among them).
"""
function check_setup(st::EMState{N}, problem::EMProblem{M}) where {N,M}
    wrong(what) = throw(ArgumentError("the problem \"$(problem.name)\" does not have the configuration the state was built for ($what): build a new EMState for it"))
    N == M || wrong("N = $M against $N")
    st.recorder.kmode == problem.kmode ||
        throw(ArgumentError("the problem \"$(problem.name)\" has the diagnostic mode $(problem.kmode), the state's recorder $(st.recorder.kmode): the state's histories would be of another mode; observe with HistoryRecorder(problem, state), or build a new EMState"))
    ncells(st.grid) == problem.cells || wrong("cells $(problem.cells) against $(ncells(st.grid))")
    cellsize(st.grid) == problem.length ./ problem.cells || wrong("cell sizes $(problem.length ./ problem.cells) against $(cellsize(st.grid))")
    st.dt == problem.dt || wrong("dt $(problem.dt) against $(st.dt)")
    map(species_setup, problem.species) == st.setup ||
        wrong("the species' names, particles per cell, streams or momentum distributions $(map(species_setup, problem.species)) against $(st.setup)")
    all(map((s, d) -> s.q == oftype(s.q, d.charge) && s.m == oftype(s.m, d.mass), st.species, problem.species)) ||
        wrong("a species' charge or mass")
    check_aux_setup(st, problem, wrong)
    return problem
end

# What a problem's boundaries, window and witness bunch ask of a state: the absorber of an open
# axis, the window's frame and the bunch's placement (none of them at N = 1, where no problem has one).
function check_aux_setup(st::EMState, problem, wrong)
    window = window_frame(st)
    for d in 2:length(problem.boundaries)
        b = problem.boundaries[d]
        (b in (:open, :mirror)) == (open_absorber(st, d) !== nothing) && (b === :mirror) == (mirror_axis(mirror_edges(st)) === d) ||
            wrong("axis $d is $b")
    end
    (problem.window === nothing ? window === nothing : window !== nothing && window.window == problem.window) ||
        wrong("the moving window $(problem.window)")
    w = witness_frame(st)
    b = problem.witness
    (b === nothing) == (w === nothing) || wrong("the witness bunch")
    b === nothing || (witness_placement(b, st.grid, st.dt) == (w.kinj, w.c0, w.nc, w.ppc) && w.species.q == oftype(w.species.q, b.charge) && w.species.m == oftype(w.species.m, b.mass)) ||
        wrong("the witness bunch's injection step, lattice, charge or mass")
    fr = ionization_frame(st)
    d = problem.ionization
    (d === nothing) == (fr === nothing) || wrong("the ionization")
    d === nothing || (ionization_placement(d, st.grid, window) == (fr.c0, fr.nc, fr.ppc) && d.every == fr.every &&
                      electron_slots(d, st.numerics, capacity(fr.atoms)) == capacity(fr.electrons) && length(d.levels) == length(fr.atoms.extras) - 2) ||
        wrong("the ionization's lattice, birth cadence, capacity or number of levels")
    return nothing
end

"""
    initialize!(state, params; momenta_at = :t0, density_at = :particle) -> state
    initialize!(state, problem; momenta_at = :t0, density_at = :particle) -> state

The state at t = 0 from the parameters ([`EMParams`](@ref); or from a problem description, whose
`params(problem)` are taken after [`check_setup`](@ref)), one method for N = 1, 2 and 3: each
species loaded by the engine's quiet start (`load_quiet!`, weights
`density·(1 + amplitude·cos(k·x))/prod(ppc)` with the parameters' wave vector, so the parameters
enter through the weights, A3; momenta from the species' distribution,
[`momentum_distribution`](@ref), by Philox draws keyed by the parameters' seed and the species'
stream, [`load_species!`](@ref): a Maxwell–Jüttner or Gaussian-momentum draw writes `u = γv`
directly, a Gaussian-velocity draw is converted, and refused if a drawn speed reaches c,
`check_subluminal`; with a moving window the window's own load of its plasma columns); the witness
bunch's buffer empty and the window's counters zero; the fields zero, and with them the
convolution fields of a PML (they are field state: ψ of a field that starts at zero is zero, and a
state that ran before must not carry the last run's into this one); the initial field from the
deposited charge (`initial_field!`, below); the background fields `E0` and `B0` of the parameters
added where they are nonzero (so a run without them keeps the bits of the fields); then the
momenta at t = −Δt/2 (half-step centring, A2), and the kinetic energy there. Everything a run
evolves starts here, so a state that has run before is the same as a new one after it; the
recorder's histories are not touched (entry `k` is overwritten when step `k` is observed again).

The initial field is where the dimensions differ: at N = 1, Ex from the charge as Smilei
solves at t = 0, `cumsum_periodic!` of the deposited ρ, so that (Ex[j] − Ex[j−1])/Δx =
ρ[j] − mean(ρ) to roundoff, the mean being the immobile neutralizing background; at N = 2 and 3,
the components of the resolved axes (Ex and Ey, and Ez at N = 3) by the engine's periodic solve, `φ` from `inverse_laplacian_periodic!` of ρ and `E = G` from
`gradient_periodic!`, so that the backward-difference divergence of E is ρ − mean(ρ) to roundoff;
with a moving window the plasma starts neutral against its immobile background, so E⁰ = 0 and no
solve is made (the charge in the x-guards is dropped).

`momenta_at` says at which time the loaded momenta are taken:

- `:t0` (the default): the loaded momenta are `u⁰`, and `initialize!` moves them half a step
  back, `uⁿ⁻¹ᐟ²` from `u⁰` by the pusher with −Δt/2 in E⁰, B⁰;
- `:t_minus_half`: the loaded momenta are already `u⁻¹ᐟ²` and are kept as loaded, with no kick.
  This is the convention of Smilei and PIConGPU, which the cross-code runs use; the two
  starts differ by O(Δt·E⁰) in the momenta.

Positions, weights and fields are the same in both; anything else is an `ArgumentError`.

`density_at` says where the loader evaluates the density profile (`load_quiet!`): `:particle`
(the default) at each particle's position, `:cell_centre` at the centre of its cell, so the
loaded profile is piecewise constant per cell, as Smilei and PIConGPU sample it, which lowers a
cosine's amplitude by about sinc(kΔx/2) ≈ 1 − (kΔx)²/24 against the per-particle load (#226: a
constant 1.00017 in the field-energy ratio of the 1D two-stream case). Positions and the momenta
draws are the same in both; anything else is an `ArgumentError`, and so is `:cell_centre` with a
moving window, whose loads and refills evaluate the density at each particle only.
"""
function initialize!(st::EMState{N}, p::EMParams; momenta_at::Symbol = :t0, density_at::Symbol = :particle) where {N}
    check_momenta_at(momenta_at)
    ParticleMeshCore.check_density_at(density_at)
    window = window_frame(st)
    window === nothing || density_at === :particle ||
        throw(ArgumentError("density_at = :$density_at: the moving window's loads and refills evaluate the density at each particle (:particle) only"))
    check_params(st, p)
    (; numerics, grid) = st
    T = eltype(st.ρ)
    wgs = numerics.workgroupsize
    foreach(forget_order!, deposited_workspaces(st))     # a state that ran before: its sorts' orders are of other particles
    clear_preconditions!(st)                             # and its flags are of another run
    for (i, (s, ps, setup)) in enumerate(zip(st.species, p.species, st.setup))
        fill!(s.status, ParticleMeshCore.FREE)
        window === nothing || (load_window_species!(window, i, s, grid, wgs, window_load(setup, ps, p), setup.name); continue)
        load_species!(s, grid, ps, setup, p.seed; density_at, workgroupsize = wgs)
    end
    clear_witness!(witness_frame(st))
    initialize_ionization!(ionization_frame(st), grid, p.ionization, wgs)
    foreach(a -> fill!(a, zero(T)), st.fields)
    reset_convolution!(st)
    for (s, ws) in zip(st.species, st.ws)
        sorts(st, s) && sort_by_cell!(s, grid, ws; workgroupsize = wgs)
    end
    fill!(st.ρ, zero(T))
    for (s, ws) in zip(st.species, st.ws)
        deposit!(deposit_mode(st, s), st.ρ, s, numerics.shape, rho_stagger(Val(N)), grid, ws; workgroupsize = wgs)
    end
    fold_deposit!(st, st.ρ, gather_rho_stagger(Val(N)); workgroupsize = wgs)
    initial_field!(st)
    add_background!(st.fields, p.E0, p.B0)
    if momenta_at === :t0
        g = Int32(guards(grid))
        sharpen_gather!(st)
        pf = particle_fields(st)
        for s in st.species
            launcher(kick_kernel!, get_backend(s), wgs)(s, pf, numerics.pusher, read_shape(numerics), g,
                                                        -s.q / s.m * st.dt / 4; ndrange = capacity(s))
        end
    end
    kinetic!(st)
    return st
end

# The initial field from the deposited, folded charge in `st.ρ`. A dispatch on N that stays: the
# 1D sum and the 2D spectral solve give different bits for the same charge.
initial_field!(st::EMState{1}) = (cumsum_periodic!(st.fields.Ex, st.ρ, st.grid; workgroupsize = st.numerics.workgroupsize); st)

# From a problem: its parameters, with the profiles of 3D shaped lasers tabulated on the state's planes (`tabulate`).
initialize!(st::EMState, problem::EMProblem; kw...) = (check_setup(st, problem); initialize!(st, tabulate(st, params(problem)); kw...))

# The transverse components the engine's `deposit_flux!` takes as per-particle quantities, the
# currents along the axes that are not resolved: Jy and Jz at N = 1, Jz at N = 2, none at N = 3
# (the components along resolved axes are Esirkepov's). A dispatch on N that stays: it is the scheme's.
transverse_currents(::Val{1}) = (; quantity_y = CurrentY(), quantity_z = CurrentZ())
transverse_currents(::Val{2}) = (; quantity_z = CurrentZ())
transverse_currents(::Val{3}) = (;)

# The current of the step, by the numerics' choice: none, or the charge-conserving one. Without a
# current nothing in the step reads the particles' places.
current!(::NoCurrent, st::EMState) = st

# Zero Jx, Jy, Jz, add the species' current with one call of the engine's `deposit_flux!`
# (Esirkepov from the old and new positions along the resolved axes, `q·w·u/γ` along the others),
# fold the guards (with a moving window, the x-guards dropped first) and apply the numerics'
# binomial filter (through the scratch field ρ, which only initialize! and the window shift read
# otherwise).
function current!(::Esirkepov, st::EMState{N}) where {N}
    (; numerics, grid, fields) = st
    T = eltype(st.ρ)
    wgs = numerics.workgroupsize
    fill!(fields.Jx, zero(T))
    fill!(fields.Jy, zero(T))
    fill!(fields.Jz, zero(T))
    deposit_flux!(numerics.mode, fields.Jx, fields.Jy, fields.Jz, deposited_species(st), numerics.shape, rho_stagger(Val(N)), grid,
                  deposited_workspaces(st); dt = st.dt, transverse_currents(Val(N))..., workgroupsize = wgs)
    L = gather_layout(Val(N))
    fold_deposit!(st, fields.Jx, L.Jx; workgroupsize = wgs)
    fold_deposit!(st, fields.Jy, L.Jy; workgroupsize = wgs)
    fold_deposit!(st, fields.Jz, L.Jz; workgroupsize = wgs)
    filter_current!(numerics.filter, fields, grid, st.ρ; workgroupsize = wgs, edges = window_frame(st), mirror = mirror_edges(st))
    return st
end

# A deposited charge or current `a` of the state on `stagger` (one per axis): the window's x-guards dropped, the
# images of a mirror plane added, the guards of the periodic axes folded.
function fold_deposit!(st::EMState, a, stagger; workgroupsize = nothing)
    zero_x_edges!(window_frame(st), a; workgroupsize)
    fold_mirror_edges!(mirror_edges(st), a, st.grid, stagger; workgroupsize)
    fold_guards!(a, st.grid; workgroupsize)
    return a
end

# The sorts of step `k`, every `sort_period` steps from the first (`EMNumerics`' `sort_every`). The order
# is for the caches only: neither the push nor the current depends on it but for the roundoff of
# `Fast()`'s sums.
#
# `sort_species!` comes before the push, so that no old positions have to move with the particles
# (`lean`), and sorts by the place each particle is about to reach (`PushedPosition`): the current of
# this step, which gains the most from the order, then finds it as fresh as after a sort behind the push.
# `resort_species!` (`resort = true`) has to come behind the push: it starts from the order of the last
# sort, which holds for bins that particles are in, not for the ones they were about to reach.
#
# A `map` over the tuples, unrolled (a `foreach` over two tuples is a fold over their `zip`): Enzyme's
# reverse pass of the 3D step fails its type analysis on a `for` loop over them (#384; WP-084, WP-086).
sorts_at(st::EMState, k::Integer) = (every = sort_period(st.numerics); every > 0 && (k - 1) % every == 0)
function sort_species!(st::EMState, k::Integer)
    sorts_at(st, k) && !st.numerics.resort || return st
    (; grid) = st
    position = PushedPosition(map(h -> st.dt / h, grid.dx), Int32.(grid.n))
    map(deposited_species(st), deposited_workspaces(st)) do s, ws
        sort_by_cell!(s, grid, ws; workgroupsize = st.numerics.workgroupsize, position, lean = true)
        return nothing
    end
    return st
end
function resort_species!(st::EMState, k::Integer)
    sorts_at(st, k) && st.numerics.resort || return st
    map(deposited_species(st), deposited_workspaces(st)) do s, ws
        resort_by_cell!(s, st.grid, ws; workgroupsize = st.numerics.workgroupsize, check = resort_check(st))
        return nothing
    end
    return st
end

"""
    step!(state, params, k; observer = state.recorder) -> state

Step `k` (from t = (k−1)Δt to kΔt, Δt the state's), a function of the state and the parameters
([`EMParams`](@ref)) with every buffer in the state and no host-side branch on device data
(§0.4). One method for N = 1, 2 and 3, the 1D case being the case of one resolved axis; what a
problem does not have (a witness bunch, a dopant, a moving window, an open axis, field modifiers: none of
them at N = 1) is `nothing` or empty and costs nothing. First the `observer` sees the state at
the start of the step ([`observe!`](@ref): Eⁿ, Bⁿ and the kinetic energy at n − 1/2 that the
previous step left in `K`; `nothing` observes nothing); then the module's step order:

1. a witness bunch (WP-047, WP-093, [`WitnessBunch`](@ref)) is injected at the start of its step with the
   parameters' momentum and weights; from then on it is pushed with the species and moved and
   retired at the edges as they are, and deposits nothing; a dopant (WP-059,
   [`FieldIonization`](@ref)) is ionized by the rates of the parameters' levels in Eⁿ at its
   atoms, and at a birth step releases its electrons, which from then on are pushed, deposited,
   retired and shifted as a species of the problem is. Before the births, at the steps the sort period
   names (`EMNumerics(; sort_every)`), the particles are sorted by the cell that this step's push is about
   to bring them to (with `resort = true` after item 3, by the cell they are in);
2. per species: store the old position as extras, push the momentum in Eⁿ, Bⁿ gathered at xⁿ on
   each component's stagger (the pusher of the numerics; with a [`CompensatedGather`](@ref) from
   the sharpened copy, which the step writes before the ionization, whose rates and births read it
   too) and move the particle along every
   resolved axis, xⁿ⁺¹ = xⁿ + Δt·u/γ;
3. with a moving window (WP-028), retire the particles that crossed an x edge, before the
   current (their current would land at the opposite edge); with a mirror plane (WP-125, [`MirrorEdges`](@ref))
   replace those that went through it by their images, and retire those that left through the face
   across from it;
4. the current of the numerics' choice. [`Esirkepov`](@ref)`()`: zero Jx, Jy, Jz and add the species' current with one call of the engine's `deposit_flux!` (charge-conserving along the resolved axes,
   `q·w·u/γ` along the others: Jy and Jz at N = 1, Jz at N = 2, none at N = 3), fold the guards, then apply the
   numerics' [`BinomialFilter`](@ref) (nothing with zero passes; the scratch is `ρ`).
   `NoCurrent()`: J stays as it is, apart from a PML's layer rows (item 6);
5. with an open axis 2 (WP-027), retire the particles that crossed the box edge, after the current
   of their last move is deposited;
6. the mesh solve of the numerics, [`solve_fields!`](@ref) (Yee: B half step, E full step with J,
   B half step), which walks the state's field modifiers around the sub-steps
   ([`field_modifiers`](@ref): an open axis' absorbing layer or PML, the PML of a window's back
   edge, the antennas, each the parameters' laser on the state's plane, a mirror plane's guards and the window's x edges;
   a PML leaves on its layer rows of J the stretched current its E step took, WP-105);
7. with a moving window, the shift by the cells it moved in this step ([`window_shifts`](@ref)):
   E, B and the particles one column back, the back column dropped, the fresh plasma of the
   injection column loaded with the parameters' densities, profile, drifts, thermal speeds and
   seed;
8. the kinetic energy at n + 1/2 of the particles the step leaves, into the cache `K`, where the
   observer reads it at the start of step `k + 1` ([`reads_kinetic`](@ref): the default recorder
   does at every step, and so does `nothing` or a function; a recorder that records every
   `every` steps or without `:kinetic` only where it records it, one with `record = ()` never). Where it does not, the step leaves `K` as it
   was and marks it stale (`state.fresh`): an observer that reads the kinetic energy of a state
   with a stale cache, because the observer or the step index changed between two steps,
   gets it recomputed first ([`observe!`](@ref)), and a reader of `state.K` itself calls
   [`refresh_caches!`](@ref).

With `Esirkepov()` and no filter passes, Gauss's law then holds to roundoff after every step, from
continuity (T-212, T-360), off the antenna columns with lasers (T-406), and off the layer rows
with an open boundary (T-451); with passes its filtered form does (T-441). Parameters that do
not fit the state are refused first ([`check_params`](@ref): a laser off its plane, a pulse the
window would pass while it emits, another element type; at N = 1 a step reads no parameter, there
being no source and no refill, but the check is the same); the default observer, the state's
[`HistoryRecorder`](@ref), refuses a `k` outside the steps it was allocated for with an
`ArgumentError`. The step reads and writes the state's evolved arrays ([`evolved`](@ref)) and
nothing else that outlives it but the cache `K` (whose bits do not enter the evolved arrays: a
run's fields and particles are the same under every observer), and `k` enters only through the source's time,
the window's position, the witness bunch's injection step and the sort period: no step is special, so a run
continues from any step of a saved state ([`restore!`](@ref)).

The kernels that already read what a precondition of the engine or the module concerns flag it
when it breaks (WP-100: a move of more than one cell, a value that is not finite in the Reference current, a broken precondition of the sort from the last order, a dopant level past its rate
maximum), at no measurable cost and with no change of bits; with the numerics' `checks = :step` the
step reads the flags at its end (a device sync) and throws a `PreconditionError`
([`check_preconditions`](@ref)), with `:run` (the default) [`run!`](@ref) reads them once after its
loop, and with `:off` the kernels carry no flags.

Under Enzyme the time step is a constant: the engine's rules take `dt` as a constant keyword
(`EnzymeRules.inactive_kwarg`), so a derivative with respect to the state's `dt` comes back as
exactly zero, not as a partial gradient that looks right (#535). `dt` is configuration, not a
parameter (A3); differentiate with respect to a parameter of [`EMParams`](@ref).

One piece of the step is per N by dispatch: in `initialize!` the initial field (at N = 1 the
periodic prefix sum `cumsum_periodic!`, above it the spectral solve). Besides it N enters through
the engine's conventions only: a bare stagger in its N = 1 depositions (`rho_stagger`), and which
components of the current are per-particle quantities (`transverse_currents`).
"""
function step!(st::EMState, p::EMParams, k::Integer; observer = st.recorder)
    check_params(st, p)
    (; numerics, grid, fields, dt) = st
    wgs = numerics.workgroupsize
    n = Int32.(grid.n)
    g = Int32(guards(grid))
    dt_dx = map(h -> dt / h, grid.dx)
    window = window_frame(st)
    observe!(observer, st, k)
    st.fresh[] = false                     # from here on the particles change: `K` is of the step's start
    inject_witness!(witness_frame(st), p.witness, grid, k, wgs)
    sharpen_gather!(st)
    sort_species!(st, k)
    ionize!(ionization_frame(st), st, p, k)
    pf = particle_fields(st)
    for s in (deposited_species(st)..., witness_species(st)...)
        launcher(push_kernel!, get_backend(s), wgs)(s, pf, numerics.pusher, read_shape(numerics), g, s.q / s.m * dt / 2, dt_dx, n;
                                                    ndrange = capacity(s))
    end
    retire_x!(window, st)
    mirror_particles!(mirror_edges(st), st)
    resort_species!(st, k)
    current!(numerics.current, st)
    retire_open!(open_absorbers(st), st)
    solve_fields!(numerics.solver, fields, grid, dt, st.modifiers, p, k; workgroupsize = wgs)
    advance_window!(window, st, p, k)
    # after the window's shift, which moves, retires and refills particles: once per step, and
    # only where the observer reads it at the next step (the mesh solve reads no particle)
    reads_kinetic(observer, k + 1) && kinetic!(st)
    st.numerics.checks === :step && check_preconditions(st; step = k)
    return st
end

"""
    run!(state, params, nsteps; first = 1, observer = state.recorder)

The plain loop: `step!` with `observer` for `k = first:first+nsteps-1`. Call
[`initialize!`](@ref) once before, or [`restore!`](@ref) a snapshot and continue with
`first = snapshot.k + 1`. With the numerics' `checks = :run` (the default) it then reads the
state's precondition flags once and throws a `PreconditionError` naming what broke
([`check_preconditions`](@ref)); with `:step` the step has read them already.
"""
function run!(st::EMState, p::EMParams, nsteps::Integer; first::Integer = 1, observer = st.recorder)
    for k in first:(first + nsteps - 1)
        step!(st, p, k; observer)
    end
    st.numerics.checks === :run && check_preconditions(st)
    return st
end
