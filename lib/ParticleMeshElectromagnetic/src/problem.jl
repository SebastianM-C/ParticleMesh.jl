# The problem description (A10): what is simulated, in A1 units, with no kernel, solver or pusher
# named. The numerics are chosen separately, by type, in EMNumerics.

"""
    CosineProfile()

The density profile `n(x, p) = p[1]·(1 + p[2]·cos(p[3]·x))`: background density (n_c), relative
perturbation amplitude and wavenumber (ω₀/c); at N = 2, for a position `x::NTuple{2}`,
`n(x, p) = p[1]·(1 + p[2]·cos(p[3]·x[1] + p[4]·x[2]))` with the wave vector `(p[3], p[4])`, and at
N = 3 likewise with `p[5]·x[3]` added and the wave vector `(p[3], p[4], p[5])`. An isbits
callable for the engine's loader, so the parameters enter through the weights (A3).
"""
struct CosineProfile end
@inline (::CosineProfile)(x, p) = p[1] * (1 + p[2] * cos(p[3] * x))
@inline (::CosineProfile)(x::NTuple{2}, p) = p[1] * (1 + p[2] * cos(p[3] * x[1] + p[4] * x[2]))
@inline (::CosineProfile)(x::NTuple{3}, p) = p[1] * (1 + p[2] * cos(p[3] * x[1] + p[4] * x[2] + p[5] * x[3]))

"""
    SpeciesDescription{T}

One mobile species of the problem, in A1 units: `charge` (e), `mass` (mₑ), `density` (n_c),
`amplitude` and `mode` of the cosine perturbation, `ppc` particles per cell (quiet start), the
drift velocity `drift` (β, in c) and the thermal speeds `thermal` per component (v_th = √(T/m),
in c), the Philox `stream` of its momentum draws, and `momentum`, the distribution they are
drawn from (WP-033, [`momentum_distribution`](@ref)):

- `:maxwell_juttner`: Maxwell–Jüttner at θ = T/(mc²) = v_th², drifting with β = `drift`; it needs
  an isotropic, nonzero `thermal`;
- `:gaussian_momentum`: `u = Γβ + thermal·z` per component, Γ = 1/√(1 − β²), `z` standard normal;
- `:gaussian_velocity`: `v = drift + thermal·z` per component, converted to `u = γv` after loading
  (a load in which a drawn speed reaches c is refused, [`check_subluminal`](@ref)).

The keyword `momentum = :default` (of the 10-argument constructor) picks `:maxwell_juttner` for an
isotropic nonzero spread, `:gaussian_momentum` for any other nonzero spread, and
`:gaussian_velocity` for a cold species, where all three load `u = Γβ` and that one keeps the
bits of the cold loads; the first two always give a finite γ. Anything else, or
`:maxwell_juttner` with a spread that is not isotropic and nonzero, is an `ArgumentError`. At N = 1 `mode` and `ppc` are integers and
n(x) = density·(1 + amplitude·cos(2π·mode·x/L)); at N = 2 both are `NTuple{2,Int}`, one integer
per axis, and n(x, y) = density·(1 + amplitude·cos(2π(mode₁·x/L₁ + mode₂·y/L₂))) on a lattice of
`ppc₁ × ppc₂` particles per cell; at N = 3 both are `NTuple{3,Int}`, with the third axis' term
`mode₃·z/L₃` added and `ppc₁ × ppc₂ × ppc₃` particles per cell. A species of zero density is a set of test particles: zero
weight, so it carries no charge and no current.
"""
struct SpeciesDescription{T,M}
    name::Symbol
    charge::T
    mass::T
    density::T
    amplitude::T
    mode::M
    ppc::M
    drift::NTuple{3,T}
    thermal::NTuple{3,T}
    stream::Int
    momentum::Symbol
end

const MOMENTUM_DISTRIBUTIONS = (:maxwell_juttner, :gaussian_momentum, :gaussian_velocity)

function SpeciesDescription{T}(name, charge, mass, density, amplitude, mode::M, ppc::M, drift, thermal, stream;
                               momentum::Symbol = :default) where {T,M}
    th = T.(Tuple(thermal))
    isotropic = th[1] == th[2] == th[3] && th[1] > 0
    cold = all(iszero, th)
    m = momentum === :default ? (cold ? :gaussian_velocity : isotropic ? :maxwell_juttner : :gaussian_momentum) : momentum
    m in MOMENTUM_DISTRIBUTIONS ||
        throw(ArgumentError("species $name: momentum = :$momentum, one of :default, :maxwell_juttner, :gaussian_momentum and :gaussian_velocity"))
    m === :maxwell_juttner && !isotropic &&
        throw(ArgumentError("species $name: a Maxwell–Jüttner load is isotropic and hot, so its thermal spread must be the same nonzero speed in every component, got $thermal"))
    return SpeciesDescription{T,M}(name, charge, mass, density, amplitude, mode, ppc, drift, th, stream, m)
end

"""
    momentum_distribution(d::SpeciesDescription{T}) -> GaussianVelocity, GaussianMomentum or MaxwellJuttner
    momentum_distribution(momentum::Symbol, name, drift, thermal)

The engine's distribution object (`load_quiet!`'s `dist`) of a species' `momentum`:
`MaxwellJuttner(thermal[1]², drift)`, `GaussianMomentum(Γ·drift, thermal)` or
`GaussianVelocity(drift, thermal)`. For the two momentum draws a drift of |β| ≥ 1 (or NaN) or a
thermal speed that is not finite is an `ArgumentError` (the velocity draw leaves both to
[`check_subluminal`](@ref)). The second form takes the kind and the numbers apart, as a state
(the kind) and its parameters (`drift`, `thermal`, [`SpeciesParams`](@ref)) hold them.
"""
momentum_distribution(d::SpeciesDescription) = momentum_distribution(d.momentum, d.name, d.drift, d.thermal)
function momentum_distribution(momentum::Symbol, name, drift::NTuple{3,T}, thermal::NTuple{3,T}) where {T}
    momentum === :gaussian_velocity && return GaussianVelocity(drift, thermal)
    all(isfinite, thermal) || throw(ArgumentError("species $name: the thermal speeds $thermal must be finite"))
    b2 = drift[1]^2 + drift[2]^2 + drift[3]^2
    b2 < 1 || throw(ArgumentError("species $name: the drift speed $(sqrt(b2)) must be below c"))
    momentum === :maxwell_juttner && return MaxwellJuttner{T}(thermal[1]^2, drift)
    Γ = one(T) / sqrt(one(T) - b2)
    return GaussianMomentum(map(b -> Γ * b, drift), thermal)
end

const PROFILE_NEEDS_WINDOW = "a density profile needs the window's edges along axis 1 (a ramp does not close across a periodic seam, and the plasma starts neutral against the profile's own background): for a box that does not move, take boundaries with :window on axis 1 and window = MovingWindow(; start = Inf)"

"""
    EMProblem{N,T}

The problem description of a periodic electromagnetic run in `N = 1`, `N = 2` or `N = 3`
dimensions, in A1 units (time 1/ω₀, length c/ω₀, density n_c, velocity c, fields mₑcω₀/e): the
box `length` and number of `cells` (a number at N = 1, one per axis at N = 2 and 3), the time step `dt` and the
number of steps `nsteps`, the mobile `species` (a tuple of [`SpeciesDescription`](@ref);
immobile species of uniform density are the neutralizing background and carry no particles,
A2), the `seed` of the velocity draws, the diagnostic `kmode`, the uniform background fields
`E0` and `B0` (three components each, zero by default), which [`initialize!`](@ref) adds to the
fields at t = 0 (a magnetized plasma, or the prescribed fields of test particles; they are
not differentiable parameters, A3: the addition tests them for zero on the host), and the
`lasers`, a tuple of [`GaussianLaser`](@ref) or [`ShapedLaser`](@ref) descriptions launched by antenna planes during
the steps (empty by default; their parameters may be differentiable, A3; at N = 3 Gaussian lasers
with a `center` of two coordinates, WP-073), and the
`boundaries`, one `Symbol` per axis: `:periodic` (the default on every axis), or `:open` on axis 2
at N = 2 and on axis 2, axis 3 or both at N = 3, an open transverse boundary (WP-027, WP-072), where
fields leave through the numerics' [`AbsorbingLayer`](@ref) or [`PML`](@ref) (the same on every
open axis) and particles that cross the box edge are retired, or `:mirror` on one of these axes, half
a box that is symmetric about its lower face (WP-125, [`MirrorEdges`](@ref)): the box's coordinate 0 is the
mirror plane, on which the lasers are centered and in which they are polarized
([`mirror_asymmetry`](@ref)), and its upper face is open, or `:window` on
axis 1 at N = 2 and 3 with a [`MovingWindow`](@ref) as `window` (WP-028, WP-074): the box moves at c along
axis 1, its x edges are not periodic, and the plasma, of the longitudinal `profile` (a
[`DensityRamp`](@ref) or a [`TabulatedProfile`](@ref), or `nothing` for a uniform one), starts neutral against an immobile
background of its own profile (so every species' `amplitude` is zero and `E0`, `B0` are zero) and
is refilled behind the front, every species with `momentum = :gaussian_velocity` (the window's
loads draw in velocity); a window that starts later than t = 0 takes only cold species at
rest (before it moves, its front is a fixed edge that a moving plasma reaches); a laser's antenna plane stays at its place in the lab frame and must have
finished its pulse before the window passes it (checked by the state). At N = 2 and 3 a `witness`, a
[`WitnessBunch`](@ref) of the problem's N (WP-047, WP-093), adds test particles injected during the run whose mean energy
gain is the optimization objective; they change nothing else in the run. At N = 2 and 3 an
`ionization`, a [`FieldIonization`](@ref) (WP-059, WP-075), adds a dopant on a fixed lattice that
the fields ionize without random numbers, its electrons born by weight into a species of their
own. At N = 3 axis 1 is periodic or the window and the transverse axes are periodic or open
(WP-072, WP-074), with Gaussian lasers (WP-073) and shaped lasers of a Zernike pupil (WP-085), each with either field solver (WP-079, WP-093). At N = 1
`kmode` is the diagnostic wavenumber (ω₀/c); at N = 2 and 3 it is an integer mode per axis, the wave
vector `k_d = 2π·kmode[d]/length[d]`, nonzero. It names no kernel: the same description runs with
any [`EMNumerics`](@ref).

    EMProblem(name, length, cells, dt, nsteps, species, seed, kmode; E0 = zeros, B0 = zeros, lasers = (), boundaries = periodic,
              window = nothing, profile = nothing, witness = nothing, ionization = nothing)

checks that every species has the problem's dimension (an integer `mode` and `ppc` at N = 1, two
of each at N = 2, three at N = 3), that the cells and the particles per cell are positive, at
N = 2 and 3 that `kmode` is not the zero mode, that the lasers fit the dimension (a `center` of one
coordinate at N = 2, of two at N = 3, no laser at N = 1), and that the
boundaries are `:periodic`, `:open` or `:mirror`, one per axis, with axis 1 periodic, or `:window` on axis 1
together with a `window` and the conditions above at N = 2 and 3, and that an `ionization`'s
lattice has N entries in `ppc` and the `rows` of its N (an `ArgumentError` otherwise).
"""
struct EMProblem{N,T,S<:Tuple,L,C,K,LZ<:Tuple,BD,W,PR,WB,IZ}
    name::String
    length::L
    cells::C
    dt::T
    nsteps::Int
    species::S
    seed::Int
    kmode::K
    E0::NTuple{3,T}
    B0::NTuple{3,T}
    lasers::LZ
    boundaries::BD
    window::W
    profile::PR
    witness::WB
    ionization::IZ
end

function EMProblem(name, box, cells, dt::T, nsteps::Integer, species::Tuple, seed::Integer, kmode;
                   E0 = ntuple(_ -> zero(T), 3), B0 = ntuple(_ -> zero(T), 3), lasers::Tuple = (),
                   boundaries = nothing, window = nothing, profile = nothing, witness = nothing, ionization = nothing) where {T}
    N = cells isa Integer ? 1 : length(cells)
    N in (1, 2, 3) || throw(ArgumentError("cells = $cells: N = 1 (an integer), N = 2 or N = 3 (two or three integers) are implemented"))
    M = N == 1 ? Int : NTuple{N,Int}
    if N == 1
        box isa Number || throw(ArgumentError("a 1D problem takes one box length, got $box"))
        kmode isa Number || throw(ArgumentError("a 1D problem takes the diagnostic wavenumber as a number, got $kmode"))
    else
        box isa NTuple{N} || throw(ArgumentError("a $(N)D problem takes $N box lengths, got $box"))
        kmode isa NTuple{N,Int} || throw(ArgumentError("a $(N)D problem takes the diagnostic mode as $N integers, got $kmode"))
        all(iszero, kmode) && throw(ArgumentError("the diagnostic mode must not be $kmode"))
    end
    all(>(0), cells) || throw(ArgumentError("cells = $cells must be positive"))
    for d in species
        d.mode isa M && d.ppc isa M ||
            throw(ArgumentError("species $(d.name): mode $(d.mode) and ppc $(d.ppc) must be $(N == 1 ? "integers" : "$N integers each") for N = $N"))
        all(>(0), d.ppc) || throw(ArgumentError("species $(d.name): ppc = $(d.ppc) must be positive"))
    end
    isempty(lasers) || N >= 2 || throw(ArgumentError("laser antennas are implemented at N = 2 and 3 only"))
    all(is_laser, lasers) || throw(ArgumentError("lasers must be GaussianLaser or ShapedLaser descriptions, got $(map(typeof, lasers))"))
    for l in lasers
        transverse_axes(l) == N - 1 ||
            throw(ArgumentError("a laser at N = $N takes a center of $(N - 1) coordinate$(N == 3 ? "s (y, z)" : " (y)"), got center = $(l.center)"))
    end
    boundaries isa Union{Symbol,AbstractString} &&
        throw(ArgumentError("boundaries = $(repr(boundaries)): one of :periodic, :open and :window per axis, a tuple of $N"))
    bd = boundaries === nothing ? ntuple(_ -> :periodic, N) : Tuple(Symbol.(boundaries))
    length(bd) == N && all(in((:periodic, :open, :window, :mirror)), bd) ||
        throw(ArgumentError("boundaries = $boundaries: one of :periodic, :open, :window and :mirror per axis, $N of them"))
    first(bd) in (:periodic, :window) && all(b -> b in (:periodic, :open, :mirror), bd[2:end]) ||
        throw(ArgumentError("boundaries = $bd: axis 1 is :periodic or :window (the moving window), the transverse axes :periodic, :open (an open transverse boundary) or :mirror (a mirror plane at the lower face, the upper one open)"))
    moving = first(bd) === :window
    moving && N == 1 && throw(ArgumentError("the moving window is implemented at N = 2 and 3 only"))
    moving == (window !== nothing) ||
        throw(ArgumentError("boundaries = $bd with window = $window: a :window axis 1 and a MovingWindow come together"))
    window === nothing || window isa MovingWindow || throw(ArgumentError("window must be a MovingWindow, got $window"))
    profile === nothing || profile isa LongitudinalProfile ||
        throw(ArgumentError("profile must be a DensityRamp or a TabulatedProfile, got $profile"))
    profile !== nothing && !moving && throw(ArgumentError(PROFILE_NEEDS_WINDOW))
    if moving
        for d in species
            iszero(d.amplitude) ||
                throw(ArgumentError("species $(d.name): a moving-window plasma starts neutral against its immobile background, so its amplitude must be zero, got $(d.amplitude)"))
            d.momentum === :gaussian_velocity ||
                throw(ArgumentError("species $(d.name): the moving window loads and refills with the Gaussian velocity draw only, got momentum = :$(d.momentum); pass momentum = :gaussian_velocity (a thermal spread in momentum in the window is #350)"))
        end
        all(iszero, E0) && all(iszero, B0) ||
            throw(ArgumentError("a moving-window problem takes no background fields (the outside of the window is field-free)"))
        if window isa MovingWindow && window.start > 0
            for d in species
                all(iszero, d.drift) && all(iszero, d.thermal) ||
                    throw(ArgumentError("species $(d.name): before a moving window starts (start = $(window.start)) its front is a fixed edge, and a plasma with a drift or a thermal speed reaches it and leaves a residual of Gauss's law that the shifts carry into the box; start the window at 0 or load the species cold, got drift $(d.drift) and thermal $(d.thermal)"))
            end
        end
    end
    witness === nothing || witness isa WitnessBunch || throw(ArgumentError("witness must be a WitnessBunch, got $witness"))
    check_mirror_problem(bd, species, lasers, witness)
    witness === nothing || N >= 2 || throw(ArgumentError("a witness bunch is implemented at N = 2 and 3 only"))
    witness === nothing || witness isa WitnessBunch{<:Any,N} ||
        throw(ArgumentError("the witness bunch of a problem at N = $N needs a region, ppc and center of $N axes, got $(length(witness.region))"))
    wb = witness === nothing ? nothing : witness_as(T, witness)
    ionization === nothing || ionization isa FieldIonization || throw(ArgumentError("ionization must be a FieldIonization, got $ionization"))
    iz = ionization === nothing ? nothing : ionization_as(T, ionization, Val(N))
    L = N == 1 ? T(box) : T.(box)
    c = N == 1 ? Int(cells) : Int.(Tuple(cells))
    k = N == 1 ? T(kmode) : kmode
    win = window === nothing ? nothing : MovingWindow(T(window.start))
    return EMProblem{N,T,typeof(species),typeof(L),typeof(c),typeof(k),typeof(lasers),typeof(bd),typeof(win),typeof(profile),typeof(wb),
                     typeof(iz)}(
        String(name), L, c, dt, Int(nsteps), species, Int(seed), k, T.(Tuple(E0)), T.(Tuple(B0)), lasers, bd, win, profile, wb, iz)
end

Base.eltype(::EMProblem{N,T}) where {N,T} = T
Base.ndims(::EMProblem{N}) where {N} = N

"""
    Esirkepov()

The charge-conserving current of an [`EMNumerics`](@ref), the default at N = 1, 2 and 3: the
engine's `deposit_flux!` from each particle's position before and after the move (Esirkepov's
decomposition for the components along the resolved axes, all three at N = 3; at N = 1
`q·w·u_{y,z}/γ` for Jy and Jz, at N = 2 `q·w·u_z/γ` for Jz), so that with ρ deposited by the
same shape the discrete continuity equation, and with it Gauss's law, holds to roundoff after
every step (T-212, T-360, T-950).
"""
struct Esirkepov end

"""
    NoCurrent()

The current choice of an [`EMNumerics`](@ref) that deposits no current: the step pushes the
particles through the fields and solves Maxwell's equations with J = 0. For prescribed-field
runs and test particles, at every N. A J set by hand is kept from step to step, except on a PML's
layer rows, where each step writes back the stretched current it took (WP-105): a prescribed
current there is convolved again every step and decays, instead of acting as a fixed source.
"""
struct NoCurrent end

"The settings of `EMNumerics`' `checks`."
const CHECK_MODES = (:run, :step, :off)

"""
    EMNumerics(; shape = Quadratic, mode = Reference(), pusher = Boris(), solver = Yee(), workgroupsize = nothing,
               current = Esirkepov(), filter = BinomialFilter(0), absorber = nothing, back_absorber = nothing, headroom = 1/4,
               resort = false, node_bins = true, gather = nothing, checks = :run, sort_every = 4, tile = 0)

The numerical implementation, chosen by type (A10): the shape order, the deposition mode
(`Reference()`, integer sums, bitwise deterministic, or `Fast()`, atomics on the numbers), the pusher, the mesh
solver, the current and its filter. `workgroupsize` is passed to every engine launch (it selects
the launch shape only). A fixed size has to fit every kernel of the step: the largest work-group
a kernel accepts depends on the backend, the kernel and the element type (on the CPU (PoCL)
backend the 2D flux deposition with `Dual{Float32,3}` and the quadratic shape takes at most 983
work-items, as PoCL reported it, #297), and a launch it does not fit stops the step with an
`ArgumentError` that names the size and the kernel; `nothing` fits every kernel. `current` is [`Esirkepov`](@ref)`()`, the charge-conserving current, or
[`NoCurrent`](@ref)`()` (prescribed fields), at N = 1, 2 and 3; a state refuses any other. `filter` is the [`BinomialFilter`](@ref) the step applies to the folded current
before the mesh solve, with no passes by default. `absorber` realizes an open boundary of the
problem: an [`AbsorbingLayer`](@ref) or a [`PML`](@ref) when a transverse axis of the problem is `:open`, a
`PML` when one is `:mirror` (at N = 2
axis 2, at N = 3 axis 2, 3 or both, each open axis getting its own placed layer; required then,
refused otherwise), `nothing` for a periodic box; with filter passes the absorber has at least
the guard width plus the passes of cells ([`check_filter_fits`](@ref)). `back_absorber` is a [`PML`](@ref) on
the moving window's back edge (WP-034: its first `cells` columns, the profile graded towards the
back), or `nothing`, the window's field-free outside alone; a state refuses it without a
window, and refuses a laser antenna that the layer reaches before its pulse is over. `headroom` sizes the particle buffers of
a moving-window state, `(1 + headroom)·prod(cells)·prod(ppc)` slots per species, for particles
that stay in the window longer than the plasma at rest (a refill that finds no free slot is
counted, [`window_lost`](@ref)); other states ignore it. `resort`, which needs `sort_every = 1`,
sorts the particles of a step from their order of the last sort (the engine's `resort_by_cell!`, WP-041),
with the particles a window refill or a birth added since merged in; `false` sorts every key
anew (`sort_by_cell!`). The `Reference()` fields and particles are the same bits, the particles in other slots. The default is `false`: on the CPU the full sort
of the keys is as fast (WP-041's step timings), and on an RTX 5090 the sort from the last order
is about 10 % faster in Float32 at 0.9 and 3.8 million particles but 10 to 20 % slower in Float64
and duals at 3.8 million (`git show 1333cd0:scripts/sort/gather_bench.jl`). `node_bins` groups the
particles of the sort by
the first node of their stencil with the shape and ρ's stagger (the engine's `NodeBins`, WP-041)
instead of by cell: at order 2 the `Reference()` charge deposits (the initial charge, the
diagnostics) then walk 3 bins per axis where they walk 4 cells. On the
window's x axis, which is not periodic, the bins are not wrapped and run to the node past the last
cell (`NodeBins`' `open`). The ionization's atoms keep cells.
`gather` is what the particles read: `nothing`, the grid's E and B, or a [`CompensatedGather`](@ref),
a copy sharpened along axis 1 that undoes the shape's mean loss of field at a wavenumber, the
laser's by default (WP-067), or a [`GalerkinGather`](@ref), each component read one order lower
along its staggered axes, the transpose of the current deposition, optionally with a compensation
(WP-070); the mesh solve, the current and the diagnostics read the grid's.
`checks` is when the state's precondition flags are read (WP-100, [`check_preconditions`](@ref)):
kernels that already read the data flag a broken precondition of the engine or the module (a value
that is not finite in the `Reference()` current, a particle more than one cell from its old cell, a broken `resort`
precondition, a dopant level past its rate maximum while still bound), and the host reads the
flags (a device sync) and throws a `PreconditionError` that names the engine's (the dopant's
warns). `:run` (the default) reads them
once, at the end of [`run!`](@ref); a loop over [`step!`](@ref) calls `check_preconditions(state)`
itself. `:step` reads them after every step, so the run stops at the step that broke one, and
also checks the sort from the last order against the full sort (`resort_by_cell!`'s `check`,
which allocates, costs more than the sort it saves, and throws its own `ArgumentError` within
the step, before the flags are read). `:off` builds the kernels without the
flags. The checks change no bits.

`sort_every` sorts the particles by cell (the engine's `sort_by_cell!`) at the start of every
step `k` with `(k - 1) % sort_every == 0`; `0` never does, `4` is the default (WP-106, WP-116). The cell is
the one that the step's push is about to bring a particle to, by its momentum before the push, so that
the step's current finds the order fresh while no old position has to be moved (WP-129); with `resort = true`
the sort comes behind the push instead, by the cell the particle is in.
Neither deposition mode needs the order, but particles that leave it spread each warp's gathers and
atomic adds over many cache lines: on an RTX 5090, in a 3D warm plasma at one and eight particles
per cell (Float32), a sort every 5 steps made the `Fast()` step 2.7 to 2.9 times faster than none.
From `2` on, a window's refills and a dopant's births between two sorts go behind the slots in use
without a sort of their own, and the state allocates the slots for them; with `0` and `1` the
particles are sorted at each window shift, and with `0` the born electrons before each birth step.
`Reference()`'s fields do not depend on the order, so not on `sort_every`, as long as the slots it
adds do not take the species' slots together past a power of two (the scale of the integer sums is taken
from the sum of their capacities). That scale is one for all species that deposit, so in `Float32` the
current of a species of much lighter particles loses digits where it is alone: with `2^20` slots its error, relative to its own
largest current, was `3.5e-7` at particles `10^4` times lighter than the heaviest and `2.7e-5` at `10^6` times (WP-129). Without a current (`NoCurrent()`) it counts as `0`.

`tile` is how the `Reference()` current adds the particles (WP-122). With `0`, the default, every particle
adds to the grid. With `tile = B` the sort orders the particles by tiles of `B` cells per axis, and the workgroups
of a tile sum its particles in shared memory before they add to the grid (the engine's `TiledBins`). The
fields do not depend on it beyond the roundoff of a device's fused multiply-adds; which one is faster depends on
the plasma, the element type and the card: a step in `Float32` is 1.5 times faster with tiles where many particles share a
cell (RTX PRO 6000), and in the trapped cases 1.02 to 1.09 times on that card and 1.06 to 1.13 times on an RTX 4080 SUPER
(`reports/wp-127-crowded-tiles.md`);
in `Float64` and on a CPU tiles gain little or lose. Use 8 at N = 2 and 4 at N = 3; the
largest tile is set by the shared memory that the element type's sums need (3 at N = 3 with 5 partials in
`Float64`), and past it the state or the first deposit stops with an `ArgumentError`. It needs `Reference()`, a sort (`sort_every ≥ 1`) and `resort = false`.
"""
struct EMNumerics{S<:Shape,M,P<:Pusher,F,W,C,A,K,GA}
    shape::S
    mode::M
    pusher::P
    solver::F
    workgroupsize::W
    current::C
    filter::BinomialFilter
    absorber::A
    back_absorber::K
    headroom::Float64
    resort::Bool
    node_bins::Bool
    gather::GA
    checks::Symbol
    sort_every::Int
    tile::Int
end

function EMNumerics(; shape = Quadratic, mode = Reference(), pusher = Boris(), solver = Yee(), workgroupsize = nothing,
                    current = Esirkepov(), filter::BinomialFilter = BinomialFilter(0), absorber = nothing, back_absorber = nothing,
                    headroom::Real = 1 / 4, resort::Bool = false, node_bins::Bool = true,
                    gather = nothing, checks::Symbol = :run, sort_every::Integer = 4, tile::Integer = 0)
    headroom >= 0 && isfinite(headroom) || throw(ArgumentError("headroom must be finite and ≥ 0, got $headroom"))
    gather === nothing || gather isa CompensatedGather || gather isa GalerkinGather ||
        throw(ArgumentError("gather = $gather: a state reads the grid's fields (nothing), a CompensatedGather(...) or a GalerkinGather(...)"))
    checks in CHECK_MODES || throw(ArgumentError("checks = $(repr(checks)): one of $(join(map(repr, CHECK_MODES), ", "))"))
    sort_every >= 0 || throw(ArgumentError("sort_every must be ≥ 0 (0: never), got $sort_every"))
    !resort || sort_every == 1 || throw(ArgumentError("resort = true sorts from the order of the step before: it needs sort_every = 1, got $sort_every"))
    tile >= 0 || throw(ArgumentError("tile must be ≥ 0 (0: no tiles), got $tile"))
    tile == 0 || (mode isa Reference && sort_every >= 1 && !resort) ||
        throw(ArgumentError("tile = $tile adds the current of a sorted species as integers: it needs mode = Reference(), sort_every ≥ 1 and resort = false"))
    return EMNumerics(shape, mode, pusher, solver, workgroupsize, current, filter, absorber, back_absorber, Float64(headroom), resort, node_bins,
                      gather, checks, Int(sort_every), Int(tile))
end

"""
    SpeciesParams{T,N}

The parameters of one mobile species (A3) of a problem of element type `T`: the `density` (n_c)
and the relative `amplitude` and `wavevector` (ω₀/c, one component per axis) of its cosine
perturbation, which enter through the particle weights in the initial load and, with a moving
window, in every refill; the `drift` velocity (c) and the `thermal` speeds per component (c),
which enter through the loaded momenta. `density`, `amplitude`, `drift` and `thermal` may be
`Dual`s. The species' charge and mass are not here: they belong to the engine's `Species`, fixed
when the state is built.

`SpeciesParams{T,N}(density, amplitude, wavevector, drift, thermal)` converts every number to `T`.
`params(problem)` keeps the four numbers of the description in the description's own type `S`
(the third type parameter; `S = T` unless a `SpeciesDescription{S}` of another type was put into
the problem), as the loader has always received them: a Float64 species in a Float32 problem
loads from Float64 numbers.
"""
struct SpeciesParams{T,N,S}
    density::S
    amplitude::S
    wavevector::NTuple{N,T}
    drift::NTuple{3,S}
    thermal::NTuple{3,S}
    # written out so that no constructor without type parameters exists: its `NTuple{N,T}`
    # argument would leave `T` unbound for an empty tuple
    SpeciesParams{T,N,S}(density, amplitude, wavevector, drift, thermal) where {T,N,S} =
        new{T,N,S}(density, amplitude, wavevector, drift, thermal)
end

SpeciesParams{T,N}(density, amplitude, wavevector, drift, thermal) where {T,N} =
    SpeciesParams{T,N,T}(T(density), T(amplitude), T.(Tuple(wavevector)), T.(Tuple(drift)), T.(Tuple(thermal)))

"""
    WitnessParams{T,N}

The parameters of a witness bunch (A3, [`WitnessBunch`](@ref)): the `momentum` its particles are
injected with (u = γv, mₑc) and the `center`, `length` and `width` of the Gaussian averaging
weights; all may be `Dual`s. The injection time, the region and the lattice are configuration
of the state, and the charge and mass belong to the bunch's `Species`.
"""
struct WitnessParams{T,N}
    momentum::NTuple{3,T}
    center::NTuple{N,T}
    length::T
    width::T
end
WitnessParams{T}(momentum, center::NTuple{N,Any}, length, width) where {T,N} = WitnessParams{T,N}(momentum, center, length, width)

"""
    EMParams{T}

The parameters of a run (A3), everything of the problem description that [`initialize!`](@ref)
and [`step!`](@ref) read as numbers, in the state's element type `T`:

- `lasers`: the [`GaussianLaser`](@ref)s and [`ShapedLaser`](@ref)s, read by the antennas' source in every step;
- `species`: one [`SpeciesParams`](@ref) per mobile species, read by the initial load and by the
  moving window's refill;
- `profile`: the [`DensityRamp`](@ref) or [`TabulatedProfile`](@ref) of a moving-window plasma, or `nothing`, read where the
  species' densities are;
- `witness`: the [`WitnessParams`](@ref) of a witness bunch, or `nothing`, read at its injection
  step and by [`witness_gains`](@ref);
- `ionization`: the [`IonizationParams`](@ref) of a dopant, or `nothing`: its density and section,
  read where its atoms are loaded, and its levels, read by every step's rates;
- `seed`: the seed of the momentum draws (initial load and refill);
- `E0`, `B0`: the uniform background fields added at t = 0 (not differentiable: the addition
  tests them for zero on the host).

`params(problem)` builds them from an [`EMProblem`](@ref). A state holds no copy of any of them:
the same state initialized or stepped with other parameters gives the run of those parameters
(T-731), and a `Dual` parameter reaches the antenna's source and the refill's weights in the step
with no new state (T-730), as long as the state's element type is the parameters'.

What stays in the state is configuration, fixed when it is built from a problem and its numerics:
every size (cells, particles per cell, the witness lattice), the time step (the absorbers'
coefficient tables, the antenna's half-cell delay, the window's shift count and the witness's
injection step are made from it, the last two as integers), the antenna plane's column (the
nearest primal node to the laser's `position`, which is therefore not a differentiable
parameter, A3), the window's start, and per species the charge, the mass, the Philox stream and
the kind of its momentum distribution. [`check_params`](@ref) says whether parameters fit a state,
and `initialize!` and `step!` ask it. A derivative with respect to a number of the configuration
(a charge, a mass, the time step) is not carried by the parameters: it needs a state built from
the dual problem, and `initialize!(state, problem)` refuses a problem whose configuration is not
the state's ([`check_setup`](@ref)).

    EMParams{T}(; species, lasers = (), profile = nothing, witness = nothing, ionization = nothing, seed, E0 = zeros, B0 = zeros)
    EMParams(p::EMParams; lasers = p.lasers, species = p.species, ...)

build them from their parts (the lasers and the profile converted to `T`), or from another set
with some parts replaced.
"""
struct EMParams{T,LZ<:Tuple,SP<:Tuple,PR,WB,IZ}
    lasers::LZ
    species::SP
    profile::PR
    witness::WB
    ionization::IZ
    seed::Int
    E0::NTuple{3,T}
    B0::NTuple{3,T}
end

function EMParams{T}(; species::Tuple, lasers::Tuple = (), profile = nothing, witness = nothing, ionization = nothing, seed::Integer,
                     E0 = ntuple(_ -> zero(T), 3), B0 = ntuple(_ -> zero(T), 3)) where {T}
    lz = map(l -> convert_laser(T, l), lasers)
    pr = convert_profile(T, profile)
    iz = ionization_params(T, ionization)
    return EMParams{T,typeof(lz),typeof(species),typeof(pr),typeof(witness),typeof(iz)}(lz, species, pr, witness, iz, Int(seed),
                                                                                      T.(Tuple(E0)), T.(Tuple(B0)))
end

EMParams(p::EMParams{T}; lasers = p.lasers, species = p.species, profile = p.profile, witness = p.witness, ionization = p.ionization,
         seed = p.seed, E0 = p.E0, B0 = p.B0) where {T} = EMParams{T}(; lasers, species, profile, witness, ionization, seed, E0, B0)

Base.eltype(::EMParams{T}) where {T} = T

# The wave vector of a cosine perturbation of integer `mode` per axis on a box of `box`.
wavevector(mode::Integer, box::T) where {T} = (2 * T(π) * mode / box,)
wavevector(mode::NTuple{N,Int}, box::Tuple{T,Vararg{T}}) where {N,T} = ntuple(a -> 2 * T(π) * mode[a] / box[a], Val(N))

"""
    params(problem::EMProblem) -> EMParams

The parameters of a problem description ([`EMParams`](@ref)), in its element type: each species'
wave vector `2π·mode/length` per axis, the lasers and the profile converted to `T`.
"""
function params(problem::EMProblem{N,T}) where {N,T}
    species = map(d -> species_params(T, d, wavevector(d.mode, problem.length)), problem.species)
    b = problem.witness
    witness = b === nothing ? nothing : WitnessParams{T}(b.momentum, b.center, b.length, b.width)
    return EMParams{T}(; lasers = problem.lasers, species, profile = problem.profile, witness, ionization = problem.ionization,
                       seed = problem.seed, E0 = problem.E0, B0 = problem.B0)
end

# The description's numbers in the description's own type, the wave vector in the problem's.
species_params(::Type{T}, d::SpeciesDescription{S}, k::NTuple{N,T}) where {T,N,S} =
    SpeciesParams{T,N,S}(d.density, d.amplitude, k, d.drift, d.thermal)

"The loader's parameters of a species' [`CosineProfile`](@ref): density, amplitude and the wave vector."
density_params(ps::SpeciesParams) = (ps.density, ps.amplitude, ps.wavevector...)

# What a state keeps of a species' description: configuration, no parameter (the name is for messages).
species_setup(d::SpeciesDescription) = (name = d.name, ppc = d.ppc, stream = d.stream, momentum = d.momentum)

getnum(d, key, default) = haskey(d, key) ? d[key] : default

"""
    case_seed(case) -> Int

The default seed of a case file's velocity draws: the first entry of its `seeds` list (a seed
ensemble, WP-012, WP-017) or its single `random_seed`. A case with both keys, or neither, is an
`ArgumentError`, as for the cross-code generator (`scripts/crosscode/smilei.jl`).
"""
function case_seed(case::AbstractDict)
    num = case["numerics"]
    a, b = haskey(num, "seeds"), haskey(num, "random_seed")
    a && b && throw(ArgumentError("case $(case["name"]): give either seeds or random_seed, not both"))
    a || b || throw(ArgumentError("case $(case["name"]): no seeds and no random_seed"))
    if a
        seeds = num["seeds"]
        seeds isa AbstractVector && !isempty(seeds) || throw(ArgumentError("case $(case["name"]): seeds must be a non-empty list"))
        return Int(first(seeds))
    end
    return Int(num["random_seed"])
end

"""
    problem_from_case(case, T; ppc = nothing, cells = nothing, t_end = nothing, dt = nothing, amplitude = nothing,
                      seed = nothing, transverse_thermal = false, momentum = nothing) -> EMProblem{1,T} or EMProblem{2,T}

The problem description of a parsed case file (`scripts/crosscode/cases/<case>.toml`, in A1
units): schema 1 gives an `EMProblem{1}` (with the per-species `transverse_drift = [v_y, v_z]`
extension), schema 2 an `EMProblem{2}`. Mobile species become [`SpeciesDescription`](@ref)s;
immobile species must be uniform (they are the neutralizing background, not particles).

Schema 1: the velocity is the `drift` along x plus the `transverse_drift`, with a thermal spread
`thermal_velocity` along x only, unless `transverse_thermal = true` (the electrostatic edge
cases have no transverse momenta); the diagnostic wavenumber is that of the first perturbed
species' mode. Schema 2: two box lengths, cells, particles per cell and mode integers per axis,
the drift `[v_x, v_y, v_z]`, an isotropic thermal spread `thermal_velocity` in all three
components (Smilei's scalar temperature), the diagnostic mode the case's `wavevector.mode`, and
`grid.boundaries`, `"periodic"` or `"open"` per axis (axis 2 may be open, WP-027; a schema-1
case is periodic).

The default seed is [`case_seed`](@ref)`(case)`: the first of a `seeds` list or the
`random_seed`. The keywords override the case for tests and scans: `ppc` for every mobile species
(an integer at schema 1, two at schema 2), `cells` (likewise), `t_end` (the run takes
`round(t_end/dt)` steps), `dt` (with `cells`, so that a finer grid keeps Δt below the Courant
limit, which `EMState` requires), `amplitude`, which replaces the magnitude of every nonzero
perturbation amplitude and keeps its sign (the parameter of the A3 gradient check, so it may be a
`Dual`), and `seed`, the seed of the velocity draws (common random numbers on both sides of a
gradient check, A7; one member of a seed ensemble), and `momentum`, the distribution of every mobile
species' momentum draws (a `Symbol` of [`SpeciesDescription`](@ref)'s `momentum`), which replaces
each species' optional `momentum_distribution` key (`"maxwell_juttner"`, `"gaussian_momentum"` or
`"gaussian_velocity"`; without it the species takes `SpeciesDescription`'s default, so an
isotropic thermal species loads Maxwell–Jüttner and a schema-1 spread along x only a Gaussian in
momentum).
"""
function problem_from_case(case::AbstractDict, ::Type{T}; ppc = nothing, cells = nothing, t_end = nothing,
                           dt = nothing, amplitude = nothing, seed = nothing, transverse_thermal::Bool = false,
                           momentum = nothing) where {T}
    schema = getnum(case, "schema", 1)
    schema in (1, 2) || throw(ArgumentError("case schema $schema: 1 and 2 are implemented"))
    grid = case["grid"]
    bounds = getnum(grid, "boundaries", "periodic")
    bounds = bounds isa AbstractVector ? bounds : [bounds]
    all(in(("periodic", "open")), bounds) || throw(ArgumentError("boundaries $bounds: \"periodic\" or \"open\" per axis"))
    schema == 2 || all(==("periodic"), bounds) || throw(ArgumentError("a schema-1 (1D) case is periodic, got $bounds"))
    dt_run = dt === nothing ? case["time"]["dt"] : dt
    dtT = T(dt_run)
    tend = t_end === nothing ? case["time"]["t_end"] : t_end
    nsteps = round(Int, tend / dt_run)
    seed = seed === nothing ? case_seed(case) : Int(seed)
    schema == 2 && return problem_from_case_2d(case, T, ppc, cells, dtT, nsteps, amplitude, seed, momentum)
    L = T(grid["length"])
    n = cells === nothing ? Int(grid["cells"]) : Int(cells)
    species = SpeciesDescription{T,Int}[]
    for (k, s) in enumerate(case["species"])
        pert = getnum(s, "perturbation", Dict("amplitude" => 0.0, "mode" => 1))
        a0 = pert["amplitude"]
        if !getnum(s, "mobile", true)
            iszero(a0) || throw(ArgumentError("immobile species $(s["name"]) must be uniform: it is the background"))
            continue
        end
        a = amplitude === nothing || iszero(a0) ? T(a0) : T(sign(a0)) * T(amplitude)
        vth = T(getnum(s, "thermal_velocity", 0.0))
        getnum(s, "velocity", "cold") == "cold" && (vth = zero(T))
        vt = getnum(s, "transverse_drift", [0.0, 0.0])
        push!(species, SpeciesDescription{T}(Symbol(s["name"]), T(s["charge"]), T(s["mass"]), T(s["density"]), a,
                                             Int(pert["mode"]),
                                             ppc === nothing ? Int(s["particles_per_cell"]) : Int(ppc),
                                             (T(getnum(s, "drift", 0.0)), T(vt[1]), T(vt[2])),
                                             transverse_thermal ? (vth, vth, vth) : (vth, zero(T), zero(T)), k;
                                             momentum = case_momentum(s, momentum)))
    end
    isempty(species) && throw(ArgumentError("the case has no mobile species"))
    i = findfirst(s -> !iszero(s.amplitude), species)
    m = i === nothing ? 1 : species[i].mode
    kmode = 2 * T(π) * m / L
    return EMProblem(String(case["name"]), L, n, dtT, nsteps, Tuple(species), seed, kmode)
end

pair(v) = (Int(v[1]), Int(v[2]))

# A species' momentum distribution: the keyword of `problem_from_case` for every species, else the
# species' `momentum_distribution` key ("maxwell_juttner", "gaussian_momentum" or
# "gaussian_velocity"), else the default of `SpeciesDescription`.
function case_momentum(s, momentum)
    momentum === nothing || return Symbol(momentum)
    m = getnum(s, "momentum_distribution", "default")
    m isa AbstractString || throw(ArgumentError("species $(s["name"]): momentum_distribution must be a string, got $(repr(m))"))
    return Symbol(m)
end

# Schema 2 (WP-019's 2D cases): every per-axis entry is a pair, the drift has three components,
# the thermal spread is isotropic.
function problem_from_case_2d(case, ::Type{T}, ppc, cells, dt, nsteps, amplitude, seed, momentum) where {T}
    grid = case["grid"]
    L = (T(grid["length"][1]), T(grid["length"][2]))
    n = cells === nothing ? pair(grid["cells"]) : pair(cells)
    species = SpeciesDescription{T,NTuple{2,Int}}[]
    for (k, s) in enumerate(case["species"])
        pert = getnum(s, "perturbation", Dict("amplitude" => 0.0, "mode" => [0, 0]))
        a0 = pert["amplitude"]
        if !getnum(s, "mobile", true)
            iszero(a0) || throw(ArgumentError("immobile species $(s["name"]) must be uniform: it is the background"))
            continue
        end
        a = amplitude === nothing || iszero(a0) ? T(a0) : T(sign(a0)) * T(amplitude)
        cold = getnum(s, "velocity", "cold") == "cold"
        cold || haskey(s, "thermal_velocity") ||
            throw(ArgumentError("species $(s["name"]): a thermal schema-2 species needs a thermal_velocity"))
        vth = cold ? zero(T) : T(s["thermal_velocity"])
        v = getnum(s, "drift", [0.0, 0.0, 0.0])
        length(v) == 3 || throw(ArgumentError("species $(s["name"]): a schema-2 drift has three components, got $v"))
        push!(species, SpeciesDescription{T}(Symbol(s["name"]), T(s["charge"]), T(s["mass"]), T(s["density"]), a,
                                             pair(pert["mode"]), ppc === nothing ? pair(s["particles_per_cell"]) : pair(ppc),
                                             (T(v[1]), T(v[2]), T(v[3])), (vth, vth, vth), k; momentum = case_momentum(s, momentum)))
    end
    isempty(species) && throw(ArgumentError("the case has no mobile species"))
    kmode = pair(case["wavevector"]["mode"])
    bounds = getnum(grid, "boundaries", ["periodic", "periodic"])
    boundaries = bounds isa AbstractVector ? Tuple(Symbol.(bounds)) : (Symbol(bounds), Symbol(bounds))
    return EMProblem(String(case["name"]), L, n, dt, nsteps, Tuple(species), seed, kmode; boundaries)
end

"""
    numerics_from_case(case; mode = Reference(), pusher = Boris(), workgroupsize = nothing, gather = nothing) -> EMNumerics

The numerics a case file asks for (either schema): its `shape_order` (1 or 2); the deposition
must be `"esirkepov"` ([`Esirkepov`](@ref), the engine's `deposit_flux!`); `filter_passes`
(default 0), a non-negative integer, is the pass count of the [`BinomialFilter`](@ref) (A2), and
anything else is an `ArgumentError`. With an open boundary in `grid.boundaries`, the table
`[numerics.absorbing_layer]` gives the layer's `cells`, `strength` and optional `order`
([`AbsorbingLayer`](@ref), WP-027), or the table `[numerics.pml]` the PML's `cells` and optional
`sigma_max`, `order`, `kappa_max`, `kappa_order`, `alpha_max`, `alpha_order` and `alpha_min` ([`PML`](@ref),
WP-034), exactly one of the two; a periodic case must have neither. The mode, the pusher,
the launch shape and the particles' `gather` are not in the case.
"""
function numerics_from_case(case::AbstractDict; mode = Reference(), pusher = Boris(), workgroupsize = nothing, gather = nothing)
    num = case["numerics"]
    getnum(num, "current_deposition", "esirkepov") == "esirkepov" ||
        throw(ArgumentError("current_deposition must be \"esirkepov\""))
    passes = getnum(num, "filter_passes", 0)
    passes isa Integer && !(passes isa Bool) && passes >= 0 ||
        throw(ArgumentError("filter_passes must be a non-negative integer, got $(repr(passes))"))
    shape = Int(getnum(num, "shape_order", 2)) == 1 ? Linear : Quadratic
    bounds = getnum(case["grid"], "boundaries", "periodic")
    open_axis = any(==("open"), bounds isa AbstractVector ? bounds : [bounds])
    absorber = nothing
    has_al, has_pml = haskey(num, "absorbing_layer"), haskey(num, "pml")
    if open_axis
        has_al + has_pml == 1 ||
            throw(ArgumentError("an open boundary needs exactly one of [numerics.absorbing_layer] (cells, strength) and [numerics.pml] (cells)"))
        if has_al
            al = num["absorbing_layer"]
            absorber = AbsorbingLayer(; cells = Int(al["cells"]), strength = Float64(al["strength"]), order = Int(getnum(al, "order", 2)))
        else
            pl = num["pml"]
            order = Int(getnum(pl, "order", 4))
            sm = getnum(pl, "sigma_max", nothing)
            absorber = PML(; cells = Int(pl["cells"]), sigma_max = sm === nothing ? nothing : Float64(sm), order,
                           kappa_max = Float64(getnum(pl, "kappa_max", 1)), kappa_order = Int(getnum(pl, "kappa_order", order)),
                           alpha_max = Float64(getnum(pl, "alpha_max", 0)), alpha_order = Int(getnum(pl, "alpha_order", 1)),
                           alpha_min = Float64(getnum(pl, "alpha_min", getnum(pl, "alpha_max", 0) / 10)))
        end
    else
        has_al && throw(ArgumentError("[numerics.absorbing_layer] needs an open boundary"))
        has_pml && throw(ArgumentError("[numerics.pml] needs an open boundary"))
    end
    return EMNumerics(; shape, mode, pusher, workgroupsize, current = Esirkepov(), filter = BinomialFilter(passes),
                      absorber, gather)
end
