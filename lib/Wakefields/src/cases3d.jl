# The 3D trapped-beam case of WP-084, which lived in scripts/optim/trapped3d_case.jl: WP-065's case
# at a fixed laser energy on a 3D box (`cases/trapped-3d.toml`), its problem and numerics, its
# fixed energy and its objective.

"The WP-084 case, `cases/trapped-3d.toml`: [`TRAPPED_CASE`](@ref) on a 3D box with a round pulse, ADK's rates and λ₀/16."
const TRAPPED_3D_CASE = read_case(case_file("trapped-3d"))

"""
    pulse_energy3(a0, duration, waist) -> W

The energy of the 3D case's round pulse ([`laser_energy`](@ref) of a `GaussianLaser` with a
centre of two coordinates): π·√(π/2)·a₀²·w²·τ/4, in the arguments' own type (Float32 and its duals stay so).
"""
function pulse_energy3(a0, duration, waist)
    p = oftype(float(a0 * waist * duration), π)
    return p * sqrt(p / 2) * a0^2 * waist^2 * duration / 4
end

"The 3D energy budget: the pulse's energy at a₀ = `a0E` and the case's base duration and waist."
budget3(a0E = first(TRAPPED_3D_CASE.optimization.budgets)) = pulse_energy3(a0E, TRAPPED_3D_CASE.laser.duration, TRAPPED_3D_CASE.laser.waist)

"The a₀ of a round pulse of `duration` and `waist` that carries `energy`, the inverse of [`pulse_energy3`](@ref)."
a0_for_energy3(duration, waist; energy = budget3()) = sqrt(energy / pulse_energy3(one(duration), duration, waist))

"""
    trapped3d_capacity(ppl; nt = 1, ion_ppc = (1, 1, 1), every = 1, factor = 1, length_wavelengths, mirror = false) -> slots

The born electrons' slots: one per atom slot of the window's dopant lattice (a birth step offers
one slot per atom) and room for the electrons alive, the 2D case's rule (six times the atoms at
λ₀/16, growing with the cells along x) times `factor`. The grid study's λ₀/32 runs held 10 to 15
times the most electrons alive at `factor = 1` and gave the same J at 0.2. `length_wavelengths` is
the window's length, the case's by default. With a `mirror` plane the half box takes half of them (WP-125).
"""
function trapped3d_capacity(ppl::Integer; nt::Integer = 1, ion_ppc = (1, 1, 1), every::Integer = 1, factor = 1,
                            length_wavelengths::Integer = TRAPPED_3D_CASE.grid.length_wavelengths, mirror::Bool = false)
    c = TRAPPED_3D_CASE
    atoms = length_wavelengths * ppl * (2 * c.dopant.half_rows * nt)^2 * prod(ion_ppc)
    slots = atoms + round(Int, Float64(factor) * max(400_000, 6 * atoms * (ppl / 16) / every))
    return mirror ? cld(slots, 2) : slots
end

"""
    trapped3d_problem(duration, waist, focus, delay, density; energy, ppl, nt, rows, ppc, ion_ppc, capacity, law, cfl, every, t_end, window_start, length_wavelengths, mirror, float) -> EMProblem{3}

The 3D case ([`TRAPPED_3D_CASE`](@ref)) at the five parameters: a window of `length_wavelengths` laser wavelengths at Δx = λ₀/`ppl`, Δy = Δz = π/(4·`nt`) on `rows`·`nt` cells along
each transverse axis, `ppc` plasma electrons and `ion_ppc` dopant atoms per cell, the time step at
`cfl` hundredths of the Courant limit, a₀ from [`a0_for_energy3`](@ref) at `energy`, the dopant at
the case's fraction of `density` with the rates of N⁵⁺ and N⁶⁺ by `law` ([`CASE_LAWS`](@ref), the
case's by default), and `capacity` born-electron slots. The element type is `float` for plain arguments, or the duals' when an argument is one.
With `shape = (; profile, envelope)` of [`PulseShapes`](@ref) (a `ZernikeBeam` profile, and
optionally a carrier `phase`) and its `a0`, the pulse is a [`ShapedLaser`](@ref) at `a0`, `delay`
and `focus` in place of the Gaussian (`duration`, `waist` and `energy` then unused, WP-087); its
table is built on the state ([`tabulate`](@ref)). With `mirror = true` the box is the half on one side
of the plane z = 0 through the axis (`grid.mirror = "z"` of the case, WP-125): half the cells and
particles, for a pulse symmetric about it, and J, the metric and the summaries are still the whole box's. It is `EMProblem` of the case with these values
in their places ([`case_with`](@ref)).
"""
function trapped3d_problem(duration, waist, focus, delay, density; float::Type{<:AbstractFloat} = Float32, energy = budget3(),
                           ppl::Integer = 16, nt::Integer = 1, rows::Integer = TRAPPED_3D_CASE.grid.rows, ppc = (2, 1, 1), ion_ppc = (1, 1, 1),
                           cfl::Integer = 95, every::Integer = TRAPPED_3D_CASE.dopant.every, law::AbstractString = TRAPPED_3D_CASE.dopant.law, length_wavelengths::Integer = TRAPPED_3D_CASE.grid.length_wavelengths,
                           mirror::Bool = false, capacity::Integer = trapped3d_capacity(ppl; nt, ion_ppc, every, length_wavelengths, mirror),
                           t_end = TRAPPED_3D_CASE.time.t_end, window_start = TRAPPED_3D_CASE.window.start, shape = nothing, a0 = nothing)
    ppl % 8 == 0 || throw(ArgumentError("ppl must be a multiple of 8, got $ppl"))
    (shape === nothing) == (a0 === nothing) || throw(ArgumentError("a shaped pulse takes its a0, a Gaussian one takes it from the energy: pass both or neither"))
    c = case_with(TRAPPED_3D_CASE; duration, waist, focus, delay, density, ppl, ny = nt, rows, z_rows = rows, ppc = Tuple(ppc), ion_ppc = Tuple(ion_ppc),
                  courant = cfl / 100, every, capacity, law, t_end, window_start, wavelengths = length_wavelengths)
    mirror && (c = case_with(c; mirror = "z"))
    c = a0 === nothing ? case_with(c; energy) : case_with(c; a0)
    return EMProblem(c; float, shape)
end

"""
The 3D case's numerics ([`EMNumerics`](@ref) of the case at `ppl` and `nt`): Reference mode,
quadratic shapes, PMLs of 12·`nt` cells on the four open faces and of a quarter wavelength (at
least 4 cells) at the window's back, the `solver` and the particles' `gather` (the case's, the
compensated gather of WP-067 and WP-076, by default).
"""
trapped3d_numerics(ppl::Integer, nt::Integer = 1; solver = Yee(), gather = :case) =
    EMNumerics(case_with(TRAPPED_3D_CASE; ppl, ny = nt); solver, gather)

"""
    trapped3d_start(free; backend, ppl, nt, solver, gather, kw...) -> (st, p, prob)

The 3D case's state at its start at the four free parameters `free` (duration, waist, focus,
density; the delay at its base value, [`trapped_point`](@ref)), their element type or `float`, on `backend`;
the other keywords as [`trapped3d_problem`](@ref).
"""
function trapped3d_start(free; backend = CPU(), ppl::Integer = 16, nt::Integer = 1, solver = Yee(), gather = :case, kw...)
    prob = trapped3d_problem(trapped_point(free)...; ppl, nt, kw...)
    return trapped3d_start(prob; backend, ppl, nt, solver, gather)
end

"The start of the 3D problem `prob` (a [`trapped3d_problem`](@ref)): its state on `backend` and its parameters, a shaped laser's table built on the state ([`tabulate`](@ref))."
function trapped3d_start(prob::EMProblem; backend = CPU(), ppl::Integer = 16, nt::Integer = 1, solver = Yee(), gather = :case)
    st = EMState(prob, trapped3d_numerics(ppl, nt; solver, gather); record = (), backend)
    p = params(prob)
    any(l -> l isa ShapedLaser, p.lasers) && (p = tabulate(st, p))
    initialize!(st, p)
    return st, p, prob
end

"The parts of J (the born electrons', the plasma's) of a 3D state: [`trapped_parts`](@ref)'s sums with the cell's volume, over the whole box of a state with a mirror plane too (`mirror_copies`)."
function trapped_parts3(st; fade = TRAPPED_3D_CASE.objective.fade, rise = TRAPPED_3D_CASE.objective.rise)
    check_fade(st, fade)
    check_rise(rise)
    h = cellsize(st.grid)
    v = h[1] * h[2] * h[3] * mirror_copies(st)
    born = v * species_trapped(ionization_electrons(st), h[1], fade[1], fade[2], rise[1], rise[2])
    plasma = v * foldl(+, map(s -> species_trapped(s, h[1], fade[1], fade[2], rise[1], rise[2]), st.species))
    return (; born, plasma)
end

"""
    trapped_energy3(st; fade, rise) -> J

J of a 3D state, the sum of [`trapped_parts3`](@ref):

    J = Δx·Δy·Δz · Σ_i w_i·(γ_i − 1)·S(x_i)·R(u_x,i)

in n_c·mₑc²·(c/ω₀)³, the 2D sum of [`trapped_energy`](@ref) with the cell's volume for its area.
"""
trapped_energy3(st; kw...) = (q = trapped_parts3(st; kw...); q.born + q.plasma)
