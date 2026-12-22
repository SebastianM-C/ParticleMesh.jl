# The WP-052 case: WP-045's small 2D LWFA run (wake.jl) at a fixed laser energy, run longer, with a
# WP-047 witness bunch on the axis as the objective. The free parameters are the pulse duration τ,
# the plasma density n₀ and the witness bunch's centre x_c; a₀ follows from τ so that the energy
# the antenna launches stays fixed ([`a0_for_energy`](@ref)).

include_dependency(case_file("witness-2d"))

"The WP-052 case, `cases/witness-2d.toml` (whose comments explain its values), as an [`LWFACase`](@ref)."
const WITNESS_CASE = read_case(case_file("witness-2d"))

"""
WP-052's box: the pulse duration τ ∈ [4, 9] (1/ω₀), the density n₀ ∈ [0.04, 0.10] (n_c) and the
witness centre x_c ∈ [30, 50] (c/ω₀, 3 bunch lengths inside the lattice, which starts at x = 24),
and the scale of each: the optimizers work in z = (τ/6, n₀/0.07, x_c/40).
"""
const WITNESS_BOX = case_box(WITNESS_CASE)

"""
    witness_problem(duration, density, center; nsteps, t_end, ppl, cells, ppc, dy_cells, energy, focus, inject) -> EMProblem{2}

[`WITNESS_CASE`](@ref) at a pulse duration (1/e field half width), plasma density (n_c) and witness
centre (window x, c/ω₀), with a₀ from the fixed energy; the element type follows the arguments,
`energy` and `focus` among them (Float64 by default). For
resolution checks: `ppl` cells per λ₀ along x, Δy = `dy_cells`·Δx, the window's `cells` at them
(by default the case's box), and `t_end`, which replaces `nsteps` by the steps that reach that
time: Δt follows Δx and Δy, so a fixed step count would shorten the run when they shrink. The
antenna stays 6 cells from the back edge and the witness's lattice on the two rows at the axis.
"""
function witness_problem(duration, density, center; nsteps = WITNESS_CASE.time.steps, t_end = nothing, ppl = WITNESS_CASE.grid.cells_per_wavelength,
                         cells = nothing, ppc = WITNESS_CASE.plasma.particles_per_cell, dy_cells = 4, energy = WITNESS_CASE.laser.energy,
                         focus = WITNESS_CASE.laser.focus, inject = WITNESS_CASE.witness.inject)
    time = t_end === nothing ? (; steps = nsteps) : (; t_end)
    T = promote_type(map(typeof, (duration, density, center, focus, energy))...)
    # the energy in the run's element type: a plain one next to a dual duration moves ∂a₀/∂τ in its last bit;
    # the waist in its plain float: a Float64 one would widen a₀, and with it the run, of a dual of Float32
    F = plain_float(T)
    case = case_with(WITNESS_CASE; duration, density, center, ppc, energy = T(energy), waist = F(WITNESS_CASE.laser.waist), focus, inject, time...,
                     grid_keywords(WITNESS_CASE, ppl, dy_cells, cells)...)
    antenna = merge(WITNESS_CASE.laser.antenna, (; cells_per_wavelength = ppl))
    return EMProblem(with_part(case, :laser, merge(case.laser, (; antenna))); float = F)
end

"The case's state after its run, and the parameters of the run (which the witness's read-out takes: the state keeps no copy)."
function witness_state(duration, density, center; kw...)
    prob = witness_problem(duration, density, center; kw...)
    st = EMState(prob, EMNumerics(WITNESS_CASE))
    p = params(prob)
    initialize!(st, p)
    run!(st, p, prob.nsteps)
    return st, p
end

"The objective: the witness bunch's weighted mean energy gain (mₑc²) at the last step (WP-047)."
witness_gain(duration, density, center; kw...) = witness_energy_gain(witness_state(duration, density, center; kw...)...)

"""
    lattice_x(st) -> Vector{Float64}

The window x of every witness lattice point at its injection, in lattice order (cells along axis 1
fastest, then rows; within a cell axis 1 fastest, then axis 2), from the state's witness frame: the
positions the averaging weights are a Gaussian of (only x: the case's weights do not depend on y).
"""
function lattice_x(st)
    w = witness_frame(st)
    h = Float64(ForwardDiff.value(cellsize(st.grid)[1]))
    p1, p2 = Int.(w.ppc)
    n1, n2 = Int.(w.nc)
    return [(w.c0[1] - 1 + c1 + (k1 - 0.5) / p1) * h for c2 in 0:(n2 - 1) for c1 in 0:(n1 - 1) for k2 in 1:p2 for k1 in 1:p1]
end

"""
    gain_at_centers(st, p, centers; length) -> Vector

The objective at other witness centres from one run (`st`, `p` of `witness_state`): the witnesses are test particles, so their
gains do not depend on the centre, which enters only through the weights (A3). The weighted mean
of the run's gains with the weights recomputed at each centre, summed in lattice order as
`witness_energy_gain` sums; a run with duals gives each centre's derivatives too. A state that
`witness_energy_gain` refuses is refused here (a lost witness, or one in the window's back band),
and a centre so far outside the lattice's region that every weight underflows is an
`ArgumentError`, as there, never a NaN.
"""
function gain_at_centers(st, p, centers; length = WITNESS_CASE.witness.length)
    witness_energy_gain(st, p)                       # refuses what is no read-out at any centre
    x0 = lattice_x(st)
    gains = witness_gains(st, p).gain
    return map(centers) do c
        w = exp.(-((x0 .- c) ./ length) .^ 2 ./ 2)
        den = sum(w)
        den > 0 || throw(ArgumentError("the witness weights vanish (they underflow) at the centre $c, far outside the lattice's region"))
        sum(w .* gains) / den
    end
end
