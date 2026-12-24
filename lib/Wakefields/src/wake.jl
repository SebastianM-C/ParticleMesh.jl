# The WP-045 case: a small 2D LWFA run with the amplitude of the wake on the axis as the objective,
# the pulse's duration and focus free.

include_dependency(case_file("wake-2d"))

"The WP-045 case, `cases/wake-2d.toml` (whose comments explain its values), as an [`LWFACase`](@ref)."
const WAKE_CASE = read_case(case_file("wake-2d"))

"""
WP-045's box: the pulse duration τ ∈ [4, 9] (1/ω₀) and the focus x_f ∈ [60, 130] (c/ω₀), and the
scale of each: the optimizers work in z = (τ/6, x_f/90).
"""
const WAKE_BOX = case_box(WAKE_CASE)

"The keywords of the grid by which the wake and the witness case are refined: Δx = λ₀/`ppl`, Δy = `dy_cells`·Δx, and the window's `cells` at them, or `nothing` for the case's box."
function grid_keywords(case, ppl, dy_cells, cells)
    cells === nothing || length(cells) == 2 || throw(ArgumentError("the window's cells are a pair, got $cells"))
    ppl % dy_cells == 0 || throw(ArgumentError("Δy = $dy_cells·Δx is no whole fraction of λ₀ at $ppl cells per λ₀"))
    y_cells = ppl ÷ dy_cells
    cells === nothing && return (; ppl, y_cells, rows = case.grid.rows * y_cells ÷ case.grid.y_cells_per_wavelength)
    cells[1] % ppl == 0 || throw(ArgumentError("the window's $(cells[1]) cells are not whole wavelengths of $ppl cells"))
    return (; ppl, y_cells, wavelengths = cells[1] ÷ ppl, rows = cells[2])
end

# The plain float type of a number, that of a dual's value.
plain_float(::Type{T}) where {T<:AbstractFloat} = T
plain_float(::Type{D}) where {D<:ForwardDiff.Dual} = plain_float(ForwardDiff.valtype(D))

"""
    wake_problem(duration, focus; nsteps, ppl, dy_cells, cells, ppc, a0, waist) -> EMProblem{2}

[`WAKE_CASE`](@ref) at a pulse duration (1/e field half width) and focus; the element type follows
the arguments. `ppl` (cells per λ₀ along x, Δx = λ₀/ppl, a multiple of 8, at which the antenna is
on a cell edge), `dy_cells` (Δy in units of Δx, a divisor of `ppl`), `cells` (by default the case's
14 λ₀ × 16 λ₀ box at that resolution) and `ppc` are there for resolution checks; `a0` and `waist`
override the case's pulse (WP-051: low-a₀ and plane-wave comparisons).
"""
function wake_problem(duration, focus; nsteps = WAKE_CASE.time.steps, ppl = WAKE_CASE.grid.cells_per_wavelength, dy_cells = 4, cells = nothing,
                      ppc = WAKE_CASE.plasma.particles_per_cell, a0 = WAKE_CASE.laser.a0, waist = WAKE_CASE.laser.waist)
    ppl % 8 == 0 || throw(ArgumentError("ppl = $ppl: the antenna sits at 3λ₀/8, a cell edge only for ppl divisible by 8"))
    case = case_with(WAKE_CASE; duration, focus, steps = nsteps, ppc, a0, waist, grid_keywords(WAKE_CASE, ppl, dy_cells, cells)...)
    return EMProblem(case; float = plain_float(promote_type(typeof(duration), typeof(focus))))
end

"The case's state after its run (the arguments of [`wake_problem`](@ref))."
function wake_state(duration, focus; kw...)
    prob = wake_problem(duration, focus; kw...)
    st = EMState(prob, EMNumerics(WAKE_CASE); record = ())     # the objective reads the fields of the end; no history
    initialize!(st, prob)
    run!(st, params(prob), prob.nsteps)
    return st
end

"E_x on the axis's node row (the first one of a box with a mirror plane there), interior columns past the window's back band (WP-044)."
function axis_Ex(st)
    g, n = guards(st.grid), ncells(st.grid)
    return Array(st.fields.Ex)[(g + 1 + window_back_band(st)):(g + n[1]), g + 1 + (mirror_copies(st) == 2 ? 0 : n[2] ÷ 2)]
end

"""
    wake_amplitude(duration, focus; kw...) -> J

The objective: the RMS wake amplitude √(2·mean E_x²) of the on-axis E_x past the back band at the
last step, in units of E₀ = √n₀ (for a sinusoid of amplitude A over whole periods it is A). It
replaces a soft maximum of E_x, whose optimum sat where two wake crests tie (the soft maximum's
bonus of log 2/β there outweighed the crests' own change) and where the hard maximum had a
local minimum. [`slab_amplitude`](@ref) does not depend on when it is read.
"""
wake_amplitude(duration, focus; kw...) = (v = axis_Ex(wake_state(duration, focus; kw...)); sqrt(2 * sum(abs2, v) / length(v)) / sqrt(WAKE_CASE.plasma.density))
