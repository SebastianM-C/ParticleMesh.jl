# The state's precondition flags (WP-100): the engine's per workspace (ParticleMeshCore's
# `PRECONDITIONS`) and the module's own, read on the host by `check_preconditions` at the end of
# `run!` or after every step (`EMNumerics`' `checks`), never inside a step's kernels (§0.4 rule 2).

import ParticleMeshCore: check_preconditions, clear_preconditions!

const PAST_PEAK_TEXT = "the dopant's fields went past a level's rate maximum (ionization_rate falls with the field beyond it, rate_peak_ratio) " *
                       "while more than 1 % of the atoms were in that level: the rate law does not hold there, and the level is under-ionized " *
                       "(a TongLinLevel far above its barrier-suppression field; a level that ionizes on the pulse's rising edge does not reach it)"

"The names, workspaces and module flags of a state's checks, in the order of the report."
function state_flags(st::EMState)
    named = map((setup, ws) -> ("species $(setup.name)", flagged(ws)), st.setup, st.ws)
    fr = ionization_frame(st)
    fr === nothing && return named
    ion = (("the dopant's atoms", flagged(fr.atoms_ws)), ("the dopant's electrons", flagged(fr.electrons_ws)))
    peak = fr.past_peak === nothing || Array(fr.past_peak)[1] == 0 ? () : (("the dopant", (:past_peak,)),)
    return (named..., ion..., peak...)
end

"""
    check_preconditions(state::EMState; step = nothing) -> nothing

Read the state's precondition flags (a device sync) and throw a `PreconditionError` that names
each species or dopant whose kernels flagged a broken precondition and what broke (`step` adds the
step it was read after): the engine's ([`PRECONDITIONS`](@ref ParticleMeshCore.PRECONDITIONS): an
unsorted segment in the Reference current, a move of more than one cell, a broken precondition of
the sort from the last order) for every species and the dopant's atoms and electrons, and the
module's: a dopant level whose rate law the fields took past its maximum while more than 1 % of the
atoms were in it ([`rate_peak_ratio`](@ref)). Nothing when no flag is set or the numerics have
`checks = :off`. The flags are set from [`initialize!`](@ref) on and stay set; [`run!`](@ref) calls
this at its end with `checks = :run`, [`step!`](@ref) after every step with `checks = :step`, and a
loop of its own over `step!` calls it where it likes (after the loop: one sync per run).
"""
function check_preconditions(st::EMState; step = nothing)
    checks_on(st.numerics) || return nothing
    found = filter(x -> !isempty(x[2]), state_flags(st))
    isempty(found) && return nothing
    text(k) = k === :past_peak ? PAST_PEAK_TEXT : ParticleMeshCore.PRECONDITION_TEXT[k]
    at = step === nothing ? "" : " (read after step $step)"
    throw(ParticleMeshCore.PreconditionError("broken preconditions$at: " *
                                             join((name * ": " * join(map(text, ks), "; ") for (name, ks) in found), " | ")))
end

"""
    clear_preconditions!(state::EMState) -> state

Clear every precondition flag of the state (device fills), as [`initialize!`](@ref) does.
"""
function clear_preconditions!(st::EMState)
    foreach(clear_preconditions!, st.ws)
    fr = ionization_frame(st)
    if fr !== nothing
        clear_preconditions!(fr.atoms_ws)
        clear_preconditions!(fr.electrons_ws)
        fr.past_peak === nothing || fill!(fr.past_peak, Int32(0))
    end
    return st
end
