# The state's precondition flags (WP-100): the engine's per workspace (ParticleMeshCore's
# `PRECONDITIONS`) and the module's own, read on the host by `check_preconditions` at the end of
# `run!` or after every step (`EMNumerics`' `checks`), never inside a step's kernels (§0.4 rule 2).

import ParticleMeshCore: check_preconditions, clear_preconditions!
using ParticleMeshCore: flagged_list

const PAST_PEAK_TEXT = "the dopant's fields went past a level's rate maximum (ionization_rate falls with the field beyond it, rate_peak_ratio) " *
                       "while more than 1 % of the atoms were in that level: the rate law does not hold there, and the level is under-ionized " *
                       "(a TongLinLevel far above its barrier-suppression field; a level that ionizes on the pulse's rising edge does not reach it)"

"The names and the set engine flags of a state's workspaces, in the order of the report (a vector of one concrete type, for a caller inside a step)."
function state_flags(st::EMState)
    named = Tuple{String,Vector{Symbol}}[map((setup, ws) -> ("species $(setup.name)", flagged_list(ws)), st.setup, st.ws)...]
    fr = ionization_frame(st)
    if fr !== nothing
        push!(named, ("the dopant's atoms", flagged_list(fr.atoms_ws)))
        push!(named, ("the dopant's electrons", flagged_list(fr.electrons_ws)))
    end
    return named
end

"Whether the dopant's past-peak flag is set (a read of the device)."
past_peak_set(::Nothing) = false
past_peak_set(fr) = fr.past_peak !== nothing && Array(fr.past_peak)[1] != 0

"""
    check_preconditions(state::EMState; step = nothing) -> nothing

Read the state's precondition flags (a device sync) and throw a `PreconditionError` that names
each species or the dopant's atoms or electrons whose kernels flagged a broken precondition of the
engine ([`PRECONDITIONS`](@ref ParticleMeshCore.PRECONDITIONS): a value that is not finite in
the Reference current, a move of more than one cell, a broken precondition of the sort from the last
order) and what broke (`step` adds the step it was read after). The module's own check, a dopant
level whose rate law the fields took past its maximum while more than 1 % of the atoms were in it
([`rate_peak_ratio`](@ref)), is a warning instead, once per run: the step computed what its rate
law says, outside the law's range. Nothing when no flag is set or the numerics have
`checks = :off`. The flags are set from [`initialize!`](@ref) on and stay set; [`run!`](@ref)
calls this at its end with `checks = :run`, [`step!`](@ref) after every step with
`checks = :step`, and a loop of its own over `step!` calls it where it likes (after the loop: one
sync per run).
"""
function check_preconditions(st::EMState; step = nothing)
    checks_on(st.numerics) || return nothing
    at = step === nothing ? "" : " (read after step $step)"
    fr = ionization_frame(st)
    if past_peak_set(fr) && !fr.peak_warned[]
        fr.peak_warned[] = true
        @warn "the dopant$at: " * PAST_PEAK_TEXT
    end
    found = filter(x -> !isempty(x[2]), state_flags(st))
    isempty(found) && return nothing
    text(ks::Vector{Symbol}) = join(String[ParticleMeshCore.PRECONDITION_TEXT[k] for k in ks], "; ")
    throw(ParticleMeshCore.PreconditionError("broken preconditions$at: " * join(String[name * ": " * text(ks) for (name, ks) in found], " | ")))
end

"""
    clear_preconditions!(state::EMState) -> state

Clear every precondition flag of the state (device fills) and its record of a past-peak warning,
as [`initialize!`](@ref) does.
"""
function clear_preconditions!(st::EMState)
    foreach(clear_preconditions!, st.ws)
    fr = ionization_frame(st)
    if fr !== nothing
        clear_preconditions!(fr.atoms_ws)
        clear_preconditions!(fr.electrons_ws)
        fr.past_peak === nothing || fill!(fr.past_peak, Int32(0))
        fr.peak_warned[] = false
    end
    return st
end
