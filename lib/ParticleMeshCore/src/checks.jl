# Precondition flags (WP-100): device-side checks of the preconditions that kernels which already
# read the data can test for free, set inside those kernels and read by the host when the caller
# chooses (after a run, or after every step), never inside them (§0.4 rule 2).

"""
    PRECONDITIONS

The preconditions the engine's kernels flag, in the order of a workspace's flags (`ws.flags`):

1. `:finite`: `Reference()` [`deposit_flux!`](@ref) found an alive particle with a weight, an offset
   or a deposited quantity that is not finite, or a partial of one; the components of the call's current
   that it enters are `NaN`.
2. `:short_move`: [`deposit_flux!`](@ref) (either mode) or [`gather_flux!`](@ref) found a particle
   whose cell is more than one cell from the old position's cell on an axis, which the flux stencil
   does not reach. It tests the cells, not the distance: a move of one to two cells that ends in
   the next cell is not flagged.
3. `:resort`: [`resort_by_cell!`](@ref) found a particle more than one bin from its bin at the last
   sort on an axis, or more particles behind the sorted count than the workspace's `append`.
4. `:sorted`: the `Reference()` [`deposit!`](@ref) read a particle outside the bin of its segment, so
   the species was not sorted since its particles last moved. Particles added behind the sorted ones
   are in no segment: it neither deposits nor flags them.

Each is a flag, not a count: a kernel that finds a violation stores `1` into the flag with a plain
store, the same value from every work item that finds one, so the result does not depend on their
order and the kernel needs no atomics (§0.4 rule 5). On a periodic axis of fewer than four cells or
bins a move of two cells is a move of one the other way, so it is not detected there.
"""
const PRECONDITIONS = (:finite, :short_move, :resort, :sorted)

const FLAG_FINITE = 1
const FLAG_SHORT_MOVE = 2
const FLAG_RESORT = 3
const FLAG_SORTED = 4

"""
    precondition_flags(backend)

A device vector of one `Int32` flag per entry of [`PRECONDITIONS`](@ref), all clear: what
`Workspace(species, grid)` holds as `ws.flags`, and what a caller of [`gather_flux!`](@ref) passes as
its `flags` when it has no workspace.
"""
precondition_flags(backend) = KernelAbstractions.zeros(backend, Int32, length(PRECONDITIONS))

# Set flag `k` where `bad`. `nothing` is a kernel compiled without the check.
@inline flag!(::Nothing, k, bad::Bool) = nothing
@inline function flag!(flags, k, bad::Bool)
    bad && (@inbounds flags[k] = Int32(1))
    return nothing
end

# Whether the cell `c` is more than one cell from `c0` on an axis, periodically on `n`: the step
# of `mod(c0 - c + 1, n)` past 2 that `flux_axis_frame` and `resort_bin` take as -1, 0 or 1. For
# cells in 1:n that is a difference of more than one that is not the wrap, n − 1, without the
# integer division of `mod`.
@inline function long_move(c::NTuple{N,Integer}, c0::NTuple{N,Integer}, n::NTuple{N,Integer}) where {N}
    far = ntuple(Val(N)) do d
        Δ = abs(Int32(c0[d]) - Int32(c[d]))
        (Δ > Int32(1)) & (Δ != Int32(n[d]) - Int32(1))
    end
    return any(far)
end

"""
    PreconditionError(message)

A broken precondition of the engine or of a module that a kernel flagged ([`PRECONDITIONS`](@ref)),
reported by [`check_preconditions`](@ref): the run that set it computed something its contract does
not cover, so its results are not to be trusted.
"""
struct PreconditionError <: Exception
    msg::String
end
Base.showerror(io::IO, e::PreconditionError) = print(io, "PreconditionError: ", e.msg)

const PRECONDITION_TEXT = (
    finite = "the Reference() deposit_flux! read a particle with a weight, an offset or a deposited quantity (or a partial of one) that is not finite, and made the current NaN",
    short_move = "deposit_flux! or gather_flux! read a particle more than one cell from its old position's cell on an axis (the flux takes a move of less than one cell per axis; check the time step against the Courant limit)",
    resort = "resort_by_cell! read a particle more than one bin from its bin at the last sort, or more particles behind the sorted count than the workspace's append (sort_by_cell! instead)",
    sorted = "the Reference() deposit! read a particle outside the bin of its segment (sort_by_cell! first)",
)

"""
    flagged(flags) -> Tuple of Symbol

The names ([`PRECONDITIONS`](@ref)) of the flags that are set, read from the device: a copy to the
host, which waits for the kernels before it. `nothing` (checks off) has none.
"""
flagged(x) = Tuple(flagged_list(x))

# The names of the set flags as a `Vector{Symbol}`, inferred concretely for a caller inside a
# step (`EMNumerics(; checks = :step)`).
flagged_list(::Nothing) = Symbol[]
flagged_list(flags::AbstractVector{Int32}) = flagged_names(Array(flags))
flagged_list(ws::Workspace) = flagged_list(ws.flags)
flagged_names(f::Vector{Int32}) = Symbol[PRECONDITIONS[k] for k in eachindex(PRECONDITIONS) if f[k] != 0]

"""
    check_preconditions(ws_or_flags; name = "") -> nothing

Throw a [`PreconditionError`](@ref) that names every set flag of a workspace (or of a flags vector,
[`precondition_flags`](@ref)) and what broke, prefixed by `name`; nothing when none is set or the
checks are off (`Workspace(...; checks = false)`). A read of device data: call it outside a step
(after a run, or after a step where a caller wants to stop at once). The flags stay set until
[`clear_preconditions!`](@ref).
"""
function check_preconditions(x; name::AbstractString = "")
    f = flagged(x)
    isempty(f) && return nothing
    throw(PreconditionError(precondition_message(name, f)))
end

precondition_message(name, f) = (isempty(name) ? "" : name * ": ") * join((PRECONDITION_TEXT[k] for k in f), "; ")

"""
    clear_preconditions!(ws_or_flags) -> ws_or_flags

Clear every flag (a device fill; nothing with the checks off).
"""
clear_preconditions!(::Nothing) = nothing
clear_preconditions!(flags::AbstractVector{Int32}) = fill!(flags, Int32(0))
clear_preconditions!(ws::Workspace) = (clear_preconditions!(ws.flags); ws)
