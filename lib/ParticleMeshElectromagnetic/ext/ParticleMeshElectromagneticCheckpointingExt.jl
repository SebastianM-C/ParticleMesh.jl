"""
    ParticleMeshElectromagneticCheckpointingExt

A storage backend for Checkpointing.jl's schemes over a `StepBody` loop body (WP-080, WP-114):
`EvolvedStorage`, which `checkpoint_storage` returns. It implements Checkpointing.jl's storage
interface (`save!`, `load!`, `similar`, `length`, as its own `ArrayStorage` and `HDF5Storage` do):
a checkpoint is a copy of the `evolved` arrays of the body's state, allocated at the first store
into a slot and copied into after that, and a restore is `restore!`. And the working copy of a
`StepBody` (`checkpoint_alloc`, `checkpoint_copy!`): a `StepBody` over `working_state`, the evolved
arrays alone (WP-086).
"""
module ParticleMeshElectromagneticCheckpointingExt

using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: StepBody, evolved, restore!, copy_arrays!, working_state
using KernelAbstractions: get_backend, pagelock!
import Checkpointing
using Checkpointing: AbstractStorage

"""
    EvolvedStorage{FT,H}(checkpoints)

Checkpoints of the `evolved` arrays of the state of a `StepBody` of type `FT`, `checkpoints`
slots, on the state's backend (`H = false`) or in host memory (`H = true`). Each slot is `nothing`
until the first store into it, then a tuple of arrays in `evolved`'s order. A scheme builds it
with `FT = Nothing` and takes its own with `similar(storage, FT)` once it knows the loop body,
which refuses any body but a `StepBody`.
"""
struct EvolvedStorage{FT,H} <: AbstractStorage
    slots::Vector{Any}
end
EvolvedStorage{FT,H}(checkpoints::Integer) where {FT,H} = EvolvedStorage{FT,H}(Vector{Any}(nothing, checkpoints))

function Base.similar(s::EvolvedStorage{<:Any,H}, ::Type{FT}) where {FT,H}
    FT <: StepBody ||
        throw(ArgumentError("checkpoint_storage: the loop body is a $FT, not a StepBody; its checkpoints are the evolved arrays " *
                            "of the state of a StepBody, `checkpoint_for(StepBody(state, Ref(p)), scheme, 1:n)`"))
    return EvolvedStorage{FT,H}(length(s.slots))
end
Base.ndims(::Type{<:EvolvedStorage}) = 1
Base.size(s::EvolvedStorage) = size(s.slots)
Base.length(s::EvolvedStorage) = length(s.slots)

ParticleMeshElectromagnetic.checkpoint_storage(; host::Bool = false) = EvolvedStorage{FT,host} where {FT}

save_copy(a, ::Val{false}) = copy(a)
# page-locked, so that a GPU copies into and out of a host slot directly
function save_copy(a, ::Val{true})
    h = Array{eltype(a)}(undef, size(a))
    isempty(h) || pagelock!(get_backend(a), h)
    return copyto!(h, a)
end

function Checkpointing.save!(s::EvolvedStorage{FT,H}, body::FT, i::Integer) where {FT<:StepBody,H}
    checkbounds(s.slots, i)
    slot = s.slots[i]
    if slot === nothing
        s.slots[i] = map(a -> save_copy(a, Val(H)), evolved(body.state))
    else
        copy_arrays!(slot, evolved(body.state))
    end
    return s
end

function Checkpointing.load!(body::FT, s::EvolvedStorage{FT}, i::Integer) where {FT<:StepBody}
    checkbounds(s.slots, i)
    slot = s.slots[i]
    slot === nothing && throw(ArgumentError("checkpoint_storage: checkpoint $i was restored before it was stored"))
    restore!(body.state, slot)
    return body
end

# The reverse sweep's working copy of a `StepBody`: `Revolve` takes one at the first u-turn and
# `Periodic` at the end of its forward sweep, and each steps it through the reverse sweep;
# `ArrayStorage` (`Periodic`'s steps inside a period) takes its slots so.
# Of the state only the evolved arrays are new (`working_state`); the function and the parameters'
# reference are the body's.
Checkpointing.checkpoint_alloc(b::StepBody) = StepBody(b.f, working_state(b.state), b.params)

function Checkpointing.checkpoint_copy!(dst::StepBody, src::StepBody)
    dst === src || restore!(dst.state, evolved(src.state))
    return dst
end

end
