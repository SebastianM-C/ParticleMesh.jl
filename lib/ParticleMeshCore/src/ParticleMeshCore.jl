"""
    ParticleMeshCore

The engine core of ParticleMesh.jl: a periodic grid with guard cells, fixed-capacity
structure-of-arrays species with module-declared extras, B-spline shapes of order 1 and 2,
gather, the deposition of a module-supplied quantity and the charge-conserving flux
deposition (Esirkepov), each in a deterministic `Reference` mode and an atomic `Fast` mode,
the flux deposition's transpose `gather_flux!`, the periodic fill/fold pair, a sort by cell, counter-based Philox4x32-10 draws, quiet-start
loading with a momentum distribution (a Gaussian in velocity or in momentum, or Maxwell–Jüttner,
WP-033), the zero-mean periodic prefix sum `cumsum_periodic!`, and the periodic spectral
inverse of the discrete Laplacian `inverse_laplacian_periodic!` with its forward-difference
gradient `gradient_periodic!`.

The engine holds no physics (A9): a physics module composes its own step from these pieces.
All kernels are KernelAbstractions kernels, generic in the element type `T`, with static
shapes and no host-side branching on device data (`docs/plan/architecture-draft.md` §0.4);
every launch takes `workgroupsize = nothing` (the backend default), which selects the launch
shape only; a fixed size the kernel cannot take is refused with an `ArgumentError` (`launcher`).
`N = 1` and `N = 2` are implemented and tested (`N = 2` on the periodic grid, without
the prefix sum, which is `N = 1` only). At `N = 3` the grid, the fill/fold pair, the quiet start,
the sort, the gather, the deposition of a quantity, the charge-conserving flux deposition and the
periodic solve with its gradient are implemented and tested. The pullbacks of the transfers and the
sort (`deposit_pullback!`, `gather_pullback!`, `flux_pullback!` at N = 1 to 3, `sort_pullback!`)
are hand-written reverse-mode adjoints, which the extension on EnzymeCore registers as Enzyme's
reverse rules (WP-077). The contracts are those of `docs/plan/architecture-draft.md` §0.7.
"""
module ParticleMeshCore

using KernelAbstractions
using KernelAbstractions: @kernel, @index, get_backend
import Atomix
import UnsafeAtomics
import Adapt
import AcceleratedKernels as AK

export PeriodicGrid, ncells, cellsize, guards, field, interior, interior_view, linear_cell, cartesian_cell
export Species, capacity, alive_count
export Shape, Linear, Quadratic, Node, Center, order, guard_width, shape_weights, tensor_weights, advance
export fill_guards!, fold_guards!, fill_mirror!, fold_mirror!, mirror_species!, mirrored_place
export Reference, Fast, Atomic, Sorted, accumulation, effective_mode
export Workspace, sort_by_cell!, resort_by_cell!, forget_order!, with_sorted_by_cell, deposit!, gather!, ChargeWeight, CurrentPosition, CellBins, NodeBins, TiledBins, note_shift!
export cumsum_periodic!
export GaussianVelocity, GaussianMomentum, MaxwellJuttner, draws_momentum
export SpectralWorkspace, inverse_laplacian_periodic!, gradient_periodic!
export deposit_flux!, FluxSums, gather_flux!, flux_guard_width, flux_extras, old_cells, old_offsets, store_old_position!
export PRECONDITIONS, PreconditionError, precondition_flags, check_preconditions, clear_preconditions!, flagged
export pullback_quantity!, deposit_pullback!, gather_pullback!, flux_pullback!, sort_pullback!
export philox4x32, uniform_open, box_muller
export load_quiet!, quiet_particle, quiet_particle_2d
public ALIVE

include("launch.jl")
include("grid.jl")
include("species.jl")
include("shapes.jl")
include("bins.jl")
include("guards.jl")
include("philox.jl")
include("loading.jl")
include("momenta.jl")
include("sort.jl")
include("checks.jl")
include("resort.jl")
include("transfers.jl")
include("mesh_ops.jl")
include("spectral.jl")
include("flux.jl")
include("mirror.jl")
include("flux_sums.jl")
include("flux_tiles.jl")
include("pullbacks.jl")
include("flux_gather.jl")

end
