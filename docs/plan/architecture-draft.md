# ParticleMesh: architecture draft

Companion to `landscape-and-requirements.md`. §0.1 to §0.6 and the goals and decisions in `docs/goals/` are binding, §0.7 holds the engine contracts written from the spike's code (A0) and the proposals still open; §0 is derived work and changes through pull requests like any other plan text, while `docs/goals/` changes only with the owner.

Constraints:
- keep a symbolic-numeric angle possible without blocking on it;
- start with Cartesian 2D, reach multi-GPU 3D eventually, quasi-3D RZ optional;
- about 3 parameters with ForwardDiff first; find out later where Enzyme and Reactant help;
- prototype on the local RTX 4080 SUPER, produce on rented datacenter GPUs (MI300X or NVIDIA instances, through EDM's campaign backends);
- objective design and gradient-versus-Bayesian are discussed separately (not covered here);
- long term (A9) a generic particle–mesh framework and a showcase and stress test for Julia and Reactant compiler technology, with modular physics, a path to EDM integration and possible connections to Molly.jl; LWFA is the first physics module, not the definition of the package (§0).

Prior work this builds on (ElectronDynamicsModels.jl): MTK component models compiled to eight ODEs, KernelAbstractions kernels portable across NVIDIA and AMD, electron sharding across eight datacenter GPUs at 98% kernel efficiency, the Landau–Lifshitz force generated symbolically for any field, the run-manifest provenance layer, and the outlook naming differentiability of the field kernels as the next step.

## 0. Scope: a generic particle–mesh framework

Scope (A9): long term the package is a showcase and stress test for Julia and Reactant compiler technology, the physics is modular so it can be extended and perhaps integrate with EDM, and connections to packages such as Molly.jl are worth exploring. All of it is long term. The near-term plan (2D LWFA, ForwardDiff with about three parameters, KernelAbstractions on the 4080) stands. What §0 fixes now is only what would be expensive to retrofit: the split between engine and physics modules, the rules that keep the Reactant path open, and the name.

### 0.1 Engine and physics modules

The engine owns what every particle–mesh method shares: particle sets (SoA, fixed capacity, alive mask, cell sorting and compaction), structured grids with staggering and guard cells, the two transfers particle→mesh (deposition) and mesh→particle (gather) with shape functions, mesh operators (stencils, FFT-based solves), the time-loop harness, the diagnostics machinery (saving and callbacks; the physical quantities are the module's), checkpointing, the parallel exchange, and the differentiation and backend machinery. A physics module supplies the specific content: which quantities are deposited, which mesh equations are solved, which force acts on a particle and which pusher integrates it, which sources and boundaries exist.

| Module | Deposit | Mesh solve | Gather / force | Pusher | Status |
|---|---|---|---|---|---|
| Electromagnetic PIC (`ParticleMeshElectromagnetic`) | current through the engine's charge-conserving `deposit_flux!` (Esirkepov), optionally charge | Yee FDTD or the low-dispersion M4 (WP-079), absorbing layers (the matched layer, WP-027, and a convolutional PML, WP-034), binomial filter | E, B at the particle; Lorentz force | Boris | the self-consistent Maxwell–Vlasov module, phases 1–3; exists for N = 1 and N = 2 periodic (WP-014: Yee, relativistic Boris, the module's step, the three 1D cases; WP-023: the 2D3V step, oblique Landau and 2D Weibel against theory, Smilei and PIConGPU; WP-026: the laser antenna; WP-029: the binomial current filter; WP-027: open transverse boundaries through an absorbing layer; WP-028: the moving window; WP-034: the convolutional PML) and N = 3 (WP-042: the 3D3V step; WP-072: open y and z; WP-073: the laser antenna) |
| Laser–plasma (LWFA, `Wakefields`), built on the electromagnetic module | as the electromagnetic module | as the electromagnetic module, plus the moving window and the laser antenna | as the electromagnetic module | Boris | first application, phases 1–3 |
| Electrostatic cases (Landau damping, two-stream, the JAX-in-Cell and ParticleInCell.jl set) | as the electromagnetic module | as the electromagnetic module, with no transverse fields | as the electromagnetic module | Boris | not a module (A9): edge cases of the electromagnetic module, as Smilei runs them; the 1D electrostatic spike of WP-010 is their first reference |
| Test particles in prescribed fields | none | none (analytic fields from LaserTypes.jl / EDM evaluators) | MTK-generated forces incl. radiation reaction | Boris or per-particle RK | the EDM integration path (L3); first as the "external field" source inside the LWFA module |
| Envelope (ponderomotive) laser | susceptibility | envelope equation plus Yee for the wake | ponderomotive force, |a|²-corrected γ | modified Boris | phase 5 (B2) |
| Pairwise and P³M corrections | charge (long-range part) | Poisson / Ewald mesh part | mesh force plus short-range pairwise force | Verlet family | the Molly.jl bridge, long term (§0.3) |

Only the LWFA module has a schedule. The table exists so that the engine's interfaces are shaped by more than one module from the start, which is the cheap part; the electromagnetic module is the proof that the split holds (A9), and the electrostatic cases test it in the limit of no transverse fields.

Interface sketch. The main integration goal is SciML (A9); Molly compatibility is a nice-to-have, not a design driver (§0.3). So the container is a problem-like object that SciML can `solve` through the `DiscreteProblem`/`FunctionMap` harness (§0.6), parameters follow the SciML conventions (`p`, MTK parameter identities, `remake`), diagnostics are callbacks or saved states, and the reduced models of the ladder are ordinary SciML problems. Within that frame the vocabulary is close to Molly's, because both are particle codes: a container holding species, grids and fields; "interactions" as the pluggable unit in three kinds: mesh-mediated (deposit → solve → gather, the PIC kind), pairwise (short-range, needs a neighbour structure, the MD kind) and external (analytic fields and forces, the EDM kind); a `step!` that composes them; loggers for diagnostics; a simulator type that owns the time loop. Element type `T`, dimension `N` and the array type (hence the backend) are type parameters of the container, as decided in A8; unit handling stays in the user layer (A1), which also matches Molly's experience that units and differentiable simulation do not mix.

### 0.2 The compiler showcase and stress test

The same kernel source should run on three execution paths: (i) KernelAbstractions native on CUDA and ROCm, the production path of phases 1–3; (ii) Reactant, where the same KA kernels are traced, raised to StableHLO, fused with the surrounding array program, sharded across devices and differentiated by Enzyme-MLIR; (iii) Enzyme on the native path.

Verified mechanism (Reactant 0.2.289 sources; 0.2.303 registered): `ReactantKernelAbstractionsExt` defines `ReactantBackend <: KA.GPU`; `KA.get_backend` of a traced or concrete Reactant array returns it; a kernel launch inside `@compile` is captured through `Reactant.ka_with_reactant`; CUDA.jl must be loaded for kernel compilation even without an NVIDIA device; raising is automatic on TPU and opt-in (`raise=true`) elsewhere; AD of kernels inside Reactant works only on raised kernels (`raise=true, raise_first=true`); the docs state that not every class of kernel is raisable yet. Sharding needs the IFRT runtime preference, `Sharding.Mesh` plus `NamedSharding`, arrays created with `to_rarray(; sharding)`, communication inserted by the compiler, one compiled function per sharding, multi-host supported.

The precedent is Oceananigans: `OceananigansReactantExt` defines the `ReactantState` architecture whose `device` is Reactant's `ReactantBackend`, and its `Distributed(::ReactantState)` builds a `Sharding.Mesh` over `(:x, :y[, :z])`; DJ4Oceananigans (JuliaCon 2026) reports accurate Enzyme+Reactant gradients on several configurations and runs on CPU, GPU and TPU; the FOSDEM talk shows the model retargeted to thousands of TPUs. Oceananigans is a stencil code. A particle–mesh code stresses exactly what stencils do not:

- data-dependent indexing in gather and deposition (scatter with collisions: atomics on the native path, scatter-add or sort plus segmented reduction on the raised path);
- sorting, compaction and injection at fixed capacity (dynamic particle counts expressed through masks and a count scalar, no `push!` or `resize!` inside a traced step);
- the moving window (index shift of fields, refill at the front) and, under sharding, particle migration between shards next to halo exchange;
- mixed precision and compensated accumulation;
- reverse mode through scatter and gather over a long loop with checkpointing (the open Reactant regressions #3589, #3550, #3276 sit precisely here);
- compile time of a full step with a dozen kernels.

Deliverable of this angle: a particle-workload benchmark and correctness suite (gather, both deposition variants, sort and compaction, window shift, halo plus migration, one full step, one gradient) run on KA-CUDA, Reactant-CUDA and Reactant-CPU, with a run manifest next to each result (F3) and failures turned into upstream issues with minimal reproducers. It has value for the Julia ecosystem independent of the LWFA result, the way Oceananigans serves as Reactant's stencil benchmark.

### 0.3 Molly.jl: a nice-to-have compatibility target, not a design driver

Decision (A9): the main integration goal is SciML; Molly compatibility is a nice-to-have, kept in case other interesting physics comes up; do not design around it. What follows is therefore reference material and a list of things not to preclude.

Molly 0.23.3 (verified from its documentation and its sources): `System` holds `atoms`, `coords`, `velocities`, `boundary`, `pairwise_inters`, `specific_inter_lists`, `general_inters`, `neighbor_finder`, `loggers`, `constraints`; general interactions implement the AtomsCalculators `forces!` interface and `System` implements the AtomsBase `AbstractSystem` interface; simulators (`VelocityVerlet`, `Langevin`, ...) run through `simulate!`; the backend follows the array type (a CUDA fast path in `MollyCUDAExt`, a KernelAbstractions path for all backends); long-range electrostatics are the `Ewald` and `PME` general interactions, and PME is itself a particle–mesh method with KA kernels; reverse-mode differentiable simulation goes through `MollyEnzymeExt` with `autodiff(set_runtime_activity(Reverse), loss, ...)`, forward mode exists, memory is named as the limit (Checkpointing.jl suggested), loggers are ignored by AD, units are unsupported in differentiable runs, velocity Verlet in NVE gives exploding gradients, adjoint sensitivity is not available, and the stated golden rule is to check against finite differences.

To take now: the container / interaction / simulator / logger vocabulary, the array-type-selects-backend convention, and Molly's AD lessons (chunked losses, loggers outside the differentiated path, finite-difference checks as a gate) for L2. To explore later: (a) exposing a particle–mesh field solve as an AtomsCalculators general interaction so Molly can use it as a long-range solver, and conversely using Molly's pairwise interactions and neighbour finders as the short-range part of a P³M scheme here; (b) a shared benchmark on deposition and gather kernels, since PME and PIC deposition are the same operation; (c) whether a species here can present an AtomsBase-compatible view. None of it is scheduled; it is recorded so the interfaces do not preclude it.

### 0.4 Rules that keep the Reactant path open at no cost

1. Static shapes: fixed-capacity particle buffers, an alive mask and a count; injection and the moving window write into free slots; compaction is a stable partition within the same buffer. No data-dependent allocation inside `step!`.
2. The step is a pure function of (state, parameters) with its buffers passed explicitly: no globals, no host-side branching on device data (branch on static configuration only).
3. Both deposition modes are first-class and tested for equality: floating-point atomics (`Fast()`), whose sums depend on the order of the adds, and `Reference()`, whose bits do not: the flux in 64-bit integer atomics (item 13), the scalar `deposit!` by sort plus segmented reduction, which has no atomics at all. The raised path may also use scatter-add; its determinism with floating-point values is a measurement, not an assumption, and with integers it follows from the arithmetic.
4. Scalar indexing never appears outside kernels; allocations go through `similar` or `KernelAbstractions.allocate`, so Reactant's traced `allocate` applies.
5. Reference kernels use only patterns the raiser handles: index arithmetic, loads and stores, scalar math; no shared-memory or warp-intrinsic tricks. Optimized native variants may exist behind the same interface.
6. Parameters are arrays or scalars of `T`, never baked into closures, so Enzyme-MLIR can see them.
7. A Reactant CPU smoke test runs in CI once Reactant is unparked (A9; §0.7): each kernel compiled with `@compile` and compared with the native CPU result, growing to one step of the electromagnetic module as it lands, first on an electrostatic case with no transverse fields and then with the full fields (A9: there is no electrostatic module). It needs no GPU, so the cloud sessions can run it. Until then no package depends on Reactant, and rules 1 to 6 keep every kernel ready for it. Once it runs, its failures are handled as A9 prescribes: our kernel is fixed, Reactant itself is parked.
8. The AD strategy sits behind an interface (`jvp(step!, state, params, seeds)`, later `vjp`): the native path implements it with arrays of duals (§4), the Reactant path with Enzyme-MLIR forward mode on the raised program. User code does not see the difference.

Long term and unscheduled: TPU runs, multi-host sharding, reverse mode over the full loop on Reactant, P³M and Molly interoperability, EDM symbolic forces inside raised kernels (B6 extended: can an MTK-generated force be raised?).

### 0.5 Problem description separated from numerical implementation

Rationale (A10) for keeping the symbolic connection: it enforces a separation of concerns between the description of the problem and its numerical implementation. That turns the symbolic front-end (L3) from a door kept open into the mechanism behind a design principle: a physics module should be expressible as a problem description (species with their equations of motion and forces as MTK systems; the mesh equations as a `PDESystem` or an equation type; sources and boundaries as data), and the numerical implementation (shape functions, Yee versus FEM versus DG, pusher, deposition variant, backend) should be a separate choice that leaves the description untouched. Hand-written kernels remain the production path; the principle fixes what the kernel interfaces must look like so that generated code can replace them one slot at a time.

Numerical backends this admits for the mesh-solve slot, with an assessment:

- Yee FDTD as hand-written KA kernels (phases 1 to 3) and MOL's `staggered_groups` fused update (verified GPU-safe; §5 and the landscape notes).
- FEM through an expected MOL Ferrite backend (nothing public as of 2026-10-30, so timing is unknown; Ferrite 1.7.0 is the current release). Assessment: an unstructured FEM Poisson or Maxwell solve is what geometry-heavy electrostatic problems need (electrodes, structures), not what LWFA needs (structured box, moving window, GPU throughput, charge-conserving deposition matched to the Yee stagger); GPU assembly in Ferrite could not be verified. Value: a second mesh backend that proves the slot and the description/implementation split, for geometry-heavy electrostatic problems, which no planned module covers (A9: the electromagnetic module is the only one); no role in the LWFA module.
- DG through Trixi.jl: the inspected copy (0.11.1; 0.17.18 registered) carries a 1D Maxwell equation type; DG-PIC is an established method family, but charge conservation and the particle–mesh coupling on DG meshes are a research topic of their own, and Trixi's GPU support (TrixiCUDA, CUDA-only, unregistered; a multi-GPU prototype) is not at the level of the KA path. Value: a third mesh backend and the precedent of `semidiscretize` turning a mesh solver into an `ODEProblem` right-hand side; not for the first module.
- Fast multipole as a mesh-free alternative for the long-range slot: FastMultipole.jl 2.3.0 (BYU FLOW Lab; Laplace kernel, CPU-parallel expansions, CUDA only for the direct interactions, ForwardDiff- and ReverseDiff-compatible per its README) and ExaFMMt.jl 0.1.2 (wrapper). Not needed for LWFA; relevant only if a pairwise or gravity module wants long-range sums without a mesh.
- TrixiParticles.jl 0.5.3 (SPH with KA kernels on NVIDIA, AMD and Apple per the March 2026 poster and the JuliaCon 2026 talk) and PointNeighbors.jl 0.6.7 (`GridNeighborhoodSearch` with `FullGridCellList` marked GPU-compatible, GPU support still "work in progress"): precedents for a KA particle framework whose coupled particle systems form one `Semidiscretization`, and a candidate neighbour search for the pairwise and P³M slot (§0.3) to compare with the engine's own cell sorting. SPH itself is a different physics (fluids whose particles carry the state) and enters only if a module wants it.

### 0.6 Time integration on Reactant: the harness ties the ladder together

`sciml-reuse.md` §1 wraps the hand-written step in a `DiscreteProblem` with `FunctionMap` (OrdinaryDiffEq) or `SimpleFunctionMap` (SimpleDiffEq), and the reduced models of the ladder are ODE problems. Two facts make this harness the natural Reactant entry point: SimpleDiffEq already runs under Reactant (prior work, to be reused), and OrdinaryDiffEq PR #4436 "Share ordinary solver paths with Reactant" (a draft; what it changes and its status are in the landscape table, `landscape-and-requirements.md` §3) makes explicit solves inside Reactant compilation run the ordinary `solve!` loop, with untraceable options throwing before tracing. So on the Reactant path the PIC step runs under `SimpleFunctionMap` or a `@trace` loop now, and under the shared OrdinaryDiffEq loop once #4436 lands (whether it covers `FunctionMap` is part of the B9 spike). The level-0 and level-1 reduced models run on Reactant through the same solvers, so the whole ladder, not only the PIC core, sits on the compiler path. Diagnostics then live outside the traced solve, as saved states or as reductions inside the step; Molly's lesson that loggers are ignored by AD applies.

### 0.7 Engine core: contracts

Each contract states what the engine guarantees and the tests that hold it, and changes only together with its code and tests; signatures, keywords and measurements are in the docstrings and in the reports they name. Code: `lib/ParticleMeshCore/src`; tests and tolerances: `lib/ParticleMeshCore/test`. N = 1, 2 and 3 are implemented on one periodic device (contract 11 is N = 1 only).

What the engine is. The physics-free pieces: species, the grid and its guards, the transfers between particles and mesh, the sort, loading and mesh operators. It names no physics (T-171) and owns no `System`, `State` or `step!`: a physics module composes its own step from these pieces in its own order (§0.1, A10). The electrostatic cases run through the electromagnetic module with no transverse fields (A9; T-213 to T-215).

The contracts:

1. **Grid.** `PeriodicGrid{N,T}`: `n_d` cells of size `dx_d` per axis and one guard width `g` per side; a field is a column-major array of size `n .+ 2g` with interior index `i ↦ i + g`, and cells linearize column-major, axis 1 fastest (T-261). Periodicity is the engine's; what happens at a bounded edge is the module's.
2. **Species.** A structure of arrays at fixed capacity (§0.4 rule 1): per resolved axis an `Int32` cell and a `T` offset in `[0, 1)`, three components `u` whose meaning the module sets, the weight `w`, `status` (alive or free), a one-element device `count`, per-species `q` and `m`, and module-declared `extras` at capacity.
3. **Position advance.** `advance` keeps the offset in `[0, 1)` and wraps the cell per axis, exactly for dyadic moves, through seams and corners, and for `Dual`, whose cell carries no partials (T-138, T-261).
4. **Shapes.** `Shape{P}` with a stagger `Node()` or `Center()` per axis; the weights sum to one, and an N-dimensional weight is the product of the 1D weights in axis order, bit for bit (T-130, T-262).
5. **Guards.** `fill_guards!` copies the periodic images into the guards and `fold_guards!` adds the guards into the interior and zeroes them; they are adjoints (T-133, T-263). Depositions write into the guards, then fold.
6. **Gather.** `gather!` reproduces constant and multilinear fields (T-131, T-264); per-axis shapes and order 0 are allowed for a gather (T-990), which sums along axis 1 first, then axis 2, then axis 3 (T-1660).
7. **Deposition.** `deposit!` adds a module-supplied quantity of every alive particle (q·w by default); the total is kept, it is the adjoint of `gather!`, and `Dual` weights give exact partials (T-132, T-134, T-140, T-174, T-175). `Reference()` sums per node in a fixed order after `sort_by_cell!` and is bitwise across reruns, thread counts and launch shapes (A4; T-174, T-177, T-266); `Fast()` adds with atomics; the two agree within `C·eps(T)·Σ|contributions|` (T-135, T-265).
8. **Accumulation trait.** `accumulation(T)` says whether a type's adds can be floating-point atomics: Float32 and Float64; every other type takes `Reference()` in both modes (`effective_mode`). The scalar `deposit!` then needs nothing of the type (A8, T-345); the flux needs its `scalars`, which the engine has for Float32, Float64 and, in an extension, `Dual`s of them, and refuses other types.
9. **Sort.** `sort_by_cell!` sorts by the unique key `cell·capacity + slot`, so the permutation does not depend on the algorithm, the backend or the thread count; it moves every core array and extra and writes the per-cell segments and the alive count (T-136, T-173, T-266, T-920 to T-924). A step that sorts before its push asks for less: `lean` moves the core arrays of the alive particles alone, and `position` sorts by the place the push is about to give them (T-1630, T-1631). Its scratch is a `Workspace` allocated once.
10. **Loading.** `load_quiet!` puts `ppc` particles per cell on a fixed lattice, draws from Philox4x32-10 keyed by seed, stream and cell, so a seed means the same on every backend (A4, T-139), and sets the weights from the density, so parameters enter through the weights only (A3, T-267). A cell's draws do not depend on which call loads it (T-470); the momentum distributions are isbits objects (T-530 to T-538).
11. **Periodic prefix sum.** `cumsum_periodic!` gives the zero-mean periodic antiderivative to `C·eps(T)·n·max|a|` in an association order fixed by the operator, so it is bitwise across reruns, thread counts and launch shapes (T-172, T-177, T-192, T-197).
12. **Launch keyword.** Every engine launch takes `workgroupsize = nothing`, the backend's default; it selects the launch shape only and never changes the Reference bits (T-113, T-177, T-192, T-196, T-266, T-312).
13. **Charge-conserving flux.** `deposit_flux!` deposits Esirkepov's current of one step at N = 1, 2 and 3 from the old position that the module stores in the extras of `flux_extras` before its push (T-1313, T-1314). With ρ from `deposit!` of the same shape and stagger, discrete continuity holds at every node to `C·eps(T)·max|ρ|/dt`, in both modes, at orders 1 and 2, every stagger and every required element type (T-110, T-300, T-940), measured with up to a few tens of particles per cell (#621). The sums of J, the reduction to fewer dimensions, Reference against Fast, the Reference bits, exact `Dual` partials, C¹ in the displacement at order 2, zero current at rest and flat allocation are T-111 to T-117, T-301 to T-309 and T-941 to T-949, on CUDA T-946. Preconditions: a move of less than one cell per step and axis, at least 3 cells per axis and `flux_guard_width` guards (checked). `Reference()` adds each value as `round(x·2^k)`, an `Int64` (two for a `Float64`, one set per scalar of a `Dual`), into the `FluxSums` of the `Workspace`: exact sums of the rounded values, so the same bits for any order of the slots, any launch shape and thread count, with or without a sort (T-1310, T-1494). Per component and scalar, k is the largest power of two with which the slots of the species in the call times a bound on every particle's values stay below 2^62, so no sum overflows whatever the particles do (T-1495); the slots enter through the power of two above them, so a buffer of another size changes the bits only across one. At 2^23 slots a value is resolved to 2^-37 of the largest particle's bound. A tuple of species is one deposit with one set of scales and one conversion to floats: the bits of one species with all the particles (T-1634). With a workspace whose bins are `TiledBins`, the sort orders the particles by tiles of cells and a tile's workgroups, several where it is crowded (WP-127), sum its particles' integers in shared memory before they add them to the grid's: the same bits on the CPU backend, wherever the particles have gone since the sort (T-1560, T-1566), and faster where many particles share a node (WP-122). `gather_flux!` is its transpose: `Σ J·E` equals `Σ quantity·output` in both modes (T-1000 to T-1004).
14. **Periodic spectral inverse of the discrete Laplacian.** `inverse_laplacian_periodic!` solves `L φ = s − mean(s)` with the Yee-consistent symbol, and `gradient_periodic!` gives `G = ∇φ` on the Yee faces, so a module takes `E = G` for `div E = ρ` (T-310, T-311, T-313, T-881). Each transform sums its line serially in a fixed order, so the result is bitwise across reruns, thread counts and launch shapes (T-312), and `Dual` partials are the solve of the partials (T-314). It costs O(`prod(n)·Σ_d n_d`) and is meant for the field at t = 0 (`reports/wp-021-periodic-solve-2d.md`); FFTW is not used, since it takes only Float32 and Float64.

The electromagnetic module (`lib/ParticleMeshElectromagnetic`) owns the step and its order, composed from the contracts above.

- Layout: `field_layout(Val(N))`, the Yee layout with ρ on the primal nodes, at N = 2 the one the Smilei and PIConGPU sources state (`reports/wp-022-yee-nd.md`, T-880). The momenta are γv.
- Problem and numerics are separate types (A10): an `EMProblem` names no kernel, and an `EMNumerics` chooses the shape, the deposition mode, the pusher, the mesh solver, the current, the filter and the absorbers.
- State and parameters (WP-055, WP-056): `EMParams` holds every number the run reads of the problem (A3) and the state holds no copy of one, so one state runs whichever parameters it is handed, duals included (T-730 to T-734). `evolved(state)` lists what a run evolves; with the step index it is a complete restart, bitwise in Reference mode, and the SciML harness's partition (T-740 to T-744).
- The step: `initialize!` and `step!` are one method each over N (WP-057), and N = 1 runs the engine's N-axis kernels and the step's own, with the kinetic energy the fixed chunks' sums at every N; only the initial field is per N (WP-109). A step observes, sorts one time in `sort_every` (T-1393), pushes, deposits and folds J, filters it, and runs the mesh solve, which walks a tuple of `FieldModifier`s (the antennas, the absorbers, the window's edges) and with the empty tuple is the periodic solve bit for bit (T-750 to T-752, T-759).
- What holds: Gauss's law and ∇·B to roundoff after every step without a re-solve, in both modes, every element type and N = 1 to 3 (T-212, T-360, T-950); the Yee solver's discrete dispersion, energy and stability (T-320 to T-329), with the Courant limit checked by the state constructor (T-326); a run invariant along an axis is the run with one dimension fewer (T-361, T-953); the Reference step is bitwise across reruns, thread counts and launch shapes (T-363, T-952); Landau and Weibel rates agree with linear theory (T-364, T-365, T-954).
- Sources and boundaries, each a modifier or a numerics choice with its report: the laser antenna (WP-026, WP-073; T-400 to T-409, T-1020 to T-1029), the binomial filter (WP-029; T-440 to T-444), the absorbing layer and the PML of an open axis (WP-027, WP-034, WP-072; T-450 to T-457, T-540 to T-548, T-1010 to T-1015), the moving window and its back PML (WP-028, WP-074; T-470 to T-479, T-570, T-590, T-1030), field ionization (WP-059, WP-075; T-1040), and the mirror plane at an axis' lower face, for half of a box that is symmetric about it (`:mirror`, `MirrorEdges` over the engine's `fill_mirror!`, `fold_mirror!` and `mirror_species!`; WP-125; T-1590 to T-1597). Parameters enter through the sources and the weights only (A3).

Element types (A8). The required matrix is Float32, Float64 and `Dual{Float32,3}`, all through the same kernels, and every test above runs it where it applies. State and workspaces are built in the execution element type, which is enough for ForwardDiff. Bitwise reproducibility holds per element type and backend (A4); the value part of a `Dual` run is not the primal run bit for bit, so comparisons across element types use measured tolerances.

Acceptance (A7). Exact identities are held to `C·eps(T)` scaled by the problem size, with `C` measured and proposed in each package's `test/tolerances.toml`. Allocation per call of every engine operation, and of the module's whole step, does not grow with the particle count or the grid (T-144, T-268, T-315, T-220). The finite-difference floor of a gradient check is defined by the test helper `fd_scan` (`lib/ParticleMeshCore/test/helpers.jl`): central quotients over at least five steps, the floor the spread of three neighbouring quotients minimised over the scan, in Float64, the Reference mode and one seed on both sides (T-176, T-219).

Reactant (§0.4, A9). Every kernel above keeps rules 1 to 6; the likeliest to need work once Reactant is unparked are the scalar Reference deposition's data-dependent segment loops, the flux deposition's 64-bit integer atomics, the one-work-item `cumsum_periodic!` and AcceleratedKernels' sort. None is tested under Reactant yet.

Proposals, not yet tested in code: one element type per array, so that accumulators may differ from particles (B5); `fill`, `fold` and `exchange` as the three communication points that later carry the multi-device exchange.

## 1. Layering

The rule: the hot loop is plain numeric kernels over typed arrays; everything symbolic generates code that plugs into those kernels, never the other way around. That is the EDM pattern applied to a grid code.

```
L4  Optimization / campaigns     Optimization.jl, BO baseline, run manifests, cloud (EDM backends)
L3  Symbolic front-end (opt.)    MTK particle models → force kernels; MOL staggered groups → Maxwell update;
                                 LaserTypes.jl / Symbolics expressions → laser & density kernels; parameter identities
L2  Differentiation              forward mode on arrays of `ForwardDiff.Dual`, the reference mode's deposition for them (A8);
                                 Enzyme forward/reverse on kernels; Reactant path: same KA kernels traced, raised, sharded (smoke test once Reactant is unparked, A9)
L1  Parallel layout              PeriodicGrid{N} with guard cells, slab/block decomposition, halo + particle exchange,
                                 moving window as a global shift; single device → multi-device node → MPI
L0  Core numerics                SoA fields and particles, KernelAbstractions kernels: gather, push, deposit,
                                 Yee E/B, filter, inject, absorb; generic in N (§0.7); physics modules plug in via §0.1
```

The layers describe the whole stack, engine and physics modules together; which pieces are the engine's is fixed in §0.7. L0 and L1 have no symbolic dependency and are the first deliverable. L3 is an optional package extension that reuses EDM. The engine/module split of §0.1 cuts across the layers: the engine is the L0–L2 machinery, a physics module is a set of L0 kernels (and, through L3, their generators) plugged into the interaction interfaces.

## 2. Core numerics (L0)

This section lists the kernels of the whole stack, not of the engine: the engine holds the physics-free transfers, the sort, guards, loading and mesh operators (§0.7), and Yee, Boris, the filter, absorbing layers, injection and the window belong to the electromagnetic and LWFA modules.

Data layout
- Fields: one `AbstractArray{T,N}` per component, its stagger an `NTuple{N,Stagger}` (§0.7), guard cells sized by the shape-function order (§0.7). The components are the module's: the electromagnetic module declares Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz and optionally ρ with Yee staggers. In 2D3V all field and momentum components exist and vary only along the two resolved axes, as in Smilei and PIConGPU; the grid is `PeriodicGrid{2}` and the collapsed axis is not stored (§0.7), which keeps one kernel source for N = 1, 2, 3.
- Particles (per species): SoA buffers with `cell::Int32` per resolved axis plus an in-cell offset `T` in [0, 1) per resolved axis, momentum `T × 3`, weight, alive mask, optional tag (§0.7). The cell+offset split is what keeps FP32 usable over a long moving window (PIConGPU layout); FP32 is required on the 4080 SUPER (FP64 at 1/64 rate), FP64 is available on rented datacenter GPUs (MI300X, NVIDIA data-center cards). `T` is a type parameter throughout and is chosen at the user level; nothing assumes Float64 or Float32. The same kernels run every element type of A8's required matrix (§0.7); the deposition kernel selects its accumulation path by a trait on `T` (atomics for primitive types, the sorted segmented reduction for every other type (§0.7)). See `docs/goals/A8-element-type.md`.
- Fixed-capacity buffers with periodic compaction and cell sorting (supercells). The step sorts one time in `sort_every` (4 by default), before its push and by the cells the push is about to bring the particles to, so that the old positions the deposition needs do not move with them (WP-129), for the memory locality of the gather and the deposition and, where `EMNumerics(; tile)` asks for it, for a deposition tile by tile in shared memory; sorting also enables a scalar deposition without atomics (segmented reduction), which matters for the Reactant path.

Kernels (KernelAbstractions, `foreachindex` style as in EDM)
- `gather!`: tensor-product shape functions (order 2 or 3; order 1 only for tests, its kinks hurt gradients), per-component staggering.
- `push_particles!` (the module's hook, §0.7): Boris by default in the electromagnetic module; the force term is a pluggable callable so that L3 can substitute an MTK-generated force (Lorentz + Landau–Lifshitz, later quantum corrections). For non-Lorentz forces a generic RK/implicit per-particle step replaces Boris.
- `deposit_flux!` (engine, §0.7 contract 13), which the electromagnetic module calls for the current: Esirkepov, N = 1, 2 and 3; floating-point atomics only on primitive components, integer sums otherwise (§0.7).
- `yee_E!`, `yee_B!`: curl stencils over guard cells; Lehe or PSATD solver later for numerical Cherenkov.
- `filter!` (binomial), `absorb!` (PML or simple damping layers), `inject!` (plasma at the window front, laser antenna at a plane), `window_shift!`.
- Time loop: the module's `step!` is the unit (the engine owns none, §0.7). Tests drive it with `run!`, a plain loop; runs drive it through the `DiscreteProblem`/`FunctionMap` harness of §0.6, which supplies saved states and `remake`. No ODE integrator acts inside the step: the harness only calls it at fixed steps (§0.7).

Validation targets: Landau damping, two-stream, Weibel (JAX-in-Cell set), 1D wake against the analytic nonlinear wake, 2D LWFA against Smilei and PIConGPU (containerized setups exist), energy and charge conservation.

## 3. Parallel layout (L1): 2D now, multi-GPU 3D later

- The multi-device grid carries a global extent, a local block, and guard regions; every N stays single-device for now (§0.7). Single-device runs use the same code with a no-op exchange.
- Decomposition: start with a 1D slab decomposition along the propagation axis. It matches the moving window (ranks form a ring; the window advance is a whole-cell shift where the front rank injects and the back rank drops), keeps halo exchange one-dimensional, and already covers one node of eight GPUs. 3D block decomposition and load balancing (particles concentrate in the bubble and bunch) come after.
- Exchange primitive: `fill_guards!(fields, grid, gstate)`, its adjoint `fold_guards!(fields, grid, gstate)` after deposition, and `exchange_particles!(species, grid)` as the only communication points (§0.7); on a single device they implement periodic axes and nothing else. Implementations in order: none (single device); device-to-device copies between devices of one node driven by one Julia task per device (EDM's sharding pattern, generalized from "split the electrons" to "split the domain"); CUDA-aware MPI.jl for multi-node. ImplicitGlobalGrid.jl is a candidate for the structured-grid halo part (GPU-aware MPI, CUDA and AMDGPU); particle migration is ours.
- Vendor portability stays free through KernelAbstractions plus GPUDiagnostics.jl, so the MI300X cloud route remains open.
- Prototyping without a multi-GPU box: run the decomposition on the KA CPU backend with MPI on a many-core CPU, or several ranks on one GPU, before renting a multi-GPU instance.

### On skipping quasi-3D

RZ with azimuthal modes is a separate numerics path (cylindrical Maxwell, mode-decomposed deposition) that does not advance the multi-GPU 3D goal. The cost reducer that keeps Cartesian geometry and the same kernels is the laser envelope (ponderomotive guiding center) model: it removes the λ₀ resolution along the propagation axis, 10 to 30 times fewer cells, and the ponderomotive force is smoother than the resolved laser oscillation, which is good for gradients. Suggested path: 2D full PIC → 2D envelope → 3D envelope on one node → 3D full PIC for production checks. Validity (a₀ up to a few, pulse length much larger than λ₀) covers the LWFA regime of interest.

## 4. Differentiation (L2)

### Forward mode with about 3 parameters (phase 1)

- Field and particle arrays hold `ForwardDiff.Dual{Tag,T,P}` elements, and every kernel runs on them unchanged (A8). Atomics on `Dual` structs are not available, so deposition takes `Reference()` for them in both modes (`effective_mode`): the current in integer sums, one per scalar. A plain `T` runs the primal code with no overhead.
- Cost: memory and FLOPs scale as `P + 1`. A 2D run at 2048 × 512 cells, 16 particles per cell, FP32, P = 3 needs roughly 2 GB for particles, which fits the 4080.
- Which parameters are active is a setup-time decision (a₀, w₀ or τ, n₀, focus position, ramp length). Through L3 these are symbolic parameter identities, so "active parameter" is a tag on the MTK parameter and the tangent seeding is generated, not hand-written.
- Noise and non-smoothness (cell crossings, injection events) are discussed with the objective; the layout above is neutral to that discussion.

### Where Enzyme helps

- Enzyme forward mode with `BatchDuplicated` shadows over the same SoA layout could replace the hand-rolled Dual load/store with less code and possibly better register use. Worth a phase 2 comparison on `push_particles!`.
- Reverse mode becomes necessary when the parameter count grows (pulse shaping with 10 to 100 spectral coefficients, a spline- or network-parameterized density profile). Plan: `Enzyme.autodiff(Reverse, step!, ...)` per time step with a checkpointing schedule over the loop (store full state every k steps, recompute in between), custom rules for `deposit_flux!` if Enzyme does not handle the atomics (its adjoint is a gather, easy to write by hand). Open Enzyme-on-CUDA bugs as of Oct 2026 (`cis` in kernels, `fill!`, tape types) are tracked in the landscape notes; none is a blocker for forward mode.
- Enzyme on MTK-generated scalar force functions is well-trodden; the L3 symbolic force is not a risk for AD.

### Where Reactant helps

- Reactant compiles whole Julia array programs to XLA with Enzyme-MLIR for both AD modes, supports `@trace` loops with automatic checkpointing, and has multi-device sharding. A PIC written as array operations (sort, segmented reduction for deposition, gather by indexing, stencil broadcasts) would get fusion, sharding and reverse mode in one go. That is the JAX-in-Cell route and the most direct bridge to the symbolic layer, because generated array code (including MOL's fused staggered update) can be traced.
- Risks as of Oct 2026: gather/scatter under reverse mode has open correctness and performance regressions, compile times, and control-flow restrictions. Since A9 Reactant is a declared long-term target, not an experiment, and the mechanism is verified (§0.2): the KA kernels are traced through `ReactantBackend` and raised, so no array rewrite is needed; the deposition stays available with floating-point atomics and with integer sums so the raised path is a backend, not a rewrite; AD inside Reactant works only on raised kernels, so forward mode on that path is Enzyme-MLIR forward over the raised program, while the Dual layout above stays the native-path implementation behind the `jvp` interface (§0.4, rule 8). Whether `Dual`-valued locals inside a kernel survive raising is untested and part of the B9 spike. The first Reactant target is the 1D3V level, where parity with JAX-in-Cell is a day's work; Reactant on CPU needs no GPU, so a smoke test belongs in CI as soon as Reactant is unparked (A9: parked until it supports GPUCompiler 2 and KernelAbstractions 0.10).

## 5. Symbolic front-end (L3): the door kept open

The principle this layer serves is stated in §0.5: the symbolic layer is how problem description and numerical implementation are kept apart, which is why it stays in the design even though hand-written kernels are the production path.

What EDM already gives, and how it maps onto PIC:

| EDM today | ParticleMesh use |
|---|---|
| `ChargedParticle(external_field, radiation_model)` composed from `ParticleDynamics`, `EMFieldDynamics`, forces | same components with a `GridField` input in place of `external_field`: E and B at the particle are kernel inputs; `mtkcompile` + `build_function` yield a device-callable force or RHS |
| Landau–Lifshitz generated for any field | radiation reaction in the pusher for free; quantum-corrected LL later as one more component |
| LaserTypes.jl fields, unit systems | laser antenna/initial fields and density profiles as symbolic expressions compiled to kernels; SI/natural units handled once. The antenna's pulse shapes (spectral phase, near field, aberration modes) live meanwhile in `PulseShapes`, a submodule of the electromagnetic module that depends on nothing of ParticleMesh, so it can move upstream once LaserTypes evaluates its fields as isbits, cache-free, generic-`T` functions (WP-066) |
| parameters via SymbolicIndexingInterface, tunables | the active-parameter set for the tangent layer |
| run manifests, campaigns, dashboard | unchanged |

On the grid side, MOL's `staggered_groups` with `scalarize_single_element_regions = false` produces resolution-independent fused-broadcast Yee updates that run on the GPU (measured in `landscape-and-requirements.md` §4.1). It can be an alternative Maxwell backend behind the same `yee_E!`/`yee_B!` interface once (a) a constructor from the `System` avoids the `DAEProblem` residual build (§4.1 there; a small MOL PR), (b) current sources and guard-cell exchange are added. ModelingToolkit #5139 would extend this to arbitrary array models; worth tracking, not worth waiting for.

What this buys: composable physics models, units, documentation value, and symbolic parameter identities for AD; what it costs: nothing on the hot loop, since the generated code is scalar per particle or fused per slice.

## 6. Hardware mapping

| Stage | Machine | Precision | Notes |
|---|---|---|---|
| L0/L1 development, 1D and 2D | local 4080, KA CPU backend for tests | FP32 (FP64 for CPU reference) | 16 GB limits 2D with P = 3 to ~10⁷ particles |
| 2D campaigns, envelope 2D/3D prototypes | local 4080, or a rented single-GPU instance when 16 GB is not enough | FP32 | consumer cards keep the FP64 caveat |
| 3D, multi-GPU, production | rented multi-GPU instance (MI300X via KA/ROCm, or NVIDIA) | FP64 available | slab decomposition over one instance's devices first, MPI later |

## 7. Suggested order of work

1. L0 core, dims-generic, CPU backend, 1D3V and 2D3V, benchmark suite (JAX-in-Cell set), bitwise-reproducible runs with manifests; the engine/module split proven by the electromagnetic module, with the electrostatic cases as its edge cases (A9); the §0.4 Reactant rules in every kernel, with the smoke test once Reactant is unparked (A9).
2. CUDA backend on the 4080; 2D LWFA with moving window, laser antenna, density ramp, test bunch; cross-check against Smilei.
3. Tangent layer with P = 3; gradient checks against finite differences (common seeds) at 1D and 2D.
4. L3 spike: EDM `ChargedParticle` with `GridField` → force kernel; MOL staggered Yee as alternative backend.
5. Envelope model in 2D, then 3D on one node with slab decomposition.
6. Enzyme forward comparison; the Reactant stress-test suite (§0.2) on CPU and on the 4080, then 2D on Reactant-CUDA; reverse mode with checkpointing for a many-parameter objective.

Open points, deferred by decision (open-items D): the objective and the gradient-versus-Bayesian question; both only touch L4 and the diagnostics hooks, not the layering above.

Which SciML pieces each layer reuses, with what was verified in the package sources, is in `sciml-reuse.md`.
