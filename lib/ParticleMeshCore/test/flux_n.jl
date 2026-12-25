# WP-097, the one flux deposition over N: T-1310, T-1313 to T-1315, T-1317 and T-1318 (T-1316 is their rerun on CUDA, gpu.jl);
# WP-127: T-1610, the frame of a particle's weights. The species, grids and quantities are
# those of the flux tests per N (flux_cases.jl, flux2d_cases.jl, flux3d_cases.jl), on grids with 3
# guards, which every shape and stagger below can take.

flux_grid_n(::Val{1}, ::Type{T}) where {T} = PeriodicGrid(10, basetype(T)(1 // 2), 3)
flux_grid_n(::Val{2}, ::Type{T}) where {T} = grid2(T, 3)
flux_grid_n(::Val{3}, ::Type{T}) where {T} = grid3(T, 3; n = N3F)
flux_species_n(::Val{1}, ::Type{T}, grid) where {T} = moved_species(T, grid, 400; seed = 3, dead = (40, 41, 300))
flux_species_n(::Val{2}, ::Type{T}, grid) where {T} = flux_species_2d(T, grid, 400)
flux_species_n(::Val{3}, ::Type{T}, grid) where {T} = flux_species_3d(T, grid, 400)
"The module's quantities of the flux tests at `N`, as `deposit_flux!`'s keywords and as `flux_stencil` takes them."
flux_keywords(::Val{1}) = (; quantity_y = ChargeUy(), quantity_z = ChargeUz())
flux_keywords(::Val{2}) = (; quantity_z = QZ2)
flux_keywords(::Val{3}) = (;)
stencil_quantities(::Val{1}) = Q1
stencil_quantities(::Val{2}) = Q2
stencil_quantities(::Val{3}) = Q3
"The deposition modes (flux.jl's `MODES`, which a group without that file does not load)."
const MODES_N = (Reference(), Fast())
"One stagger on every axis."
staggers(::Val{N}, st) where {N} = ntuple(_ -> st, N)

"""
    flux_case_n(Val(N), T, shape, st; be, into, kw...) -> (; Jx, Jy, Jz, s, ws, grid, dt)

The Reference() flux of the flux tests' species at `N` (400 particles, faces and seams crossed)
into fields of zeros on `be`, or into copies of the three fields `into`, unfolded, from the particles
in the order they were made in; `kw` go to `deposit_flux!`.
"""
function flux_case_n(vN::Val, ::Type{T}, shape, st; be = CPU(), into = nothing, kw...) where {T}
    grid = flux_grid_n(vN, T)
    s = flux_species_n(vN, T, grid)
    ws = Workspace(s, grid; flux = true)
    dt = T(basetype(T)(1 // 4))
    Jx, Jy, Jz = into === nothing ? ntuple(_ -> field(backend, T, grid), 3) : map(copy, into)
    on(be, deposit_flux!, Reference(), Jx, Jy, Jz, s, shape, st, grid, ws; dt, flux_keywords(vN)..., kw...)
    return (; Jx, Jy, Jz, s, ws, grid, dt)
end

"T-1310 on `be`: on the CPU backend the bound of the integers, on a device that of the values' own roundoff."
function body_T1310(be)
    C = tolC("T-1310")
    for (N, types) in ((1, (Float32, Float64)), (2, (Float32, Float64)), (3, (Float32, Float64))), T in types, shape in SHAPES, st1 in STAGGERS
        vN = Val(N)
        st = staggers(vN, st1)
        c = flux_case_n(vN, T, shape, st; be)
        H = flux_by_hand(c.s, shape, st, c.grid, c.dt, stencil_quantities(vN))
        steps = integer_step(c.s, c.grid, c.dt, stencil_quantities(vN))
        @test all(J -> any(!iszero, J), (c.Jx, c.Jy, c.Jz))
        worst = maximum(1:3) do k
            j, h, a, m = (c.Jx, c.Jy, c.Jz)[k], H.J[k], H.K[k], H.M[k]
            # K roundings to an integer, half a unit each, and the conversion's to T (one for Float32, three for Float64)
            scale(I) = be isa CPU ? eps(T) * abs(h[I]) * (T === Float64 ? 1.5 : 0.5) + a[I] * steps[k] / 2 : eps(T) * m[I]
            maximum(I -> iszero(a[I]) ? (iszero(j[I]) ? 0.0 : Inf) : iszero(j[I]) && iszero(h[I]) ? 0.0 : Float64(abs(j[I] - h[I]) / scale(I)), eachindex(h))
        end
        @test record!(be isa CPU ? "T-1310 integers" : "T-1310", T, worst, be) <= (be isa CPU ? 1 : C)
    end
end

@testset "T-1310 the Reference flux is the exact sum of its particles' values, rounded once, to within half a unit of its integers per value, N = 1, 2 and 3 [A4, WP-097, WP-116]" begin
    body_T1310(CPU())
end

"T-1318 on `be`: the Reference flux into fields that hold values, against those values plus the flux into zeros, bit for bit."
function body_T1318(be)
    for (N, types) in ((1, TYPES), (2, TYPES), (3, (Float32, D3))), T in types
        vN = Val(N)
        st = staggers(vN, Node())
        zero_run = flux_case_n(vN, T, Quadratic, st; be)
        # values of the size of the flux's on every node, the guards included, different in the three fields
        into = ntuple(c -> map(k -> seeded(T, ((37k + 11c) % 64 - 31) / 16), LinearIndices(zero_run.Jx)), 3)
        c = flux_case_n(vN, T, Quadratic, st; be, into)
        J0 = (zero_run.Jx, zero_run.Jy, zero_run.Jz)
        @test all(J -> any(!iszero, J), J0)
        # one addition per node: the field's value plus the node's sum
        @test same_bits.((c.Jx, c.Jy, c.Jz), map((a, j) -> a .+ j, into, J0)) == (true, true, true)
    end
end

@testset "T-1318 the Reference flux adds to the fields it is given, at N = 1, 2 and 3: each node's value plus the node's sum, in one addition [A4, WP-097]" begin
    body_T1318(CPU())
end

# One work item per slot: store a position as the old one and read it back.
@kernel function old_position_kernel!(ok, s, c, δ)
    i = @index(Global, Linear)
    store_old_position!(s, i, c, δ)
    c0, δ0 = ParticleMeshCore.old_position(s, i)
    @inbounds ok[i] = c0 == c && δ0 == δ
end

@testset "T-1313 the position before the step has one naming at every N: the extras old_cell_d and old_offset_d, read and written through the engine's accessors, on the host and in a kernel [A9, WP-097]" begin
    for T in TYPES
        @test flux_extras(T, 1) == (old_cell_1 = Int32, old_offset_1 = T)
        @test flux_extras(T, 2) == (old_cell_1 = Int32, old_cell_2 = Int32, old_offset_1 = T, old_offset_2 = T)
        @test keys(flux_extras(T, 3)) == (:old_cell_1, :old_cell_2, :old_cell_3, :old_offset_1, :old_offset_2, :old_offset_3)
        for N in 1:3
            s = Species(backend, T, 6; q = -1, m = 1, N, extras = merge(flux_extras(T, N), (tag = Int32,)))
            @test ParticleMeshCore.has_flux_extras(s)
            @test all(d -> old_cells(s)[d] === getfield(s.extras, Symbol(:old_cell_, d)), 1:N)
            @test all(d -> old_offsets(s)[d] === getfield(s.extras, Symbol(:old_offset_, d)), 1:N)
            @test length(old_cells(s)) == length(old_offsets(s)) == N
            c, δ = ntuple(d -> Int32(2d + 1), N), ntuple(d -> seeded(T, d / 8), N)
            ok = fill(false, capacity(s))
            old_position_kernel!(backend)(ok, s, c, δ; ndrange = capacity(s))
            KernelAbstractions.synchronize(backend)
            @test all(ok)
            @test all(d -> all(==(c[d]), old_cells(s)[d]) && all(x -> x === δ[d], old_offsets(s)[d]), 1:N)
            @test ParticleMeshCore.old_position(s, 3) === (c, δ)
            # the extras follow the sort, like every array of the species
            grid = PeriodicGrid(ntuple(_ -> 8, N), ntuple(_ -> basetype(T)(1 // 2), N), 3)
            fill!(s.status, ParticleMeshCore.ALIVE); fill!(s.count, Int32(6))
            foreach(d -> (s.cell[d] .= Int32[6, 5, 4, 3, 2, 1]; old_cells(s)[d] .= Int32[6, 5, 4, 3, 2, 1]), 1:N)
            sort_by_cell!(s, grid, Workspace(s, grid))
            @test all(d -> old_cells(s)[d] == s.cell[d] == Int32[1, 2, 3, 4, 5, 6], 1:N)
        end
    end
    @test_throws ArgumentError flux_extras(Float32, 0)
    @test_throws ArgumentError flux_extras(Float32, 4)
    # a species without them, or with other names for them, is refused by name before any launch
    grid = flux_grid_n(Val(1), Float64)
    J = ntuple(_ -> field(backend, Float64, grid), 3)
    for extras in (NamedTuple(), (old_cell = Int32, old_offset = Float64), (old_cell_1 = Int32,), (old_offset_1 = Float64,))
        s = test_species(Float64, grid, 50; extras)
        @test !ParticleMeshCore.has_flux_extras(s)
        @test_throws r"reads the old position" deposit_flux!(Fast(), J..., s, Quadratic, Node(), grid, Workspace(s, grid); dt = 0.25,
                                                             flux_keywords(Val(1))...)
    end
end

@testset "T-1314 deposit_flux! is one method over N with one set of argument checks: ρ's stagger per axis, a quantity for each component out of the resolved space and for no other, integer sums of the grid and element type for Reference [A9, WP-097]" begin
    # one definition each (a default argument and a kernel's constructors are methods of the same line)
    definitions(f) = length(unique(m -> (m.file, m.line), methods(f)))
    @test length(methods(deposit_flux!)) == 2                              # over a tuple of species, and one species as a tuple of one
    @test definitions(ParticleMeshCore.flux_stencil) == 1
    @test definitions(ParticleMeshCore.flux_kernel!) == 1                  # the kernel of both modes
    for N in 1:3
        vN = Val(N)
        grid = flux_grid_n(vN, Float64)
        s = flux_species_n(vN, Float64, grid)
        st = staggers(vN, Node())
        J = ntuple(_ -> field(backend, Float64, grid), 3)
        kw = flux_keywords(vN)
        ws = Workspace(s, grid; flux = true)
        flux(mode = Reference(), w = ws; st = st, shape = Quadratic, kw...) = deposit_flux!(mode, J..., s, shape, st, grid, w; dt = 0.25, kw...)
        @test flux(; kw...) === J
        # a quantity for every component out of the resolved space, and for no other
        for k in keys(kw)
            @test_throws r"needs quantity" flux(; Base.structdiff(kw, NamedTuple{(k,)})...)
        end
        for k in setdiff((:quantity_y, :quantity_z), keys(kw))
            @test_throws r"takes no quantity" flux(; kw..., NamedTuple{(k,)}((ChargeWeight(),))...)
        end
        # ρ's stagger: one per axis (the Stagger itself at N = 1 only)
        @test_throws ArgumentError flux(; st = ntuple(_ -> Node(), N + 1), kw...)
        N > 1 && @test_throws ArgumentError flux(; st = Node(), kw...)
        # Reference() needs integer sums, of this grid and element type; Fast() needs none
        @test_throws r"needs the workspace's integer sums" flux(Reference(), Workspace(s, grid); kw...)
        other = PeriodicGrid(grid.n .+ 1, grid.dx, guards(grid))
        for sums in (FluxSums(s, other), FluxSums(backend, Float32, grid), FluxSums(backend, Dual{Nothing,Float64,1}, grid))
            @test_throws r"built for another grid or element type" flux(Reference(), Workspace(s, grid; flux = sums); kw...)
        end
        @test_throws ArgumentError Workspace(s, grid; flux = (Quadratic, st))
        @test flux(Fast(), Workspace(s, grid); kw...) === J
    end
    # the guards: the widest need among the axes (order 2 needs 3 at Node(), 2 at Center()), in both modes
    g2 = grid2(Float64, 2)
    s2 = flux_species_2d(Float64, g2, 20)
    J2 = ntuple(_ -> field(backend, Float64, g2), 3)
    for st in ((Node(), Center()), (Center(), Node())), mode in MODES_N
        @test_throws r"needs 3 guard cells" deposit_flux!(mode, J2..., s2, Quadratic, st, g2, Workspace(s2, g2); dt = 0.25, quantity_z = QZ2)
    end
    @test deposit_flux!(Fast(), J2..., s2, Quadratic, (Center(), Center()), g2, Workspace(s2, g2); dt = 0.25, quantity_z = QZ2) === J2
    # at N = 1 the deposit takes ρ's stagger as the Stagger or as a 1-tuple, to the same bits
    grid = flux_grid_n(Val(1), Float32)
    runs = map((Center(), (Center(),))) do dst
        s = flux_species_n(Val(1), Float32, grid)
        J = ntuple(_ -> field(backend, Float32, grid), 3)
        deposit_flux!(Reference(), J..., s, Quadratic, dst, grid, Workspace(s, grid; flux = true); dt = 0.25f0, flux_keywords(Val(1))...)
    end
    @test all(same_bits.(runs...))
    # an element type without scalars is refused by name (its sums cannot be made)
    @test_throws r"adds Float32, Float64 and ForwardDiff.Duals of them as integers, not Float16" FluxSums(backend, Float16, grid)
end

@testset "T-1315 the N = 1 flux stencil compiles to straight-line code, with no call left out of line, for every element type [A7, A8, WP-097]" begin
    for T in (TYPES..., Dual{Nothing,Float64,2}), shape in SHAPES, st in STAGGERS
        @test isempty(stencil_calls(T, shape, (st,), Q1))
    end
end

if isempty(VERSION.prerelease)
    @eval using JET
    @testset "T-1317 deposit_flux! runs without runtime dispatch at N = 1, 2 and 3, Reference() and Fast(), Float32 and Dual{Float32,3} [A8, WP-097]" begin
        for N in 1:3, T in (Float32, D3), shape in SHAPES
            vN = Val(N)
            grid = flux_grid_n(vN, T)
            s = flux_species_n(vN, T, grid)
            st = staggers(vN, Node())
            ws = Workspace(s, grid; flux = true)
            J = ntuple(_ -> field(backend, T, grid), 3)
            dt = T(basetype(T)(1 // 4))
            kw = flux_keywords(vN)
            types = (typeof(J), typeof(s), typeof(grid), typeof(ws))
            for mode in MODES_N
                flux = (J, s, grid, ws) -> deposit_flux!(mode, J..., s, shape, st, grid, ws; dt, kw...)
                rep = JET.report_opt(flux, types; target_modules = (ParticleMeshCore,))
                reports = JET.get_reports(rep)
                isempty(reports) || (println("N = $N, $T, $shape, $mode"); show(stdout, MIME"text/plain"(), rep))
                @test isempty(reports)
            end
        end
    end
else
    println("T-1317 skipped: JET runs on released Julia versions only (this is $(VERSION))")
end

# --- T-1610: the frame of a particle's weights ----------------------------------------------------

# The old stencil's first node relative to the new cell by its definition, with the periodic step from cell to cell,
# and the values `w` of a stencil from node `first` on, on the frame's `P + 2` nodes from node `f` on.
frame_step(c0, c, n) = mod(c0 - c + 1, n) - 1
on_nodes(w, first, f, P) = ntuple(m -> (k = f + m - first; 1 <= k <= length(w) ? w[k] : zero(w[1])), P + 2)

@testset "T-1610 a particle's old and new weights and slopes lie on the nodes of its frame that their stencils reach, for every move of less than a cell, also across the seam and on the smallest grid; for a longer one the frame stays in the guards [A4, WP-097, WP-127]" begin
    PM = ParticleMeshCore
    for T in TYPES, shape in SHAPES, st in STAGGERS
        P, g = PM.order(shape), flux_guard_width(shape, st)
        moves = Set{NTuple{2,Bool}}()
        for n in (2g, 2g + 1, 10), c0 in 1:n, δ0 in 0:1//16:15//16, Δ in -15//16:1//16:15//16
            x = c0 - 1 + δ0 + Δ
            c, δ = mod(floor(Int, x), n) + 1, x - floor(x)
            a, b = seeded(T, Float64(δ)), seeded(T, Float64(δ0))
            f, Wo, Wn = PM.flux_axis_frame(shape, st, Int32(c), a, Int32(c0), b, Int32(n))
            dWo, dWn = PM.flux_axis_slopes(shape, st, Int32(c), a, Int32(c0), b, Int32(n))
            (f1, w1), (fo, w0) = PM.shape_weights(shape, st, a), PM.shape_weights(shape, st, b)
            f0 = fo + frame_step(c0, c, n)
            ok = f == min(f0, f1) && abs(f0 - f1) <= 1 && Wo === on_nodes(w0, f0, f, P) && Wn === on_nodes(w1, f1, f, P) &&
                 dWo === on_nodes(last(PM.shape_slopes(shape, st, b)), f0, f, P) && dWn === on_nodes(last(PM.shape_slopes(shape, st, a)), f1, f, P) &&
                 PM.flux_full(shape, st, Int32(c), a, Int32(c0), b, Int32(n)) == (f0 != f1)
            ok || @test (T, shape, st, n, c0, δ0, Δ) === nothing
            push!(moves, (f0 < f1, f0 > f1))
        end
        @test length(moves) == 3                                                 # both ways and none
        reached(c, δ, c0, δ0, n) = (f = first(PM.flux_axis_frame(shape, st, Int32(c), T(δ), Int32(c0), T(δ0), Int32(n))); -g <= f && f + P + 1 <= g)
        @test all(((c, c0, δ, δ0),) -> reached(c, δ, c0, δ0, 10), Iterators.product(1:10, 1:10, (0, 0.4, 0.6, 0.99), (0, 0.4, 0.6, 0.99)))
    end
end
