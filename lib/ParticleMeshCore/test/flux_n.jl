# WP-097, the one flux deposition over N: T-1310 to T-1315, T-1317 and T-1318 (T-1316 is their rerun on CUDA, gpu.jl). The species, grids and quantities are
# those of the flux tests per N (flux_cases.jl, flux2d_cases.jl, flux3d_cases.jl), on grids with 3
# guards, which every shape, stagger and bins choice below can take.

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
    flux_case_n(Val(N), T, shape, st; bins, be, flux_layout, into, kw...) -> (; Jx, Jy, Jz, s, ws, grid, dt)

The Reference() flux of the flux tests' species at `N` (400 particles, faces and seams crossed)
into fields of zeros on `be`, or into copies of the three fields `into`, unfolded, sorted by
`bins`; `kw` go to `deposit_flux!`.
"""
function flux_case_n(vN::Val, ::Type{T}, shape, st; bins = CellBins(), be = CPU(), flux_layout = ParticleMeshCore.flux_patch_layout(backend),
                     into = nothing, kw...) where {T}
    grid = flux_grid_n(vN, T)
    s = flux_species_n(vN, T, grid)
    ws = Workspace(s, grid; flux = (shape, st), flux_layout, bins)
    on(be, sort_by_cell!, s, grid, ws)
    dt = T(basetype(T)(1 // 4))
    Jx, Jy, Jz = into === nothing ? ntuple(_ -> field(backend, T, grid), 3) : map(copy, into)
    on(be, deposit_flux!, Reference(), Jx, Jy, Jz, s, shape, st, grid, ws; dt, flux_keywords(vN)..., kw...)
    return (; Jx, Jy, Jz, s, ws, grid, dt)
end

"T-1310's sums in the stated order on `be`: bit for bit on the CPU backend, to roundoff of the particles' values per node on a device."
function body_T1310(be)
    C = tolC("T-1310")
    for (N, types) in ((1, TYPES), (2, TYPES), (3, (Float32,))), T in types, shape in SHAPES, st1 in STAGGERS, nodebins in (false, true)
        N == 3 && !(shape === Quadratic && st1 isa Node) && continue      # every 3D case is T-945's
        vN = Val(N)
        st = staggers(vN, st1)
        bins = nodebins ? NodeBins(shape, st) : CellBins()
        c = flux_case_n(vN, T, shape, st; bins, be)
        H = reference_by_hand(c, shape, st, bins, stencil_quantities(vN))
        if be isa CPU
            @test same_bits.(H, (c.Jx, c.Jy, c.Jz)) == (true, true, true)
        else
            # the scale: per node, the sum over the particles whose bin frame holds it of the particle's |value| there, or of
            # its largest |value| where the node is outside the particle's own frame (zeros and the roundoff tail), as T-946's
            A = reference_by_hand(c, shape, st, bins, stencil_quantities(vN); bound = true)
            worst = maximum(zip(H, (c.Jx, c.Jy, c.Jz), A)) do (h, j, a)
                maximum(k -> iszero(a[k]) ? (iszero(h[k]) && iszero(j[k]) ? 0.0 : Inf) : Float64(absdiff(h[k], j[k]) / (base_eps(T) * a[k])), eachindex(h))
            end
            @test record!("T-1310", T, worst, be) <= C
        end
        @test all(J -> any(!iszero, J), (c.Jx, c.Jy, c.Jz))
    end
end

@testset "T-1310 the Reference flux is one sum in one order at N = 1, 2 and 3: per bin its particles' values in slot order from zero, per node the bins in increasing index, and at N = 1 a bin's patch holds its 3M - 1 sums [A4, WP-097]" begin
    body_T1310(CPU())
    # The N = 1 patch: one column per bin, Jx's M - 1 values, then Jy's and Jz's M, each the sum
    # of the bin's particles in slot order from zero; an empty bin holds zeros.
    for T in TYPES, shape in SHAPES, st in STAGGERS, bins in (CellBins(), NodeBins(shape, st))
        c = flux_case_n(Val(1), T, shape, (st,); bins)
        (; s, ws, grid) = c
        M = only(ParticleMeshCore.flux_widths(shape, (st,), bins))
        K = ParticleMeshCore.flux_patch_values(shape, (st,), bins)
        @test K == 3M - 1 && size(ws.flux_patch) == (K, ncells(grid))
        sx = map(h -> h / c.dt, grid.dx)
        same, filled = true, 0
        for L in 1:ncells(grid)
            acc = zeros(T, K)
            for i in ws.seg_start[L]:ws.seg_stop[L]
                _, D, j = ParticleMeshCore.flux_stencil(s, i, shape, (st,), Int32.(grid.n), sx, Q1, bin_frame(bins))
                @test D == ((M - 1,), (M,), (M,))
                acc .+= T[j[1]..., j[2]..., j[3]...]
            end
            filled += ws.seg_stop[L] >= ws.seg_start[L]
            same &= same_bits(ws.flux_patch[:, L], acc)
        end
        @test same && filled == ncells(grid)
    end
    # a workspace is reused every step: an empty bin's column is overwritten with zeros
    grid = flux_grid_n(Val(1), Float64)
    s = flux_species_n(Val(1), Float64, grid)
    foreach(i -> s.cell[1][i] == 4 && (s.status[i] = ParticleMeshCore.FREE), 1:capacity(s))
    ws = Workspace(s, grid; flux = (Quadratic, Node()))
    sort_by_cell!(s, grid, ws)
    fill!(ws.flux_patch, 1.0)
    J = ntuple(_ -> field(backend, Float64, grid), 3)
    deposit_flux!(Reference(), J..., s, Quadratic, Node(), grid, ws; dt = 0.25, flux_keywords(Val(1))...)
    @test ws.seg_stop[4] < ws.seg_start[4] && all(iszero, ws.flux_patch[:, 4]) && any(!iszero, ws.flux_patch[:, 5])
end

"T-1311's frames at N = 1 on the host: per alive particle and wider frame, against its own frame."
function body_T1311()
    C = tolC("T-1311")
    for T in TYPES, shape in SHAPES, st in STAGGERS
        P = order(shape)
        grid = flux_grid_n(Val(1), T)
        s = flux_species_n(Val(1), T, grid)
        n = Int32.(grid.n)
        sx = map(h -> h / T(basetype(T)(1 // 4)), grid.dx)
        frames = (ParticleMeshCore.CellFrame(), ParticleMeshCore.BinFrame(NodeBins(shape, st)), ParticleMeshCore.BinFrame(NodeBins(Quadratic, Node())),
                  ParticleMeshCore.BinFrame(NodeBins(Linear, Center())))
        shared, zeros_ok, hits, tails, worst = true, true, 0, 0, 0.0
        for i in 1:capacity(s), frame in frames
            s.status[i] == ParticleMeshCore.ALIVE || continue
            VW = particle_values(s, i, shape, (st,), n, sx, Q1, frame)
            VP = particle_values(s, i, shape, (st,), n, sx, Q1, ParticleMeshCore.ParticleFrame())
            @test map(v -> v[2], VP) == ((P + 1,), (P + 2,), (P + 2,))
            for C3 in 1:3
                (lo, D, v), (f, DP, vp) = VW[C3], VP[C3]
                @test lo[1] <= f[1] && f[1] + DP[1] <= lo[1] + D[1]            # the wider frame holds the particle's
                scale = C3 == 1 ? absmax(s.q * s.w[i] * sx[1]) : absmax(Q1[C3](s, i))
                for k in 1:D[1]
                    m = k + lo[1] - f[1]                                       # the node in the particle's frame
                    if 1 <= m <= DP[1]
                        shared &= same_bits([v[k]], [vp[m]])
                        hits += 1
                    elseif C3 == 1 && m > DP[1]
                        # past the particle's frame along the axis of Jx: the prefix sum of all ΔS, roundoff
                        tails += 1
                        worst = max(worst, absmax(v[k]) / (base_eps(T) * scale))
                    else
                        zeros_ok &= iszero(v[k])
                    end
                end
            end
        end
        @test shared && zeros_ok
        @test hits > 0 && tails > 0
        @test record!("T-1311", T, worst) <= C
    end
end

@testset "T-1311 at N = 1 a particle's values are the same bits in the cell's frame, a node bin's and its own, and the wider frame's other nodes hold exact zeros or, past it along x, the roundoff of the sum of all weight changes [A4, A7, WP-097]" begin
    body_T1311()
end

"T-1312's launches on `be`: every split against the default; on the CPU backend also the patch and both layouts (`on` builds a device workspace of its own, in the device's layout)."
function body_T1312(be)
    SM, CM = ParticleMeshCore.StencilMajor(), ParticleMeshCore.CellMajor()
    cases = ((1, TYPES, SHAPES, ((; components = 1), (; components = 2), (; components = 3), (; planes = 1), (; planes = 2), (; planes = 1, components = 1))),
             (2, (Float32, D3), (Quadratic,), ((; planes = 1), (; planes = 2), (; planes = 7), (; planes = 1, components = 1))),
             (3, (Float32,), (Quadratic,), ((; components = 1),)))
    for (N, types, shapes, splits) in cases, T in types, shape in shapes, nodebins in (false, true)
        vN = Val(N)
        st = staggers(vN, Node())
        bins = nodebins ? NodeBins(shape, st) : CellBins()
        ref = flux_case_n(vN, T, shape, st; bins, be, flux_layout = SM)
        @test all(J -> any(!iszero, J), (ref.Jx, ref.Jy, ref.Jz))
        for kw in splits
            c = flux_case_n(vN, T, shape, st; bins, be, flux_layout = SM, kw...)
            @test same_bits.((c.Jx, c.Jy, c.Jz), (ref.Jx, ref.Jy, ref.Jz)) == (true, true, true)
            be isa CPU && @test same_bits(c.ws.flux_patch, ref.ws.flux_patch)
        end
        be isa CPU || continue
        c = flux_case_n(vN, T, shape, st; bins, be, flux_layout = CM)
        @test same_bits.((c.Jx, c.Jy, c.Jz), (ref.Jx, ref.Jy, ref.Jz)) == (true, true, true)
        @test same_bits(permutedims(c.ws.flux_patch), ref.ws.flux_patch)
    end
end

@testset "T-1312 the Reference flux gives the same bits and the same patch for every split of its per-bin launches (components, planes) and both patch layouts, N = 1, 2 and 3 [A4, WP-097]" begin
    body_T1312(CPU())
    # the splits a launch can take, as the driver forms them: ranges (component, offset, first value, values)
    FL = ParticleMeshCore.flux_launches
    @test FL(Float32, Val(1), (1, 2, 3), (0, 5, 11), ((5,), (6,), (6,)), nothing, nothing) == [((1, 0, 0, 5), (2, 5, 0, 6), (3, 11, 0, 6))]
    @test FL(Float32, Val(1), (1, 2, 3), (0, 5, 11), ((5,), (6,), (6,)), 2, nothing) == [((1, 0, 0, 5), (2, 5, 0, 6)), ((3, 11, 0, 6),)]
    @test FL(Float32, Val(1), (1, 2, 3), (0, 5, 11), ((5,), (6,), (6,)), nothing, 4) ==
          [((1, 0, 0, 4),), ((1, 0, 4, 1),), ((2, 5, 0, 4),), ((2, 5, 4, 2),), ((3, 11, 0, 4),), ((3, 11, 4, 2),)]
    @test FL(D3, Val(3), (2,), (0,), ((4, 5, 5), (5, 4, 5), (5, 5, 4)), nothing, nothing) == [((2, 0, 0, 40),), ((2, 0, 40, 40),), ((2, 0, 80, 20),)]
    @test ParticleMeshCore.flux_patch_groups(Val(1)) == ParticleMeshCore.flux_patch_groups(Val(2)) == ((1, 2, 3),)
    @test ParticleMeshCore.flux_patch_groups(Val(3)) == ((1,), (2,), (3,))
    # the plan: per group of components the patch holds together, its launches and then its one reduction (component, node counts, offset)
    FP = ParticleMeshCore.flux_plan
    @test FP(Float32, Val(1), ((5,), (6,), (6,)), nothing, nothing) ==
          (((((1, 0, 0, 5), (2, 5, 0, 6), (3, 11, 0, 6)),), ((1, (5,), 0), (2, (6,), 5), (3, (6,), 11))),)
    @test FP(Float64, Val(2), ((6, 6), (6, 6), (6, 6)), 2, nothing) ==
          (((((1, 0, 0, 36), (2, 36, 0, 36)), ((3, 72, 0, 36),)), ((1, (6, 6), 0), (2, (6, 6), 36), (3, (6, 6), 72))),)
    d3 = ((4, 5, 5), (5, 4, 5), (5, 5, 4))
    @test FP(D3, Val(3), d3, nothing, nothing) == (((((1, 0, 0, 40),), ((1, 0, 40, 40),), ((1, 0, 80, 20),)), ((1, (4, 5, 5), 0),)),
                                                   ((((2, 0, 0, 40),), ((2, 0, 40, 40),), ((2, 0, 80, 20),)), ((2, (5, 4, 5), 0),)),
                                                   ((((3, 0, 0, 50),), ((3, 0, 50, 50),)), ((3, (5, 5, 4), 0),)))
    @test ParticleMeshCore.default_flux_plan(D3, Val(3), d3) === FP(D3, Val(3), d3, nothing, nothing)
    # the node counts the plan is formed from: a component has one node fewer along its own axis than the frame, except in
    # the cell's or a bin's frame at N = 2, which keeps that closing column
    PD, CL = ParticleMeshCore.flux_patch_dims, ParticleMeshCore.closing
    nb(N) = NodeBins(Quadratic, staggers(Val(N), Node()))
    @test PD(Quadratic, (Node(),)) == ((5,), (6,), (6,)) && PD(Quadratic, (Node(),), nb(1)) == ((4,), (5,), (5,))
    @test PD(Quadratic, (Node(), Node())) == ((6, 6), (6, 6), (6, 6)) && PD(Quadratic, (Node(), Node()), nb(2)) == ((5, 5), (5, 5), (5, 5))
    @test PD(Quadratic, (Node(), Node(), Node())) == ((5, 6, 6), (6, 5, 6), (6, 6, 5)) && PD(Quadratic, (Node(), Node(), Node()), nb(3)) == d3
    @test PD(Linear, (Center(), Node())) == ((5, 4), (5, 4), (5, 4)) && PD(Linear, (Center(),)) == ((4,), (5,), (5,))
    for N in 1:3
        @test CL(ParticleMeshCore.ParticleFrame(), Val(N)) === Val(false)
        @test CL(ParticleMeshCore.CellFrame(), Val(N)) === CL(ParticleMeshCore.BinFrame(nb(N)), Val(N)) === Val(N == 2)
    end
end

"T-1318 on `be`: the Reference flux into fields that hold values, against those values plus the flux into zeros, bit for bit."
function body_T1318(be)
    for (N, types) in ((1, TYPES), (2, TYPES), (3, (Float32, D3))), T in types, nodebins in (false, true)
        vN = Val(N)
        st = staggers(vN, Node())
        bins = nodebins ? NodeBins(Quadratic, st) : CellBins()
        zero_run = flux_case_n(vN, T, Quadratic, st; bins, be)
        # values of the size of the flux's on every node, the guards included, different in the three fields
        into = ntuple(c -> map(k -> seeded(T, ((37k + 11c) % 64 - 31) / 16), LinearIndices(zero_run.Jx)), 3)
        c = flux_case_n(vN, T, Quadratic, st; bins, be, into)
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

@testset "T-1314 deposit_flux! is one method over N with one set of argument checks: ρ's stagger per axis, a quantity for each component out of the resolved space and for no other, a flux workspace for Reference, the launch split [A9, WP-097]" begin
    # one definition each (a default argument and a kernel's constructors are methods of the same line)
    definitions(f) = length(unique(m -> (m.file, m.line), methods(f)))
    @test length(methods(deposit_flux!)) == 1
    @test definitions(ParticleMeshCore.flux_stencil) == 1
    @test definitions(ParticleMeshCore.flux_patch_kernel!) == definitions(ParticleMeshCore.flux_reduce_kernel!) == 1
    @test definitions(ParticleMeshCore.flux_atomic_kernel!) == 1
    for N in 1:3
        vN = Val(N)
        grid = flux_grid_n(vN, Float64)
        s = flux_species_n(vN, Float64, grid)
        st = staggers(vN, Node())
        J = ntuple(_ -> field(backend, Float64, grid), 3)
        kw = flux_keywords(vN)
        ws = Workspace(s, grid; flux = (Quadratic, st))
        sort_by_cell!(s, grid, ws)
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
        # Reference() needs the flux workspace of this shape and stagger; Fast() needs none
        @test_throws r"workspace was built with" flux(Reference(), Workspace(s, grid); kw...)
        @test_throws r"workspace was built with" flux(Reference(), Workspace(s, grid; flux = (Linear, st)); kw...)
        @test_throws r"workspace was built with" flux(Reference(), Workspace(s, grid; flux = (Quadratic, staggers(vN, Center()))); kw...)
        @test flux(Fast(), Workspace(s, grid); kw...) === J
        # the launch split
        for bad in ((; components = 0), (; components = 4), (; components = 2.0), (; planes = 0), (; planes = true), (; planes = 1, components = 2))
            @test_throws ArgumentError flux(; kw..., bad...)
        end
        N == 3 && @test_throws r"holds 1 component at a time" flux(; kw..., components = 2)
        @test flux(Fast(); kw..., components = 1, planes = 3) === J            # Fast() ignores a valid split
    end
    # the guards: the widest need among the axes (order 2 needs 3 at Node(), 2 at Center()), in both modes
    g2 = grid2(Float64, 2)
    s2 = flux_species_2d(Float64, g2, 20)
    J2 = ntuple(_ -> field(backend, Float64, g2), 3)
    for st in ((Node(), Center()), (Center(), Node())), mode in MODES_N
        @test_throws r"needs 3 guard cells" deposit_flux!(mode, J2..., s2, Quadratic, st, g2, Workspace(s2, g2); dt = 0.25, quantity_z = QZ2)
    end
    @test deposit_flux!(Fast(), J2..., s2, Quadratic, (Center(), Center()), g2, Workspace(s2, g2); dt = 0.25, quantity_z = QZ2) === J2
    # at N = 1 the workspace and the deposit take ρ's stagger as the Stagger or as a 1-tuple, to the same bits
    grid = flux_grid_n(Val(1), Float32)
    runs = map(((Center(), Center()), (Center(), (Center(),)), ((Center(),), Center()), ((Center(),), (Center(),)))) do (wst, dst)
        s = flux_species_n(Val(1), Float32, grid)
        ws = Workspace(s, grid; flux = (Quadratic, wst))
        @test ws.flux == (Quadratic, (Center(),))
        sort_by_cell!(s, grid, ws)
        J = ntuple(_ -> field(backend, Float32, grid), 3)
        deposit_flux!(Reference(), J..., s, Quadratic, dst, grid, ws; dt = 0.25f0, flux_keywords(Val(1))...)
    end
    @test all(r -> all(same_bits.(r, runs[1])), runs)
    @test_throws ArgumentError Workspace(flux_species_n(Val(1), Float32, grid), grid; flux = (Quadratic, (Node(), Node())))
end

@testset "T-1315 the N = 1 flux stencil compiles to straight-line code, with no call left out of line, for every element type and frame [A7, A8, WP-097]" begin
    for T in (TYPES..., Dual{Nothing,Float64,2}), shape in SHAPES, st in STAGGERS,
        frame in (ParticleMeshCore.CellFrame(), ParticleMeshCore.ParticleFrame(), ParticleMeshCore.BinFrame(NodeBins(shape, st)))
        @test isempty(stencil_calls(T, shape, (st,), frame, Q1))
    end
end

if isempty(VERSION.prerelease)
    @eval using JET
    @testset "T-1317 deposit_flux! runs without runtime dispatch in its default launch split at N = 1, 2 and 3, Reference() and Fast(), Float32 and Dual{Float32,3}; a split given by keyword costs the one dispatch on its plan [A8, WP-097]" begin
        for N in 1:3, T in (Float32, D3), shape in SHAPES, bins in (CellBins(), NodeBins(shape, staggers(Val(N), Node())))
            vN = Val(N)
            grid = flux_grid_n(vN, T)
            s = flux_species_n(vN, T, grid)
            st = staggers(vN, Node())
            ws = Workspace(s, grid; flux = (shape, st), bins)
            J = ntuple(_ -> field(backend, T, grid), 3)
            dt = T(basetype(T)(1 // 4))
            kw = flux_keywords(vN)
            types = (typeof(J), typeof(s), typeof(grid), typeof(ws))
            for mode in MODES_N
                flux = (J, s, grid, ws) -> deposit_flux!(mode, J..., s, shape, st, grid, ws; dt, kw...)
                rep = JET.report_opt(flux, types; target_modules = (ParticleMeshCore,))
                reports = JET.get_reports(rep)
                isempty(reports) || (println("N = $N, $T, $shape, $bins, $mode"); show(stdout, MIME"text/plain"(), rep))
                @test isempty(reports)
            end
            # by keyword the ranges are run-time values: the plan is dispatched on once
            split = (J, s, grid, ws) -> deposit_flux!(Reference(), J..., s, shape, st, grid, ws; dt, kw..., components = 1)
            @test !isempty(JET.get_reports(JET.report_opt(split, types; target_modules = (ParticleMeshCore,))))
        end
    end
else
    println("T-1317 skipped: JET runs on released Julia versions only (this is $(VERSION))")
end
