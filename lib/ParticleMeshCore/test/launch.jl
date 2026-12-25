# #297: a fixed workgroupsize that a kernel cannot take, T-500 and T-501. The largest work-group
# a compiled kernel accepts is per kernel; PoCL lowers it for kernels with a large private stack.
# KernelAbstractions computes it inside the launch, after compiling the kernel for its arguments,
# and has no public query for it, so the engine cannot clamp to it: it refuses the launch with an
# ArgumentError that names the size and the kernel (`launcher`, src/launch.jl).

import KernelAbstractions.KernelInterface as KI

"""
    flux2d_or_refusal(T, shape, st, wg) -> (; J, err)

The unfolded 2D Reference flux of the 400-particle case of T-300 with the
fixed `workgroupsize = wg`, or the exception its launch threw (`J = nothing` then).
"""
function flux2d_or_refusal(::Type{T}, shape, st, wg) where {T}
    grid = grid2(T, flux_g2(shape, st))
    s = flux_species_2d(T, grid, 400)
    try
        return (; J = flux2d(Reference(), s, shape, st, grid; workgroupsize = wg), err = nothing)
    catch err
        return (; J = nothing, err)
    end
end

"The exception of a launch of the 2D Reference flux kernel alone, for `T` with `workgroupsize = wg`, or `nothing`."
function flux_kernel_error(::Type{T}, shape, st, wg) where {T}
    grid = grid2(T, flux_g2(shape, st))
    s = flux_species_2d(T, grid, 400)
    ws = Workspace(s, grid; flux = true)
    dims = size(ws.flux.q[1][1])
    sums = ntuple(C -> ParticleMeshCore.integer_nodes(ws.flux, T, C, max(C - 2, 0), one(T), 9, dims), Val(3))
    try
        ParticleMeshCore.launch_flux!(sums, s, shape, st, grid, ws, (one(T), one(T)), (nothing, nothing, QZ2), wg)
        return nothing
    catch err
        return err
    end
end

"Whether `err` is the engine's refusal of `workgroupsize = wg` for the kernel `kernel`."
engine_refusal(err, wg, kernel) =
    err isa ArgumentError && occursin("workgroupsize = $wg does not fit the launch of $kernel on", err.msg) &&
    occursin("workgroupsize = nothing", err.msg)

@testset "T-500 a fixed workgroupsize either gives the Reference bits of a small one or is refused by name, for the Dual 2D quadratic flux [A4, A8]" begin
    st = (Node(), Node())   # the stagger of the electromagnetic 2D step's current
    wmax = KI.max_work_group_size(backend)
    # #297: Dual{Float32,3}, Quadratic, 2D at 512 and 1024 (PoCL reported 983 work-items as the
    # maximum of the flux kernel of then at this stagger in #297; the maximum moves with the kernel's
    # code and with the machine). Not at the backend's maximum: PoCL accepts sizes at or near the
    # maximum it reports for a kernel and then crashes the process in some of them (a flux kernel on a
    # 4-thread Xeon segfaulted at its reported 3276, and that of PR #582 on a CI runner at 4096), so
    # no launch that runs there can be part of a test. A size past the backend's limit is T-501's.
    ref = flux2d_or_refusal(D3, Quadratic, st, 32)
    @test ref.err === nothing
    @test same_bits.(flux2d_or_refusal(D3, Quadratic, st, nothing).J, ref.J) == (true, true, true)
    outcomes = Dict{Any,Symbol}()
    for wg in (512, 1024)
        r = flux2d_or_refusal(D3, Quadratic, st, wg)
        if r.err === nothing
            outcomes[wg] = :ran
            @test same_bits.(r.J, ref.J) == (true, true, true)
        else
            outcomes[wg] = :refused
            @test engine_refusal(r.err, wg, :flux_kernel!)
        end
    end
    # The per-kernel refusal of #297 needs a flux kernel whose own maximum is below the backend's.
    # PoCL derives the maximum from the kernel's private memory, so Dual{Float64,16}, with 8.5 times
    # the bytes per value of Dual{Float32,3}, is refused at the backend's limit. The maximum moves with the
    # machine: it was 771 of 4096 for this type on a 4-core Xeon and 2730 for Dual{Float64,8}, which ran at 4096 on a CI runner.
    heavy = Dual{Nothing,Float64,16}
    err = flux_kernel_error(heavy, Quadratic, st, wmax)
    outcomes[heavy] = err === nothing ? :ran : :refused
    @test err !== nothing && engine_refusal(err, wmax, :flux_kernel!)
    println("T-500 Dual{Float32,3} Quadratic 2D flux on $(nameof(typeof(backend))): ",
            join(("workgroupsize $wg $(outcomes[wg])" for wg in (512, 1024)), ", "),
            "; Dual{Float64,16} at workgroupsize $wmax $(outcomes[heavy])")
    @test :refused in values(outcomes)
    # Float32 and Float64 at 1024: the bits of 32.
    for T in (Float32, Float64)
        a, b = flux2d_or_refusal(T, Quadratic, st, 32), flux2d_or_refusal(T, Quadratic, st, 1024)
        @test a.err === nothing && b.err === nothing
        @test same_bits.(a.J, b.J) == (true, true, true)
    end
end

@testset "T-501 the launcher passes nothing through, refuses an oversized launch by name before it writes, and rewraps only ArgumentErrors about the work-group [A4, A9]" begin
    k = ParticleMeshCore.fill_guards_axis_kernel!
    @test ParticleMeshCore.launcher(k, backend, nothing) isa KernelAbstractions.Kernel
    @test ParticleMeshCore.launcher(k, backend, 7) isa ParticleMeshCore.SizedLaunch
    grid = PeriodicGrid(12, 0.5, 2)
    a = field(backend, Float64, grid)
    a .= 1:length(a)
    before = copy(a)
    wmax = KI.max_work_group_size(backend)
    err = try
        fill_guards!(a, grid; workgroupsize = 2wmax)
        nothing
    catch e
        e
    end
    @test engine_refusal(err, 2wmax, :fill_guards_axis_kernel!)
    # KernelAbstractions' own message is kept. Which of its two checks refuses 2wmax depends on
    # the backend's per-dimension limit: POCL builds report either 4096 per dimension ("exceeds
    # the maximum of ... per dimension") or more ("has more than ... work-items, the maximum
    # for this kernel"), and the CI pre-release job resolves a newer pocl_standalone_jll.
    @test occursin(r"exceeds the maximum|the maximum for this kernel", err.msg)
    @test a == before                                # refused before the kernel ran
    b = copy(before)
    fill_guards!(a, grid; workgroupsize = 3)
    fill_guards!(b, grid)
    @test a == b && a != before
    # Only an ArgumentError about the work-group is rewrapped; any other exception, an
    # ArgumentError about something else included (#325), passes unchanged.
    stub(e) = ParticleMeshCore.SizedLaunch((args...; ndrange) -> throw(e), k, backend, 7)
    @test_throws DomainError(1.0) stub(DomainError(1.0))(a; ndrange = 4)
    unrelated = ArgumentError("Don't know how to convert arguments for Kernel")
    @test_throws unrelated stub(unrelated)(a; ndrange = 4)
    msg = "Work-group size (9,) has more than 8 work-items, the maximum for this kernel"
    r = try stub(ArgumentError(msg))(a; ndrange = 4) catch e e end
    @test engine_refusal(r, 7, :fill_guards_axis_kernel!) && occursin(": $msg.", r.msg)
end

@testset "T-1420 the N = 1 methods of gather!, deposit! and load_quiet! take a workgroupsize to the N-axis kernels they call [A4, A9, WP-109]" begin
    # the one-line N = 1 methods hand their keywords on: an oversized workgroupsize reaches the
    # launcher, which refuses it by name (T-501), and one that fits runs with the default's bits
    grid = PeriodicGrid(16, 0.25, guard_width(Quadratic))
    s = Species(backend, Float64, 16 * 8; q = -1, m = 1)
    p = (1.0, 1 / 20, 2π / (16 * 0.25))
    load_quiet!(s, grid, N1Density(), p, 8; vth = (0.05, 0.05, 0.05), seed = 1, stream = 1)
    ws = Workspace(s, grid)
    sort_by_cell!(s, grid, ws)
    ρ = field(backend, Float64, grid)
    out = similar(s.w)
    wmax = KI.max_work_group_size(backend)
    refusal(f) = try f(); nothing catch e e end
    refuses(err, kernel) = engine_refusal(err, 2wmax, kernel)
    @test refuses(refusal(() -> gather!(out, ρ, s, Quadratic, Center(), grid; workgroupsize = 2wmax)), :gather_kernel!)
    @test refuses(refusal(() -> deposit!(Fast(), ρ, s, Quadratic, Center(), grid, ws; workgroupsize = 2wmax)), :deposit_atomic_kernel!)
    err = refusal(() -> deposit!(Reference(), ρ, s, Quadratic, Center(), grid, ws; workgroupsize = 2wmax))
    @test err isa ArgumentError && occursin("workgroupsize = $(2wmax) does not fit", err.msg)
    s2 = Species(backend, Float64, 16 * 8; q = -1, m = 1)
    err = refusal(() -> load_quiet!(s2, grid, N1Density(), p, 8; vth = (0.05, 0.05, 0.05), seed = 1, stream = 1, workgroupsize = 2wmax))
    @test err isa ArgumentError && occursin("workgroupsize = $(2wmax) does not fit", err.msg)
    for mode in (Reference(), Fast())
        a, b = field(backend, Float64, grid), field(backend, Float64, grid)
        deposit!(mode, a, s, Quadratic, Center(), grid, ws; workgroupsize = 3)
        deposit!(mode, b, s, Quadratic, Center(), grid, ws)
        mode isa Reference ? (@test a == b) : (@test isapprox(a, b; rtol = 1e-14))
    end
    o3 = similar(s.w)
    gather!(o3, ρ, s, Quadratic, Center(), grid; workgroupsize = 3)
    gather!(out, ρ, s, Quadratic, Center(), grid)
    @test o3 == out
end

@testset "T-502 the tuned workgroupsize runs the Dual{Float64,2} 2D quadratic flux with the bits of a small one [A4, A8]" begin
    # #375: KernelAbstractions 0.10.4 and 0.10.5 tuned the CPU work-group without regard to the
    # kernel's private memory, and a flux kernel with 2.6 kB of it per work item overflowed the
    # thread's stack in work-groups of 1024: the process died with signal 11. 0.10.6 caps the tuned
    # size; a regression kills this process.
    D2 = Dual{Nothing,Float64,2}
    st = (Node(), Node())
    grid = grid2(D2, flux_g2(Quadratic, st))
    s = flux_species_2d(D2, grid, 4096)
    tuned = flux2d(Reference(), s, Quadratic, st, grid)
    small = flux2d(Reference(), s, Quadratic, st, grid; workgroupsize = 32)
    @test same_bits.(tuned, small) == (true, true, true)
    @test any(!iszero, tuned[1])
end
