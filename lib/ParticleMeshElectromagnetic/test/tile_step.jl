# WP-122, the current added tile by tile (`EMNumerics(; tile)`): T-1566 and T-1567; T-1569 is their rerun
# on CUDA (gpu.jl). The runs are resort_step.jl's (`run_states` on `ion_window` and
# `ion_window_3d_small`), whose file this one comes after.

"The largest difference of a field of `a` and `b`, over eps(T) times that field's largest |value|."
function field_distance(a, b)
    T = eltype(a.ρ)
    return maximum(zip(values(a.fields), values(b.fields))) do (x, y)
        m = Float64(maximum(absmax, Array(y)))
        m == 0 ? 0.0 : Float64(maximum(absdiff.(Array(x), Array(y)))) / (base_eps(T) * m)
    end
end

# The current is the same integers, so a run with tiles is the run without them, through the window's shifts
# between two sorts, its refills and the births behind the sorted particles, bit for bit on the CPU backend. A
# device may fuse the multiply-adds of the two kernels in different ways, so there the fields agree to roundoff, and
# the runs with tiles have the same bits as one another.
function body_T1566(be)
    C = emC("T-1566")
    cases(T) = ((ion_window(T; every = 1, capacity = 10000), ((; tile = 8), (; tile = 8, sort_every = 1), (; tile = 3, node_bins = false))),
                (ion_window_3d_small(T; nsteps = 110, capacity = 20000), ((; tile = 4), (; tile = 4, sort_every = 2))))
    for T in TYPES, (prob, kws) in cases(T)
        (plain, tiled...), nborn, shifts = run_states(prob, ((;), kws...); be)
        @test nborn > 0 && shifts > 10
        @test all(st -> all(ws -> ws.tiles !== nothing, ParticleMeshElectromagnetic.deposited_workspaces(st)), tiled)
        @test all(ws -> ws.tiles === nothing, ParticleMeshElectromagnetic.deposited_workspaces(plain))
        @test Array(tiled[1].ws[1].perm) != Array(plain.ws[1].perm)                 # another order
        @test all(st -> same_state(st, tiled[1]), tiled[2:end])
        worst = maximum(st -> field_distance(st, plain), tiled)
        record!("T-1566", T, worst, be)
        @test worst <= C
        be isa CPU && @test same_state(tiled[1], plain)
    end
end

@testset "T-1566 a run with tiles is the run without them, bit for bit, with a window, its refills and a dopant's births, at other sort periods and tiles, in 2D and 3D, Float32, Float64 and Dual{Float32,3} [A2, A4, A8, WP-122]" begin
    body_T1566(CPU())
end

@testset "T-1567 tiles are off by default, need the integer sums and a sort from scratch, count the window's shifts since the last sort, and stop at a tile too large for the element type [A4, A10, WP-122]" begin
    @test EMNumerics().tile == 0 && EMNumerics(; tile = 8).tile == 8
    @test_throws "tile" EMNumerics(; tile = -1)
    for kw in ((; mode = Fast()), (; sort_every = 0), (; resort = true, sort_every = 1))
        @test_throws "tile = 4" EMNumerics(; tile = 4, kw...)
    end
    prob = ion_window(Float32)
    p = params(prob)
    st = EMState(prob, EMNumerics(; tile = 8))
    initialize!(st, prob)
    counted = map(1:prob.nsteps) do k
        before = window_shifts(st, k - 1)
        step!(st, p, k)
        ((k - 1) % 4 == 0 ? 0 : nothing, window_shifts(st, k) - before, map(ws -> ws.tiles.shift[], ParticleMeshElectromagnetic.deposited_workspaces(st)))
    end
    since = 0
    @test all(counted) do (reset, moved, shifts)
        since = something(reset, since) + moved
        all(==(since), shifts)
    end
    @test maximum(c -> maximum(c[3]), counted) >= 2
    big = EMState(prob, EMNumerics(; tile = 128))
    initialize!(big, prob)
    @test_throws "smaller tile" step!(big, p, 1)
end
