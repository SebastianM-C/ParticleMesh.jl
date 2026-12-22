mysync() = CUDA.synchronize()
function tm(f; n = 10)
    f(); mysync()
    ts = map(1:n) do _
        mysync(); t = time_ns(); f(); mysync(); (time_ns() - t) / 1e6
    end
    return round(minimum(ts); digits = 3), round(sort(ts)[(n + 1) ÷ 2]; digits = 3)
end
# the trapped 3D case, stopped inside step at+1 after the push and the sort, before the current
function pushed_state(P; at = 600)
    V = Float32
    θ0 = [TCASE.x0[i] for i in TCASE.free]
    θ = P == 0 ? V.(θ0) : [Dual{StepTag}(V(θ0[j]), ntuple(i -> V(i == j), P)...) for j in eachindex(θ0)]
    st, p, prob = start(θ, parse_step("reference-sort4"); N = 3, V, ppl = 16, rows = 128, ny = 1, t_end = 300.0, backend = CUDABackend())
    run!(st, p, at; observer = nothing)
    half!(st, p, at + 1)
    return st, p
end
function half!(st, p, k; sorts = true)
    (; numerics, grid, dt) = st
    PME.sharpen_gather!(st)
    PME.ionize!(PME.ionization_frame(st), st, p, k)
    pf = PME.particle_fields(st)
    for s in PME.deposited_species(st)
        PMC.launcher(PME.push_kernel!, CUDABackend(), nothing)(s, pf, numerics.pusher, PME.read_shape(numerics), Int32(PMC.guards(grid)), s.q / s.m * dt / 2,
                                                               map(h -> dt / h, grid.dx), Int32.(grid.n); ndrange = PMC.capacity(s))
    end
    PME.retire_x!(PME.window_frame(st), st)
    sorts && PME.sort_species!(st, k)
    return nothing
end
function finish!(st, p, k)   # the rest of step k
    PME.current!(st.numerics.current, st)
    PME.retire_open!(PME.open_absorbers(st), st)
    PME.solve_fields!(st.numerics.solver, st.fields, st.grid, st.dt, st.modifiers, p, k)
    PME.advance_window!(PME.window_frame(st), st, p, k)
end
function fluxargs(st, i = 1)
    s, ws = PME.deposited_species(st)[i], PME.deposited_workspaces(st)[i]
    T = eltype(st.ρ)
    sts = PMC.flux_staggers(PME.rho_stagger(Val(3)), Val(3))
    q = PMC.flux_quantities(Val(3), PMC.NoQuantity(), PMC.NoQuantity())
    sx = map(h -> h / st.dt, st.grid.dx)
    h = Base.top_set_bit(PMC.capacity(s) - 1)
    nodes = ntuple(C -> PMC.integer_nodes(ws.flux, T, C, 0, sx[C], h, size(st.fields.Jx)), 3)
    return (; s, ws, sts, q, sx, nodes, grid = st.grid, shape = st.numerics.shape)
end
flux!(a, targets) = PMC.launch_flux!(targets, a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing)
zero!(a) = foreach(q -> foreach(x -> fill!(x, 0), q), a.ws.flux.q)
snapshot(a) = map(q -> map(Array, q), a.ws.flux.q)

st0, p0 = pushed_state(0)
a0 = fluxargs(st0)
println("F32: n = ", st0.grid.n, " field ", size(st0.fields.Jx), " capacity ", PMC.capacity.(PME.deposited_species(st0)), " alive ", alive_count.(PME.deposited_species(st0)))
PME.current!(st0.numerics.current, st0)            # sets the exponents
println("whole current!   ", tm(() -> PME.current!(st0.numerics.current, st0)))
# exponents hold the last species' bounds: set the plasma's again
PMC._deposit_flux!(Reference(), (st0.fields.Jx, st0.fields.Jy, st0.fields.Jz), a0.s, a0.shape, a0.sts, a0.grid, a0.ws, a0.sx, a0.q, nothing)
println("zero sums        ", tm(() -> zero!(a0)))
println("flux kernel      ", tm(() -> flux!(a0, a0.nodes)))
println("bounds kernel    ", tm(() -> PMC.launcher(PMC.flux_bounds_kernel!, CUDABackend(), nothing)(a0.ws.flux.exponents, a0.s, (), PMC.relative_slopes(a0.sx), Int32(PMC.BOUND_ITEMS); ndrange = PMC.BOUND_ITEMS)))
