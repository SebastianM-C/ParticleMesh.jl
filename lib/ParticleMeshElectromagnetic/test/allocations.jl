# T-220: the allocation of one step, after warm-up, does not grow with the particle count or the
# grid size (measured at two sizes, not asserted to be zero bytes). At more than one thread the
# Reference sort allocates per particle in AcceleratedKernels' threaded CPU sample sort (#82,
# the open item of the engine's T-144), and not in every step: at four threads the Landau case's
# step grew with the particles and the Weibel case's did not, so these checks can neither pass
# there nor be marked broken reliably, and are skipped (`sort_allocates`; every step allocation check
# of the module that reaches a full sort alike, while a step that sorts from the last order, T-1258,
# holds at any thread count). At one thread each sort may allocate Base's radix count buffer, a bound whatever the size
# (`SORT_COUNTS_BYTES`, as T-144).

# The case's dt on a grid of `cells` cells, scaled down with Δx when the grid is finer than the
# case's, so that the run keeps Δt < Δx (EMState refuses it otherwise, #202).
function alloc_dt(name, cells)
    case = load_case(name)
    dt = case["time"]["dt"]
    return min(dt, dt * case["grid"]["cells"] / cells)
end

function step_bytes(name, mode; ppc, cells)
    st, p, prob, _ = case_state(name, Float64; mode, ppc, cells, t_end = 1, dt = alloc_dt(name, cells))
    return step_bytes!(st, p)
end

"Host and device bytes of one synchronized step on the device backend `be`, after warm-up (T-198)."
function device_step_bytes(be, name, mode; ppc, cells)
    st, p, prob, _ = case_state(name, Float64; mode, ppc, cells, t_end = 1, dt = alloc_dt(name, cells), be)
    sync_step!(k) = (step!(st, p, k); KernelAbstractions.synchronize(be))
    sync_step!(1)
    sync_step!(2)
    host = @allocated sync_step!(3)
    dev = CUDACore.@allocated sync_step!(4)
    return (; host, dev, sorted = count(s -> ParticleMeshElectromagnetic.sorts(st, s), st.species))
end

@testset "T-220 allocation per step does not grow with particle count or grid size [A7, WP-014]" begin
    for name in ("landau", "weibel"), mode in (Reference(), Fast())
        small, sorts = step_bytes(name, mode; ppc = 16, cells = 64)
        more_particles, _ = step_bytes(name, mode; ppc = 256, cells = 64)
        larger_grid, _ = step_bytes(name, mode; ppc = 16, cells = 512)
        @info "T-220 bytes per step" name mode small more_particles larger_grid sorts threads = Threads.nthreads()
        # each sort may add Base's radix count buffer, bounded whatever the size (`SORT_COUNTS_BYTES`)
        bound = small + sorts * SORT_COUNTS_BYTES
        @test_alloc more_particles <= bound skip = sort_allocates(mode)
        @test_alloc larger_grid <= bound skip = sort_allocates(mode)
    end
end

@testset "T-221 step! refuses a step outside the histories it was allocated for [A7, WP-014]" begin
    st, p, prob, _ = case_state("weibel", Float64; ppc = 4, t_end = 1)
    @test_throws ArgumentError step!(st, p, prob.nsteps + 1)
    @test_throws ArgumentError step!(st, p, 0)
    step!(st, p, prob.nsteps)
end
