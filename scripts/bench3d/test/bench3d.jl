# Tests of WP-090's benchmark generator, timers and readers (scripts/bench3d/bench3d.jl), run by
# scripts/lwfa/test/runtests.jl after the LWFA tests (the benchmark builds on ionization.jl).

include(joinpath(@__DIR__, "..", "bench3d.jl"))

const BENCH_CASE_FILE = joinpath(@__DIR__, "..", "cases", "gpu-3d.toml")

param_number(text, key) = parse(Float64, match(Regex("\\b$key = ([-0-9.e]+)"), text).captures[1])

@testset "T-1200 the uniform benchmark is one plasma in both codes: the box, Δt, density, lattice, temperature, element type and algorithms of ParticleMesh's problem are PIConGPU's deck [A1, A5, WP-090]" begin
    case = TOML.parsefile(BENCH_CASE_FILE)
    U = reference_units(Float64(case["lambda0_um"]) * 1e-6)
    # an anisotropic entry next to the case's: every axis of the box and the lattice keeps its place
    aniso = deepcopy(case)
    push!(aniso["uniform"], Dict{String,Any}("name" => "aniso", "cells" => [16, 24, 32], "ppc" => [1, 2, 3]))
    ua = last(uniform_entries(aniso))
    @test uniform_problem(ua).cells == (16, 24, 32) && only(uniform_problem(ua).species).ppc == (1, 2, 3)
    @test occursin("mCT::Int<1, 2, 3>", picongpu_uniform_param_files(ua)["particle.param"])
    @test occursin("-g 16 24 32 ", picongpu_uniform_arguments(ua)) && ua.particles == 16 * 24 * 32 * 6
    @test occursin("mCT::Int<8, 8, 4>", picongpu_uniform_param_files(ua)["memory.param"])
    for u in uniform_entries(case)
        @test u.dt == 0.95 / sqrt(3 / u.dx^2) && u.dx == 2π / 32
        prob = uniform_problem(u)
        T = u.float == "Float32" ? Float32 : Float64
        @test prob.cells == u.cells && prob.dt == T(u.dt) && prob.nsteps == u.steps && prob.boundaries == (:periodic, :periodic, :periodic)
        @test prob.length == ntuple(k -> T(u.cells[k] * u.dx), 3) && isempty(prob.lasers) && prob.window === nothing
        e = only(prob.species)
        @test e.ppc == u.ppc && e.density == T(u.density) && e.thermal == ntuple(_ -> T(u.vth), 3) && iszero(e.amplitude)
        @test e.charge == -one(T) && e.mass == one(T) && all(iszero, e.drift)
        f = picongpu_uniform_param_files(u)
        @test occursin("#define SIMDIM DIM3", f["dimension.param"])
        @test occursin("precisionPIConGPU = $(u.float == "Float32" ? "precision32Bit" : "precision64Bit");", f["precision.param"])
        for k in ("Sqrt", "Exp", "Trigonometric")
            @test occursin("precision$k = precisionPIConGPU;", f["precision.param"])
        end
        sim = f["simulation.param"]
        @test param_number(sim, "DELTA_T_SI") == u.dt * U.time
        @test all(param_number(sim, "CELL_$(w)_SI") == u.dx * U.length for w in ("WIDTH", "HEIGHT", "DEPTH"))
        @test param_number(sim, "BASE_DENSITY_SI") == U.density
        @test param_number(f["density.param"], "DENSITY_e") == u.density
        @test occursin("mCT::Int<$(u.ppc[1]), $(u.ppc[2]), $(u.ppc[3])>", f["particle.param"])
        @test occursin("TYPICAL_PARTICLES_PER_CELL = $(prod(u.ppc))u;", sim)
        # PIConGPU's temperature is mₑv_th² in keV: 1.28 keV at v_th = 0.05 c
        @test param_number(f["particle.param"], "temperature") ≈ u.vth^2 * 510.99895 rtol = 1e-8
        @test occursin("particles::shapes::TSC", f["species.param"]) && occursin("currentSolver::Esirkepov<UsedParticleShape>", f["species.param"])
        @test occursin("particles::pusher::Boris", f["species.param"]) && occursin("maxwellSolver::Yee", f["fieldSolver.param"])
        @test occursin("FileOutputParticles = MakeSeq_t<>", f["fileOutput.param"])
        args = picongpu_uniform_arguments(u)
        @test occursin("-d 1 $(u.ranks) 1 ", args) && occursin("-g $(u.cells[1]) $(u.cells[2]) $(u.cells[3]) ", args) && occursin("-s $(u.steps) ", args)
        @test occursin("--periodic 1 1 1 ", args) && occursin("--currentInterpolation none", args) && !occursin("openPMD", args)
        @test count("--periodic", args) == 1 && count("--currentInterpolation", args) == 1
        @test occursin("--fields_energy.period $(u.steps)", args) && occursin("--e_energy.period $(u.steps)", args) && occursin("--e_energy.filter all", args)
    end
    # ParticleMesh's numerics: the same algorithms, no filter
    for m in ("reference", "fast")
        n = bench_numerics(mode_named(m))
        @test n.shape === Quadratic && n.pusher isa Boris && n.solver isa Yee && n.current isa Esirkepov && n.filter == BinomialFilter(0)
        @test n.mode isa (m == "reference" ? Reference : Fast) && n.gather === nothing
    end
    bad = deepcopy(case)
    bad["uniform"][1]["cells"] = [100, 128, 128]
    @test_throws ErrorException uniform_entries(bad)               # not a multiple of PIConGPU's supercell
    bad = deepcopy(case)
    bad["uniform"][1]["ranks"] = 2
    @test_throws ErrorException uniform_entries(bad)               # two ranks with ParticleMesh modes
    # prepare: one directory per entry and mode, PIConGPU's with its params, build.sh and run.sh
    root = prepare_bench(BENCH_CASE_FILE, "t1200-$(getpid())")
    try
        names = readlines(joinpath(root, "runs.txt"))
        @test length(names) == sum(u -> 1 + length(u.modes), uniform_entries(case)) + 3 * length(case["lwfa"]["kinds"])
        @test "pm-c128-p8-fast" in names && "picongpu-c256-p4" in names && "pm-lwfa-plasma-reference" in names && "picongpu-lwfa-plasma" in names
        # the two-rank entry is PIConGPU's alone, two ranks on the one GPU split along y
        @test "picongpu-c128-p8-r2" in names && !any(n -> startswith(n, "pm-c128-p8-r2"), names)
        @test occursin("mpiexec -n 2 setup/bin/picongpu -d 1 2 1 -r 2 -g 128 128 128", read(joinpath(root, "picongpu-c128-p8-r2", "run.sh"), String))
        lw = read(joinpath(root, "picongpu-lwfa-plasma", "arguments.txt"), String)
        @test occursin("--e_macroParticlesCount.period 85", lw) && occursin("--eb_macroParticlesCount.period 85", lw)
        @test !occursin("eb_macroParticlesCount", read(joinpath(root, "picongpu-lwfa-plasma-nodopant", "arguments.txt"), String))
        run_sh = read(joinpath(root, "picongpu-c128-p1", "run.sh"), String)
        @test occursin("mpiexec -n 1 setup/bin/picongpu -d 1 1 1 -r 1 -g 128 128 128", run_sh) && occursin("PIC_SEED=1", run_sh)
        @test occursin("pic-build", read(joinpath(root, "picongpu-c128-p1", "build.sh"), String)) && !occursin("pic-build", run_sh)
        @test TOML.parsefile(joinpath(root, "pm-c128-p8-f64-reference", "entry.toml"))["float"] == "Float64"
        lroot = joinpath(root, "picongpu-lwfa-plasma")
        @test occursin("precision32Bit", read(joinpath(lroot, "params", "precision.param"), String))
        lrun = read(joinpath(lroot, "run.sh"), String)
        @test occursin("mpiexec -n 2 setup/bin/picongpu -d 1 2 1 -r 2 -g 128 1104 128 -s 1704 ", lrun) && !occursin("openPMD", lrun)
        @test occursin(strip(read(joinpath(lroot, "arguments.txt"), String)), lrun)
        @test TOML.parsefile(joinpath(lroot, "entry.toml"))["ranks"] == 2
        for n in names
            startswith(n, "picongpu-") || continue
            b = read(joinpath(root, n, "build.sh"), String)
            @test findfirst("# compile start", b).start < findfirst("pic-build", b).start < findfirst("# compile end", b).start
            @test !occursin("openPMD", read(joinpath(root, n, "run.sh"), String))
        end
        pmu = TOML.parsefile(joinpath(root, "pm-c128-p8-fast", "entry.toml"))
        @test pmu["mode"] == "fast" && uniform_entry(case, pmu).float == "Float32" && pmu["kind"] == "uniform"
        @test TOML.parsefile(joinpath(root, "pm-lwfa-plasma-nodopant-reference", "entry.toml"))["float"] == "Float32"
        @test strip(read(joinpath(root, "pm-lwfa-plasma-nodopant-reference", "kind.txt"), String)) == "plasma-nodopant"
    finally
        rm(root; recursive = true)
    end
end

@testset "T-1201 WP-082's LWFA deck in Float32 and without outputs: precision32Bit and otherwise WP-082's files, the same grid, ranks and window [A5, WP-082, WP-090]" begin
    lcase = read_case(joinpath(REPO, "scripts", "lwfa", "cases", "ionization-3d.toml"))
    d = ion_derived(lcase)
    for kind in ("plasma", "plasma-nodopant", "vacuum")
        f64 = picongpu_ion_param_files(lcase; kind, seed = 1)
        f32 = picongpu_ion_param_files(lcase; kind, seed = 1, precision = "Float32")
        @test occursin("precision64Bit", f64["precision.param"]) && occursin("precision32Bit", f32["precision.param"])
        @test keys(f64) == keys(f32) && all(f64[n] == f32[n] for n in keys(f64) if n != "precision.param")
    end
    p = picongpu_parameters(picongpu_ion_lab(lcase); plasma = true, precision = "Float32")
    a = picongpu_ion_arguments(lcase, p)
    b = picongpu_bench_lwfa_arguments(a, d.steps)
    @test !occursin("openPMD", b) && !occursin("energyHistogram", b) && occursin("--fields_energy.period $(d.steps)", b)
    @test count("--fields_energy.period", b) == 1 && !occursin("macroParticlesCount", b)
    bc = picongpu_bench_lwfa_arguments(a, d.steps; count_every = 85, species = ("e", "eb"))
    @test bc == b * " --e_macroParticlesCount.period 85 --eb_macroParticlesCount.period 85"
    be = picongpu_bench_lwfa_arguments(a, d.steps; energy_every = 5)
    @test occursin("--fields_energy.period 5", be) && count("--fields_energy.period", be) == 1 && replace(be, "period 5" => "period $(d.steps)") == b
    for keep in ("-d 1 2 1", "-r 2", "-g 128 1104 128", "-s $(d.steps)", "--periodic 0 0 0", "-m", "--windowMovePoint", "--fieldAbsorber pml",
                 "--currentInterpolation none", "--autoAdjustGrid 0")
        @test occursin(keep, b)
    end
    # the words kept are WP-082's, in order
    kept = split(a)
    @test all(w -> w in kept, split(b)[1:(end - 2)])
    # the plasma edge: the electrons' profile is zero in the outer 12 cells of both transverse axes,
    # and nothing else of the deck changes (the dopant's profile included)
    for kind in ("plasma", "plasma-nodopant")
        f = picongpu_ion_param_files(lcase; kind, seed = 1, precision = "Float32")
        g = picongpu_plasma_edge!(deepcopy(f), lcase, 12)
        @test all(g[n] == f[n] for n in keys(f) if n != "density.param")
        @test occursin("constexpr float_64 EDGE = 12.0;", g["density.param"]) && occursin("ROWS_X = $(Float64(d.ny));", g["density.param"])
        @test occursin("ROWS_Z = $(Float64(d.nz));", g["density.param"])
        @test count("if(cx <= EDGE || cx >= ROWS_X - EDGE || cz <= EDGE || cz >= ROWS_Z - EDGE)", g["density.param"]) == 1
        e = g["density.param"][findfirst("struct ProfileFunctor_e", g["density.param"])[1]:end]
        @test findfirst("return 0.0_X;", e)[1] < findfirst("float_64 s = (x - VACUUM) / RAMP;", e)[1]
        # dropping the added lines gives the deck back
        dropped = join(filter(l -> !any(k -> occursin(k, l), ("EDGE", "ROWS_X", "ROWS_Z", "const float_64 cx", "const float_64 cz", "return 0.0_X;", " * centre counted")),
                              split(g["density.param"], "\n")), "\n")
        @test dropped == join(filter(l -> !occursin("return 0.0_X;", l), split(f["density.param"], "\n")), "\n")
        @test_throws ErrorException picongpu_plasma_edge!(deepcopy(f), lcase, 64)
    end
    edge = TOML.parsefile(joinpath(REPO, "scripts", "bench3d", "cases", "gpu-3d-lwfa32-edge.toml"))
    root = prepare_bench(joinpath(REPO, "scripts", "bench3d", "cases", "gpu-3d-lwfa32-edge.toml"), "t1201-$(getpid())")
    try
        @test readlines(joinpath(root, "runs.txt")) == ["picongpu-lwfa-plasma-nodopant", "picongpu-lwfa-plasma"]
        for kind in ("plasma-nodopant", "plasma")
            dir = joinpath(root, "picongpu-lwfa-$kind")
            @test TOML.parsefile(joinpath(dir, "entry.toml"))["plasma_edge_cells"] == 12
            @test read(joinpath(dir, "params", "density.param"), String) ==
                  picongpu_plasma_edge!(picongpu_ion_param_files(lcase; kind, seed = 1, precision = "Float32"), lcase, 12)["density.param"]
        end
        bad = joinpath(root, "bad.toml")
        edge["lwfa"]["modes"] = ["reference"]
        open(io -> TOML.print(io, edge), bad, "w")
        @test_throws ErrorException prepare_bench(bad, "t1201b-$(getpid())")
    finally
        rm(root; recursive = true)
    end
end

@testset "T-1202 PIConGPU's log: its durations, initialization and loop times, progress points, and the steady time per step from timing points [A5, WP-090]" begin
    @test pic_duration("6sec 188msec") == 6.188
    @test pic_duration("1min  1sec 539msec") ≈ 61.539
    @test pic_duration("1h  2min  0sec 5msec") ≈ 3720.005
    log = """
    PIConGPUVerbose PHYSICS(1) | macro particles per device: 9043968
    initialization time:  3sec 474msec = 3.474 sec
      0 % =        0 | time elapsed:             2sec 521msec | avg time per step:   0msec
      4 % =       85 | time elapsed:             6sec 188msec | avg time per step:  43msec
      9 % =      170 | time elapsed:            10sec 380msec | avg time per step:  41msec
     69 % =     1190 | time elapsed:            57sec 443msec | avg time per step:  44msec
     99 % =     1700 | time elapsed:       1min 25sec 817msec | avg time per step:  52msec
    calculation  simulation time:  1min 26sec 856msec = 86.856 sec
    full simulation time:  1min 31sec  73msec = 91.073 sec
    """
    r = read_picongpu_log(log)
    @test r.init == 3.474 && r.loop == 86.856 && r.full == 91.073
    @test r.marks == [(0, 2.521), (85, 6.188), (170, 10.38), (1190, 57.443), (1700, 85.817)]
    s = steady_step(r.marks, 170)
    @test s.from == 170 && s.to == 1700 && s.seconds ≈ (85.817 - 10.38) / 1530
    @test steady_step(r.marks, 100).from == 170                     # the first point at or after the warm-up
    @test_throws ErrorException steady_step(r.marks, 1701)          # no point after it
    @test_throws ErrorException steady_step(r.marks, 1700)          # one point is no interval
    @test read_picongpu_log("no timing here").marks == Tuple{Int,Float64}[] && read_picongpu_log("").init === nothing
    # the mean of a count over the steady steps, trapezoidal between its points and held at the ends
    @test mean_count([(0, 10), (100, 30)], 0, 100) ≈ 20
    @test mean_count([(0, 10), (100, 30), (200, 30)], 50, 200) ≈ (50 * 25 + 100 * 30) / 150
    @test mean_count([(85, 4), (170, 4)], 100, 160) ≈ 4
    # PIConGPU's counters: the plasma's and the born electrons' summed by step
    mktempdir() do dir
        @test picongpu_counts(dir) == Tuple{Int,Int}[]
        write(joinpath(dir, "e_macroParticlesCount.dat"), "#step count\n0 100\n85 120\n")
        write(joinpath(dir, "eb_macroParticlesCount.dat"), "#step count\n85 7\n")
        @test picongpu_counts(dir) == [(0, 100), (85, 127)]
    end
end

@testset "T-1203 ParticleMesh's timer on the CPU: the particle count, the timing points every block, the steady interval, and a plasma at the loaded temperature [A5, A7, WP-090]" begin
    case = TOML.parsefile(BENCH_CASE_FILE)
    case["uniform_defaults"]["steps"], case["uniform_defaults"]["warmup"], case["uniform_defaults"]["block"] = 40, 20, 10
    case["uniform"] = [Dict{String,Any}("name" => "c16-p8", "cells" => [16, 16, 16], "ppc" => [2, 2, 2])]
    mktempdir() do dir
        open(io -> TOML.print(io, case), joinpath(dir, "case.toml"), "w")
        open(io -> TOML.print(io, merge(case["uniform"][1], Dict("kind" => "uniform", "mode" => "reference"))), joinpath(dir, "entry.toml"), "w")
        out = run_pm_uniform(dir)
        @test out["particles"] == 16^3 * 8 && out["computed_cells"] == 16^3 && out["steps"] == 40
        @test [m[1] for m in out["marks"]] == [1, 10, 20, 30, 40]
        @test out["marks"][1][2] == 0 && issorted([m[2] for m in out["marks"]])
        s = out["steady"]
        @test s["from"] == 20 && s["to"] == 40
        @test s["seconds_per_step"] ≈ (out["marks"][end][2] - out["marks"][3][2]) / 20
        @test s["ns_per_particle_step"] ≈ 1e9 * s["seconds_per_step"] / out["particles"]
        @test s["ns_per_cell_step"] ≈ 1e9 * s["seconds_per_step"] / 16^3
        @test out["loop_seconds"] == out["first_step_seconds"] + out["marks"][end][2] && out["loop_after_first_seconds"] == out["marks"][end][2]
        # the loaded kinetic energy is the temperature's, 3/2·v_th² per unit mass and weight (θ = v_th² ≪ 1; 32768
        # particles with three components drawn, a relative sampling error of about √(2/(3·32768)) = 0.45 %)
        V = (16 * case["uniform_defaults"]["dx"])^3
        K0 = 1.5 * case["uniform_defaults"]["thermal_velocity"]^2 * case["uniform_defaults"]["density"] * V
        @test isapprox(out["energy_start"]["K"], K0; rtol = 0.03)
        @test out["energy_start"]["WE"] < 1e-12 * K0 && out["energy_start"]["WB"] == 0     # the initial solve leaves roundoff
        # 40 steps of a resolved warm plasma: the total energy holds to well under a percent, and the field takes some
        e1 = out["energy_end"]
        @test 0 < e1["WE"] < 0.05 * K0
        @test isapprox(e1["K"] + e1["WE"] + e1["WB"], out["energy_start"]["K"]; rtol = 0.01)
        @test isfile(joinpath(dir, "timing.json")) && isfile(joinpath(dir, "manifest.toml"))
        # what compare reads back from a PIConGPU directory and this one
        pic = joinpath(dir, "runs", "picongpu-c16-p8")
        mkpath(pic)
        cp(joinpath(dir, "case.toml"), joinpath(pic, "case.toml"))
        open(io -> TOML.print(io, merge(case["uniform"][1], Dict("kind" => "uniform", "ranks" => 1, "float" => "Float32"))), joinpath(pic, "entry.toml"), "w")
        write(joinpath(pic, "picongpu.log"), """
        initialization time:  1sec 0msec = 1.0 sec
          0 % =        0 | time elapsed:             0sec 100msec | avg time per step:   0msec
         50 % =       20 | time elapsed:             0sec 300msec | avg time per step:   0msec
         95 % =       38 | time elapsed:             0sec 480msec | avg time per step:   0msec
        calculation  simulation time:  0sec 500msec = 0.5 sec
        full simulation time:  1sec 600msec = 1.6 sec
        """)
        U = reference_units(0.8e-6)
        J = U.energy * U.density * U.length^3
        write(joinpath(pic, "fields_energy.dat"), "#step total Bx By Bz Ex Ey Ez\n0 0 0 0 0 0 0 0\n40 $(6J) 1 0 $(J) $(2J) $(3J) 0\n")
        rest = case["uniform_defaults"]["density"] * V                 # Σ w mₑc²: E_Joule is the total energy, Ekin_Joule a threshold form
        write(joinpath(pic, "e_energy_all.dat"), "#step Ekin_Joule E_Joule\n0 0 $((K0 + rest) * J)\n40 0 $((K0 + rest) * J)\n")
        write(joinpath(pic, "container.txt"), "# compile start: 2026-11-28T08:00:00.000000000Z\n# compile end: 2026-11-28T08:01:10.500000000Z\n" *
                                              "# gpu at run: NVIDIA GeForce RTX 5090, 1.0\n# start: 2026-11-28T09:00:00.000000000Z\n# end: 2026-11-28T09:00:02.250000000Z\n")
        r = read_picongpu_bench(pic)
        @test r["steady"]["seconds_per_step"] ≈ 0.18 / 18 && r["particles"] == 16^3 * 8 && r["compile_seconds"] == 70.5
        @test r["init_seconds"] == 1.0 && r["loop_seconds"] == 0.5 && r["full_seconds"] == 1.6 && r["wall_seconds"] == 2.25
        @test r["steady"]["ns_per_particle_step"] ≈ 1e9 * 0.01 / (16^3 * 8) && r["steady"]["ns_per_cell_step"] ≈ 1e9 * 0.01 / 16^3
        @test r["gpu"] == "NVIDIA GeForce RTX 5090, 1.0"
        @test r["energy_end"]["WE"] ≈ 5 && r["energy_end"]["WB"] ≈ (1 + J) / J && r["energy_start"]["K"] ≈ K0
        cp(dir * "/timing.json", mkpath(joinpath(dir, "runs", "pm-c16-p8-reference")) * "/timing.json")
        c = compare_bench(joinpath(dir, "runs"), joinpath(dir, "cmp"))
        g = c["groups"]["uniform/c16-p8/Float32"]
        @test g["picongpu_over_pm"]["pm-reference"] ≈ r["steady"]["seconds_per_step"] / s["seconds_per_step"]
        t = bench_table(JSON.parsefile(joinpath(dir, "cmp", "comparison.json")))
        @test occursin("| c16-p8 | Float32 | 32768 | PIConGPU 0.8.0 | 10.0 | $(fmt(1e9 * 0.01 / 32768)) | $(fmt(1e9 * 0.01 / 4096)) |  |", t)
        @test occursin("| c16-p8 | Float32 | 32768 | ParticleMesh, Reference | $(fmt(1e3 * s["seconds_per_step"])) | $(fmt(s["ns_per_particle_step"])) | " *
                       "$(fmt(s["ns_per_cell_step"])) | $(fmt(0.01 / s["seconds_per_step"])) |", t)
        @test isfile(joinpath(dir, "cmp", "steps.png")) && isfile(joinpath(dir, "cmp", "steps.json"))
    end
end

# a stand-in state that records the steps it is given: timed_steps! must step exactly 1:steps, once each
struct CountingState
    ks::Vector{Int}
end
ParticleMeshElectromagnetic.step!(st::CountingState, p, k::Integer) = (push!(st.ks, k); st)

@testset "T-1204 the timers step every step once, the host energies read the interior only, and PIConGPU's LWFA directory reads into cells, counts and energies [A5, A7, WP-090]" begin
    for (steps, block) in ((40, 10), (37, 10), (1704, 85))
        st = CountingState(Int[])
        r = timed_steps!(st, nothing, CPU(), steps, block; counter = s -> length(s.ks))
        @test st.ks == collect(1:steps)
        @test [m[1] for m in r.marks] == [1; [k for k in block:block:steps]; (steps % block == 0 ? Int[] : [steps])]
        @test r.counts == [(m[1], m[1]) for m in r.marks]
    end
    # the field energy of one interior value, with the guards filled: ½E²ΔV of the interior alone
    case = TOML.parsefile(BENCH_CASE_FILE)
    u = uniform_entry(case, Dict{String,Any}("name" => "c8", "cells" => [8, 8, 8], "ppc" => [1, 1, 1], "float" => "Float64"))
    st = EMState(uniform_problem(u), bench_numerics(Reference()); record = ())
    initialize!(st, params(uniform_problem(u)))
    g = guards(st.grid)
    for c in (:Ex, :Ey, :Ez, :Bx, :By, :Bz)
        fill!(getfield(st.fields, c), 1.0)
        getfield(st.fields, c)[(g + 1):(g + 8), (g + 1):(g + 8), (g + 1):(g + 8)] .= 0
    end
    st.fields.Ey[g + 3, g + 4, g + 5] = 2.0
    st.fields.Bz[g + 1, g + 8, g + 2] = 3.0
    e = host_energies(st)
    @test e["WE"] ≈ 0.5 * 4 * u.dx^3 && e["WB"] ≈ 0.5 * 9 * u.dx^3
    # PIConGPU's LWFA directory: the box it computes, the window, the steady interval, the electrons' mean, the energies
    lcase_path = joinpath(REPO, "scripts", "lwfa", "cases", "ionization-3d.toml")
    mktempdir() do dir
        cp(lcase_path, joinpath(dir, "case.toml"))
        write(joinpath(dir, "kind.txt"), "plasma\n")
        open(io -> TOML.print(io, Dict("kind" => "lwfa", "float" => "Float32", "warmup" => 765, "block" => 85, "ranks" => 2)), joinpath(dir, "entry.toml"), "w")
        write(joinpath(dir, "picongpu.log"), """
        initialization time:  3sec 0msec = 3.0 sec
         44 % =      765 | time elapsed:            30sec 0msec | avg time per step:  40msec
         99 % =     1700 | time elapsed:       1min 10sec 0msec | avg time per step:  40msec
        calculation  simulation time:  1min 11sec 0msec = 71.0 sec
        full simulation time:  1min 15sec 0msec = 75.0 sec
        """)
        U = reference_units(0.8e-6)
        J = U.energy * U.density * U.length^3
        write(joinpath(dir, "fields_energy.dat"), "#step total Bx By Bz Ex Ey Ez\n0 0 0 0 0 0 0 0\n1704 $(10J) $(J) 0 0 $(2J) $(7J) 0\n")
        write(joinpath(dir, "e_macroParticlesCount.dat"), "0 100\n765 1000\n1700 3000\n")
        write(joinpath(dir, "eb_macroParticlesCount.dat"), "765 0\n1700 200\n")
        r = read_picongpu_bench(dir)
        @test r["cells"] == [1104, 128, 128] && r["computed_cells"] == 1104 * 128 * 128 && r["window_cells"] == [552, 128, 128] && r["steps"] == 1704
        @test r["steady"]["from"] == 765 && r["steady"]["to"] == 1700 && r["steady"]["seconds_per_step"] ≈ 40 / 935
        @test r["steady"]["mean_particles"] ≈ (1000 + 3200) / 2 && r["steady"]["ns_per_particle_step"] ≈ 1e9 * (40 / 935) / 2100
        @test r["steady"]["ns_per_cell_step"] ≈ 1e9 * (40 / 935) / (1104 * 128 * 128)
        @test r["check"]["energy_end"]["WE"] ≈ 9 && r["check"]["energy_end"]["WB"] ≈ 1
        @test r["ranks"] == 2 && r["init_seconds"] == 3.0 && r["loop_seconds"] == 71.0 && r["entry"] == "plasma"
        @test r["check"]["first_nonfinite_step"] === nothing && r["check"]["fields_energy"] == [[0, 0.0], [1704, 10.0]]
        # fields that blew up: PIConGPU prints nan, the reader keeps the timing and says from which energy row
        write(joinpath(dir, "fields_energy.dat"), "#step total Bx By Bz Ex Ey Ez\n0 0 0 0 0 0 0 0\n850 $(10J) $(J) 0 0 $(2J) $(7J) 0\n1700 nan nan nan nan nan nan nan\n")
        r = read_picongpu_bench(dir)
        @test r["check"]["first_nonfinite_step"] == 1700 && r["check"]["fields_energy"][3] == [1700, nothing] && r["check"]["energy_end"] === nothing
        t = JSON.parsefile(joinpath(dir, "timing.json"))
        @test t["steady"]["seconds_per_step"] ≈ 40 / 935 && t["check"]["fields_energy"][2][2] ≈ 10 && t["check"]["fields_energy"][3][2] === nothing
        tab = bench_table(Dict("groups" => Dict("lwfa/plasma" => Dict("kind" => "lwfa", "entry" => "plasma", "rows" => Dict("picongpu" => t)))))
        @test occursin("| plasma | Float32 | PIConGPU 0.8.0 (fields non-finite by step 1700) | 1104 × 128 × 128 |", tab)
        # a comparison of LWFA runs alone (gpu-3d-lwfa64.toml), from two roots: the non-finite run is left out and listed,
        # the finite one makes the only group, keyed by its precision
        cp(joinpath(dir, "timing.json"), mkpath(joinpath(dir, "runs32", "picongpu-lwfa-plasma")) * "/timing.json")
        fin = merge(t, Dict("float" => "Float64", "check" => Dict("first_nonfinite_step" => nothing)))
        open(io -> JSON.print(io, fin), joinpath(mkpath(joinpath(dir, "runs64", "picongpu-lwfa-plasma")), "timing.json"), "w")
        cl = compare_bench([joinpath(dir, "runs32"), joinpath(dir, "runs64")], joinpath(dir, "cmp"))
        @test collect(keys(cl["groups"])) == ["lwfa/plasma/Float64"] && isfile(joinpath(dir, "cmp", "steps.png"))
        @test cl["excluded"] == [Dict("run" => "runs32/picongpu-lwfa-plasma", "first_nonfinite_step" => 1700)] && cl["runs"] == ["runs32", "runs64"]
        @test occursin("Left out: runs32/picongpu-lwfa-plasma, its fields non-finite by step 1700.", bench_table(cl))
        @test length(TOML.parsefile(joinpath(dir, "cmp", "manifest.toml"))["inputs"]) == 2
        # the same run twice is refused
        cp(joinpath(dir, "runs64"), joinpath(dir, "runs64b"))
        @test_throws ErrorException compare_bench([joinpath(dir, "runs64"), joinpath(dir, "runs64b")], joinpath(dir, "cmp2"))
        # a deck with a plasma edge (gpu-3d-lwfa32-edge.toml): the reader carries it, the table says it
        @test !haskey(r, "plasma_edge_cells")
        open(io -> TOML.print(io, Dict("kind" => "lwfa", "float" => "Float32", "warmup" => 765, "block" => 85, "ranks" => 2, "plasma_edge_cells" => 12)),
             joinpath(dir, "entry.toml"), "w")
        write(joinpath(dir, "fields_energy.dat"), "#step total Bx By Bz Ex Ey Ez
0 0 0 0 0 0 0 0
1704 $(10J) $(J) 0 0 $(2J) $(7J) 0
")
        r = read_picongpu_bench(dir)
        @test r["plasma_edge_cells"] == 12 && r["check"]["first_nonfinite_step"] === nothing
        tab = bench_table(Dict("groups" => Dict("lwfa/plasma" => Dict("kind" => "lwfa", "entry" => "plasma", "rows" => Dict("picongpu" => r)))))
        @test occursin("| plasma | Float32 | PIConGPU 0.8.0 (no plasma in the outer 12 transverse cells) | 1104 × 128 × 128 |", tab)
    end
end
