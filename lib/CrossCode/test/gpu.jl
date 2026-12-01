# The Smilei GPU build's namelists and the load-check run (WP-030). Included by runtests.jl.

# The lines of a namelist other than the one setting `key`.
without_key(text, key) = filter(l -> !occursin(Regex("^\\s*$key\\s*="), l), split(text, '\n'))
python_parses(text) = (f = tempname() * ".py"; write(f, text);
    success(`python3 -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" $f`))

@testset "T-431 the GPU namelist differs from the CPU one only in the build and the layout [A5, WP-030]" begin
    @test Sys.which("python3") !== nothing
    for name in ("landau-oblique-2d", "weibel-2d")
        c = load_case(name)
        cpu = namelist(c)
        gpu = namelist(c; gpu = true)
        @test !occursin("gpu_computing", cpu)
        @test count("gpu_computing", gpu) == 1 && nl_value(gpu, "gpu_computing") == "True"
        @test nl_value(gpu, "number_of_patches") == "[1, 1]"
        # apart from the gpu line, only the patch line differs; with the CPU's layout nothing does
        lc, lg = split(cpu, '\n'), without_key(gpu, "gpu_computing")
        @test length(lc) == length(lg)
        diffs = [(a, b) for (a, b) in zip(lc, lg) if a != b]
        @test length(diffs) == 1 && occursin("number_of_patches", diffs[1][1])
        pc = smilei_parameters(c).number_of_patches
        @test without_key(namelist(c; gpu = true, patches = pc), "gpu_computing") == lc
        p = smilei_parameters(c; gpu = true)
        @test p.threads == 1 && p.gpu_computing && p.number_of_patches == (1, 1)
        @test smilei_parameters(c).threads == prod(pc) && !smilei_parameters(c).gpu_computing
        @test python_parses(gpu)
    end
    # the patch rule: per axis a power of 2 dividing the cells, more than 5 cells per patch
    c = load_case("landau-oblique-2d")    # 128 × 128 cells
    @test smilei_parameters(c; patches = (16, 8)).number_of_patches == (16, 8)
    @test_throws ErrorException smilei_parameters(c; patches = (3, 1))
    @test_throws ErrorException smilei_parameters(c; patches = (32, 1))   # 4 cells per patch
    @test_throws ErrorException smilei_parameters(c; patches = (4,))
    # the rule at its edges, on cell counts where they show: 96 cells in 16 patches have 6 cells
    # each (accepted), 80 cells in 16 have 5 (refused), 96 in 3 or 6 are not powers of 2
    @test SmileiDeck.check_patches((16, 1), (96, 96)) == (16, 1)
    @test_throws ErrorException SmileiDeck.check_patches((16, 1), (80, 80))
    @test_throws ErrorException SmileiDeck.check_patches((3, 1), (96, 96))
    @test_throws ErrorException SmileiDeck.check_patches((6, 1), (96, 96))
    # a GPU run is one rank without threads whatever its layout
    @test smilei_parameters(c; gpu = true, patches = (4, 4)).threads == 1
    # schema 1 has no GPU path (Smilei's GPU port covers 2D and 3D Cartesian)
    @test_throws ErrorException namelist(load_case("landau"); gpu = true)
    @test_throws ErrorException smilei_parameters(load_case("landau"); patches = (2,))
    @test_throws ErrorException SmileiDeck.prepare_run("landau-oblique-2d"; runs = mktempdir(), fastmath = false)
end

@testset "T-433 the load-check run: one step, the t = 0 corner of every mobile species [A5, WP-030]" begin
    for name in ("landau-oblique-2d", "weibel-2d")
        c = load_case(name)
        s = first(case_seeds(c))
        p = smilei_parameters(c)
        for gpu in (false, true)
            full = namelist(c; seed = s, gpu)
            lc = namelist(c; seed = s, gpu, load_check = true)
            @test python_parses(lc)
            @test nl_number(lc, "number_of_timesteps") == 1
            @test floor(Int, nl_number(lc, "simulation_time") / nl_number(lc, "timestep")) == 1
            # the case's namelist up to its diagnostics, apart from the step count and the cadences
            head(x) = split(x[1:findfirst("DiagScalar(", x).start-1], '\n')
            hf, hl = head(full), head(lc)
            @test length(hf) == length(hl)
            changed = [strip(split(a, "=")[1]) for (a, b) in zip(hf, hl) if a != b]
            @test sort(changed) == ["number_of_timesteps", "print_every", "simulation_time"]
            # every diagnostic at t = 0 only: the cadences exceed the one step
            every = [parse(Int, m[1]) for m in eachmatch(r"every = (\d+)", lc[findfirst("DiagScalar(", lc).start:end])]
            @test every[1] == 1 && all(>(1), every[2:end])
            mobile = [x.name for x in p.species if x.time_frozen == 0]
            tracked = [m[1] for m in eachmatch(r"DiagTrackParticles\(\s*species = \"([^\"]+)\"", lc)]
            @test tracked == mobile
            @test count("filter = pm_load_check_corner", lc) == length(mobile)
            @test occursin(r"\n    return \(particles\.x < [0-9.e-]+\) \* \(particles\.y < [0-9.e-]+\)\n", lc)
            corner = parse.(Float64, [m[1] for m in eachmatch(r"particles\.[xy] < ([0-9.e-]+)", lc)])
            @test corner == collect(p.grid_length ./ 8)
            @test count("attributes = [\"x\", \"y\", \"px\", \"py\", \"pz\", \"w\"]", lc) == length(mobile)
            @test (count("gpu_computing", lc) == 1) == gpu
        end
    end
    runs = mktempdir()
    c = load_case("landau-oblique-2d")
    h = bytes2hex(open(sha256, c["_path"]))[1:8]
    for (gpu, layout, tag) in ((true, nothing, "smilei-gpu-loadcheck-landau-oblique-2d-p1x1-$h"),
                               (true, (4, 4), "smilei-gpu-loadcheck-landau-oblique-2d-p4x4-$h"),
                               (false, nothing, "smilei-loadcheck-landau-oblique-2d-p4x4-$h"))
        dir = SmileiDeck.prepare_run("landau-oblique-2d"; runs, gpu, patches = layout, load_check = true)
        @test basename(dir) == tag
        @test !isdir(joinpath(dir, "seed-$(first(case_seeds(c)))"))   # one run, the first seed
        m = TOML.parsefile(joinpath(dir, "manifest.toml"))
        @test m["load_check"] == true && m["seeds"] == [first(case_seeds(c))]
        @test read(joinpath(dir, "namelist.py"), String) ==
              namelist(c; seed = first(case_seeds(c)), gpu, patches = layout, load_check = true)
        @test occursin("namelist.py > smilei.log", read(joinpath(dir, "run.sh"), String))
    end
end
