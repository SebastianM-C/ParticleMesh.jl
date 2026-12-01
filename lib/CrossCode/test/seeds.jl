# The run scripts of a seeded case (WP-025). Included by runtests.jl after picongpu.jl.

# A fake command for the run scripts: records its call in calls.txt and sleeps `secs` seconds.
function fake_command(bin, name, body)
    f = joinpath(bin, name)
    write(f, "#!/usr/bin/env bash\n" * body * "\n")
    chmod(f, 0o755)
end

@testset "T-391 a seeded run.sh skips finished seeds and starts none after its budget [A5, WP-025]" begin
    seeds = [11, 22, 33]
    runjob(dir, bin, env...) = read(addenv(`bash $(joinpath(dir, "run.sh"))`, "PM_RUN_DIR" => dir,
        "PATH" => bin * ":" * ENV["PATH"], env...), String)
    # Smilei: seed 11 finished in an earlier job; budget 2 s, each run 3 s
    mktempdir() do dir
        bin = mkpath(joinpath(dir, "bin"))
        fake_command(bin, "smilei", "echo \"\$(basename \"\$PWD\")\" >> \"\$PM_RUN_DIR/calls.txt\"; sleep 3")
        for s in seeds
            mkpath(joinpath(dir, "seed-$s"))
        end
        write(joinpath(dir, "seed-11", "container.txt"), "# start: x\n# end: y\n")
        p = SmileiDeck.smilei_parameters(load_case("landau-oblique-2d"))
        write(joinpath(dir, "run.sh"), SmileiDeck.run_script(p; seeds, budget = 2))
        out1 = runjob(dir, bin)
        @test readlines(joinpath(dir, "calls.txt")) == ["seed-22"]
        @test occursin("# seeds remaining after the budget: 33", out1)
        @test count(l -> startswith(l, "# end:"), readlines(joinpath(dir, "seed-22", "container.txt"))) == 1
        out2 = runjob(dir, bin)                         # the next job runs what is left
        @test readlines(joinpath(dir, "calls.txt")) == ["seed-22", "seed-33"]
        @test occursin("# all seeds done", out2)
        runjob(dir, bin)                                # and a third one runs nothing
        @test length(readlines(joinpath(dir, "calls.txt"))) == 2
        # without a budget every pending seed runs in one job
        write(joinpath(dir, "run.sh"), SmileiDeck.run_script(p; seeds))
        rm(joinpath(dir, "seed-33", "container.txt"))
        rm(joinpath(dir, "seed-22", "container.txt"))
        runjob(dir, bin)
        @test readlines(joinpath(dir, "calls.txt")) == ["seed-22", "seed-33", "seed-22", "seed-33"]
    end
    # PIConGPU: one compile per job that has work, the end lines in the top container.txt
    mktempdir() do dir
        bin = mkpath(joinpath(dir, "bin"))
        fake_command(bin, "pm-versions", "echo 'fake = true'")
        fake_command(bin, "pic-create", "mkdir -p \"\$2/include/picongpu/param\"")
        fake_command(bin, "pic-build", "mkdir -p bin; echo built >> \"\$PM_RUN_DIR/calls.txt\"")
        fake_command(bin, "mpiexec", "echo \"seed \$PIC_SEED in \$(basename \"\$PWD\")\" >> \"\$PM_RUN_DIR/calls.txt\"; sleep 3")
        mkpath(joinpath(dir, "params"))
        write(joinpath(dir, "params", "x.param"), "")
        for s in seeds
            mkpath(joinpath(dir, "seed-$s"))
        end
        write(joinpath(dir, "container.txt"), "# run seed-11 seed 11 start: x\n# run seed-11 seed 11 end: y\n")
        p = merge(PIConGPUDeck.picongpu_parameters(load_case("landau-oblique-2d")), (; seeds))
        write(joinpath(dir, "run.sh"), PIConGPUDeck.run_script(p; budget = 2))
        env = ("PIC_EXAMPLES" => dir, "PICONGPU_TAG" => "t", "PICONGPU_COMMIT" => "c", "PIC_BACKEND" => "b")
        out1 = runjob(dir, bin, env...)
        @test readlines(joinpath(dir, "calls.txt")) == ["built", "seed 22 in seed-22"]
        @test occursin("# seeds remaining after the budget: 33", out1)
        out2 = runjob(dir, bin, env...)
        @test readlines(joinpath(dir, "calls.txt")) == ["built", "seed 22 in seed-22", "built", "seed 33 in seed-33"]
        @test occursin("# all seeds done", out2)
        out3 = runjob(dir, bin, env...)                 # nothing left: no compile
        @test length(readlines(joinpath(dir, "calls.txt"))) == 4 && occursin("# all seeds done", out3)
        lines = readlines(joinpath(dir, "container.txt"))
        for s in seeds                                  # each seed started and ended once
            @test count(==("# run seed-$s seed $s end"), [l[1:findfirst(':', l)-1] for l in lines if startswith(l, "# run ")]) == 1
        end
        @test count(l -> startswith(l, "# compile start:"), lines) == 2   # appended, not overwritten
    end
    # a killed seed (a start line, no end) runs again; a finished one after it does not; the
    # budget lists every seed it did not start, in order, and only those
    for code in (:smilei, :picongpu)
        mktempdir() do dir
            five = [11, 22, 33, 44, 55]
            bin = mkpath(joinpath(dir, "bin"))
            for s in five
                mkpath(joinpath(dir, "seed-$s"))
            end
            if code === :smilei
                fake_command(bin, "smilei", "echo \"\$(basename \"\$PWD\")\" >> \"\$PM_RUN_DIR/calls.txt\"; sleep 3")
                write(joinpath(dir, "seed-11", "container.txt"), "# start: x\n")
                write(joinpath(dir, "seed-44", "container.txt"), "# start: x\n# end: y\n")
                write(joinpath(dir, "run.sh"), SmileiDeck.run_script(SmileiDeck.smilei_parameters(load_case("landau-oblique-2d")); seeds = five, budget = 2))
                env = ()
            else
                fake_command(bin, "pm-versions", "echo 'fake = true'")
                fake_command(bin, "pic-create", "mkdir -p \"\$2/include/picongpu/param\"")
                fake_command(bin, "pic-build", "mkdir -p bin")
                fake_command(bin, "mpiexec", "echo \"seed-\$PIC_SEED\" >> \"\$PM_RUN_DIR/calls.txt\"; sleep 3")
                mkpath(joinpath(dir, "params")); write(joinpath(dir, "params", "x.param"), "")
                write(joinpath(dir, "container.txt"), "# run seed-11 seed 11 start: x\n# run seed-44 seed 44 start: x\n# run seed-44 seed 44 end: y\n")
                p = merge(PIConGPUDeck.picongpu_parameters(load_case("landau-oblique-2d")), (; seeds = five))
                write(joinpath(dir, "run.sh"), PIConGPUDeck.run_script(p; budget = 2))
                env = ("PIC_EXAMPLES" => dir, "PICONGPU_TAG" => "t", "PICONGPU_COMMIT" => "c", "PIC_BACKEND" => "b")
            end
            out = runjob(dir, bin, env...)
            @test readlines(joinpath(dir, "calls.txt")) == ["seed-11"]
            @test occursin("# seeds remaining after the budget: 22 33 55\n", out)
        end
    end
    # prepare_run passes the budget into run.sh in both codes, and leaves it empty without one
    mktempdir() do runs
        for (prep, name) in ((SmileiDeck.prepare_run, "s"), (PIConGPUDeck.prepare_run, "p"))
            @test occursin("\nbudget=5400\n", read(joinpath(prep("landau-oblique-2d"; tag = name * "1", runs, budget = 5400), "run.sh"), String))
            @test occursin("\nbudget=\n", read(joinpath(prep("landau-oblique-2d"; tag = name * "2", runs), "run.sh"), String))
        end
    end
    # the command line: flags anywhere, positional arguments in order
    @test SmileiDeck.cli_options(["case", "--budget", "60", "tag"], ("--budget",)) == (["case", "tag"], Dict("--budget" => "60"))
    @test SmileiDeck.cli_options(["--precision", "Float32", "case", "--budget", "7"], ("--precision", "--budget")) ==
          (["case"], Dict("--precision" => "Float32", "--budget" => "7"))
    @test_throws ErrorException SmileiDeck.cli_options(["case", "--budget"], ("--budget",))
end
