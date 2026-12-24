using Test
using RunManifests
using TOML: TOML
using KernelAbstractions: KernelAbstractions, CPU
using RunManifests.Dates: DateTime, Second, UTC, now, @dateformat_str

@testset "T-1240 a manifest records SHA-256 test vectors, relative inputs and keeps earlier entries [A6, WP-092]" begin
    mktempdir() do d
        # FIPS 180-2's test vectors: the empty message and "abc"
        write(joinpath(d, "empty.txt"), "")
        write(joinpath(d, "abc.txt"), "abc")
        @test file_hash(joinpath(d, "empty.txt")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        @test file_hash(joinpath(d, "abc.txt")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        mkpath(joinpath(d, "run"))
        outside = joinpath(d, "abc.txt")
        inside = joinpath(d, "run", "case.toml")
        write(inside, "name = \"x\"\n")
        write_manifest(joinpath(d, "run"); inputs = [outside, "case.toml"], extra = Dict{String,Any}("step" => "prepare"))
        m = read_manifest(joinpath(d, "run"))
        # an input inside the run directory is recorded relative to it, one outside by the path given
        @test m["inputs"]["case.toml"] == "sha256:" * file_hash(inside)
        @test m["inputs"][outside] == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        @test m["step"] == "prepare" && occursin(r"^\d{4}-\d\d-\d\dT.*Z$", m["updated"])
        # a second step adds to the manifest: earlier inputs and entries stay unless overwritten
        write(joinpath(d, "run", "summary.json"), "{}")
        write_manifest(joinpath(d, "run"); inputs = ["summary.json"], extra = Dict{String,Any}("analyzed" => true))
        m2 = read_manifest(joinpath(d, "run"))
        @test m2["inputs"]["case.toml"] == m["inputs"]["case.toml"] && haskey(m2["inputs"], "summary.json")
        @test m2["step"] == "prepare" && m2["analyzed"] === true
        @test m2 == TOML.parsefile(joinpath(d, "run", "manifest.toml"))
        # an entry of extra overwrites the one before it, and the time stamp moves
        sleep(0.01)
        write_manifest(joinpath(d, "run"); extra = Dict{String,Any}("step" => "analyze"))
        m3 = read_manifest(joinpath(d, "run"))
        @test m3["step"] == "analyze" && m3["updated"] > m2["updated"] && m3["inputs"] == m2["inputs"]
        # the file's keys are sorted, so two runs of the same steps write the same bytes
        keys_in_file = [m.captures[1] for m in eachmatch(r"^(\w+) ="m, read(joinpath(d, "run", "manifest.toml"), String))]
        @test issorted(keys_in_file) && "step" in keys_in_file
        # the bytes as they are, against sha256sum: a final newline, a CR, and a file past 1 MiB
        write(joinpath(d, "nl.txt"), "abc\n")
        write(joinpath(d, "crlf.txt"), "a\r\nb\n")
        write(joinpath(d, "big.txt"), repeat("a", 2^21))
        @test file_hash(joinpath(d, "nl.txt")) == "edeaaff3f1774ad2888673770c6d64097e391bc362d7d6fb34982ddf0efd18cb"
        @test file_hash(joinpath(d, "crlf.txt")) == "953bba9ac9726eaea07e844abcf144a0afe998039257c7a88b6665819597f39d"
        @test file_hash(joinpath(d, "big.txt")) == "5256ec18f11624025905d057d6befb03d77b243511ac5f77ed5e0221ce6d84b5"
        # three inputs, one given relative but outside, one in a sibling directory whose name
        # starts with the run directory's: both are outside and recorded by the path given
        mkpath(joinpath(d, "run2"))
        sibling = joinpath(d, "run2", "x.txt")
        write(sibling, "x")
        write_manifest(joinpath(d, "run"); inputs = ["../nl.txt", sibling, "case.toml"])
        h = read_manifest(joinpath(d, "run"))["inputs"]
        @test h["../nl.txt"] == "sha256:edeaaff3f1774ad2888673770c6d64097e391bc362d7d6fb34982ddf0efd18cb"
        @test h[sibling] == "sha256:" * file_hash(sibling) && !haskey(h, "../run2/x.txt")
        @test h["case.toml"] == m["inputs"]["case.toml"]
    end
end

"Run `git` in `dir` with a fixed identity, quietly."
git_in(dir, args...) = run(pipeline(`git -C $dir -c user.name=t -c user.email=t@example.org -c commit.gpgsign=false $args`; stdout = devnull, stderr = devnull))

@testset "T-1440 a manifest hashes only the inputs the commit does not fix, and every tracked file that changed [A6, WP-111]" begin
    mktempdir() do top
        repo = joinpath(top, "repo")
        mkpath(joinpath(repo, "src"))
        write(joinpath(repo, "src", "a.jl"), "a = 1\n")
        write(joinpath(repo, "src", "b.jl"), "b = 2\n")
        write(joinpath(repo, "src", "gone.jl"), "gone = 3\n")
        write(joinpath(repo, "case.toml"), "n = 4\n")
        git_in(repo, "init", "-q")
        git_in(repo, "add", "src", "case.toml")
        git_in(repo, "commit", "-q", "-m", "first")
        run_dir = joinpath(repo, "runs", "r1")                 # an untracked run directory inside the checkout
        mkpath(run_dir)
        write(joinpath(run_dir, "request.toml"), "seed = 7\n")
        write(joinpath(repo, "extra.toml"), "untracked = true\n")
        outside = joinpath(top, "data.bin")
        write(outside, "abc")
        # a clean tree: tracked inputs are left to the commit, the others are hashed, and nothing changed
        write_manifest(run_dir; root = repo, inputs = [joinpath(repo, "src", "a.jl"), joinpath(repo, "case.toml"), "request.toml",
                                                        joinpath(repo, "extra.toml"), outside])
        m = read_manifest(run_dir)
        c = git_commit(repo)
        @test m["commit"] == c.commit && m["dirty"] === false && m["changed"] == Dict{String,Any}()
        @test sort(collect(keys(m["inputs"]))) == sort(["request.toml", "extra.toml", outside])
        @test m["inputs"]["request.toml"] == "sha256:" * file_hash(joinpath(run_dir, "request.toml"))
        @test m["inputs"]["extra.toml"] == "sha256:" * file_hash(joinpath(repo, "extra.toml"))      # relative to the checkout
        @test m["inputs"][outside] == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        # edit a tracked file, delete one, rename one: the tree is dirty, the three show up under
        # `changed` with their hashes, and the edited input is hashed as an input again
        write(joinpath(repo, "src", "a.jl"), "a = 10\n")
        rm(joinpath(repo, "src", "gone.jl"))
        git_in(repo, "mv", "src/b.jl", "src/c.jl")
        rm(joinpath(run_dir, "manifest.toml"))
        write_manifest(run_dir; root = repo, inputs = [joinpath(repo, "src", "a.jl"), joinpath(repo, "case.toml")])
        m = read_manifest(run_dir)
        @test m["dirty"] === true
        @test m["changed"] == Dict{String,Any}("src/a.jl" => "sha256:" * file_hash(joinpath(repo, "src", "a.jl")), "src/gone.jl" => "deleted",
                                               "src/b.jl" => "deleted", "src/c.jl" => "sha256:" * file_hash(joinpath(repo, "src", "c.jl")))
        @test m["inputs"] == Dict{String,Any}("src/a.jl" => "sha256:" * file_hash(joinpath(repo, "src", "a.jl")))
        # the same checkout reached through a symbolic link: git names its real path, the inputs still match
        link = joinpath(top, "link")
        symlink(repo, link)
        d2 = mktempdir()
        write_manifest(d2; root = link, inputs = [joinpath(link, "case.toml"), joinpath(link, "src", "a.jl")])
        m2 = read_manifest(d2)
        @test collect(keys(m2["inputs"])) == ["src/a.jl"] && m2["changed"] == m["changed"]
        # a subdirectory of the checkout as `root`: the same files are tracked, and an untracked file
        # at the top that shares a tracked file's path under `root` is still hashed
        write(joinpath(repo, "a.jl"), "untracked\n")
        d4 = mktempdir()
        write_manifest(d4; root = joinpath(repo, "src"), inputs = [joinpath(repo, "a.jl"), joinpath(repo, "case.toml"), joinpath(repo, "src", "c.jl")])
        m4 = read_manifest(d4)
        @test m4["inputs"] == Dict{String,Any}(joinpath(repo, "a.jl") => "sha256:" * file_hash(joinpath(repo, "a.jl")),
                                               "c.jl" => "sha256:" * file_hash(joinpath(repo, "src", "c.jl")))
        @test m4["changed"] == m["changed"]
        rm(joinpath(repo, "a.jl"))
        # changes that are all staged leave the tree dirty
        git_in(repo, "add", "-A")
        @test git_commit(repo).dirty === true
        git_in(repo, "commit", "-q", "-m", "second")
        @test git_commit(repo).dirty === false
        write(joinpath(repo, "src", "a.jl"), "a = 11\n")
        git_in(repo, "add", "src/a.jl")
        @test git_commit(repo).dirty === true
        # without git (no `root`) every input is hashed, by the path given
        d3 = mktempdir()
        write_manifest(d3; inputs = [joinpath(repo, "case.toml")])
        @test read_manifest(d3)["inputs"] == Dict{String,Any}(joinpath(repo, "case.toml") => "sha256:" * file_hash(joinpath(repo, "case.toml")))
        @test !haskey(read_manifest(d3), "changed")
        # a commit that git cannot see (PM_COMMIT in a container): every input is hashed and `changed` goes
        mktempdir() do nogit
            write(joinpath(nogit, "manifest.toml"), "changed = { \"x\" = \"deleted\" }\n")
            write(joinpath(nogit, "in.txt"), "abc")
            withenv("PM_COMMIT" => c.commit) do
                write_manifest(nogit; root = nogit, inputs = ["in.txt"])
            end
            mn = read_manifest(nogit)
            @test mn["commit_source"] == "PM_COMMIT" && !haskey(mn, "changed") && haskey(mn["inputs"], "in.txt")
        end
    end
end

@testset "T-1441 a script names its backend, and the manifest records that backend's hardware [A6, WP-111]" begin
    @test RunManifests.backend_named("cpu") isa CPU
    # CUDA needs CUDACore loaded at the script's top level (its extension), which this file does only after this testset
    @test Base.get_extension(RunManifests, :RunManifestsCUDACoreExt) === nothing
    @test_throws "using CUDACore" RunManifests.backend_named("cuda")
    @test_throws "using AMDGPU" RunManifests.backend_named("rocm")
    @test_throws "the backends are cpu, cuda and rocm" RunManifests.backend_named("metal")
    @test_throws ArgumentError RunManifests.backend_named("cuda")
    @test_throws ArgumentError RunManifests.backend_named("rocm")
    h = RunManifests.hardware(CPU())
    @test h == Dict{String,Any}("backend" => "KernelAbstractions CPU", "cpu" => Sys.cpu_info()[1].model, "threads" => Threads.nthreads(),
                                "julia" => string(VERSION))
    mktempdir() do d
        write_manifest(d; backend = CPU(), extra = Dict{String,Any}("threads" => 99))
        m = read_manifest(d)
        @test all(m[k] == h[k] for k in ("backend", "cpu", "julia"))
        @test m["threads"] == 99                             # `extra` has the last word
    end
end

using CUDACore: CUDACore, CUDABackend
@testset "T-1443 with CUDACore loaded, cuda is a functional GPU's backend and the manifest names that GPU [A6, WP-111]" begin
    @test Base.get_extension(RunManifests, :RunManifestsCUDACoreExt) !== nothing
    if CUDACore.functional()
        be = RunManifests.backend_named("cuda")
        @test be isa CUDABackend
        h = RunManifests.hardware(be)
        @test h["backend"] == "KernelAbstractions CUDA (CUDACore)" && h["gpu"] == CUDACore.name(CUDACore.device())
        @test h["gpu_total_memory_bytes"] == CUDACore.totalmem(CUDACore.device()) && h["cudacore"] == string(pkgversion(CUDACore))
        @test all(h[k] == v for (k, v) in RunManifests.host_hardware())
    else
        # a machine without a working GPU refuses cuda instead of running on the CPU
        @test_throws "CUDA is not functional" RunManifests.backend_named("cuda")
        @test_throws ArgumentError RunManifests.backend_named("cuda")
        println("T-1443: CUDA is not functional here; the GPU's hardware entries are not checked")
    end
end

"A backend that is not the CPU, to see its name in a manifest."
struct OtherBackend <: KernelAbstractions.Backend end

@testset "T-1500 a script's run directory: its name, its place, and what its manifest says of the script and the case [A6, WP-092]" begin
    mktempdir() do top
        top = realpath(top)
        repo = joinpath(top, "repo")
        foreach(d -> mkpath(joinpath(repo, d)), (joinpath("scripts", "study"), "cases"))
        script, case = joinpath(repo, "scripts", "study", "scan.jl"), joinpath(repo, "cases", "a.toml")
        write(script, "1\n")
        write(case, "n = 4\n")
        git_in(repo, "init", "-q")
        git_in(repo, "add", "scripts")
        git_in(repo, "commit", "-q", "-m", "first")
        data = joinpath(top, "data.bin")
        write(data, "abc")
        abc = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        # the default place and name: <root>/scripts/runs/<script's directory>-<name>-<UTC stamp>
        dir = RunManifests.run_dir(repo, "small", script; work_package = "WP-000")
        @test dirname(dir) == joinpath(repo, "scripts", "runs") && isdir(dir)
        @test occursin(r"^study-small-\d{8}T\d{6}$", basename(dir))
        m = read_manifest(dir)
        @test m["run_id"] == basename(dir) && m["script"] == joinpath("scripts", "study", "scan.jl") && m["work_package"] == "WP-000"
        @test m["parameters"] == Dict{String,Any}() && m["inputs"] == Dict{String,Any}() && !haskey(m, "case")
        @test m["commit"] == git_commit(repo).commit && m["backend"] == "KernelAbstractions CPU"
        # another script's directory names the run; the stamp is UTC wherever the machine is, and inputs are hashed without a case too
        other = joinpath(repo, "scripts", "other", "x.jl")
        mkpath(dirname(other))
        write(other, "2\n")
        t0 = floor(now(UTC), Second)
        dir = withenv("TZ" => "XYZ-5:30") do
            ccall(:tzset, Cvoid, ())
            RunManifests.run_dir(repo, "small", other; work_package = "WP-000", inputs = [data])
        end
        ccall(:tzset, Cvoid, ())
        @test startswith(basename(dir), "other-small-")
        @test t0 <= DateTime(last(split(basename(dir), '-')), dateformat"yyyymmddTHHMMSS") <= now(UTC)
        @test read_manifest(dir)["inputs"] == Dict{String,Any}(data => abc)
        # a named directory and prefix; the case (untracked here) and the other input are hashed; `extra` wins over the standard entries
        dir = RunManifests.run_dir(repo, "small", script; work_package = "WP-000", dir = joinpath(top, "out", "r1"), params = Dict{String,Any}("n" => 3),
                                   case, inputs = [data], backend = OtherBackend(), extra = Dict{String,Any}("note" => "x", "work_package" => "WP-001"))
        @test dir == joinpath(top, "out", "r1")
        m = read_manifest(dir)
        @test m["run_id"] == "r1" && m["case"] == joinpath("cases", "a.toml") && m["parameters"] == Dict{String,Any}("n" => 3)
        @test m["note"] == "x" && m["work_package"] == "WP-001" && m["backend"] == "KernelAbstractions OtherBackend"
        @test m["inputs"] == Dict{String,Any}(joinpath("cases", "a.toml") => "sha256:" * file_hash(case), data => abc)
        # a run that continues keeps what its directory and its manifest hold; a relative directory is made absolute
        write(joinpath(dir, "kept.txt"), "1")
        @test cd(() -> RunManifests.run_dir(repo, "small", script; work_package = "WP-000", dir = joinpath("out", "r1")), top) == dir
        @test isfile(joinpath(dir, "kept.txt")) && read_manifest(dir)["note"] == "x"
        # so are a relative case and input, though the run's directory holds other files of these names
        dir = joinpath(top, "out", "r2")
        mkpath(joinpath(dir, "cases"))
        write(joinpath(dir, "cases", "a.toml"), "n = 5\n")
        write(joinpath(dir, "b.txt"), "other")
        write(joinpath(repo, "b.txt"), "abc")
        cd(() -> RunManifests.run_dir(repo, "small", script; work_package = "WP-000", dir, case = joinpath("cases", "a.toml"), inputs = ["b.txt"]), repo)
        m = read_manifest(dir)
        @test m["case"] == joinpath("cases", "a.toml")
        @test m["inputs"] == Dict{String,Any}(joinpath("cases", "a.toml") => "sha256:" * file_hash(case), "b.txt" => abc)
        @test occursin(r"^scan-small-\d{8}T\d{6}$", basename(RunManifests.run_dir(repo, "small", script; work_package = "WP-000", prefix = "scan")))
        @test_throws UndefKeywordError RunManifests.run_dir(repo, "small", script)      # every run names its work package
    end
end

@testset "T-184 the manifest stores the bare image id [A5, WP-012]" begin
    id = "7030c120c62ce14dbae971cce76a3973f0a031ef63632a6c4bf4fa20e3937b4c"
    dir = mktempdir()
    log = joinpath(dir, "runner.log")
    write(log, """
    # gpu-run 2026-10-31T17:58:05Z
    # worktree: <worktree> (HEAD 1b01ce7)
    # command: smilei scripts/runs/smilei-landau-9a47a107
    # image: localhost/particlemesh-smilei:e4f0148b8952fc87 id $id
    # network: off, gpu: no, timeout: 7200s
    # gpu-run finished: exit 0 after 51s; image: $id; log: <log>
    """)
    img = image_from_header(log)
    @test img.id == id
    @test img.name == "localhost/particlemesh-smilei:e4f0148b8952fc87"
    # run-smilei.sh's image.txt writes "# image: <name> <id>" without the word id
    txt = joinpath(dir, "image.txt")
    write(txt, "# image: particlemesh-smilei:e4f0148b8952fc87 sha256:$id\n# podman run finished: exit 0\n")
    @test image_from_header(nothing, txt).id == id
    @test image_from_header(joinpath(dir, "absent.log")).id == "unknown"
    # the first image line wins, an upper-case id is stored in lower case, and a short id or a
    # line that does not start with the header's mark is no image
    two = joinpath(dir, "two.txt")
    write(two, "x # image: other $id\n# image: short id 0123abcd\n# image: first ID $(uppercase(id))\n# image: second $id\n")
    @test image_from_header(two) == (; name = "first", id)
    write_manifest(dir; extra = Dict{String,Any}("image" => Dict{String,Any}("id" => img.id, "name" => img.name)))
    m = read_manifest(dir)
    @test m["image"]["id"] == id
    @test occursin(r"^[0-9a-f]{64}$", m["image"]["id"])
end

@testset "T-460 a run manifest names its commit without git: the runner's PM_COMMIT, and says so [A6]" begin
    # A sandbox or container that mounts the worktree but not the repository's .git (the CPU box
    # and the GPU runner before #179's fix) left `commit = "unknown"` in manifests unnoticed.
    sha = "0123456789abcdef0123456789abcdef01234567"
    mktempdir() do d                                   # not a git repository
        withenv("PM_COMMIT" => nothing) do
            c = git_commit(d)
            @test (c.commit, c.commit_source) == ("unknown", "none")
            @test c.dirty === missing
        end
        for bad in ("not-a-commit", sha[1:7], "x" * sha, sha * "0")
            withenv("PM_COMMIT" => bad) do
                @test git_commit(d).commit == "unknown"
            end
        end
        withenv("PM_COMMIT" => sha) do
            c = git_commit(d)
            @test (c.commit, c.commit_source) == (sha, "PM_COMMIT")
            @test c.dirty === missing
            write_manifest(d; root = d)
            m = read_manifest(d)
            @test m["commit"] == sha && m["commit_source"] == "PM_COMMIT" && !haskey(m, "dirty")
            # a manifest first written under git keeps no stale dirty flag next to the new commit
            write(joinpath(d, "manifest.toml"), "commit = \"old\"\ndirty = true\n")
            write_manifest(d; root = d)
            m = read_manifest(d)
            @test m["commit"] == sha && m["commit_source"] == "PM_COMMIT" && !haskey(m, "dirty")
        end
    end
    root = dirname(dirname(dirname(@__DIR__)))           # this checkout: git sees it
    if isdir(joinpath(root, ".git")) || isfile(joinpath(root, ".git"))
        withenv("PM_COMMIT" => sha) do
            c = git_commit(root)
            @test c.commit_source == "git"
            @test c.commit != sha && occursin(r"^[0-9a-f]{40}$", c.commit) && c.dirty isa Bool
            # under git the manifest drops a commit_source left by a run without git
            mktempdir() do d
                write(joinpath(d, "manifest.toml"), "commit = \"$sha\"\ncommit_source = \"PM_COMMIT\"\n")
                write_manifest(d; root)
                m = read_manifest(d)
                @test m["commit"] == c.commit && !haskey(m, "commit_source") && m["dirty"] == c.dirty
            end
        end
    else
        println("T-460: the checkout's .git is not visible here; its git half is skipped")
    end
end

@testset "T-1241 wall times from appended container stamps: a killed start is superseded [A5, WP-092]" begin
    mktempdir() do d
        f = joinpath(d, "container.txt")
        write(f, """
            # compile start: 2026-11-02T10:00:00.000Z
            # compile end: 2026-11-02T10:01:40.000Z
            # run seed-1 seed 1 start: 2026-11-02T10:01:40.000Z
            # compile start: 2026-11-02T11:00:00.000Z
            # compile end: 2026-11-02T11:01:00.000Z
            # run seed-1 seed 1 start: 2026-11-02T11:01:00.000Z
            # run seed-1 seed 1 end: 2026-11-02T11:06:30.000Z
            """)
        @test stamp_interval(f, "# run seed-1 seed 1 start:", "# run seed-1 seed 1 end:") == 330.0
        @test stamp_intervals(f, "# compile start:", "# compile end:") == [100.0, 60.0]
        @test stamp_interval(f, "# never start:", "# never end:") === nothing
        @test stamp_intervals(joinpath(d, "absent.txt"), "a", "b") == Float64[]
        # milliseconds count; with two complete runs stamp_interval gives the first; an end line
        # without a start before it adds nothing
        g = joinpath(d, "two.txt")
        write(g, """
            # run a start: 2026-11-02T10:00:00.250Z
            # run a end: 2026-11-02T10:00:01.500Z
            # run a end: 2026-11-02T10:00:09.000Z
            # run a start: 2026-11-02T10:00:10.000Z
            # run a end: 2026-11-02T10:00:12.000Z
            """)
        @test stamp_intervals(g, "# run a start:", "# run a end:") == [1.25, 2.0]
        @test stamp_interval(g, "# run a start:", "# run a end:") == 1.25
    end
end

using Aqua
@testset "T-1242 RunManifests patches nothing: no piracy, no eval, no stale dependencies or missing compat [A6, WP-092]" begin
    Aqua.test_all(RunManifests)
    # no method added to another module's function from outside, and no code evaluated into one
    srcdir = dirname(pathof(RunManifests))
    for f in filter(endswith(".jl"), readdir(srcdir; join = true))
        @test !occursin(r"@eval|\beval\(|Core\.eval|Base\.eval|include_string|Symbol\(\"ev", read(f, String))
    end
end
