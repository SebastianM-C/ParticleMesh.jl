# Tests of the run-data tools (F3), with the weekly pruning of the CPU box's test and smoke runs:
# julia +1.13 --project=scripts scripts/rundata/test/runtests.jl
# Each test builds a throwaway repository with a bare remote in a temporary directory; nothing here
# touches this repository or the network.
using Test
using TOML
using SHA: sha256

const RD = dirname(@__DIR__)
const RUNDATA = joinpath(RD, "run-data.sh")
const BUDGET = joinpath(RD, "report-budget.sh")
const CPUBOX = joinpath(dirname(RD), "cpu-box.sh")
const PRUNE = joinpath(RD, "prune-runs.sh")
const GITENV = ("GIT_AUTHOR_NAME" => "test", "GIT_AUTHOR_EMAIL" => "test@example.invalid",
                "GIT_COMMITTER_NAME" => "test", "GIT_COMMITTER_EMAIL" => "test@example.invalid",
                "GIT_CONFIG_GLOBAL" => "/dev/null", "GIT_CONFIG_NOSYSTEM" => "1")

sh(dir, cmd::Cmd) = read(setenv(addenv(cmd, GITENV...); dir), String)
# exit code and combined output of a command that may fail
function trysh(dir, cmd::Cmd)
    out = IOBuffer()
    p = run(pipeline(ignorestatus(setenv(addenv(cmd, GITENV...); dir)); stdout = out, stderr = out))
    return p.exitcode, String(take!(out))
end
hexsha(path) = bytes2hex(open(sha256, path))

# A clone `work` of a bare `remote.git` whose main is pushed, scripts/runs/ ignored as in this repository.
function fixture(root)
    remote, work = joinpath(root, "remote.git"), joinpath(root, "work")
    sh(root, `git init -q --bare -b main $remote`)
    sh(root, `git clone -q $remote $work`)
    write(joinpath(work, ".gitignore"), "scripts/runs/\n")
    write(joinpath(work, "README.md"), "fixture\n")
    sh(work, `git add .gitignore README.md`)
    sh(work, `git commit -q -m init`)
    sh(work, `git push -q origin HEAD:main`)
    sh(work, `git fetch -q origin`)
    return work
end
function run_dir(work, name)
    d = joinpath(work, "scripts", "runs", name)
    mkpath(joinpath(d, "plots"))
    write(joinpath(d, "manifest.toml"), "commit = \"abc\"\n")
    write(joinpath(d, "plots", "field.png"), rand(UInt8, 3000))
    return d
end

@testset "T-930 publish pushes runs/<tag> with the run directories and writes their published.toml [A6]" begin
    mktempdir() do root
        work = fixture(root)
        d = run_dir(work, "demo")
        out = sh(work, `bash $RUNDATA publish demo-1 scripts/runs/demo`)
        @test occursin("pushed runs/demo-1", out)
        p = TOML.parsefile(joinpath(d, "published.toml"))
        @test p["branch"] == "runs/demo-1"
        @test strip(sh(work, `git ls-remote origin refs/heads/runs/demo-1`))[1:40] == p["commit"]
        paths = sort([f["path"] for f in p["files"]])
        @test paths == ["scripts/runs/demo/manifest.toml", "scripts/runs/demo/plots/field.png"]
        for f in p["files"]
            @test f["sha256"] == hexsha(joinpath(work, f["path"]))
            @test f["bytes"] == filesize(joinpath(work, f["path"]))
        end
        # the commit is HEAD plus the run, and the worktree, its index and its branch are untouched
        @test strip(sh(work, `git rev-parse $(p["commit"])^`)) == strip(sh(work, `git rev-parse HEAD`))
        @test strip(sh(work, `git status --porcelain`)) == ""
        @test strip(sh(work, `git log -1 --format=%s`)) == "init"
    end
end

@testset "T-934 publish records a non-ASCII or tab file name and the committed blob under core.autocrlf=input [A6]" begin
    mktempdir() do root
        work = fixture(root)
        sh(work, `git config core.autocrlf input`)
        d = run_dir(work, "demo")
        name = "a₀\tb.png"
        write(joinpath(d, "plots", name), rand(UInt8, 100))
        write(joinpath(d, "log.txt"), "one\r\ntwo\r\n")
        sh(work, `bash $RUNDATA publish demo-1 scripts/runs/demo`)
        p = TOML.parsefile(joinpath(d, "published.toml"))
        files = Dict(f["path"] => f for f in p["files"])
        @test haskey(files, "scripts/runs/demo/plots/$name")
        # the record holds the hash of the committed blob: CRLF normalized to LF
        log = files["scripts/runs/demo/log.txt"]
        @test log["bytes"] == 8 && log["sha256"] == bytes2hex(sha256("one\ntwo\n"))
        @test log["sha256"] != hexsha(joinpath(d, "log.txt"))
        # a fetch with the same setting normalizes nothing on the way out, so the record checks
        other = joinpath(root, "other")
        sh(root, `git clone -q $(joinpath(root, "remote.git")) $other`)
        record = joinpath(root, "published.toml")
        cp(joinpath(d, "published.toml"), record)
        out = sh(other, `bash $RUNDATA fetch $record`)
        @test occursin("matches its SHA-256", out)
        @test isfile(joinpath(other, "scripts/runs/demo/plots", name))
    end
end

@testset "T-931 publish refuses a used tag, large or leaking files, an unpushed HEAD and other paths [A6]" begin
    mktempdir() do root
        work = fixture(root)
        run_dir(work, "a")
        sh(work, `bash $RUNDATA publish t1 scripts/runs/a`)
        run_dir(work, "b")
        code, out = trysh(work, `bash $RUNDATA publish t1 scripts/runs/b`)
        @test code == 64 && occursin("exists; pick a new tag", out)
        code, out = trysh(work, `bash $RUNDATA publish t2 scripts/runs/a`)
        @test code == 64 && occursin("published already", out)
        code, out = trysh(work, `bash $RUNDATA publish t2 README.md`)
        @test code == 64 && occursin("name a directory exactly", out)
        code, out = trysh(work, `bash $RUNDATA publish t2 scripts/runs/../x`)
        @test code == 64 && occursin("name a directory exactly", out)
        big = run_dir(work, "big")
        open(io -> truncate(io, 21 * 1024^2), joinpath(big, "dump.bin"), "w")
        code, out = trysh(work, `bash $RUNDATA publish t2 scripts/runs/big`)
        @test code == 64 && occursin("over 20 MB", out)
        leak = run_dir(work, "leak")
        write(joinpath(leak, "log.txt"), "host " * join(["10", "1", "2", "3"], ".") * "\n")
        code, out = trysh(work, `bash $RUNDATA publish t2 scripts/runs/leak`)
        @test code == 64 && occursin("leak-scan pattern", out)
        sh(work, `git commit -q --allow-empty -m local`)
        code, out = trysh(work, `bash $RUNDATA publish t2 scripts/runs/b`)
        @test code == 64 && occursin("not on any pushed branch", out)
        @test isempty(strip(sh(work, `git ls-remote origin refs/heads/runs/t2`)))
    end
end

@testset "T-932 fetch restores a published run and checks every file against its SHA-256 [A6]" begin
    mktempdir() do root
        work = fixture(root)
        d = run_dir(work, "demo")
        sh(work, `bash $RUNDATA publish demo-1 scripts/runs/demo`)
        record = joinpath(root, "published.toml")
        cp(joinpath(d, "published.toml"), record)
        # a fresh clone, as a reviewer has it
        other = joinpath(root, "other")
        sh(root, `git clone -q $(joinpath(root, "remote.git")) $other`)
        out = sh(other, `bash $RUNDATA fetch $record`)
        @test occursin("matches its SHA-256", out)
        @test read(joinpath(other, "scripts/runs/demo/plots/field.png")) == read(joinpath(d, "plots/field.png"))
        # a local file that differs is kept and reported
        write(joinpath(other, "scripts/runs/demo/manifest.toml"), "commit = \"changed\"\n")
        code, out = trysh(other, `bash $RUNDATA fetch $record`)
        @test code == 64 && occursin("MISMATCH scripts/runs/demo/manifest.toml", out)
        # a record naming a commit that is not on its branch
        p = TOML.parsefile(record)
        p["commit"] = repeat("0", 40)
        open(io -> TOML.print(io, p), joinpath(root, "forged.toml"), "w")
        code, out = trysh(other, `bash $RUNDATA fetch $(joinpath(root, "forged.toml"))`)
        @test code == 64 && occursin("is not on runs/demo-1", out)
        # by tag: the run directories of the branch, never over a local one
        third = joinpath(root, "third")
        sh(root, `git clone -q $(joinpath(root, "remote.git")) $third`)
        out = sh(third, `bash $RUNDATA fetch demo-1`)
        @test strip(out) == "scripts/runs/demo"
        @test isfile(joinpath(third, "scripts/runs/demo/manifest.toml"))
        code, out = trysh(third, `bash $RUNDATA fetch demo-1`)
        @test code == 64 && occursin("exists already", out)
        code, out = trysh(third, `bash $RUNDATA fetch no-such-tag`)
        @test code == 64 && occursin("no branch runs/no-such-tag", out)
    end
end

@testset "T-933 report-budget holds files added or changed under reports/ to 1 MB each and 5 MB in all [A6]" begin
    mktempdir() do root
        work = fixture(root)
        base = strip(sh(work, `git rev-parse HEAD`))
        commit!(msg) = (sh(work, `git add -A`); sh(work, `git commit -q -m $msg`); strip(sh(work, `git rev-parse HEAD`)))
        mkpath(joinpath(work, "reports", "r"))
        write(joinpath(work, "reports", "r", "fig.png"), rand(UInt8, 900_000))
        write(joinpath(work, "reports", "r.md"), "text\n")
        write(joinpath(work, "elsewhere.bin"), rand(UInt8, 2_000_000))   # outside reports/: not counted
        small = commit!("small")
        code, out = trysh(work, `bash $BUDGET $base $small`)
        @test code == 0 && occursin("900005 bytes", out)
        write(joinpath(work, "reports", "r", "big.h5"), rand(UInt8, 1_000_001))
        big = commit!("big")
        code, out = trysh(work, `bash $BUDGET $small $big`)
        @test code == 1 && occursin("over 1 MB: reports/r/big.h5", out)
        rm(joinpath(work, "reports", "r", "big.h5"))
        removed = commit!("removed")
        @test first(trysh(work, `bash $BUDGET $big $removed`)) == 0           # a deletion costs nothing
        for i in 1:5
            write(joinpath(work, "reports", "r", "p$i.png"), rand(UInt8, 900_000))
        end
        many = commit!("many")
        code, out = trysh(work, `bash $BUDGET $removed $many`)
        @test code == 0                                                      # 4.5 MB
        code, out = trysh(work, `bash $BUDGET $base $many`)
        @test code == 1 && occursin("over the 5 MB budget", out)              # 5.4 MB since base
        write(joinpath(work, "reports", "r", "fig.png"), rand(UInt8, 1_200_000))
        changed = commit!("changed")
        code, out = trysh(work, `bash $BUDGET $many $changed`)
        @test code == 1 && occursin("over 1 MB: reports/r/fig.png", out)     # a changed file counts too
        @test first(trysh(work, `bash $BUDGET $base`)) == 64
    end
end

# A request of one julia step, pushed with `cpu-box.sh submit`, and the box's part played here: the
# result as one commit on runs/<tag>, as the relay pushes it.
function box_request(root, tag, category)
    req = joinpath(root, "$tag.toml")
    write(req, "timeout = 600\ncategory = \"$category\"\noutputs = []\n[[steps]]\nkind = \"julia\"\nargs = [\"-e\", \"1\"]\n")
    return req
end
function box_run(root, work, tag, category)
    out = sh(work, `bash $CPUBOX submit $tag $(box_request(root, tag, category))`)
    @test occursin("pushed runs/$tag", out)
    box = joinpath(root, "box-$tag")
    sh(root, `git clone -q $(joinpath(root, "remote.git")) $box`)
    sh(box, `git fetch -q origin refs/heads/runs/$tag`)
    sh(box, `git checkout -q --detach FETCH_HEAD`)
    write(joinpath(box, "box-status.toml"), "ok = true\ntag = \"$tag\"\n")
    write(joinpath(box, "box-log.txt"), "log of $tag\n")
    sh(box, `git add box-status.toml box-log.txt`)
    sh(box, `git commit -q -m "CPU box result for $tag: ok"`)
    sh(box, `git push -q origin HEAD:refs/heads/runs/$tag`)
    return strip(sh(box, `git rev-parse HEAD`))
end
# the run branches of the remote, as "<commit> <tag>" lines
run_branches(work) = sort([replace(l, "\trefs/heads/runs/" => " ") for l in eachline(IOBuffer(sh(work, `git ls-remote origin 'refs/heads/runs/*'`)))])
# prune-runs.sh with its clock set `days` days ahead
prune(work, days, args...) = trysh(work, addenv(`bash $PRUNE $args`, "PRUNE_RUNS_NOW" => string(round(Int, time()) + days * 86400)))

@testset "T-1271 prune-runs deletes the branch of a test or smoke run two weeks after its result, and no other [A6]" begin
    mktempdir() do root
        work = fixture(root)
        result = Dict(tag => box_run(root, work, tag, category) for (tag, category) in
                      (("suite-1", "test"), ("smoke-1", "smoke"), ("scan-1", "validation"), ("plain-1", "unspecified")))
        sh(work, `bash $CPUBOX submit pending-1 $(box_request(root, "pending-1", "test"))`)   # no result yet
        run_dir(work, "demo")
        sh(work, `bash $RUNDATA publish demo-1 scripts/runs/demo`)                             # published run data
        before = run_branches(work)
        @test length(before) == 6
        # no result is two weeks old: nothing goes
        code, out = prune(work, 0)
        @test code == 0 && occursin("prune-runs: 0 deleted, 6 kept", out)
        code, out = prune(work, 13)
        @test code == 0 && occursin("prune-runs: 0 deleted, 6 kept", out)
        @test run_branches(work) == before
        # fifteen days after the results the dry run names the two, with their commits, and deletes nothing
        code, out = prune(work, 15, "--dry-run")
        @test code == 0 && occursin("prune-runs: 2 to delete, 4 to keep", out)
        @test occursin("would delete runs/suite-1 (test run, result of ", out) && occursin(result["suite-1"], out)
        @test occursin("would delete runs/smoke-1 (smoke run, result of ", out) && occursin(result["smoke-1"], out)
        @test count("would delete", out) == 2
        @test run_branches(work) == before
        code, out = prune(work, 15)
        @test code == 0 && occursin("prune-runs: 2 deleted, 4 kept", out)
        @test occursin("deleted runs/suite-1 (test run", out) && occursin(result["suite-1"], out)
        @test occursin("deleted runs/smoke-1 (smoke run", out) && occursin(result["smoke-1"], out)
        @test run_branches(work) == filter(l -> !endswith(l, " suite-1") && !endswith(l, " smoke-1"), before)
        # the worktree, its index and its branches are untouched, and a second run finds nothing
        @test strip(sh(work, `git status --porcelain`)) == ""
        @test strip(sh(work, `git for-each-ref --format='%(refname)' refs/heads refs/runs`)) == "refs/heads/main"
        code, out = prune(work, 15)
        @test code == 0 && occursin("prune-runs: 0 deleted, 4 kept", out)
        # the commit is still pushable while a clone holds it: the branch comes back as it was
        sh(joinpath(root, "box-suite-1"), `git push -q origin $(result["suite-1"]):refs/heads/runs/suite-1`)
        @test run_branches(work) == filter(l -> !endswith(l, " smoke-1"), before)
    end
end

@testset "T-1272 prune-runs keeps a run that a tracked file names, takes --days, and exits 1 on a refused delete [A6]" begin
    mktempdir() do root
        work = fixture(root)
        result = Dict(tag => box_run(root, work, tag, "test") for tag in ("cited-1", "loose-1", "stuck-1"))
        mkpath(joinpath(work, "reports"))
        write(joinpath(work, "reports", "note.md"), "The suite's log is on the run branch `runs/cited-1`.\n")
        sh(work, `git add reports/note.md`)
        sh(work, `git commit -q -m note`)
        before = run_branches(work)
        # --days moves the limit
        code, out = prune(work, 15, "--days", "30", "--dry-run")
        @test code == 0 && occursin("prune-runs: 0 to delete, 3 to keep (test and smoke runs go 30 days after their result)", out)
        code, out = prune(work, 3, "--days", "2", "--dry-run")
        @test code == 0 && occursin("prune-runs: 2 to delete, 1 to keep", out) && !occursin("cited-1", out)
        # a remote that refuses to delete a branch: the run says which, deletes what it can, and exits 1
        hook = joinpath(root, "remote.git", "hooks", "pre-receive")
        write(hook, "#!/bin/sh\nwhile read old new ref; do\n  [ \"\$ref\" = refs/heads/runs/stuck-1 ] && { echo 'no deletes here' >&2; exit 1; }\ndone\nexit 0\n")
        chmod(hook, 0o755)
        code, out = prune(work, 15)
        @test code == 1 && occursin("prune-runs: could not delete runs/stuck-1", out) && occursin("no deletes here", out)
        @test occursin("deleted runs/loose-1 (test run", out) && occursin("prune-runs: 1 deleted, 2 kept", out)
        @test run_branches(work) == filter(l -> !endswith(l, " loose-1"), before)
        # arguments
        for args in (("--days",), ("--days", "soon"), ("--all",), ("runs/cited-1",))
            code, out = prune(work, 15, args...)
            @test code == 64 && occursin("prune-runs: ", out)
        end
        @test run_branches(work) == filter(l -> !endswith(l, " loose-1"), before)
        # without run branches there is nothing to do
        mktempdir() do empty
            code, out = prune(fixture(empty), 15)
            @test code == 0 && occursin("prune-runs: no run branches", out)
        end
    end
end

# Scripts load their backend at the top level and take it from RunManifests (WP-111), so no code
# needs to call into a newer world; the pattern is assembled so that this file does not match it.
@testset "T-1442 no Julia file in the repository calls invokelatest [WP-111]" begin
    repo = dirname(dirname(RD))
    pattern = Regex("invoke" * "latest\\s*\\(")
    found = String[]
    for top in ("src", "lib", "test", "benchmark", "scripts", "docs")
        isdir(joinpath(repo, top)) || continue
        for (dir, dirs, files) in walkdir(joinpath(repo, top))
            filter!(d -> !startswith(d, ".") && relpath(joinpath(dir, d), repo) != joinpath("scripts", "runs"), dirs)
            for f in filter(endswith(".jl"), files), (n, line) in enumerate(eachline(joinpath(dir, f)))
                occursin(pattern, line) && push!(found, "$(relpath(joinpath(dir, f), repo)):$n")
            end
        end
    end
    isempty(found) || @info "load the package at the script's top level (`using CUDACore`) and take the backend from RunManifests.backend_named instead" found
    @test isempty(found)
end
