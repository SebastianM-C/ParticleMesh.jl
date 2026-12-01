# WP-013: T-199, the GPU switch (gpu_switch.jl), on the CPU.

"Run gpu_switch.jl in a fresh process with `PM_TEST_GPU` set to `env` (or unset) and no visible CUDA device."
function switch_subprocess(env)
    code = """
    include($(repr(joinpath(@__DIR__, "gpu_switch.jl"))))
    println("FUNCTIONAL ", CUDACore.functional())
    sw = gpu_switch()
    println(sw.run ? "RUN" : gpu_skip_line(sw))
    """
    vars = Dict{String,Union{String,Nothing}}("CUDA_VISIBLE_DEVICES" => "", "PM_TEST_GPU" => env)
    cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) -e $code`, vars)
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = devnull))
    return (; ok = success(p), lines = split(String(take!(out)), '\n'; keepempty = false))
end

@testset "T-199 the GPU switch [A6, WP-013]" begin
    # The decision, for every combination of the variable and the GPU.
    @test gpu_switch("", false).run == false
    @test gpu_switch("", true).run == true
    @test gpu_switch("0", true).run == false && gpu_switch("0", false).run == false
    @test gpu_switch("1", true).run == true
    @test_throws ErrorException gpu_switch("1", false)
    @test_throws ErrorException gpu_switch("yes", true)
    @test startswith(gpu_skip_line(gpu_switch("", false)), "GPU tests (WP-013) not run: ")
    # The suite's own path, in a process with no visible CUDA device: unset or 0, one line and a
    # clean exit; 1, a failure. Should CUDA still report itself functional there, the unset case
    # runs the GPU tests instead, as it must on a machine with a GPU.
    unset = switch_subprocess(nothing)
    @test unset.ok
    functional = "FUNCTIONAL true" in unset.lines
    if functional
        @test "RUN" in unset.lines
    else
        @test count(startswith("GPU tests (WP-013) not run: "), unset.lines) == 1
        @test !switch_subprocess("1").ok
    end
    off = switch_subprocess("0")
    @test off.ok && "GPU tests (WP-013) not run: PM_TEST_GPU=0" in off.lines
end

@testset "T-1210 the GPU testsets can wait for their turn in a machine's GPU queue (PM_GPU_HOLD) [A6]" begin
    @test gpu_hold("") === nothing
    released = joinpath(mktempdir(), "released")
    # A queue's hold mode: answers once it has the GPU, keeps it until its input closes.
    p = gpu_hold("echo granted; cat >/dev/null; touch $(released)")
    @test p isa Base.Process && p in GPU_HOLD
    sleep(0.2)
    @test process_running(p) && !isfile(released)
    close(p.in)
    wait(p)
    @test success(p) && isfile(released)
    filter!(!=(p), GPU_HOLD)
    # Anything but "granted" is refused, so the GPU testsets never run without their turn.
    @test_throws ErrorException gpu_hold("echo busy")
    @test_throws ErrorException gpu_hold("exit 1")
end

@testset "T-1211 the machine GPU queue runs one job at a time, in priority order, with the hold among them [A6]" begin
    queue = normpath(joinpath(@__DIR__, "..", "..", "..", "scripts", "gpu-queue.sh"))
    q = mktempdir()
    order = joinpath(q, "order.txt")
    env = ("GPU_QUEUE_DIR" => q, "PM_GPU_LOCK" => joinpath(q, "lock"), "GPU_QUEUE_POLL" => "0.1")
    gq(args...) = addenv(`bash $queue $args`, env...)
    job(name) = "echo start $name >> $order; sleep 0.3; echo end $name >> $order"
    withenv(env...) do
        # A job already running outside the queue books the card first; the rest wait for it.
        outside = run(`sleep 1.5`; wait = false)
        run(gq("--pid", string(getpid(outside)), "-p", "0", "-t", "outside"); wait = false)
        sleep(0.3)
        for (tag, prio) in (("A", 5), ("B", 5), ("C", 1), ("D", 9))
            read(gq("-d", "-t", tag, "-p", string(prio), "--", "sh", "-c", job(tag)), String)
            sleep(0.05)
        end
        read(gq("-d", "-t", "X", "--", "sh", "-c", "exit 3"), String)
        hold = gpu_hold("bash $queue --hold -t suite")    # waits behind X, ahead of D
        open(io -> println(io, "start suite"), order, "a")
        sleep(0.3)
        open(io -> println(io, "end suite"), order, "a")
        close(hold.in)
        wait(hold)
        filter!(!=(hold), GPU_HOLD)
        deadline = time() + 30
        while !(isfile(order) && count(==("end D"), readlines(order)) == 1) && time() < deadline
            sleep(0.1)
        end
        @test readlines(order) == ["start C", "end C", "start A", "end A", "start B", "end B",
                                   "start suite", "end suite", "start D", "end D"]
        logs = readdir(joinpath(q, "logs"); join = true)
        xlog = only(filter(contains("/X-"), logs))
        @test startswith(last(readlines(xlog)), "# gpu-run finished: exit 3 after ")
        @test success(outside)
        @test contains(read(gq("--status"), String), "waiting, in the order they will run:\n  (none)")
    end
end

"The machine GPU queue of scripts/gpu-queue.sh on a fresh directory, with fast polls and stall checks and no GPU to read."
function queue_env()
    q = mktempdir()
    env = ("GPU_QUEUE_DIR" => q, "PM_GPU_LOCK" => joinpath(q, "lock"), "GPU_QUEUE_POLL" => "0.1",
           "GPU_QUEUE_STALL_EVERY" => "1", "GPU_QUEUE_GRACE" => "2", "GPU_QUEUE_UTIL_CMD" => "echo 0", "HOME" => q)
    queue = normpath(joinpath(@__DIR__, "..", "..", "..", "scripts", "gpu-queue.sh"))
    return q, env, (args...) -> addenv(`bash $queue $args`, env...)
end

"Wait up to 30 s for `cond()`."
function wait_for(cond)
    deadline = time() + 30
    while !cond() && time() < deadline
        sleep(0.1)
    end
    return cond()
end

"Whether a process with exactly this command line is running."
running(args) = any(readdir("/proc")) do d
    all(isdigit, d) || return false
    cl = try read("/proc/$d/cmdline", String) catch; "" end
    return cl == join(args, '\0') * '\0'
end

@testset "T-1212 a driver holds the GPU only for the part inside gpu_turn [A6]" begin
    q, env, gq = queue_env()
    order = joinpath(q, "order.txt")
    note(s) = open(io -> println(io, s), order, "a")
    withenv(env...) do
        hold = "bash $(normpath(joinpath(@__DIR__, "..", "..", "..", "scripts", "gpu-queue.sh"))) --hold -t driver"
        note("compile")                   # before the turn: a queued job may run meanwhile
        @test gpu_turn(hold) do
            read(gq("-d", "-t", "J", "--", "sh", "-c", "echo job >> $order"), String)
            sleep(0.5)
            note("measure")
            42
        end == 42
        @test wait_for(() -> count(==("job"), readlines(order)) == 1)
        @test readlines(order) == ["compile", "measure", "job"]   # J waited for the turn to end
        @test isempty(GPU_HOLD)
        # A turn whose body throws gives the GPU back too: the next job runs.
        @test_throws ErrorException gpu_turn(() -> error("boom"), hold)
        read(gq("-d", "-t", "K", "--", "sh", "-c", "echo after >> $order"), String)
        @test wait_for(() -> "after" in readlines(order))
        @test gpu_turn(() -> 1, "") == 1  # no command, no turn
        # A turn inside a turn takes no second one, which would wait for the first forever.
        @test gpu_turn(() -> gpu_turn(() -> 2, hold), hold) == 2
        @test isempty(GPU_HOLD)
    end
end

@testset "T-1213 the queue stops a job on its timeout or when it stalls, with its whole process group [A6]" begin
    q, env, gq = queue_env()
    log(tag) = joinpath(q, "$tag.log")
    # Sleep lengths no other run of this test on the machine uses, to look for them afterwards.
    s1, s2, s3, s4 = string.(rand(10^6:10^7 - 1, 4))
    withenv(env...) do
        # A timeout stops the job and a child that ignores TERM, with exit 124 and the reason.
        p = run(ignorestatus(gq("-t", "to", "-l", log("to"), "--timeout", "1", "--",
                                "sh", "-c", "sleep $s1 & sh -c 'trap \"\" TERM; sleep $s2'")))
        @test p.exitcode == 124
        @test !running(["sleep", s1]) && !running(["sleep", s2])
        lines = readlines(log("to"))
        @test any(contains("timeout: it held the GPU for 1s; stopping it"), lines)
        @test startswith(last(lines), "# gpu-run finished: exit 124 after ")
        # A job with no output, no CPU use and an idle GPU is stopped as stalled.
        p = run(ignorestatus(gq("-t", "st", "-l", log("st"), "--stall", "2", "--", "sleep", s3)))
        @test p.exitcode == 124 && !running(["sleep", s3])
        @test any(contains("stall: no GPU use, no CPU use and no output for "), readlines(log("st")))
        # One that computes in silence, as a compiling job does, is not.
        p = run(ignorestatus(gq("-t", "busy", "-l", log("busy"), "--stall", "2", "--",
                                "sh", "-c", "end=\$((\$(date +%s) + 4)); while [ \$(date +%s) -lt \$end ]; do :; done; exit 7")))
        @test p.exitcode == 7
        # A signal to the queue stops the job too, and the log still ends with its finish line.
        sig = run(gq("-t", "sig", "-l", log("sig"), "--", "sleep", s4); wait = false)
        @test wait_for(() -> isfile(log("sig")) && any(contains("got the GPU"), readlines(log("sig"))))
        kill(sig, Base.SIGTERM)
        wait(sig)
        @test sig.exitcode == 143 && !running(["sleep", s4])
        @test startswith(last(readlines(log("sig"))), "# gpu-run finished: exit 143 ")
        hist = readlines(joinpath(q, "history.log"))
        @test endswith.(hist, [" stopped=timeout", " stopped=stall", "prep=0s", " stopped=signal"]) == trues(4)
        # The job reads the caller's standard input, and a hold inside it is granted at once.
        @test read(pipeline(`echo hello`, gq("-t", "in", "-l", log("in"), "--", "cat")), String) == ""
        @test "hello" in readlines(log("in"))
        run(gq("-t", "nest", "-l", log("nest"), "--timeout", "10", "--", "sh", "-c",
               "echo | bash $(normpath(joinpath(@__DIR__, "..", "..", "..", "scripts", "gpu-queue.sh"))) --hold"))
        @test "granted" in readlines(log("nest"))
    end
end

@testset "T-1214 the backlog runs whenever the queue runs dry, one file at a time, never ahead of a job [A6]" begin
    q, env, gq = queue_env()
    order = joinpath(q, "order.txt")
    backlog = joinpath(q, "backlog")
    mkpath(backlog)
    for i in 1:3
        write(joinpath(backlog, "0$i-chunk"), "echo fill$i >> $order; sleep 0.2\n")
    end
    withenv(env...) do
        @test contains(read(gq("--status"), String), "backlog, run when the queue is empty: 3 job(s), next 01-chunk")
        # A job that finishes starts the backlog, and each backlog job starts the next.
        run(gq("-t", "real", "--", "sh", "-c", "echo real >> $order"))
        @test wait_for(() -> isfile(order) && "fill3" in readlines(order))
        @test readlines(order) == ["real", "fill1", "fill2", "fill3"]
        @test length(readdir(joinpath(backlog, "taken"))) == 3
        @test wait_for(() -> count(contains("tag=fill-"), readlines(joinpath(q, "history.log"))) == 3)
        @test all(contains("prio=9"), filter(contains("tag=fill-"), readlines(joinpath(q, "history.log"))))
        # While a job holds the GPU, --fill leaves the backlog alone; it runs after that job.
        write(joinpath(backlog, "09-late"), "echo late >> $order\n")
        read(gq("-d", "-t", "holder", "--", "sleep", "3"), String)
        @test wait_for(() -> any(f -> contains(read(joinpath(q, "running", f), String), "tag=holder"), readdir(joinpath(q, "running"))))
        run(gq("--fill"))
        @test isfile(joinpath(backlog, "09-late"))
        @test wait_for(() -> last(readlines(order)) == "late")
        # A backlog job starts in a clean environment, whatever the job before it had set,
        # and a failed --prep starts the backlog too.
        write(joinpath(backlog, "10-env"), "echo \"hold=\${PM_GPU_HOLD:-unset}\" >> $order\n")
        withenv("PM_GPU_HOLD" => "inherited") do
            run(ignorestatus(gq("-t", "badprep", "--prep", "exit 4", "--", "true")))
        end
        @test wait_for(() -> last(readlines(order)) == "hold=unset")
    end
end

@testset "T-1215 --share jobs run side by side within the memory budget, other jobs alone, all in queue order [A6]" begin
    q, env, gq = queue_env()
    log = joinpath(q, "events.txt")
    job(name, secs) = "echo start $name >> $log; sleep $secs; echo end $name >> $log"
    withenv(env..., "GPU_QUEUE_SHARE_GB" => "10") do
        # A and B (4 + 4 GB) share; C (4 GB) does not fit beside them and waits for one of them;
        # X, without --share, waits for all of them; D, a --share job behind X, waits for X.
        for (tag, sh, secs) in (("A", "4", 1.0), ("B", "4", 2.0), ("C", "4", 0.5), ("X", "0", 0.5), ("D", "2", 0.2))
            read(gq("-d", "-t", tag, "--share", sh, "--", "sh", "-c", job(tag, secs)), String)
            sleep(0.15)
        end
        @test wait_for(() -> isfile(log) && "end D" in readlines(log))
        ev = readlines(log)
        at(e) = findfirst(==(e), ev)
        @test at("start B") < at("end A")                  # A and B overlap
        @test at("start C") > at("end A")                  # C waited for room
        @test at("start C") < at("end B")                  # and then shared with B
        @test at("start X") > max(at("end B"), at("end C")) # X ran alone
        @test at("start D") > at("end X")                  # D kept its place behind X
        # Without a budget, a --share job takes the card alone.
        withenv("GPU_QUEUE_SHARE_GB" => nothing, "PATH" => "/usr/bin:/bin") do
            @test success(gq("-t", "nobudget", "--share", "2", "--", "true"))
        end
        @test_throws ProcessFailedException run(pipeline(gq("--share", "x", "--", "true"); stderr = devnull))
    end
end
