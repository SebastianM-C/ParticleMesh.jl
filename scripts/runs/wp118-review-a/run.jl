# Independent review of WP-118's 3D numbers: plain runs of recorded shapes on the CPU, one JSON record each.
#   julia +1.13 --project=scripts scripts/runs/<dir>/run.jl <dir name> <job>...
# A job is <shape>:<ppl>:<nt>:<rows>:<k>, the carrier phase being kπ/4. A record that is there is kept.
include(joinpath(pwd(), "scripts/optim/pulse3d_opt.jl"))
X4(f, z12, gdd, tod) = [f; zeros(8); z12; 0; 0; gdd; tod]
const SHAPES = Dict(
    "s110" => X4(110.0, -0.1, 21.58106000595214, -73.15217238335244),                      # S's optimum, start r4 of wp118-pulse3d-quality
    "x1" => X4(140.0, -0.02015754012188864, 11.007453757863392, -27.719266658767438),      # S of every electron, start x1 of -quality-f140
    "near" => X4(151.8876931331469, -0.04713896484414587, 21.73988218487066, -90.0),       # S of the dopant, the best of -dopant-f200
    "j2" => [110.0, -0.024349391689264973, 0.00866972168188746, 0.0026646387038320334, -0.005808997195188929, 0.009619996609993443, -0.0012090667971408724, -0.00197084540740489, -0.011162270985649508, -0.07304237458311424, 0.005311013923637108, 0.0011153374202518267, 12.0, -17.937907133435676])                                                                            # J's optimum r2 of WP-087, all fourteen parameters
const DIR = joinpath("scripts/runs", ARGS[1])
const CASE = (; float = Float32, backend = CPU(), grad = false, objective = "quality_born", wait = 36.0, tail = 1e-3, length_wavelengths = 18)
isfile(joinpath(DIR, "manifest.toml")) || run_dir("pulse3d-review", @__FILE__; work_package = "WP-118", dir = DIR, backend = CPU(),
    params = Dict{String,Any}("jobs" => ARGS[2:end], "shapes" => SHAPES, "wait" => 36.0, "tail" => 1e-3, "length_wavelengths" => 18, "float" => 32, "mode" => "Reference", "threads" => Threads.nthreads()))
for job in ARGS[2:end]
    f = joinpath(DIR, replace(job, ':' => '-') * ".json")
    isfile(f) && continue
    name, rest = split(job, ':'; limit = 2)
    ppl, nt, rows, k = parse.(Int, split(rest, ':'))
    try
        r = pulse3_run_point(SHAPES[name]; CASE..., ppl, nt, rows, phase = π * k / 4)
        merge!(r, Dict{String,Any}("job" => job, "phase" => π * k / 4, "rows" => rows))
        open(io -> JSON.print(io, r, 1), f, "w")
        println(job, ": S_born ", r["quality_born"], " S ", r["quality"], " Q ", r["quality_charge"], " E ", r["quality_energy"], " dE ", r["quality_width"], " J_plasma ", r["J_plasma"], " dark ", r["dark_weight"], " electrons ", r["quality_electrons"],
                " launched ", r["launched_interior"], "  ", round(r["seconds"]; digits = 0), " s, rss ", round(Sys.maxrss() / 2^30; digits = 1), " GiB")
    catch e
        println(job, ": FAILED ", first(sprint(showerror, e), 400))
    end
    flush(stdout); GC.gc()
end
println("REVIEW RUNS DONE")
