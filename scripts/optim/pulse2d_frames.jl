# WP-087: data for pages and figures of the 2D pulse-shape pilot (pulse2d_opt.jl). Data only; it
# asserts nothing and draws nothing.
#
#   julia +1.13 --project=scripts -t 4 scripts/optim/pulse2d_frames.jl frames <out dir> <run dir> <label>=<point> ... [key=value ...]
#       one run of the case (pulse2d_case.jl) per label, at <point>: `best`, a start's name (`r3`),
#       `reference` (the unaberrated, transform-limited pulse at focus 80) or the five parameters
#       f,p3,p4,gdd,tod; frames of the electron density, the laser's envelope, the born and the
#       plasma's fast electrons and E_x on the axis, as trapped2d_frames.jl writes them, and J's two
#       parts over time, and the trapped electrons' spectrum at the end (beam_spectrum.jl); keys as
#       trapped2d_frames.jl (ppl=32 ny=2 float=32 backend=cpu gather=compensated frames=50
#       sample=2500) and law=<the run dir's> (adk or tong-lin), and with phases=<n> every label at the carrier phases kπ/n (as <label>-p<k>,
#       k from 0); writes <out dir>/manifest.toml and <out dir>/<label>.json, and refuses an
#       <out dir> that holds runs already
#   julia +1.13 --project=scripts scripts/optim/pulse2d_frames.jl vacuum <out dir> <run dir> <label>=<point> ...
#       the vacuum beams (`PulseShapes.profile`) without running the case: for every point of
#       <run dir>'s store, where the peak intensity along the beam lies and how high it is; for
#       each label, the map of |U|² over the lab frame's x and y; writes <out dir>/vacuum.json
#   julia +1.13 --project=scripts scripts/optim/pulse2d_frames.jl table <out dir> <frames dir>
#       of a `frames` directory with phases=<n>: per label, J and its two parts at the carrier phase 0
#       and their mean and range over the phases, into <out dir>/tables.md

const PULSE_FRAME_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
include(joinpath(@__DIR__, "trapped2d_frames.jl"))
include(joinpath(@__DIR__, "pulse2d_opt.jl"))
include(joinpath(@__DIR__, "beam_spectrum.jl"))
include(joinpath(@__DIR__, "phases.jl"))

const PULSE_FRAME_DEFAULTS = (; FRAME_DEFAULTS..., phases = 1, law = "")

"The five parameters a point names: `best`, a start's name, `reference`, or five numbers."
function pulse_point(at, rundir)
    at == "reference" && return collect(Float64, PCASE.x0)
    if at == "best" || occursin(r"^r\d+$", at)
        rs = load_results(rundir)
        name = at == "best" ? argmax(n -> rs[n]["J"], collect(keys(rs))) : at
        return Float64.(rs[name]["free"])
    end
    v = parse.(Float64, split(at, ","))
    length(v) == length(PCASE.x0) || error("a point is best, r<k>, reference or $(length(PCASE.x0)) numbers, got $at")
    return v
end

"E_x on the axis (the mean of the two rows around it), averaged over `nb` bins in x."
function axis_ex(st, nb)
    g, n = guards(st.grid), ncells(st.grid)
    E = Float64.(value_of.(Array(st.fields.Ex)[(g + 1):(g + n[1]), (g + 1):(g + n[2])]))
    j = n[2] ÷ 2
    a = (E[:, j] .+ E[:, j + 1]) ./ 2
    s = n[1] ÷ nb
    return [q3(sum(@view a[((i - 1) * s + 1):(i * s)]) / s) for i in 1:nb]
end

function pulse_frames(dir, label, free, o, phase = 0.0)
    F = element_type(o["float"])
    backend = opt_backend(o["backend"])
    gather = opt_gather(o["gather"])
    energy = budget(PCASE.a0_energy)
    prob = pulse_problem(F.(free); energy = F(energy), phase = F(phase), ppl = o["ppl"], ny = o["ny"], float = F, law = o["law"])
    st, p, _ = start_of(prob; ppl = o["ppl"], ny = o["ny"], backend, gather)
    h = Float64.(value_of.(cellsize(st.grid)))
    n = ncells(st.grid)
    L = (n[1] * h[1], n[2] * h[2])
    nb = (n[1] ÷ 2, n[2] ÷ 4)
    dt = Float64(value_of(prob.dt))
    marks = unique(round.(Int, range(0, prob.nsteps; length = o["frames"])))
    frames = Any[]
    t0 = time()
    done = 0
    for k in marks
        k > done && (run!(st, p, k - done; first = done + 1); done = k)
        plasma = species_xy(st.species[1], h)
        born = species_xy(ionization_electrons(st), h)
        parts = try
            pr = trapped_parts(st)
            (; born = Float64(value_of(pr.born)), plasma = Float64(value_of(pr.plasma)))
        catch
            (; born = nothing, plasma = nothing)
        end
        fr = Dict{String,Any}("t" => k * dt, "step" => k, "shift" => window_shifts(st, k) * h[1], "J_born" => parts.born, "J_plasma" => parts.plasma,
                              "ne" => frame_bytes(density_map((plasma, born), L, nb) .* (h[1] * h[2] / PCASE.density), 0.0, 4.0),
                              "a" => frame_bytes(envelope_map(st, o["ppl"], nb), 0.0, 4.0),
                              "ex" => axis_ex(st, nb[1]),
                              "born" => pick(born, trues(length(born.x)), o["sample"], k),
                              "fast" => pick(plasma, plasma.ux .> 1.0, o["sample"], k + 1))
        push!(frames, fr)
        println("$label t = $(round(k * dt; digits = 1)): born $(length(born.x)), fast $(fr["fast"]["count"]), $(round(time() - t0; digits = 1)) s"); flush(stdout)
    end
    ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot")
    shape = pulse_shape(free)
    lf = launched_fraction(pulse_problem(free; energy, ppl = o["ppl"], ny = o["ny"]))
    res = Dict{String,Any}("label" => label, "free" => free, "phase" => phase, "law" => o["law"], "a0" => pulse_a0(shape; energy), "J" => Float64(value_of(trapped_energy(st))),
                           "strehl" => strehl(shape), "launched_interior" => lf.interior, "launched_box" => lf.box,
                           "envelope_duration" => PulseShapes.envelope_extent(shape.envelope)[2],
                           "L" => collect(L), "nb" => collect(nb), "dx" => h, "dt" => dt, "nsteps" => prob.nsteps, "fade" => collect(TCASE.fade),
                           "rise" => collect(TCASE.rise), "window_start" => BCASE.start, "vacuum" => BCASE.vacuum, "ramp" => BCASE.ramp,
                           "section" => Dict(string(k) => v for (k, v) in pairs(BCASE.section)), "seconds" => time() - t0, "frames" => frames, "spectrum" => beam_spectrum(st),
                           "summary" => Dict{String,Any}(string(k) => v for (k, v) in pairs(trapped_summary(st))))
    open(io -> JSON.print(io, res), joinpath(dir, "$label.json"), "w")
    println("wrote $(joinpath(dir, "$label.json")): J = $(res["J"]) in $(round(time() - t0; digits = 1)) s"); flush(stdout)
end

"The x (lab frame) and height of the largest |U|² along the beam, over y in ±20 and x in focus ± 80."
function vacuum_peak(free)
    b = PulseShapes.convert_eltype(Float64, pulse_shape(free).profile)
    ξs = range(-80, 80; length = 641)
    ys = range(-20, 20; length = 161)
    pk = [maximum(abs2(first(PulseShapes.profile(b, ξ, y))) for y in ys) for ξ in ξs]
    k = argmax(pk)
    return (; x = free[1] + ξs[k], peak = pk[k])
end

"|U|² of the point's vacuum beam over the lab frame's x in 0 … 200 and y in ±40, as bytes."
function vacuum_map(free)
    b = PulseShapes.convert_eltype(Float64, pulse_shape(free).profile)
    xs = range(0, 200; length = 401)
    ys = range(-40, 40; length = 161)
    M = [abs2(first(PulseShapes.profile(b, x - free[1], y))) for x in xs, y in ys]
    return merge(frame_bytes(M, 0.0, 1.0), Dict{String,Any}("x" => [first(xs), last(xs)], "y" => [first(ys), last(ys)]))
end

function pulse_vacuum(out, rundir, labels)
    mkpath(out)
    pts = Any[]
    for f in sort(readdir(joinpath(rundir, "points"); join = true))
        endswith(f, ".json") || continue
        r = JSON.parsefile(f)
        free = Float64.(r["free"])
        v = vacuum_peak(free)
        push!(pts, Dict{String,Any}("key" => r["key"], "free" => free, "J" => r["J"], "J_born" => r["J_born"], "J_plasma" => r["J_plasma"],
                                    "strehl" => r["strehl"], "envelope_duration" => r["envelope_duration"], "x_peak" => v.x, "peak" => v.peak))
    end
    maps = Dict{String,Any}()
    for (label, at) in labels
        free = pulse_point(at, rundir)
        v = vacuum_peak(free)
        maps[label] = merge(vacuum_map(free), Dict{String,Any}("free" => free, "x_peak" => v.x, "peak" => v.peak))
    end
    open(io -> JSON.print(io, Dict("points" => pts, "maps" => maps)), joinpath(out, "vacuum.json"), "w")
    println("wrote $(joinpath(out, "vacuum.json")): $(length(pts)) points, $(length(maps)) maps")
end

"The table of a `frames` directory run at several carrier phases, printed into `out`: J, and its parts from the dopant's and the plasma's electrons."
function pulse_phase_table(out, dir)
    recs = [JSON.parsefile(joinpath(dir, f)) for f in sort(readdir(dir)) if occursin(r"-p\d+\.json$", f)]
    isempty(recs) && error("$dir holds no run at a numbered carrier phase (frames ... phases=<n>)")
    name(r) = replace(r["label"], r"-p\d+$" => "")
    n = phase_count(recs, name)
    f4(x) = string(round(x; sigdigits = 4))
    spread(v) = "$(f4(sum(v) / length(v))) ($(round(minimum(v); sigdigits = 3))–$(round(maximum(v); sigdigits = 3)))"
    mkpath(dirname(out))
    open(out, "w") do io
        println(io, "| point | focus | GDD | TOD | J at phase 0 | J, mean over $n phases (range) | dopant's electrons | plasma's electrons |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for l in unique(name.(recs))
            rs = filter(r -> name(r) == l, recs)
            x = rs[1]["free"]
            J0 = only(r["J"] for r in rs if r["phase"] == 0)
            println(io, "| $l | ", join(f4.((x[1], x[4], x[5], J0)), " | "), " | ",
                    join((spread([part(r) for r in rs]) for part in (r -> r["J"], r -> r["summary"]["J_born"], r -> r["summary"]["J_plasma"])), " | "), " |")
        end
    end
    println("wrote $out")
    return nothing
end

function pulse_labels(args)
    labels = Pair{String,String}[]
    for a in args
        i = findfirst('=', a)
        i === nothing && error("a label is <label>=<point>, got $a")
        push!(labels, a[1:(i - 1)] => a[(i + 1):end])
    end
    return labels
end

if length(PULSE_FRAME_ARGS) >= 3
    cmd, out, rundir = PULSE_FRAME_ARGS[1:3]
    if cmd == "frames"
        keys_ = filter(a -> any(k -> startswith(a, string(k) * "="), keys(PULSE_FRAME_DEFAULTS)), PULSE_FRAME_ARGS[4:end])
        o, _ = parse_options(keys_, PULSE_FRAME_DEFAULTS)
        o["law"] = run_law(rundir, o["law"])
        labels = pulse_labels(setdiff(PULSE_FRAME_ARGS[4:end], keys_))
        points = Dict(l => pulse_point(at, rundir) for (l, at) in labels)
        refuse_records(out; but = ("vacuum.json",))
        dir = run_dir("pulse2d-frames", @__FILE__; work_package = "WP-087", dir = out, backend = opt_backend(o["backend"]),
                      params = merge(Dict{String,Any}(o), Dict{String,Any}("run" => basename(normpath(rundir)),
                                                                           "points" => Dict(l => points[l] for (l, _) in labels))),
                      inputs = [joinpath(@__DIR__, f) for f in ("trapped2d_frames.jl", "trapped2d_opt.jl", "pulse2d_opt.jl",
                                                                 "pulse2d_case.jl", "trapped2d_case.jl", "born2d_case.jl", "beam_spectrum.jl", "phases.jl")] ∪
                               [joinpath(REPO, "lib", "Wakefields", f) for f in ("src/atomic.jl", "src/cases2d.jl", "src/case.jl", "cases/born-2d.toml", "cases/trapped-2d.toml")])
        n = o["phases"]
        for (l, _) in labels, k in 0:(n - 1)
            pulse_frames(dir, n == 1 ? l : "$l-p$k", points[l], o, π * k / n)
        end
    elseif cmd == "table"
        pulse_phase_table(joinpath(out, "tables.md"), rundir)
    elseif cmd == "vacuum"
        pulse_vacuum(out, rundir, pulse_labels(PULSE_FRAME_ARGS[4:end]))
    else
        error("usage: pulse2d_frames.jl frames|vacuum <out dir> <run dir> <label>=<point> ... | table <out dir> <frames dir>")
    end
end
