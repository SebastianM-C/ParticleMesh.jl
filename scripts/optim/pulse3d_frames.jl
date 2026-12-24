# WP-087: frames of single runs of the 3D pulse-shape case (pulse3d_case.jl) for pages and figures:
# the electron density and E_x on the two planes through the axis, the laser's field on the
# polarization plane, the density around the axis in 3D at a few times, the ionization's and the
# plasma's fast electrons as points, J and the trapped electrons' spectrum over time. Data only; it
# asserts nothing and draws nothing.
#
#   julia +1.13 --project=scripts -t 4 scripts/optim/pulse3d_frames.jl <out dir> <run dir> <label>=<point> ... [key=value ...]
#       one run per label at <point>: `best`, a start's name (`r2`), `reference` (the unaberrated,
#       transform-limited pulse at focus 80), or `<name>:<gdd>:<tod>`, that point with its GDD and
#       TOD replaced; keys: ppl=16 float=32 backend=cuda phase=0, frames=24 evenly over t from
#       `from`=100 to the end, volumes=4 of them with the density in 3D, sample=2500 (points per
#       kind and frame), law=<the run dir's> (adk or tong-lin); writes <out dir>/manifest.toml and <out dir>/<label>.json, and
#       refuses an <out dir> that holds runs already

const PULSE3_FRAME_ARGS = copy(ARGS)
empty!(ARGS)  # the included scripts read ARGS as their own command
include(joinpath(@__DIR__, "trapped2d_frames.jl"))
include(joinpath(@__DIR__, "pulse3d_opt.jl"))

const PULSE3_FRAME_DEFAULTS = (ppl = 16, float = 32, backend = "cuda", phase = 0.0, frames = 24, from = 100.0, volumes = 4, sample = 2500, law = "")

"The fourteen parameters a point names (the header's `best`, `r<k>`, `reference` and `<name>:<gdd>:<tod>`)."
function pulse3_point(at, rundir)
    parts = split(at, ":")
    length(parts) in (1, 3) || error("a point is a name or <name>:<gdd>:<tod>, got $at")
    name = parts[1]
    x = if name == "reference"
        collect(Float64, PCASE3.x0)
    else
        rs = load_results(rundir)
        Float64.(rs[name == "best" ? argmax(n -> rs[n]["J"], collect(keys(rs))) : name]["free"])
    end
    length(parts) == 3 && (x[(end - 1):end] .= parse.(Float64, parts[2:3]))
    return x
end

"""
The weights of the electrons `qs` ([`species_phase_space`](@ref)) per volume, linear (cloud-in-cell)
onto `n` bins of the size `d`, the first bin's centre at `x0`; times the cell's volume it is a density.
"""
function density3(qs, x0, d, n)
    M = zeros(n)
    for q in qs, i in eachindex(q.w)
        s = ntuple(a -> (q.x[a][i] - x0[a]) / d[a], 3)
        c = floor.(Int, s)
        for o in CartesianIndices((0:1, 0:1, 0:1))
            I = c .+ Tuple(o) .+ 1
            all(1 .<= I .<= n) || continue
            f = prod(ntuple(a -> o[a] == 1 ? s[a] - c[a] : 1 - (s[a] - c[a]), 3))
            @inbounds M[I...] += f * q.w[i]
        end
    end
    return M ./ prod(d)
end

"The field `F` without its guards on the plane through the axis normal to `axis` (2 or 3): the mean of the two layers around it."
function axis_plane(st, F, axis)
    g, n = guards(st.grid), ncells(st.grid)
    A = Array(F)
    k = g + n[axis] ÷ 2
    inside(a) = (g + 1):(g + n[a])
    v(k) = axis == 3 ? A[inside(1), inside(2), k] : A[inside(1), k, inside(3)]
    return (Float64.(value_of.(v(k))) .+ Float64.(value_of.(v(k + 1)))) ./ 2
end

"Up to `m` of the electrons of `q` where `keep`, picked with a fixed seed: x, y, z about the axis, and u_x, rounded."
function pick3(q, keep, m, seed, mid)
    idx = findall(keep)
    length(idx) > m && (idx = sort(Random.shuffle(Random.Xoshiro(seed), idx)[1:m]))
    return Dict{String,Any}("x" => q3.(q.x[1][idx]), "y" => q3.(q.x[2][idx] .- mid[1]), "z" => q3.(q.x[3][idx] .- mid[2]), "ux" => q3.(q.u[1][idx]),
                            "count" => count(keep))
end

function pulse3_frames(dir, label, free, o)
    F = element_type(o["float"])
    t0 = time()
    st, p, prob = pulse3_start(free; energy = F(budget3(PCASE3.a0_energy)), phase = o["phase"], ppl = o["ppl"], float = F, backend = opt_backend(o["backend"]), law = o["law"])
    h = Float64.(value_of.(cellsize(st.grid)))
    n = ncells(st.grid)
    L = n .* h
    mid = (L[2] / 2, L[3] / 2)
    dt = Float64(value_of(prob.dt))
    marks = unique(round.(Int, range(o["from"] / dt, prob.nsteps; length = o["frames"])))
    nv, m = o["volumes"], length(marks)
    withvolume = Set(marks[nv == 1 ? [m] : unique(round.(Int, range(max(1, m ÷ 3), m; length = nv)))])
    d = (2h[1], h[2], h[3])                                                    # density bins: two cells along x, one across
    frames = Any[]
    done = 0
    for k in marks
        k > done && (run!(st, p, k - done; first = done + 1); done = k)
        born = species_phase_space(ionization_electrons(st), h)
        plasma = species_phase_space(st.species[1], h)
        ne = density3((plasma, born), d ./ 2, d, (n[1] ÷ 2, n[2], n[3])) .* (prod(h) / PCASE3.density)
        c2, c3 = n[2] ÷ 2, n[3] ÷ 2
        fr = Dict{String,Any}("t" => k * dt, "step" => k, "shift" => window_shifts(st, k) * h[1],
                              "ne_xy" => frame_bytes((ne[:, :, c3] .+ ne[:, :, c3 + 1]) ./ 2, 0.0, 4.0),
                              "ne_xz" => frame_bytes((ne[:, c2, :] .+ ne[:, c2 + 1, :]) ./ 2, 0.0, 4.0),
                              "ey_xy" => frame_bytes(axis_plane(st, st.fields.Ey, 3), -4.0, 4.0),
                              "ex_xy" => frame_bytes(axis_plane(st, st.fields.Ex, 3)[1:2:end, :], -0.6, 0.6),
                              "ex_xz" => frame_bytes(axis_plane(st, st.fields.Ex, 2)[1:2:end, :], -0.6, 0.6),
                              "born" => pick3(born, trues(length(born.w)), o["sample"], k, mid),
                              "fast" => pick3(plasma, plasma.u[1] .> 1.0, o["sample"], k + 1, mid))
        k in withvolume && (fr["ne_volume"] = frame_bytes(ne[:, (c2 - 31):(c2 + 32), (c3 - 31):(c3 + 32)], 0.0, 4.0))
        try
            pr = trapped_parts3(st)
            fr["J_born"], fr["J_plasma"] = Float64(value_of(pr.born)), Float64(value_of(pr.plasma))
            fr["spectrum"] = beam_spectrum(st)
        catch err                                                              # before the window has filled, J's weight has no place
            err isa ArgumentError || rethrow()
        end
        push!(frames, fr)
        println("$label t = $(round(k * dt; digits = 1)): born $(length(born.w)), fast $(fr["fast"]["count"]), $(round(time() - t0; digits = 1)) s"); flush(stdout)
    end
    ionization_lost(st) == 0 || error("$(ionization_lost(st)) births found no free slot")
    res = Dict{String,Any}("label" => label, "free" => free, "phase" => o["phase"], "law" => o["law"], "a0" => Float64(pulse3_a0(pulse3_shape(free))),
                           "J" => Float64(value_of(trapped_energy3(st))), "L" => collect(L), "dx" => collect(h), "bin" => collect(d), "dt" => dt,
                           "nsteps" => prob.nsteps, "density" => PCASE3.density, "fade" => collect(TCASE.fade), "rise" => collect(TCASE.rise),
                           "window_start" => PCASE3.window_start, "vacuum" => BCASE.vacuum, "ramp" => BCASE.ramp,
                           "section" => Dict(string(k) => v for (k, v) in pairs(BCASE.section)), "seconds" => time() - t0, "frames" => frames,
                           "spectrum" => beam_spectrum(st), "summary" => Dict{String,Any}(string(k) => v for (k, v) in pairs(trapped_summary3(st))))
    open(io -> JSON.print(io, res), joinpath(dir, "$label.json"), "w")
    println("wrote $(joinpath(dir, "$label.json")): J = $(res["J"]) in $(round(time() - t0; digits = 1)) s"); flush(stdout)
end

if length(PULSE3_FRAME_ARGS) >= 3
    out, rundir = PULSE3_FRAME_ARGS[1:2]
    isoption(a) = any(k -> startswith(a, string(k) * "="), keys(PULSE3_FRAME_DEFAULTS))
    o, _ = parse_options(filter(isoption, PULSE3_FRAME_ARGS[3:end]), PULSE3_FRAME_DEFAULTS)
    o["law"] = run_law(rundir, o["law"])
    labels = [String.(split(a, "="; limit = 2)) for a in filter(!isoption, PULSE3_FRAME_ARGS[3:end])]
    all(l -> length(l) == 2, labels) || error("a label is <label>=<point>")
    points = Dict(l => pulse3_point(at, rundir) for (l, at) in labels)
    refuse_records(out)
    dir = run_dir("pulse3d-frames", @__FILE__; work_package = "WP-087", dir = out, backend = opt_backend(o["backend"]),
                  params = merge(Dict{String,Any}(o), Dict{String,Any}("run" => basename(normpath(rundir)), "points" => points)),
                  inputs = [joinpath(@__DIR__, f) for f in ("trapped2d_frames.jl", "pulse3d_opt.jl", "pulse3d_case.jl", "trapped3d_case.jl", "beam_spectrum.jl", "phases.jl")])
    for (l, _) in labels
        pulse3_frames(dir, l, points[l], o)
    end
end
