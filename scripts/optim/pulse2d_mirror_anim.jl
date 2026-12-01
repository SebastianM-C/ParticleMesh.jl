# WP-087: an animation of the wavefront the 2D pilot's optimizer puts on the beam, along each
# start's path. The wavefront is the deformable mirror's shape, W(ρ) = P₃·P₃(ρ) + P₄·P₄(ρ) in waves
# over the pupil coordinate ρ (a mirror in reflection carries the surface W/2). Next to it: J along
# each path, and the vacuum beam |U|² around the focus of each start's current point.
#
#   julia +1.13 --project=scripts scripts/optim/pulse2d_mirror_anim.jl <out dir> <run dir> [fps=4]
#       reads <run dir> of pulse2d_opt.jl (its points and the starts' result.json) and writes
#       <out dir>/pulse2d_mirror.mp4, pulse2d_mirror.gif, the last frame as pulse2d_mirror_last.png
#       with its JSON sidecar (every start's path: the five parameters and J), and manifest.toml.
#       Frame k shows every start's k-th evaluated point; a start whose path is shorter holds its
#       last point. Runs nothing but the vacuum beam (`PulseShapes.profile`), on the CPU.

const MIRROR_ARGS = copy(ARGS)
empty!(ARGS)
include(joinpath(@__DIR__, "pulse2d_opt.jl"))
include(joinpath(@__DIR__, "pulse2d_opt_report.jl"))

"Every start's path: the five parameters and J of each point its solver evaluated, in order."
function mirror_paths(rundir)
    points = pulse_points(rundir)
    res = load_results(rundir)
    names = sort(filter(n -> occursin(r"^r\d+$", n), collect(keys(res))); by = n -> parse(Int, n[2:end]))
    return [(; name, free = [Float64.(p["free"]) for p in pulse_path(res[name], points)],
             J = [Float64(p["J"]) for p in pulse_path(res[name], points)]) for name in names]
end

const MIRROR_X = range(20, 180; length = 161)   # lab frame x of the vacuum maps
const MIRROR_Y = range(-30, 30; length = 61)

"|U|² of the vacuum beam at the five parameters `free` over `MIRROR_X` × `MIRROR_Y`."
function mirror_map(free)
    b = PulseShapes.convert_eltype(Float64, pulse_shape(free).profile)
    return [abs2(first(PulseShapes.profile(b, x - free[1], y))) for x in MIRROR_X, y in MIRROR_Y]
end

mirror_wavefront(free, ρ) = (b = pulse_shape(free).profile; [PulseShapes.wavefront(b, r) for r in ρ])

function mirror_anim(out, rundir; fps = 4)
    paths = mirror_paths(rundir)
    nf = maximum(p -> length(p.J), paths)
    ρ = collect(range(-1, 1; length = 201))
    amp = [PulseShapes.pupil_amplitude(pulse_shape(collect(Float64, PCASE.x0)).profile.amplitude, r) for r in ρ]
    maps = [Dict(k => mirror_map(p.free[k]) for k in eachindex(p.free)) for p in paths]
    peak = maximum(maximum(maximum, values(m)) for m in maps)
    wmax = maximum(maximum(abs, mirror_wavefront(f, ρ)) for p in paths for f in p.free)
    Jmax = maximum(maximum(p.J) for p in paths)
    colors = Makie.wong_colors()
    at(p, k) = min(k, length(p.J))

    fig = Figure(; size = (1500, 820), fontsize = 15)
    frame = Observable(1)
    title = Label(fig[0, 1:5], ""; fontsize = 18, tellwidth = false)
    axw = Axis(fig[1, 1:3]; xlabel = "pupil coordinate ρ", ylabel = "wavefront W (waves)",
               title = "the mirror: W(ρ) = P₃·P₃(ρ) + P₄·P₄(ρ); grey: near-field amplitude")
    band!(axw, ρ, fill(-1.1wmax, length(ρ)), -1.1wmax .+ 2.2wmax .* 0.25 .* amp; color = (:grey, 0.25))
    hlines!(axw, [0.0]; color = :grey, linestyle = :dash)
    axJ = Axis(fig[1, 4:5]; xlabel = "evaluation", ylabel = "J", title = "J along each start's path")
    for (i, p) in enumerate(paths)
        w = @lift mirror_wavefront(p.free[at(p, $frame)], ρ)
        lines!(axw, ρ, w; color = colors[i], linewidth = 3, label = p.name)
        lines!(axJ, 1:length(p.J), p.J; color = (colors[i], 0.25))
        sofar = @lift Point2f.(1:at(p, $frame), p.J[1:at(p, $frame)])
        lines!(axJ, sofar; color = colors[i], linewidth = 2)
        scatter!(axJ, @lift(Point2f(at(p, $frame), p.J[at(p, $frame)])); color = colors[i], markersize = 12)
    end
    axislegend(axw; position = :lt, orientation = :horizontal)
    ylims!(axw, -1.1wmax, 1.1wmax)
    ylims!(axJ, 0, 1.05Jmax)
    for (i, p) in enumerate(paths)
        ax = Axis(fig[2, i]; xlabel = "x (c/ω₀)", ylabel = i == 1 ? "y (c/ω₀)" : "", titlecolor = colors[i], titlesize = 13,
                  title = @lift(begin
                      f = p.free[at(p, $frame)]
                      "$(p.name): focus $(round(f[1]; digits = 1)), P₃ $(round(f[2]; digits = 3)), P₄ $(round(f[3]; digits = 3))"
                  end))
        heatmap!(ax, MIRROR_X, MIRROR_Y, @lift(maps[i][at(p, $frame)]); colormap = :inferno, colorrange = (0, peak))
        vlines!(ax, @lift([p.free[at(p, $frame)][1]]); color = :white, linestyle = :dash, linewidth = 1)
        i > 1 && hideydecorations!(ax; ticks = false)
    end
    Label(fig[3, 1:5], "vacuum |U|² (no plasma), common colour scale; dashed: the lens focus. GDD and TOD (the pulse's spectral phase) are optimized too but are not the mirror and not shown.";
          fontsize = 13, tellwidth = false)
    on(frame) do k
        title.text[] = "WP-087 2D pilot ($(basename(normpath(rundir)))): evaluation $k of $nf"
    end
    rowsize!(fig.layout, 2, Relative(0.32))

    run_dir("pulse2d-mirror", @__FILE__; prefix = "optim", work_package = "WP-087", dir = out,
            params = Dict{String,Any}("run" => basename(normpath(rundir)), "fps" => fps, "frames" => nf),
            extra_inputs = [joinpath(@__DIR__, "pulse2d_case.jl"), joinpath(@__DIR__, "pulse2d_opt.jl"), joinpath(@__DIR__, "pulse2d_opt_report.jl")])
    frame[] = 1
    record(k -> (frame[] = k), fig, joinpath(out, "pulse2d_mirror.mp4"), 1:nf; framerate = fps)
    record(k -> (frame[] = k), fig, joinpath(out, "pulse2d_mirror.gif"), 1:nf; framerate = fps)
    frame[] = nf
    save_plot(out, "pulse2d_mirror_last", fig,
              Dict{String,Any}("run" => basename(normpath(rundir)), "parameters" => ["focus", "P3", "P4", "gdd", "tod"],
                               "paths" => Dict(p.name => Dict("free" => p.free, "J" => p.J) for p in paths),
                               "rho" => ρ, "x" => collect(MIRROR_X), "y" => collect(MIRROR_Y), "colorrange" => [0, peak]))
    println("wrote $(joinpath(out, "pulse2d_mirror.mp4")) and .gif: $nf frames")
    return out
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(MIRROR_ARGS) >= 2 || error("usage: pulse2d_mirror_anim.jl <out dir> <run dir> [fps=4]")
    o, _ = parse_options(MIRROR_ARGS[3:end], (fps = 4,))
    mirror_anim(MIRROR_ARGS[1], MIRROR_ARGS[2]; fps = o["fps"])
end
