# The PML's current in its layer and the frequency shift at its outer face (WP-105, the
# measurements behind T-1380 to T-1382 and T-1386).
#
# 1. A static current loop (pml_current_loop.png): a unit current around one cell, held fixed, in
#    an empty box open along y (`open_vacuum` of lib/ParticleMeshElectromagnetic/test/
#    pml_current_cases.jl, 6 × 24 cells, 6-cell layers), its field energy over the interior for
#    10⁵ steps with the loop in the layer and in the interior, at α = 0 and α_max = 0.2; the same on
#    the back edge of a static window (`back_lwfa`, 8-cell layer); and in 3D (6 × 14 × 14, y and z
#    open, 4-cell layers, α_max = 0.2) in the corner where the y and z layers cross and in the
#    corner of a static window's back edge with them (10 × 12 × 12), 2¹⁴ steps.
# 2. A drifting plasma inside the layer (pml_current_plasma.png): #343's run (`open_plasma_2d` on
#    16 × 32 cells, 2 × 2 particles per cell per species, 6000 steps), the field energy off the
#    layer and on its rows, for the matched absorbing layer and the PML at α = 0, 0.2 and 1.
# 3. The frequency shift at the outer face (pml_alpha_floor.png): random fields in the empty window
#    of `back_lwfa` that never moves, 8-cell back edge, 12000 steps, the field energy over its
#    start for α_max = 0.2 and 1 with α_min = 0, α_max/100 and α_max/10 (the default), next to
#    α = 0 and the field-free outside (#357).
#   julia +1.13 --project=scripts -t 4 scripts/em2d/pml_current.jl
include(joinpath(@__DIR__, "..", "engine2d", "common.jl"))
const ParticleMeshCore = ParticleMesh.ParticleMeshCore   # window_cases.jl names it; the scripts reach the engine through ParticleMesh
using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: RHO_STAGGER_2D
using ForwardDiff: ForwardDiff
using Random: Xoshiro
components(x::Real) = (x,)
components(d::ForwardDiff.Dual) = (ForwardDiff.value(d), Tuple(ForwardDiff.partials(d))...)
absmax(a) = maximum(abs, components(a))
value_of(x::Real) = x
value_of(d::ForwardDiff.Dual) = ForwardDiff.value(d)
include(joinpath(EM_TEST, "boundaries_cases.jl"))
include(joinpath(EM_TEST, "window_cases.jl"))
include(joinpath(EM_TEST, "pml_back_cases.jl"))
include(joinpath(EM_TEST, "pml_current_cases.jl"))

const LOOP_STEPS = 100_000
const LOOP_EVERY = 1000

"The energy of a loop at `at` in a fresh state of `make()`, every `every` steps to `n`."
function loop_row(name, where, make, at; n, every, plane = (1, 2))
    marks = collect(every:every:n)
    prob, st = make(n)
    t = @elapsed w = loop_energies(prob, st, current_loop(st, at; plane), marks)
    println(name, ", ", where, ": ", w[end ÷ 4], " at step ", marks[end ÷ 4], ", ", w[end], " at step ", n, " (", round(t; digits = 1), " s)")
    return Dict{String,Any}("case" => name, "where" => where, "at" => collect(at), "plane" => collect(plane), "steps" => marks, "W" => w,
                            "seconds" => t)
end

function loop_rows()
    rows = Dict{String,Any}[]
    for (name, pml) in (("y layer, α = 0", PML(; cells = 6)), ("y layer, α_max = 0.2", PML(; cells = 6, alpha_max = 0.2)))
        make(n) = open_vacuum(Float64, (6, 24); absorber = pml, nsteps = n)
        for (where, at) in (("layer", (2, 2)), ("interior", (2, 12)))
            push!(rows, loop_row(name, where, make, at; n = LOOP_STEPS, every = LOOP_EVERY))
        end
    end
    back = PML(; cells = 8, alpha_max = 0.2)
    function make_back(n)
        prob = back_lwfa(Float64; plasma = false, laser = false, nsteps = n, start = Inf)
        return prob, back_state(prob; back)
    end
    for (where, at) in (("layer", (2, 6)), ("interior", (40, 6)))
        push!(rows, loop_row("back edge, α_max = 0.2", where, make_back, at; n = LOOP_STEPS, every = LOOP_EVERY))
    end
    pml = PML(; cells = 4, alpha_max = 0.2)
    make_yz(n) = open_vacuum(Float64, (6, 14, 14); absorber = pml, nsteps = n)
    make_byz(n) = open_vacuum(Float64, (10, 12, 12); absorber = pml, back = pml, nsteps = n)
    for (name, make, corner, inside, planes) in (("3D, y and z, α_max = 0.2", make_yz, (2, 1, 1), (2, 6, 6), ((1, 2), (1, 3))),
                                                 ("3D, back, y and z, α_max = 0.2", make_byz, (1, 1, 1), (5, 6, 6), ((1, 2), (1, 3), (2, 3))))
        for plane in planes, (where, at) in (("corner", corner), ("interior", inside))
            push!(rows, loop_row(name, where, make, at; n = 2^14, every = 2^9, plane))
        end
    end
    return rows
end

const PLASMA = (("matched layer, 4 cells", AbsorbingLayer(; cells = 4, strength = 1, order = 2)), ("PML, 4 cells, α = 0", PML(; cells = 4)),
                ("PML, 4 cells, α_max = 0.2", PML(; cells = 4, alpha_max = 0.2)), ("PML, 4 cells, α_max = 1", PML(; cells = 4, alpha_max = 1)),
                ("PML, 8 cells, α = 0", PML(; cells = 8)))

function plasma_rows(; nsteps = 6000, every = 200)
    rows = Dict{String,Any}[]
    for (name, ab) in PLASMA
        t = @elapsed r = plasma_layer_run(ab; nsteps, every)
        println(name, ": off the layer max ", maximum(r.free), ", end ", last(r.free), "; layer rows end ", last(r.layer), " (", round(t; digits = 1), " s)")
        push!(rows, Dict{String,Any}("absorber" => name, "steps" => collect(every:every:nsteps), "W_free" => r.free, "W_layer" => r.layer,
                                     "seconds" => t))
    end
    return rows
end

const FLOORS = (("field-free outside", nothing), ("α = 0", PML(; cells = 8)),
                ("α_max = 0.2, α_min = 0", PML(; cells = 8, alpha_max = 0.2, alpha_min = 0)),
                ("α_max = 0.2, α_min = 0.002", PML(; cells = 8, alpha_max = 0.2, alpha_min = 0.002)),
                ("α_max = 0.2, α_min = 0.02 (default)", PML(; cells = 8, alpha_max = 0.2)),
                ("α_max = 1, α_min = 0", PML(; cells = 8, alpha_max = 1, alpha_min = 0)),
                ("α_max = 1, α_min = 0.01", PML(; cells = 8, alpha_max = 1, alpha_min = 0.01)),
                ("α_max = 1, α_min = 0.1 (default)", PML(; cells = 8, alpha_max = 1)))

function floor_rows(; nsteps = 12000, every = 50)
    rows = Dict{String,Any}[]
    for (name, back) in FLOORS
        t = @elapsed r = back_long_run(back; start = Inf, nsteps, every)
        println(name, ": max ", maximum(r.w), ", end ", last(r.w), " (", round(t; digits = 1), " s)")
        push!(rows, Dict{String,Any}("edge" => name, "t" => r.t, "W_over_W0" => r.w, "seconds" => t))
    end
    return rows
end

function current_report()
    dir = run_dir("pml-current", @__FILE__; work_package = "WP-105", prefix = "em2d",
                  params = Dict{String,Any}("type" => "Float64", "mode" => "Reference", "loop_steps" => LOOP_STEPS, "loop_every" => LOOP_EVERY,
                                            "loop_3d_steps" => 2^14, "plasma_steps" => 6000, "floor_steps" => 12000))
    lr = loop_rows()
    fig = Figure(size = (1100, 520))
    for (col, cases) in enumerate((("y layer, α = 0", "y layer, α_max = 0.2", "back edge, α_max = 0.2"),
                                   ("3D, y and z, α_max = 0.2", "3D, back, y and z, α_max = 0.2")))
        ax = Axis(fig[1, col]; yscale = log10, xlabel = "step", ylabel = "field energy",
                  title = col == 1 ? "2D loop: in the layer (solid), the interior (dashed)" :
                          "3D loop: in the corner (solid), the interior (dashed)")
        keyset = unique([(r["case"], r["plane"]) for r in lr if r["case"] in cases])
        for r in lr
            r["case"] in cases || continue
            label = r["case"] * (length(r["plane"]) == 2 && col == 2 ? ", plane $(Tuple(r["plane"]))" : "")
            color = Makie.wong_colors()[findfirst(==((r["case"], r["plane"])), keyset)]
            lines!(ax, r["steps"], r["W"]; label, color, linestyle = r["where"] == "interior" ? :dash : :solid)
        end
        Legend(fig[2, col], ax; labelsize = 10, merge = true, unique = true, nbanks = 2, framevisible = false, tellheight = true)
    end
    rowsize!(fig.layout, 1, Relative(0.72))
    println("wrote ", save_plot(dir, "pml_current_loop", fig, Dict("runs" => lr, "cpu" => cpu_model(), "threads" => Threads.nthreads())))
    pr = plasma_rows()
    fig2 = Figure(size = (1000, 520))
    for (col, (key, what)) in enumerate((("W_free", "off the layer"), ("W_layer", "on the layer rows")))
        ax2 = Axis(fig2[1, col]; yscale = log10, xlabel = "step", ylabel = "field energy $what", title = "#343's drifting plasma, $what")
        for r in pr
            lines!(ax2, r["steps"], r[key]; label = r["absorber"])
        end
    end
    Legend(fig2[2, 1:2], fig2.content[1]; labelsize = 10, orientation = :horizontal, nbanks = 2, framevisible = false)
    println("wrote ", save_plot(dir, "pml_current_plasma", fig2, Dict("runs" => pr, "cpu" => cpu_model(), "threads" => Threads.nthreads())))
    fr = floor_rows()
    fig3 = Figure(size = (980, 460))
    ax3 = Axis(fig3[1, 1]; yscale = log10, xlabel = "t (1/ω₀)", ylabel = "field energy over its start",
               title = "random fields, static window, 8-cell back edge")
    for r in fr
        e = r["edge"]
        color = startswith(e, "α_max = 0.2") ? :seagreen : startswith(e, "α_max = 1") ? :darkorange : e == "α = 0" ? :gray45 : :black
        linestyle = occursin("α_min = 0,", e * ",") ? :dot : occursin("default", e) || !startswith(e, "α_max") ? :solid : :dash
        lines!(ax3, r["t"], r["W_over_W0"]; label = e, color, linestyle)
    end
    Legend(fig3[1, 2], ax3; labelsize = 10, framevisible = false)
    println("wrote ", save_plot(dir, "pml_alpha_floor", fig3, Dict("runs" => fr, "cpu" => cpu_model(), "threads" => Threads.nthreads())))
    return lr, pr, fr
end

current_report()
