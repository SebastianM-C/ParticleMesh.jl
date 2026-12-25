# Yee against M4 on coarser cells over the millimetres of an experiment-sized LWFA (lund-2d.toml):
# how far the laser, the wake and the injected beam depend on the solver and Δx.
#
#   julia +1.13 --project=scripts scripts/lowdisp/lund.jl <out> <ppl> Yee|M4 [key=value ...]
#
# Options: backend=cuda|cpu, gather=compensated|plain|galerkin|matched (below), filter (binomial passes on the current), ppcx, ppcy (electrons per cell), ionx (atoms per
# cell along x), ycells (cells per λ₀ along y), t_end, outputs, tile, fraction (the
# dopant's share of the density; a light one leaves the beam's own fields small).
# Float32, Reference mode. Writes to <out>: rows.json (the readouts at the outputs), axis-<i>.f32
# (E_x, E_y on the axis), beam-<i>.f32 (window x, y, u_x, u_y, weight, born?1:0 of the electrons
# with u_x > 5) and the run's manifest.
include(joinpath(@__DIR__, "..", "common.jl"))
using Wakefields, ParticleMeshElectromagnetic
using Wakefields: case_with, parse_case
using ParticleMeshElectromagnetic.ParticleMeshCore: ALIVE
using ParticleMeshElectromagnetic: CompensatedGather, GalerkinGather, BinomialFilter, Yee, M4, ionization_lost, ionization_electrons, window_lost, window_shifts, window_back_band,
                                   cellsize, guards, ncells

const FAST = 5.0        # u_x above which an electron is written
const TRAPPED = 20.0    # u_x above which it counts in the table: faster than the wake, γ_φ ≈ n^(-1/2) = 18

# A trial gather for electrons that travel with the laser (gather=matched). The transverse force of a
# wave on an electron at speed c along x is E_y − B_z, a difference of two large numbers. The pushed B is
# the mean of two half steps, which lowers a wave of ω = 1 by cos(Δt/2) against its E, 1.7 % at 16 cells
# per λ₀, where the physical difference is n/2 = 0.15 %. The sharpened copy of B_y and B_z that the
# particles read takes that factor back at k = 1, and to O((kΔx)⁴) below it, as the compensated gather does
# for the particle shape; the grid's fields, the current and the charge are untouched. It replaces the
# module's method, only while MATCHED[] is set: a trial, to become a gather type of its own if it holds.
const MATCHED = Ref(false)

"B/E of a wave of ω = 1 along x as the grid's fields at whole steps hold it, over its physical k/ω."
function wave_ratio(solver, dt, dx)
    k = solver isa M4 ? ParticleMeshElectromagnetic.m4_wavenumber(dt, dx) : 2 * asin(dx / dt * sin(dt / 2)) / dx
    return cos(dt / 2) * (dx * sin(dt / 2)) / (dt * sin(k * dx / 2)) / k
end

function ParticleMeshElectromagnetic.sharpen_gather!(c::CompensatedGather, st::EMState{2})
    EM = ParticleMeshElectromagnetic
    (; numerics, grid, fields) = st
    read, L, window = EM.read_shape(numerics), EM.field_layout(Val(2)), EM.window_frame(st)
    dx = grid.dx[1]
    for name in (:Ex, :Ey, :Ez, :Bx, :By, :Bz)
        β = sharpening_beta(c, EM.axis1_shape(read, L[name]), dx)
        if MATCHED[] && name in (:By, :Bz)
            s2 = 4 * sin(Float64(dx) / 2)^2
            β = oftype(β, ((1 + β * s2) / wave_ratio(numerics.solver, Float64(st.dt), Float64(dx)) - 1) / s2)
        end
        EM.sharpen_x!(st.sharpened[name], fields[name], β, grid; workgroupsize = numerics.workgroupsize)
        EM.zero_x_edges!(window, st.sharpened[name]; workgroupsize = numerics.workgroupsize)
    end
    return nothing
end

"The electrons of a species with u_x > `FAST` ahead of the back band, one per row."
function fast_electrons(s, h, back, born)
    alive = Array(s.status) .== ALIVE
    ux = Array(s.u[1])
    x = (Array(s.cell[1]) .- 1 .+ Array(s.offset[1])) .* h[1]
    keep = alive .& (ux .> FAST) .& (x .>= back) .& (Array(s.w) .> 0)
    y = (Array(s.cell[2])[keep] .- 1 .+ Array(s.offset[2])[keep]) .* h[2]
    return Float32[x[keep] y ux[keep] Array(s.u[2])[keep] Array(s.w)[keep] .* (h[1] * h[2]) fill(Float32(born), count(keep))]
end

"The laser and the wake on the grid, and the trapped electrons, after step `k`."
function readout(st, k, dt, ppl, out, i)
    h, g, n = Float64.(cellsize(st.grid)), guards(st.grid), ncells(st.grid)
    I, J = (g + 1):(g + n[1]), (g + 1):(g + n[2])
    Ex, Ey, Bz = (Float64.(Array(f)[I, J]) for f in (st.fields.Ex, st.fields.Ey, st.fields.Bz))
    ja = n[2] ÷ 2 + 1
    exa, eya = Ex[:, ja], (Ey[:, ja - 1] .+ Ey[:, ja]) ./ 2
    mean_wave(v) = [sum(@view v[m:(m + ppl - 1)]) / ppl for m in 1:(n[1] - ppl + 1)]    # over one λ₀
    xs = ((1:(n[1] - ppl + 1)) .- 1 .+ ppl / 2) .* h[1]
    amp = sqrt.(2 .* mean_wave(eya .^ 2))
    a0, ia = findmax(amp)
    # the wave's part of E_y on each row: without the mean over a wavelength, the wake's own field
    w = zeros(n[1] - ppl + 1)
    width = zeros(n[2])
    for j in 1:n[2]
        e = Ey[:, j]
        m, q = mean_wave(e), mean_wave(e .^ 2)
        d = q .- m .^ 2
        w .+= d
        width[j] = sum(d)
    end
    W = sum(w) * h[1] * h[2]                         # ∫⟨(E² + B²)/2⟩ of a wave with E = B
    xl = sum(w .* xs) / sum(w)
    ys = ((1:n[2]) .- 0.5 .- n[2] / 2) .* h[2]
    rms_y = sqrt(sum(width .* ys .^ 2) / sum(width))
    exm = mean_wave(exa)
    ex_min, im = findmin(exm)
    back = window_back_band(st) * h[1]
    b = vcat(fast_electrons(ionization_electrons(st), h, back, true), (fast_electrons(s, h, back, false) for s in st.species)...)
    write(joinpath(out, "beam-$i.f32"), b)
    write(joinpath(out, "axis-$i.f32"), Float32[exa eya])
    trapped(born) = (r = b[(b[:, 3] .> TRAPPED) .& (b[:, 6] .== born), :]; q = sum(Float64, r[:, 5]; init = 0.0);
                     J = sum(Float64.(r[:, 5]) .* (sqrt.(1 .+ Float64.(r[:, 3]) .^ 2 .+ Float64.(r[:, 4]) .^ 2) .- 1); init = 0.0);
                     (; charge = q, energy = J, mean = q > 0 ? J / q : 0.0, ux_max = Float64(maximum(r[:, 3]; init = 0.0f0)), n = size(r, 1)))
    return (; step = k, t = k * dt, shifts = window_shifts(st, k), laser_energy = W, a0, x_peak = xs[ia], x_laser = xl, rms_y, ex_min, x_ex_min = xs[im],
            born = trapped(1), plasma = trapped(0), alive = sum(s -> count(==(ALIVE), Array(s.status)), st.species),
            alive_born = count(==(ALIVE), Array(ionization_electrons(st).status)))
end

"The state of a run at its start, with what `main` needs of it."
function start(args)
    opts, rest = parse_options(args, (; backend = "cuda", gather = "compensated", ppcx = 2, ppcy = 2, ionx = 1, ycells = 2, t_end = 0.0, outputs = 20, tile = 0, filter = 0, fraction = 0.0))
    length(rest) == 3 || error("lund.jl <out> <ppl> Yee|M4 [key=value ...]")
    out, ppl = rest[1], parse(Int, rest[2])
    solver = rest[3] == "M4" ? M4() : rest[3] == "Yee" ? Yee() : error("solver: Yee or M4")
    gathers = Dict("compensated" => CompensatedGather(; k = 1), "plain" => nothing, "galerkin" => GalerkinGather(; compensate = CompensatedGather(; k = 1)),
                   "matched" => CompensatedGather(; k = 1))
    haskey(gathers, opts["gather"]) || error("gather: $(join(sort!(collect(keys(gathers))), ", "))")
    MATCHED[] = opts["gather"] == "matched"
    file = TOML.parsefile(joinpath(@__DIR__, "lund-2d.toml"))
    opts["fraction"] > 0 && (file["dopant"]["fraction"] = opts["fraction"])
    base = parse_case(file)
    yc = opts["ycells"]
    yc % base.grid.y_cells_per_wavelength == 0 || error("ycells must be a multiple of $(base.grid.y_cells_per_wavelength)")
    every = max(1, ppl ÷ 16)
    case = case_with(base; ppl, ny = yc ÷ base.grid.y_cells_per_wavelength, ppc = (opts["ppcx"], opts["ppcy"]), ion_ppc = (opts["ionx"], 1), every,
                     # the slots grow with the atoms and with the birth steps per laser period (24 at λ₀/24, where `every` cannot give 16)
                     capacity = cld(base.dopant.capacity * ppl * opts["ionx"] * (yc ÷ base.grid.y_cells_per_wavelength) * (ppl ÷ every), 256),
                     t_end = opts["t_end"] > 0 ? opts["t_end"] : base.time.t_end)
    prob = EMProblem(case; float = Float32)
    dt = Float64(prob.dt)
    num = EMNumerics(case; solver, gather = gathers[opts["gather"]], tile = opts["tile"])
    opts["filter"] == 0 || (num = EMNumerics((k === :filter ? BinomialFilter(opts["filter"]) : getfield(num, k) for k in fieldnames(EMNumerics))...))
    st = EMState(prob, num; record = (), backend = backend_named(opts["backend"]))
    p = params(prob)
    initialize!(st, p)
    return (; st, p, dt, case, opts, rest, out, ppl)
end

function main(args)
    (; st, p, dt, case, opts, rest, out, ppl) = start(args)
    mkpath(out)
    # the outputs at the same times whatever Δt: the nearest step
    ks = [round(Int, i * case.time.t_end / opts["outputs"] / dt) for i in 1:opts["outputs"]]
    rows, done, seconds = [], 0, 0.0
    for (i, k) in enumerate(ks)
        seconds += @elapsed run!(st, p, k - done; first = done + 1)
        done = k
        r = readout(st, k, dt, ppl, out, i)
        push!(rows, r)
        println("t = $(round(r.t)): laser $(round(r.laser_energy; sigdigits = 5)), a0 $(round(r.a0; digits = 3)), Ex_min $(round(r.ex_min; sigdigits = 4)), ",
                "born Q $(round(r.born.charge; sigdigits = 4)) J $(round(r.born.energy; sigdigits = 5)) mean $(round(r.born.mean; digits = 1)), ",
                "plasma Q $(round(r.plasma.charge; sigdigits = 3)), $(round(seconds)) s")
        flush(stdout)
        lost = (ionization_lost(st), sum(window_lost(st)))
        all(==(0), lost) || error("particles without a free slot (births, refills): $lost")
        open(io -> JSON.print(io, Dict("args" => args, "solver" => rest[3], "ppl" => ppl, "options" => opts, "dt" => dt, "steps" => ks[end], "seconds" => seconds,
                                       "cells" => ncells(st.grid), "rows" => rows), 1), joinpath(out, "rows.json"), "w")
    end
    write_manifest(out; root = REPO, backend = backend_named(opts["backend"]), extra = Dict{String,Any}("run_seconds" => seconds, "driver" => "scripts/lowdisp/lund.jl", "args" => args,
                                                             "case" => read(joinpath(@__DIR__, "lund-2d.toml"), String)))
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
