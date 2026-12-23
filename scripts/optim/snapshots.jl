# What the plasma does at and away from the optima of the 2D optimizations (WP-045, WP-051, WP-052):
# field and density snapshots of the wake case over the pulse duration and the focus, the witness
# bunch's gain per lattice point over the duration and the density, the sensitivity of the witness
# gain to parameters the optimizations hold fixed, and the wake objective with its gradient on
# another backend. Data for figures and pages; it asserts nothing about the optimizations.
#
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl wake <ppl> <dy_cells> <tag> τ1,τ2,… [focus1,focus2,…]
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl witness <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl sensitivity <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl backend <cpu|cuda> <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl frames <wake|witness> <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl readout <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl grid <tag>
#   julia +1.13 --project=scripts -t 8 scripts/optim/snapshots.jl scan <tag> τ1,τ2,…
#   julia +1.13 --project=scripts scripts/optim/snapshots.jl table <run directory>...
#
# Each writes scripts/runs/optim-snapshots-<tag>/: manifest.toml and <mode>.json, the frame modes with
# byte blobs (<mode>-<key>.bin) that the JSON's "blobs" entry describes. No figure is drawn
# here (CairoMakie is not loaded, so a rented machine need not precompile it). Tests:
# scripts/optim/test/snapshots.jl (T-1305 to T-1307).

using ParticleMesh, KernelAbstractions
using ParticleMeshElectromagnetic
using ParticleMeshElectromagnetic: window_shifts, window_charge!, window_back_band, witness_frame
using ForwardDiff: ForwardDiff, value as value_of
using JSON, Dates, Base64, TOML

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
using RunManifests: write_manifest, backend_named, hardware
# `backend cuda` runs on CUDA: CUDACore loads here, at the top level, so that its methods are older
# than the run's calls; the other commands do not load it.
if get(ARGS, 1, "") == "backend" && get(ARGS, 2, "") == "cuda"
    using CUDACore: CUDACore
end
using Wakefields: WAKE_CASE, WITNESS_CASE, a0_for_energy, pulse_energy, case_file, wake_problem, wake_amplitude, wake_observe, axis_Ex,
                  witness_problem, witness_state, witness_gain, gain_at_centers, lattice_x

function out_dir(tag, mode, params; backend = CPU())
    dir = joinpath(REPO, "scripts", "runs", "optim-snapshots-$tag")
    mkpath(dir)
    write_manifest(dir; root = REPO, backend, extra = Dict{String,Any}("run_id" => basename(dir), "mode" => mode, "parameters" => params))
    return dir
end

sig(x; n = 4) = x isa AbstractArray ? map(v -> sig(v; n), x) : (isfinite(x) ? round(Float64(x); sigdigits = n) : nothing)

"A value as a byte: 0 … 254 linear between lo and hi, rounded and clamped, 255 for a missing value."
byte8(v, lo, hi) = isfinite(v) ? UInt8(clamp(round(Int, 254 * (v - lo) / (hi - lo)), 0, 254)) : 0xff

"A matrix as bytes (`byte8`), base64, column-major."
function bytes(M, lo, hi)
    b = map(v -> byte8(v, lo, hi), M)
    return Dict{String,Any}("n" => collect(size(M)), "lo" => lo, "hi" => hi, "b64" => base64encode(vec(b)))
end

# A running max of |v| over ±h points: the envelope of a carrier with h about half a wavelength.
running_envelope(v, h) = [maximum(abs, @view v[max(1, i - h):min(end, i + h)]) for i in eachindex(v)]

"The axis lineouts of a state: E_x, the envelope of the laser's E_y, and (with `ρbuf`) the electron density over n₀."
function lineouts(st, k, n0; ρbuf = nothing, stride = 1, ppl = 16)
    g, n = guards(st.grid), ncells(st.grid)
    I = (g + 1):(g + n[1])
    row = g + 1 + n[2] ÷ 2
    Ex = Float64.(value_of.(Array(st.fields.Ex)[I, row]))
    Ey = Float64.(value_of.(Array(st.fields.Ey)[I, (row - 1):row]))
    env = running_envelope((Ey[:, 1] .+ Ey[:, 2]) ./ 2, ppl ÷ 2)
    o = Dict{String,Any}("shifts" => window_shifts(st, k), "Ex" => sig(Ex[1:stride:end] ./ sqrt(n0)), "a" => sig(env[1:stride:end]; n = 3))
    if ρbuf !== nothing
        window_charge!(ρbuf, st)
        o["ne"] = sig(-Float64.(Array(ρbuf)[I, row])[1:stride:end] ./ n0; n = 3)
    end
    return o
end

"The 2D maps of a state, on every `sx`-th column and `sy`-th row: electron density over n₀, E_x over E₀, E_y."
function maps(st, ρbuf, n0, sx, sy)
    g, n = guards(st.grid), ncells(st.grid)
    I, J = (g + 1):sx:(g + n[1]), (g + 1):sy:(g + n[2])
    window_charge!(ρbuf, st)
    ne = -Float64.(Array(ρbuf)[I, J]) ./ n0
    Ex = Float64.(Array(st.fields.Ex)[I, J]) ./ sqrt(n0)
    Ey = Float64.(Array(st.fields.Ey)[I, J])
    return Dict{String,Any}("ne" => bytes(ne, 0.0, 3.0), "Ex" => bytes(Ex, -0.6, 0.6), "Ey" => bytes(Ey, -1.6, 1.6))
end

# --- the wake case (WP-045, WP-051) ---------------------------------------------------------------

const BOX_TIME = 185.30578712462201      # WP-045's read-out: 512 steps of the base grid

"""
One point of the wake case: the two objectives from `wake_observe` (the slab's J and WP-045's
window J at its read-out time), then the same run again with snapshots: axis lineouts at `times`,
2D maps at `map_times`, and the on-axis E_x in the lab frame (columns x ∈ [60, 165] at the base Δx,
one row every `2π/16·1.84` in t from 100 on; the columns the window does not cover are missing).
"""
function wake_point(τ, focus; ppl, dy_cells, times = 120.0:15.0:255.0, map_times = (BOX_TIME, 240.0), with_maps = true, lab = true)
    n0 = WAKE_CASE.plasma.density
    t0 = time()
    obs = wake_observe(τ, focus; box_times = (BOX_TIME,), ppl, dy_cells)
    prob = wake_problem(τ, focus; nsteps = obs.nsteps, ppl, dy_cells)
    st = EMState(prob, EMNumerics(; mode = Reference()))
    initialize!(st, prob)
    p = params(prob)
    ρbuf = field(CPU(), Float64, st.grid)
    dt, h = obs.dt, obs.dx
    stride = ppl ÷ 16
    g, n = guards(st.grid), ncells(st.grid)
    row = g + 1 + n[2] ÷ 2
    band = window_back_band(st)
    at(t) = round(Int, t / dt)
    line_steps = Dict(at(t) => t for t in times)
    map_steps = with_maps ? Dict(at(t) => t for t in map_times) : Dict{Int,Float64}()
    lab_dt = 2π / 16 * 1.84
    lab_steps = lab ? Dict(at(t) => t for t in 100.0:lab_dt:(obs.nsteps * dt)) : Dict{Int,Float64}()
    labcols = round(Int, 60 / (h * stride)):round(Int, 165 / (h * stride))        # base columns c: x = (c − ½)·Δx_base
    labrows = Vector{Vector{Float64}}()
    lines, mapsout = Any[], Any[]
    for k in 1:prob.nsteps
        step!(st, p, k)
        if haskey(lab_steps, k)
            ex = Array(st.fields.Ex)[(g + 1):(g + n[1]), row]
            s = window_shifts(st, k)
            push!(labrows, [(i = c * stride - s; band < i <= n[1] ? ex[i] / sqrt(n0) : NaN) for c in labcols])
        end
        if haskey(line_steps, k)
            o = lineouts(st, k, n0; ρbuf, stride, ppl)
            o["t"] = k * dt
            push!(lines, o)
        end
        if haskey(map_steps, k)
            o = maps(st, ρbuf, n0, stride, max(1, 4 ÷ dy_cells))
            o["t"], o["shifts"] = k * dt, window_shifts(st, k)
            push!(mapsout, o)
        end
    end
    out = Dict{String,Any}("tau" => τ, "focus" => focus, "J_slab" => obs.slab.main, "J_window" => obs.box[1], "nsteps" => obs.nsteps,
                           "dt" => dt, "dx" => h, "stride" => stride, "band" => band, "lines" => lines, "maps" => mapsout,
                           "seconds" => time() - t0)
    lab && (out["lab"] = merge(bytes(reduce(hcat, labrows), -0.6, 0.6),
                               Dict("x0" => (first(labcols) - 0.5) * h * stride, "dx" => h * stride, "t0" => at(100.0) * dt, "dt" => lab_dt)))
    return out
end

function wake_mode(ppl, dy_cells, tag, taus, focuses)
    dir = out_dir(tag, "wake", Dict{String,Any}("ppl" => ppl, "dy_cells" => dy_cells, "taus" => taus, "focuses" => focuses))
    focus0 = (ppl, dy_cells) == (32, 2) ? 118.03939032920552 : 115.82783875101673      # WP-051's optima at the two grids
    tau0 = (ppl, dy_cells) == (32, 2) ? 8.219217151454469 : 7.894091418703013
    out = Dict{String,Any}("ppl" => ppl, "dy_cells" => dy_cells, "focus0" => focus0, "tau0" => tau0, "case" => TOML.parsefile(case_file("wake-2d")),
                           "tau_scan" => Any[], "focus_scan" => Any[])
    save() = open(io -> JSON.print(io, out), joinpath(dir, "wake.json"), "w")
    for τ in taus
        push!(out["tau_scan"], wake_point(τ, focus0; ppl, dy_cells))
        println("wake τ = $τ: J_slab = ", out["tau_scan"][end]["J_slab"], ", ", round(out["tau_scan"][end]["seconds"]; digits = 1), " s"); flush(stdout)
        save()
    end
    for f in focuses
        push!(out["focus_scan"], wake_point(tau0, f; ppl, dy_cells, lab = false, map_times = (BOX_TIME,)))
        println("wake focus = $f: J_slab = ", out["focus_scan"][end]["J_slab"]); flush(stdout)
        save()
    end
    println("DONE wake")
end

# --- the witness case (WP-047, WP-052) ------------------------------------------------------------

energy_of(a0, τ) = pulse_energy(a0, τ, WITNESS_CASE.laser.waist)
a0_at_energy(τ; energy = WITNESS_CASE.laser.energy) = a0_for_energy(τ, WITNESS_CASE.laser.waist; energy)

"""
One point of the witness case, stepped as `witness_state` steps it, with read-only snapshots (so
the gains are the driver's): the gain of every lattice point at the end, the row-averaged gain
profile and the witnesses' window positions at `times`, the axis lineouts there, and the objective
over the centres 30:0.25:50 from this one run.
"""
function witness_point(τ, n0; energy = WITNESS_CASE.laser.energy, times = (150.5, 175.0, 200.0, 225.0, 250.0, 275.0))
    t0 = time()
    prob = witness_problem(τ, n0, 36.5; energy)
    st = EMState(prob, EMNumerics(; mode = Reference()))
    p = params(prob)
    initialize!(st, p)
    dt = Float64(prob.dt)
    steps = Dict(round(Int, t / dt) => t for t in times)
    steps[prob.nsteps] = prob.nsteps * dt
    snaps = Any[]
    nrow(v) = (m = length(v) ÷ 2; (v[1:m] .+ v[(m + 1):end]) ./ 2)
    for k in 1:prob.nsteps
        step!(st, p, k)
        haskey(steps, k) || continue
        o = lineouts(st, k, n0)
        w = witness_gains(st, p)
        o["t"], o["alive"] = k * dt, count(w.alive)
        o["gain"], o["xw"] = sig(nrow(Float64.(w.gain))), sig(nrow(Float64.(w.x)))
        push!(snaps, o)
    end
    w = witness_gains(st, p)
    centers = collect(30.0:0.25:50.0)
    Jc = all(w.alive) ? gain_at_centers(st, p, centers) : fill(NaN, length(centers))
    return Dict{String,Any}("tau" => τ, "density" => n0, "a0" => a0_at_energy(τ; energy), "energy" => energy, "dt" => dt, "nsteps" => prob.nsteps,
                            "x0" => sig(lattice_x(st); n = 6), "gain" => sig(Float64.(w.gain); n = 6), "alive" => count(w.alive),
                            "centers" => centers, "J" => sig(Jc; n = 7), "J_at_36.5" => all(w.alive) ? witness_energy_gain(st, p) : NaN,
                            "snaps" => snaps, "seconds" => time() - t0)
end

function witness_mode(tag)
    taus = [4.0, 4.5, 4.9356, 5.5, 6.0, 7.0, 8.0, 9.0]
    dens = [0.05, 0.06, 0.072, 0.085, 0.095]
    dir = out_dir(tag, "witness", Dict{String,Any}("taus" => taus, "densities" => dens))
    out = Dict{String,Any}("case" => TOML.parsefile(case_file("witness-2d")), "fixed_energy" => Any[], "fixed_a0" => Any[])
    save() = open(io -> JSON.print(io, out), joinpath(dir, "witness.json"), "w")
    for n0 in dens, τ in taus
        push!(out["fixed_energy"], witness_point(τ, n0))
        println("witness τ = $τ, n₀ = $n0: best J = ", maximum(x -> x === nothing ? -Inf : x, out["fixed_energy"][end]["J"])); flush(stdout)
        save()
    end
    a0 = a0_at_energy(4.9356)
    for τ in taus
        push!(out["fixed_a0"], witness_point(τ, 0.072; energy = energy_of(a0, τ)))
        println("witness fixed a₀, τ = $τ: best J = ", maximum(x -> x === nothing ? -Inf : x, out["fixed_a0"][end]["J"])); flush(stdout)
        save()
    end
    println("DONE witness")
end

# --- sensitivities of the witness gain (which other parameters matter) ----------------------------

const SENS_NAMES = (:a0, :duration, :waist, :focus, :delay, :chirp, :density, :ramp, :vacuum, :u0, :center, :length)
"WP-052's optimum, with a₀ as its own parameter; `chirp` is 0 there, so its entry is the scale of z − 1 instead."
const SENS_P0 = (a0_at_energy(4.935566813273559), 4.935566813273559, WITNESS_CASE.laser.waist, WITNESS_CASE.laser.focus, WITNESS_CASE.laser.delay, 0.01, 0.07200235514790519,
                 WITNESS_CASE.plasma.ramp, WITNESS_CASE.plasma.vacuum, WITNESS_CASE.witness.momentum, 36.55596361907769, WITNESS_CASE.witness.length)

"""
The witness gain as a function of z, every parameter of `SENS_NAMES` at `SENS_P0·z` (the chirp at
`0.01·(z − 1)`), a₀ independent of the duration: the case of `witness_problem` with every one of
them an argument, run for `nsteps`. At z = 1 it is WP-052's optimum, and the gain the case gives
there bit for bit (T-1307).
"""
function gain_of(z; nsteps = WITNESS_CASE.time.steps)
    T = eltype(z)
    q = NamedTuple{SENS_NAMES}(ntuple(i -> SENS_NAMES[i] == :chirp ? SENS_P0[i] * (z[i] - 1) : SENS_P0[i] * z[i], length(z)))
    z3 = (zero(T), zero(T), zero(T))
    cells, ppl = (224, 64), 16
    h = 2 * T(π) / ppl
    hy = 4h
    dt = T(95) / 100 / sqrt(1 / h^2 + 1 / hy^2)
    pulse = GaussianLaser(; a0 = T(q.a0), waist = T(q.waist), duration = T(q.duration), delay = T(q.delay), focus = T(q.focus), chirp = T(q.chirp),
                          position = 6h, center = cells[2] * hy / 2)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(q.density), zero(T), (1, 0), WITNESS_CASE.plasma.particles_per_cell, z3, z3, 1)
    hy64 = Float64(value_of(hy))
    yc = cells[2] * hy64 / 2
    wb = WitnessBunch(; inject = WITNESS_CASE.witness.inject, region = (WITNESS_CASE.witness.region, (yc - hy64, yc + hy64)), ppc = (2, 1), momentum = T(q.u0),
                      center = (T(q.center), T(yc)), length = T(q.length))
    prob = EMProblem("witness2d", (cells[1] * h, cells[2] * hy), cells, dt, nsteps, (e,), 1, (1, 0);
                     lasers = (pulse,), boundaries = (:window, :periodic), window = MovingWindow(; start = T(WITNESS_CASE.window.start)),
                     profile = DensityRamp(; vacuum = T(q.vacuum), ramp = T(q.ramp)), witness = wb)
    st = EMState(prob, EMNumerics(; mode = Reference()))
    p = params(prob)
    initialize!(st, p)
    run!(st, p, prob.nsteps)
    return witness_energy_gain(st, p)
end

function sensitivity_mode(tag)
    dir = out_dir(tag, "sensitivity", Dict{String,Any}("names" => collect(string.(SENS_NAMES)), "p0" => collect(SENS_P0)))
    n = length(SENS_NAMES)
    z0 = ones(n)
    t0 = time()
    J0 = gain_of(z0)
    Jcase = witness_gain(SENS_P0[2], SENS_P0[7], SENS_P0[11])
    println("J0 = $J0, the case's J = $Jcase, ", round(time() - t0; digits = 1), " s"); flush(stdout)
    t1 = time()
    g = ForwardDiff.gradient(gain_of, z0, ForwardDiff.GradientConfig(gain_of, z0, ForwardDiff.Chunk{n}()))
    tg = time() - t1
    println("∇J = $g, $(round(tg; digits = 1)) s"); flush(stdout)
    out = Dict{String,Any}("names" => collect(string.(SENS_NAMES)), "p0" => collect(SENS_P0), "J0" => J0, "J_case" => Jcase, "grad_z" => g,
                           "seconds_value" => t1 - t0, "seconds_gradient" => tg, "fd" => Any[])
    save() = open(io -> JSON.print(io, out), joinpath(dir, "sensitivity.json"), "w")
    save()
    for i in 1:n, hstep in (1e-2, 1e-3)
        e = [j == i ? hstep : 0.0 for j in 1:n]
        fd = (gain_of(z0 .+ e) - gain_of(z0 .- e)) / 2hstep
        push!(out["fd"], Dict("name" => string(SENS_NAMES[i]), "h" => hstep, "fd" => fd, "ad" => g[i]))
        println("FD ", SENS_NAMES[i], " h = $hstep: fd = $fd, ad = ", g[i]); flush(stdout)
        save()
    end
    println("DONE sensitivity")
end

# --- the wake objective on a backend --------------------------------------------------------------

"WP-045's objective built on `be`; the element type follows `τ` and `focus`."
function wake_amplitude_on(be, τ, focus; mode = Reference(), kw...)
    prob = wake_problem(τ, focus; kw...)
    st = EMState(prob, EMNumerics(; mode); backend = be)
    initialize!(st, prob)
    run!(st, params(prob), prob.nsteps)
    v = axis_Ex(st)
    return sqrt(2 * sum(abs2, v) / length(v)) / sqrt(WAKE_CASE.plasma.density)
end

function backend_mode(name, tag)
    be = backend_named(name)
    hw = hardware(be)
    device = get(hw, "gpu", hw["cpu"])
    dir = out_dir(tag, "backend-$name", Dict{String,Any}("backend" => name, "device" => device); backend = be)
    out = Dict{String,Any}("backend" => name, "device" => device, "threads" => Threads.nthreads(), "runs" => Any[])
    save() = open(io -> JSON.print(io, out), joinpath(dir, "backend-$name.json"), "w")
    τ, focus = 7.742271854441553, 112.96457420993261         # WP-045's optimum
    grids = name == "cuda" ? ((16, 4), (32, 2), (48, 3), (64, 4)) : ((16, 4), (32, 2))
    for (ppl, dy_cells) in grids, T in (Float64, Float32), kind in ("value", "gradient"), mode in (Reference(), Fast())
        nsteps = WAKE_CASE.time.steps * ppl ÷ 16
        f = if kind == "value"
            () -> wake_amplitude_on(be, T(τ), T(focus); mode, ppl, dy_cells, nsteps)
        else
            () -> wake_amplitude_on(be, ForwardDiff.Dual{Nothing}(T(τ), one(T), zero(T)), ForwardDiff.Dual{Nothing}(T(focus), zero(T), one(T)); mode, ppl, dy_cells, nsteps)
        end
        r = Dict{String,Any}("ppl" => ppl, "dy_cells" => dy_cells, "type" => string(T), "kind" => kind, "mode" => string(nameof(typeof(mode))), "nsteps" => nsteps,
                             "cells" => [14ppl, 16ppl ÷ dy_cells])
        try
            (ppl, dy_cells) == grids[1] && f()   # compile on the small grid
            t0 = time()
            v = f()
            r["seconds"] = time() - t0
            r["J"] = Float64(ForwardDiff.value(v))
            kind == "gradient" && (r["grad"] = Float64.(collect(ForwardDiff.partials(v))))
        catch err
            r["error"] = first(sprint(showerror, err), 400)
        end
        push!(out["runs"], r)
        println(r); flush(stdout)
        save()
    end
    println("DONE backend")
end

# --- frame sequences ------------------------------------------------------------------------------

"Byte blobs of a run, written as `<name>-<key>.bin` next to its JSON; `index` says what each holds."
struct Blobs
    data::Dict{String,Vector{UInt8}}
    index::Dict{String,Any}
end
Blobs() = Blobs(Dict{String,Vector{UInt8}}(), Dict{String,Any}())

"Append `M` to the blob `key` as bytes, 0 … 254 linear between lo and hi (255 for a missing value)."
function put8!(b::Blobs, key, M, lo, hi)
    append!(get!(b.data, key, UInt8[]), (byte8(x, lo, hi) for x in M))
    e = get!(b.index, key, Dict{String,Any}("type" => "u8", "n" => collect(size(M)), "lo" => lo, "hi" => hi, "frames" => 0))
    e["frames"] += 1
    return b
end

"Append `v` to the blob `key` as little-endian Int16 of round(v·scale)."
function put16!(b::Blobs, key, v, scale)
    append!(get!(b.data, key, UInt8[]), reinterpret(UInt8, [htol(Int16(clamp(round(Int, x * scale), -32767, 32767))) for x in v]))
    e = get!(b.index, key, Dict{String,Any}("type" => "i16", "n" => collect(size(v)), "scale" => scale, "frames" => 0))
    e["frames"] += 1
    return b
end

function save_blobs(b::Blobs, dir, name)
    for (k, v) in b.data
        write(joinpath(dir, "$name-$k.bin"), v)
    end
    return b.index
end

"The fields of a state on every `sx`-th column and `sy`-th row of the 2·`half` rows about the axis: n_e/n₀, E_x/E₀ and E_y."
function put_maps!(b::Blobs, st, ρbuf, n0; sx, sy, half, exr, eyr, with_ey = true)
    g, n = guards(st.grid), ncells(st.grid)
    row = g + 1 + n[2] ÷ 2
    I, J = (g + 1):sx:(g + n[1]), (row - half * sy):sy:(row + half * sy - 1)
    window_charge!(ρbuf, st)
    put8!(b, "ne", -Float64.(Array(ρbuf)[I, J]) ./ n0, 0.0, 3.0)
    put8!(b, "ex", Float64.(Array(st.fields.Ex)[I, J]) ./ sqrt(n0), -exr, exr)
    with_ey && put8!(b, "ey", Float64.(Array(st.fields.Ey)[I, J]), -eyr, eyr)
    return b
end

"The axis lineouts of `lineouts` into `b`: E_x/E₀ (`lex`, ×20000), the laser envelope (`la`, ×100) and n_e/n₀ (`lne`, ×50)."
function put_lines!(b::Blobs, st, k, n0; ρbuf, stride, ppl)
    o = lineouts(st, k, n0; ρbuf, stride, ppl)
    put16!(b, "lex", Float64.(o["Ex"]), 20000)
    put8!(b, "la", Float64.(o["a"]), 0.0, 2.54)
    put8!(b, "lne", Float64.(o["ne"]), 0.0, 5.08)
    return o["shifts"]
end

"""
Step `prob` and record a frame at each of `times`: the cropped maps, the axis lineouts, the
window's shifts and, with a witness bunch, its window positions and gains (row averages) once it
is injected. Read-only, so the run is the case's own.
"""
function record_frames(prob, n0, times; sx, sy, half, exr, eyr, ppl, with_ey = true, witness = false, b = Blobs())
    st = EMState(prob, EMNumerics(; mode = Reference()))
    p = params(prob)
    initialize!(st, p)
    dt = Float64(prob.dt)
    ρbuf = field(CPU(), Float64, st.grid)
    steps = Set(round(Int, t / dt) for t in times)
    ts, shifts, wframe, alive = Float64[], Int[], Int[], Int[]
    nrow(v) = (m = length(v) ÷ 2; (v[1:m] .+ v[(m + 1):end]) ./ 2)
    for k in 1:prob.nsteps
        step!(st, p, k)
        k in steps || continue
        put_maps!(b, st, ρbuf, n0; sx, sy, half, exr, eyr, with_ey)
        push!(shifts, put_lines!(b, st, k, n0; ρbuf, stride = sx, ppl))
        push!(ts, k * dt)
        if witness && k * dt > WITNESS_CASE.witness.inject + 2dt
            w = witness_gains(st, p)
            put16!(b, "wx", nrow(Float64.(w.x)), 500)
            put16!(b, "wg", nrow(Float64.(w.gain)), 400)
            push!(wframe, length(ts))
            push!(alive, count(w.alive))
        end
    end
    meta = Dict{String,Any}("t" => ts, "shifts" => shifts, "wframe" => wframe, "alive" => alive, "dt" => dt, "nsteps" => prob.nsteps,
                            "band" => window_back_band(st))
    return st, p, b, meta
end

"""
The two runs the page opens with, as frame sequences: `wake`, WP-051's optimum at its converged
grid (every other column and row of the 96 rows about the axis), and `witness`, WP-052's optimum at
its own grid with the bunch.
"""
function frames_mode(which, tag)
    if which == "wake"
        τ, focus, ppl, dy_cells = 8.219217151454469, 118.03939032920552, 32, 2
        h = 2π / ppl
        dt = 0.95 / sqrt(1 / h^2 + 1 / (dy_cells * h)^2)
        dir = out_dir(tag, "frames-wake", Dict{String,Any}("tau" => τ, "focus" => focus, "ppl" => ppl, "dy_cells" => dy_cells))
        prob = wake_problem(τ, focus; nsteps = ceil(Int, 255 / dt), ppl, dy_cells)
        st, p, b, meta = record_frames(prob, WAKE_CASE.plasma.density, 60.0:3.0:255.0; sx = 2, sy = 2, half = 24, exr = 0.6, eyr = 1.3, ppl)
        merge!(meta, Dict{String,Any}("tau" => τ, "focus" => focus, "density" => WAKE_CASE.plasma.density, "dx" => 2h, "dy" => 2 * dy_cells * h))
    elseif which == "witness"
        τ, n0, c = SENS_P0[2], SENS_P0[7], SENS_P0[11]                # WP-052's optimum
        dir = out_dir(tag, "frames-witness", Dict{String,Any}("tau" => τ, "density" => n0, "center" => c))
        prob = witness_problem(τ, n0, c)
        dt = Float64(prob.dt)
        st, p, b, meta = record_frames(prob, n0, [60.0:4.0:296.0; prob.nsteps * dt]; sx = 1, sy = 1, half = 12, exr = 1.2, eyr = 2.2, ppl = 16,
                                       witness = true)
        h = 2π / 16
        nrow(v) = (m = length(v) ÷ 2; (v[1:m] .+ v[(m + 1):end]) ./ 2)
        merge!(meta, Dict{String,Any}("tau" => τ, "density" => n0, "center" => c, "a0" => a0_at_energy(τ), "dx" => h, "dy" => 4h,
                                      "J" => witness_energy_gain(st, p), "x0" => nrow(lattice_x(st))))
    else
        error("frames $which: wake or witness")
    end
    meta["blobs"] = save_blobs(b, dir, "frames")
    open(io -> JSON.print(io, meta), joinpath(dir, "frames.json"), "w")
    println("DONE frames $which, ", length(meta["t"]), " frames", haskey(meta, "J") ? ", J = $(meta["J"])" : "")
end

"""
WP-045's run at its optimum, continued to t = 215: the on-axis E_x of every step from t = 150 on,
and the window objective read at that step, so the read-out time can be moved after the fact.
"""
function readout_mode(tag)
    τ, focus, n0 = 7.742271854441553, 112.96457420993261, WAKE_CASE.plasma.density
    dt = Float64(wake_problem(τ, focus).dt)
    dir = out_dir(tag, "readout", Dict{String,Any}("tau" => τ, "focus" => focus))
    prob = wake_problem(τ, focus; nsteps = round(Int, 215 / dt))
    st = EMState(prob, EMNumerics(; mode = Reference()))
    p = params(prob)
    initialize!(st, p)
    g, n = guards(st.grid), ncells(st.grid)
    row, band = g + 1 + n[2] ÷ 2, window_back_band(st)
    b = Blobs()
    ts, Js, shifts = Float64[], Float64[], Int[]
    for k in 1:prob.nsteps
        step!(st, p, k)
        k * dt >= 150 || continue
        ex = Array(st.fields.Ex)[(g + 1):(g + n[1]), row] ./ sqrt(n0)
        v = axis_Ex(st)
        put16!(b, "lex", ex, 20000)
        push!(ts, k * dt)
        push!(Js, sqrt(2 * sum(abs2, v) / length(v)) / sqrt(n0))
        push!(shifts, window_shifts(st, k))
        k == WAKE_CASE.time.steps && println("readout at step $k: J = ", Js[end])
    end
    meta = Dict{String,Any}("tau" => τ, "focus" => focus, "t" => ts, "J" => Js, "shifts" => shifts, "band" => band, "dx" => 2π / 16, "dt" => dt,
                            "blobs" => save_blobs(b, dir, "readout"))
    open(io -> JSON.print(io, meta), joinpath(dir, "readout.json"), "w")
    println("DONE readout, ", length(ts), " steps")
end

"""
WP-045's box as pictures: at every point of the report's 7 × 7 grid and of its two optimizer paths,
the run's state at the read-out (the maps about the axis and the axis lineouts) with its J, and at
the grid points the gradient from a run with duals.
"""
function grid_mode(tag)
    rep = JSON.parsefile(joinpath(REPO, "reports", "wp-045-wake-optimization", "wake2d.json"))
    pts = [(Float64(τ), Float64(f), "grid") for f in rep["grid"]["focus"] for τ in rep["grid"]["tau"]]
    for o in rep["optimizer"], q in o["path"]
        push!(pts, (Float64(q["phys"][1]), Float64(q["phys"][2]), String(o["name"])))
    end
    haskey(ENV, "PM_SNAPSHOT_LIMIT") && (pts = pts[1:parse(Int, ENV["PM_SNAPSHOT_LIMIT"])])
    dir = out_dir(tag, "grid", Dict{String,Any}("points" => length(pts)))
    n0 = WAKE_CASE.plasma.density
    b = Blobs()
    rows = Any[]
    for (τ, f, kind) in pts
        prob = wake_problem(τ, f)
        st = EMState(prob, EMNumerics(; mode = Reference()))
        p = params(prob)
        initialize!(st, p)
        run!(st, p, prob.nsteps)
        ρbuf = field(CPU(), Float64, st.grid)
        v = axis_Ex(st)
        r = Dict{String,Any}("tau" => τ, "focus" => f, "kind" => kind, "J" => sqrt(2 * sum(abs2, v) / length(v)) / sqrt(n0))
        put_maps!(b, st, ρbuf, n0; sx = 1, sy = 1, half = 12, exr = 0.6, eyr = 1.3, with_ey = false)
        r["shifts"] = put_lines!(b, st, prob.nsteps, n0; ρbuf, stride = 1, ppl = 16)
        if kind == "grid"
            d = wake_amplitude(ForwardDiff.Dual{Nothing}(τ, 1.0, 0.0), ForwardDiff.Dual{Nothing}(f, 0.0, 1.0))
            r["grad"] = collect(ForwardDiff.partials(d))
        end
        push!(rows, r)
        println("grid ", kind, " τ = $τ, focus = $f: J = ", r["J"], haskey(r, "grad") ? ", ∇J = $(r["grad"])" : ""); flush(stdout)
    end
    meta = Dict{String,Any}("points" => rows, "band" => 0, "dx" => 2π / 16, "dy" => 4 * 2π / 16, "blobs" => save_blobs(b, dir, "grid"))
    open(io -> JSON.print(io, meta), joinpath(dir, "grid.json"), "w")
    println("DONE grid")
end

"The duration scan at the converged grid with the maps at every lineout time (the durations of `wake`, at WP-051's focus)."
function scan_mode(tag, taus)
    ppl, dy_cells, focus = 32, 2, 118.03939032920552
    h = 2π / ppl
    dt = 0.95 / sqrt(1 / h^2 + 1 / (dy_cells * h)^2)
    dir = out_dir(tag, "scan", Dict{String,Any}("taus" => taus, "focus" => focus, "ppl" => ppl, "dy_cells" => dy_cells))
    b = Blobs()
    meta = Dict{String,Any}("taus" => taus, "focus" => focus, "dx" => 2h, "dy" => 2 * dy_cells * h, "runs" => Any[])
    for τ in taus
        prob = wake_problem(τ, focus; nsteps = ceil(Int, 241 / dt), ppl, dy_cells)
        _, _, _, m = record_frames(prob, WAKE_CASE.plasma.density, 120.0:15.0:240.0; sx = 2, sy = 2, half = 24, exr = 0.6, eyr = 1.3, ppl, with_ey = false, b)
        push!(meta["runs"], m)
        println("scan τ = $τ: ", length(m["t"]), " frames"); flush(stdout)
    end
    meta["blobs"] = save_blobs(b, dir, "scan")
    open(io -> JSON.print(io, meta), joinpath(dir, "scan.json"), "w")
    println("DONE scan")
end

# --- the report's table (reports/wp-096-objective-snapshots.md) ------------------------------------

const RECORDED = joinpath(REPO, "reports")
reldiff(a, b) = abs(a - b) / max(abs(b), floatmin(Float64))

"The results a rerun is compared on: objective values, gradients, finite differences, lineouts. Inputs (sizes, steps, times, parameters) and timings are left out."
const RERUN_RESULTS = ("J", "J_slab", "J_window", "J0", "J_case", "grad", "grad_z", "fd", "ad", "Ex", "Ey", "a", "ne")

"The results of a run's JSON (`RERUN_RESULTS`) as path => value; an array's entries carry the key that holds the array."
function leaves(x, path = "", key = "", out = Dict{String,Float64}())
    if x isa AbstractDict
        foreach(((k, v),) -> leaves(v, "$path/$k", k, out), x)
    elseif x isa AbstractVector
        foreach(((i, v),) -> leaves(v, "$path[$i]", key, out), enumerate(x))
    elseif x isa Real && !(x isa Bool) && key in RERUN_RESULTS
        out[path] = Float64(x)
    end
    return out
end

"""
A rerun against an earlier run of the same mode: how many of the results both hold have the same
bits, and their largest difference relative to the largest magnitude of its array (a lineout, one
run's gradient; a scalar by its own magnitude), so that a value near zero in a lineout counts by
the lineout's scale.
"""
function rerun_difference(a, b)
    la, lb = leaves(a), leaves(b)
    common = collect(intersect(keys(la), keys(lb)))
    isempty(common) && error("table: the two runs hold no result in common")
    array(k) = replace(k, r"\[\d+\]$" => "[]")                          # the innermost index only: one array of one run
    scale = Dict{String,Float64}()
    foreach(k -> scale[array(k)] = max(get(scale, array(k), 0.0), abs(la[k])), common)
    rel(k) = isequal(la[k], lb[k]) ? 0.0 : abs(la[k] - lb[k]) / max(scale[array(k)], floatmin(Float64))
    return count(k -> isequal(la[k], lb[k]), common), length(common), maximum(rel, common)
end

backend_key(r) = (r["ppl"], r["dy_cells"], r["type"], r["kind"], r["mode"])
run_time(d) = TOML.parsefile(joinpath(d, "manifest.toml"))["updated"]
run_commit(d) = TOML.parsefile(joinpath(d, "manifest.toml"))["commit"]
run_cpu(d) = TOML.parsefile(joinpath(d, "manifest.toml"))["cpu"]
run_threads(d) = TOML.parsefile(joinpath(d, "manifest.toml"))["threads"]
"A run's parameters, without the device it ran on (which the rerun rows name)."
run_parameters(d) = filter(((k, _),) -> k != "device", get(TOML.parsefile(joinpath(d, "manifest.toml")), "parameters", Dict{String,Any}()))
g3(x; n = 3) = x === nothing ? "" : x isa Bool ? string(x) : x isa Integer ? string(x) : string(round(Float64(x); sigdigits = n))
g6(x) = g3(x; n = 6)

"""
The page's numbers against what they claim and against the reports' recorded values: one row
per check, from the run directories named (any of the modes above; a mode not given has no rows).
Each row: what is checked, the run, the value, what it is compared with, the relative difference
(for a gradient component, relative to the gradient's largest component). The `wake` runs of one
grid are taken together as one scan over τ.
"""
function table_mode(dirs)
    runs = Dict{String,Vector{String}}()
    for d in dirs
        m = TOML.parsefile(joinpath(d, "manifest.toml"))["mode"]
        push!(get!(runs, m, String[]), d)
    end
    rows = Vector{Vector{String}}()
    row(what, run, value, against, rel) = push!(rows, [what, basename(normpath(run)), value, against, rel])
    w45 = JSON.parsefile(joinpath(RECORDED, "wp-045-wake-optimization", "wake2d.json"))
    for d in get(runs, "grid", String[])
        g = JSON.parsefile(joinpath(d, "grid.json"))
        pts = filter(p -> p["kind"] == "grid", g["points"])
        taus, foci = range(w45["box_tau"]..., length = 7), range(w45["box_focus"]..., length = 7)
        rec = [w45["grid"]["J"][i][j] for p in pts for (i, τ) in enumerate(taus), (j, f) in enumerate(foci) if τ ≈ p["tau"] && f ≈ p["focus"]]
        length(rec) == length(pts) || error("table: the grid run's points are not WP-045's scan")
        Jg = [p["J"] for p in pts]
        row("WP-045's 7 × 7 scan, J at its $(length(pts)) points", d, "$(count(Jg .== rec)) bitwise equal", "wake2d.json grid", g3(maximum(reldiff.(Jg, rec))))
        opt = [q["J"] for o in w45["optimizer"] for q in o["path"]]
        Jo = [p["J"] for p in g["points"] if p["kind"] != "grid"]
        row("WP-045's two BFGS paths, J at their $(length(Jo)) points", d, "$(count(in(opt), Jo)) bitwise equal", "wake2d.json optimizer",
            g3(maximum(j -> minimum(o -> reldiff(j, o), opt), Jo)))
    end
    rd = sort(get(runs, "readout", String[]); by = run_time)
    for d in filter(d -> run_commit(d) == run_commit(rd[1]), rd)          # the page's runs; the later ones are reruns (below)
        r = JSON.parsefile(joinpath(d, "readout.json"))
        i = argmin(abs.(r["t"] .- BOX_TIME))
        row("J read at t = $(round(r["t"][i]; digits = 2)), WP-045's read-out, at its optimum", d, g6(r["J"][i]), "WP-045's J, 0.2586461504406337",
            g3(reldiff(r["J"][i], 0.2586461504406337)))
        k = argmax(r["J"])
        row("largest J over the read-out times $(round(first(r["t"]); digits = 1)) to $(round(last(r["t"]); digits = 1)), and its time", d,
            "$(g6(r["J"][k])) at t = $(round(r["t"][k]; digits = 1))", "J at t = 185.3", g3(reldiff(r["J"][k], r["J"][i])))
    end
    wakes = Dict{Tuple{Int,Int},Vector{Any}}()
    for d in get(runs, "wake", String[])
        w = JSON.parsefile(joinpath(d, "wake.json"))
        push!(get!(wakes, (w["ppl"], w["dy_cells"]), Any[]), (d, w))
    end
    for (_, ws) in sort(collect(wakes); by = first)
        sort!(ws; by = x -> run_time(x[1]))
        firsts = Dict{Float64,Any}()                                     # a τ that a later run repeats is a rerun (below), not another point
        for x in ws, p in x[2]["tau_scan"]
            haskey(firsts, p["tau"]) || (firsts[p["tau"]] = (x[1], p))
        end
        used = unique(first(v) for v in values(firsts))
        d = join(sort([basename(normpath(x[1])) for x in ws if x[1] in used]), ", ")
        w = ws[1][2]
        sc = sort([last(v) for v in values(firsts)]; by = p -> p["tau"])
        best = sc[argmax([p["J_slab"] for p in sc])]
        row("slab J over $(length(sc)) durations τ at λ₀/$(w["ppl"]), Δy = $(w["dy_cells"])Δx: the largest", d, "$(g6(best["J_slab"])) at τ = $(round(best["tau"]; digits = 3))",
            "WP-051's optimum τ = $(round(w["tau0"]; digits = 3))", g3(reldiff(best["tau"], w["tau0"])))
        at0 = filter(p -> p["tau"] == w["tau0"], sc)
        if (w["ppl"], w["dy_cells"]) == (32, 2) && !isempty(at0)
            c = JSON.parsefile(joinpath(RECORDED, "wp-051-converged-optimization", "convergence-tau8.22-focus118.0.json"))
            rec = only(r["slab"]["main"]["J"] for r in c["runs"] if (r["ppl"], r["dy_cells"]) == (32, 2))
            row("slab J at WP-051's optimum, λ₀/32 × λ₀/16", d, g6(at0[1]["J_slab"]), "WP-051's $(g6(rec)) at (8.2192, 118.0394)",
                g3(reldiff(at0[1]["J_slab"], rec)))
        end
    end
    w52 = JSON.parsefile(joinpath(RECORDED, "wp-052-fixed-energy-optimization", "witness2d.json"))
    J52 = w52["optimizer"][1]["J"]
    for d in get(runs, "frames-witness", String[])
        f = JSON.parsefile(joinpath(d, "frames.json"))
        row("witness gain at WP-052's optimum, the frames' run", d, g6(f["J"]), "WP-052's $(g6(J52))", g3(reldiff(f["J"], J52)))
    end
    for d in get(runs, "witness", String[])
        w = JSON.parsefile(joinpath(d, "witness.json"))
        p = only(q for q in w["fixed_energy"] if q["tau"] == 4.9356 && q["density"] == 0.072)
        row("witness gain at τ = 4.9356, n₀ = 0.072, centre 36.5", d, g6(p["J_at_36.5"]), "WP-052's $(g6(J52)) at its optimum", g3(reldiff(p["J_at_36.5"], J52)))
    end
    for d in first(sort(get(runs, "sensitivity", String[]); by = run_time), 1)   # a later run is a rerun (below)
        s = JSON.parsefile(joinpath(d, "sensitivity.json"))
        row("sensitivity: J of the rebuilt case against the case's own J", d, g6(s["J0"]), g6(s["J_case"]), g3(reldiff(s["J0"], s["J_case"])))
        gmax = maximum(abs, s["grad_z"])
        for (i, name) in enumerate(s["names"])
            fd = Dict(x["h"] => x["fd"] for x in s["fd"] if x["name"] == name)
            (haskey(fd, 0.01) && haskey(fd, 0.001)) || continue
            ad = s["grad_z"][i]
            e1, e2 = abs(fd[0.01] - ad), abs(fd[0.001] - ad)
            row("sensitivity ∂J/∂z, $name: ForwardDiff against central differences at h = 10⁻³ (error ratio from h = 10⁻²)", d, g3(ad),
                "$(g3(fd[0.001])) ($(e2 == 0 ? "∞" : g3(e1 / e2)))", g3(abs(fd[0.001] - ad) / gmax))
        end
    end
    cpu = get(runs, "backend-cpu", String[])
    gpu = get(runs, "backend-cuda", String[])
    if !isempty(cpu) && !isempty(gpu)
        C = Dict(backend_key(r) => r for r in JSON.parsefile(joinpath(cpu[1], "backend-cpu.json"))["runs"] if haskey(r, "J"))
        G = JSON.parsefile(joinpath(gpu[1], "backend-cuda.json"))
        for r in G["runs"]
            haskey(r, "J") && haskey(C, backend_key(r)) || continue
            c = C[backend_key(r)]
            dg = r["kind"] == "gradient" ? maximum(abs.(r["grad"] .- c["grad"])) / maximum(abs, c["grad"]) : nothing
            row("WP-045's J at λ₀/$(r["ppl"]), Δy = $(r["dy_cells"])Δx, $(r["type"]), $(r["kind"]), $(r["mode"]): GPU against CPU" *
                (dg === nothing ? "" : " (gradient: $(g3(dg)))"), gpu[1], "$(g6(r["J"])), $(g3(c["seconds"] / r["seconds"]))× faster",
                g6(c["J"]), g3(reldiff(r["J"], c["J"])))
        end
    end
    # reruns: a run of a mode against the earliest run of that mode (and grid) at another commit or on another CPU,
    # then runs at one commit on one CPU against each other by thread count; on the results both hold
    function compare(d0, d, m)
        file = only(filter(f -> endswith(f, ".json"), readdir(d)))
        a, b = JSON.parsefile(joinpath(d0, file)), JSON.parsefile(joinpath(d, file))
        if m == "wake"                                                   # the durations both runs hold
            a, b = (Dict("tau_scan" => [p for p in x["tau_scan"] if any(q -> q["tau"] == p["tau"], y["tau_scan"])]) for (x, y) in ((a, b), (b, a)))
        elseif startswith(m, "backend")                                  # the cases both runs hold, by what they are
            A, B = (Dict(backend_key(r) => r for r in x["runs"]) for x in (a, b))
            ks = sort(collect(intersect(keys(A), keys(B))); by = string)
            a, b = [A[k] for k in ks], [B[k] for k in ks]
        end
        return rerun_difference(a, b)
    end
    grid_of(m, d) = m == "wake" ? (w = JSON.parsefile(joinpath(d, "wake.json")); (w["ppl"], w["dy_cells"])) : nothing
    where_(d) = "$(run_commit(d)[1:7]) on an $(run_cpu(d))"
    for (m, ds) in sort(collect(runs); by = first), grid in unique(grid_of(m, d) for d in ds)
        sel = sort(filter(d -> grid_of(m, d) == grid, ds); by = run_time)
        for d in sel[2:end]
            (run_commit(d), run_cpu(d)) == (run_commit(sel[1]), run_cpu(sel[1])) && continue
            m == "wake" || run_parameters(d) == run_parameters(sel[1]) || continue   # wake: the durations both hold (compare)
            same, n, rel = compare(sel[1], d, m)
            row("rerun of $m at $(where_(d)), against $(where_(sel[1])): results with the same bits", d, "$same of $n", basename(normpath(sel[1])), g3(rel))
        end
        for g in unique((run_commit(d), run_cpu(d)) for d in sel)
            at = sort(filter(d -> (run_commit(d), run_cpu(d)) == g, sel); by = run_threads)
            for d in at[2:end]
                run_threads(d) == run_threads(at[1]) && continue
                run_parameters(d) == run_parameters(at[1]) || continue
                same, n, rel = compare(at[1], d, m)
                row("$m at $(where_(d)), $(run_threads(d)) threads against $(run_threads(at[1])): results with the same bits", d, "$same of $n",
                    basename(normpath(at[1])), g3(rel))
            end
        end
    end
    io = IOBuffer()
    println(io, "| Check | Run | Value | Against | Relative difference |")
    println(io, "|---|---|---|---|---|")
    foreach(r -> println(io, "| ", join(r, " | "), " |"), rows)
    print(String(take!(io)))
    return rows
end

function main(args)
    mode = args[1]
    if mode == "wake"
        taus = parse.(Float64, split(args[5], ","))
        focuses = length(args) >= 6 ? parse.(Float64, split(args[6], ",")) : Float64[]
        wake_mode(parse(Int, args[2]), parse(Int, args[3]), args[4], taus, focuses)
    elseif mode == "witness"
        witness_mode(args[2])
    elseif mode == "sensitivity"
        sensitivity_mode(args[2])
    elseif mode == "backend"
        backend_mode(args[2], args[3])
    elseif mode == "frames"
        frames_mode(args[2], args[3])
    elseif mode == "readout"
        readout_mode(args[2])
    elseif mode == "grid"
        grid_mode(args[2])
    elseif mode == "scan"
        scan_mode(args[2], parse.(Float64, split(args[3], ",")))
    elseif mode == "table"
        table_mode(args[2:end])
    else
        error("mode $mode: wake, witness, sensitivity, backend, frames, readout, grid, scan or table")
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
