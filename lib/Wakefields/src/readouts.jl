# The read-outs of a ParticleMesh run of an LWFA case that is also run in Smilei and PIConGPU
# (scripts/lwfa/lwfa.jl and ionization.jl, WP-081, WP-082): the numbers every part derives from
# the case, the lineouts, spectra and electron measures of a state, in the format of the codes'
# common summary. They lived in scripts/lwfa; the other codes' decks and readers stay there.

"""
    crosscode_layout(case) -> NamedTuple

The numbers every part of a 2D cross-code case run in ParticleMesh, Smilei and PIConGPU derives
from it (scripts/lwfa/lwfa.jl): cell sizes and counts, the antenna's columns `na` and plane `xa`,
Δt, the steps and the output stride `every`, the axis `yc` and its node row `jaxis`.
"""
function crosscode_layout(case)
    t = case.time
    (; h, cells, antenna) = crosscode_grid(case)
    dx, dy = h
    nx, ny = cells
    na = antenna
    dt = Float64(t.courant) / sqrt(1 / dx^2 + 1 / dy^2)
    steps, every = Int(t.steps), Int(t.fields_every)
    iseven(ny) || error("the axis must be a node row: an even number of transverse cells, got $ny")
    return (; dx, dy, nx, ny, na, xa = na * dx, dt, steps, every, yc = ny * dy / 2, jaxis = ny ÷ 2)
end

"The output steps: every `fields_every` steps from 0."
output_steps(case) = (d = crosscode_layout(case); collect(0:d.every:d.steps))

"Columns at the front of ParticleMesh's window that hold no plasma: its load ends on the injection column, n₁ − 3 for quadratic shapes and no filter (`window_injection_column`; T-701 reads it from a state)."
const PM_FRONT_FREE = 3

"The lattice cell m of the first cell of the case's window in ParticleMesh after step k: its shifts, `max(0, floor((k·Δt − start)/Δx))`."
pm_window_back(case, k) = (d = crosscode_layout(case); max(0, floor(Int, (k * d.dt - Float64(case.window.start)) / d.dx)))

"A running max of |v| over ±h points: the envelope of a carrier with h about half a wavelength."
running_envelope(v, h) = [maximum(abs, @view v[max(1, i - h):min(end, i + h)]) for i in eachindex(v)]

"The envelope's half width in points: half a laser wavelength, π/Δx (16 at λ₀/32, 24 at λ₀/48)."
envelope_halfwidth(case) = round(Int, π / crosscode_layout(case).dx)

"The edges of the case's kinetic-energy bins, `diagnostics.spectrum_ekin = [lo, hi, bins]`."
spectrum_edges(case) = (s = case.diagnostics.spectrum_ekin; collect(range(Float64(s[1]), Float64(s[2]); length = Int(s[3]) + 1)))

"""
    pm_spectrum(s, edges; columns = nothing) -> (; hist, ekin_max, alive)

The kinetic-energy histogram of the alive electrons, weighted by the particle weights, and the
largest kinetic energy among the electrons of positive weight. The density enters through the
weights (A3), so the loader fills the window's vacuum and the foot of the ramp with particles of
zero weight; the laser makes them quiver, and they are no electrons (#362). `alive` counts the
slots, those included. With `columns = (lo, hi)` only the particles of the window's cell columns
lo ≤ i < hi enter the histogram and the maximum.
"""
function pm_spectrum(s, edges; columns = nothing)
    alive = Array(s.status) .== ALIVE
    keep = columns === nothing ? alive : alive .& (columns[1] .<= Array(s.cell[1]) .< columns[2])
    u1, u2, u3, w = Array(s.u[1])[keep], Array(s.u[2])[keep], Array(s.u[3])[keep], Array(s.w)[keep]
    ek = @. sqrt(1 + u1^2 + u2^2 + u3^2) - 1
    h = zeros(length(edges) - 1)
    for (e, wi) in zip(ek, w)
        b = searchsortedlast(edges, e)
        1 <= b < length(edges) && (h[b] += wi)
    end
    return (; hist = h, ekin_max = maximum(ek[w .> 0]; init = 0.0), alive = count(alive))
end

"""
    pm_output(st, case, k, ρbuf, keep_map; region = nothing) -> Dict

One output of a ParticleMesh state of a cross-code case at step k: the axis lineouts with their
lattice offsets, the box's max |E_y| and its envelope, and with a plasma the charge density on the
axis, the spectra and, if `keep_map`, the map. `region = (lo, hi)` are the lattice cells whose
electrons the spectrum, `ekin_max` and `alive` take (the cells every code holds, scripts/lwfa's
`spectrum_region`); without it they take the whole window and the output has no `spectrum` and
no `spectrum_region`. `ρbuf` is a field of the grid that the charge density is deposited into.
"""
function pm_output(st, case, k, ρbuf, keep_map; region = nothing)
    d = crosscode_layout(case)
    s = window_shifts(st, k)
    g, n = guards(st.grid), ncells(st.grid)
    I, J = (g + 1):(g + n[1]), (g + 1):(g + n[2])
    Ex, Ey = Array(st.fields.Ex)[I, J], Array(st.fields.Ey)[I, J]
    m0 = s - d.na                         # node i ↔ m = i − 1 + m0; Ex index i ↔ m = i + m0 (x = (m − ½)Δx)
    ja = d.jaxis + 1                      # node row of the axis, y = (ja − 1)·Δy = y_c
    out = Dict{String,Any}("step" => k, "t" => k * d.dt, "shifts" => s,
                           "Ex_axis" => Ex[:, ja], "Ex_m0" => 1 + m0,
                           "Ey_axis" => (Ey[:, ja - 1] .+ Ey[:, ja]) ./ 2, "Ey_m0" => m0,      # Ey at y = (j − ½)Δy: rows around the axis
                           "Ey_absmax" => maximum(abs, Ey))
    out["Ey_envelope"] = running_envelope(out["Ey_axis"], envelope_halfwidth(case))
    if !isempty(st.species)
        window_charge!(ρbuf, st)
        ρ = Array(ρbuf)[I, J]
        out["rho_axis"], out["rho_m0"] = ρ[:, ja], m0
        edges = spectrum_edges(case)
        whole = pm_spectrum(st.species[1], edges)
        if region === nothing
            out["ekin_max"], out["alive"] = whole.ekin_max, whole.alive
        else
            lo, hi = region
            sp = pm_spectrum(st.species[1], edges; columns = (lo - m0 + 1, hi - m0 + 1))    # cell column i ↔ lattice cell m = i − 1 + m0
            out["spectrum"], out["spectrum_region"], out["ekin_max"], out["alive"] = sp.hist, [lo, hi], sp.ekin_max, sp.alive
        end
        out["spectrum_window"] = whole.hist
        keep_map && (out["map"] = (rho = ρ, Ey = Ey, m0 = m0))
    end
    return out
end

# --- ionization cases ----------------------------------------------------------------------------

"""
    ionization_layout(case) -> NamedTuple

The numbers every part of an ionization case (scripts/lwfa/ionization.jl, 2D or 3D) derives from it: cell sizes and counts (`nz` and `dz` at
N = 3), the antenna plane `xa`, Δt, the outputs every `every` steps from 0, `every` the nearest
whole number to ceil(t_end/Δt)/outputs, the steps `every·outputs` (the last output, the read-out),
the axis and the dopant's rows.
"""
function ionization_layout(case)
    case.codes !== nothing && get(case.grid, :origin, "box") == "box" && case.dopant !== nothing ||
        error("not an ionization case of the three codes: $(case.name)")
    t = case.time
    (; h, cells, antenna) = crosscode_grid(case)
    N = length(cells)
    dx, dy = h[1], h[2]
    dz = N == 3 ? h[3] : dy
    dt = Float64(t.courant) / sqrt(sum(1 ./ h .^ 2))
    # outputs every `every` steps from 0, the last one the run's end: Smilei's time selections are periodic
    nout = Int(t.outputs)
    every = round(Int, ceil(Int, Float64(t.t_end) / dt) / nout)
    steps = every * nout
    outs = collect(0:every:steps)
    all(iseven, cells[2:end]) || error("the axis must be a node row: an even number of transverse cells, got $cells")
    na = antenna
    D = case.dopant
    return (; N, h, dx, dy, dz, nx = cells[1], ny = cells[2], nz = N == 3 ? cells[3] : 1, cells = Tuple(cells), na, xa = na * dx,
            dt, steps, every, outputs = outs, yc = cells[2] * dy / 2, zc = N == 3 ? cells[3] * dz / 2 : 0.0, jaxis = cells[2] ÷ 2,
            kaxis = N == 3 ? cells[3] ÷ 2 : 0, rows = Int(D.half_rows) * dy, rows_z = N == 3 ? Int(D.half_rows) * dz : 0.0)
end

"The kinetic-energy histogram of weights `w` at energies `g` over the case's edges, as plain numbers."
function ekin_histogram(g, w, edges)
    hist = zeros(length(edges) - 1)
    for (gi, wi) in zip(g, w)
        b = searchsortedlast(edges, gi)
        1 <= b < length(edges) && (hist[b] += wi)
    end
    return hist
end

"""
    electron_measures(x, u, w, case, area) -> Dict

The measures of one electron population, from plain arrays: window x (c/ω₀), momenta u = γv (a
tuple of arrays), weights (n_c per particle), and the cell area (volume at N = 3): the weight,
WP-064's objective Σ w(γ − 1)S(x) (`born_energy`, `fade`), WP-065's Σ w(γ − 1)S(x)R(u_x)
(`rise`), the weight above `u_fast`, the largest u_x, and the spectrum ahead of fade[1].
"""
function electron_measures(x, u, w, case, area)
    D = case.objective
    fade, rise = Float64.(D.fade), Float64.(D.rise)
    g = sqrt.(1 .+ sum(a -> a .^ 2, u)) .- 1
    S = smooth_rise.(x, fade[1], fade[2])
    R = smooth_rise.(u[1], rise[1], rise[2])
    ahead = x .>= fade[1]
    return Dict{String,Any}("weight" => area * sum(w; init = 0.0), "J_born" => area * sum(w .* g .* S; init = 0.0),
                            "J_trapped" => area * sum(w .* g .* S .* R; init = 0.0),
                            "fast_weight" => area * sum(w[u[1] .> Float64(D.u_fast)]; init = 0.0),
                            "ux_max" => isempty(u[1]) ? 0.0 : maximum(u[1]),
                            "spectrum" => area .* ekin_histogram(g[ahead], w[ahead], spectrum_edges(case)))
end

"The alive particles of non-zero weight of a species as plain arrays: window x, momenta, weights."
function pm_particles(s, h1)
    f(a) = Float64.(Array(a))
    alive = (Array(s.status) .== ALIVE) .& (f(s.w) .> 0)
    x = (Array(s.cell[1])[alive] .- 1 .+ f(s.offset[1])[alive]) .* h1
    return x, map(a -> f(a)[alive], s.u), f(s.w)[alive]
end

"""
    pm_ion_output(st, case, k) -> Dict

One output of a ParticleMesh run of an ionization case at step k: the window's shifts, E_x and
E_y on the axis (E_y averaged over the two rows around it, and at N = 3 over the four columns),
the largest |E_y|; with a plasma the electron measures of the plasma's and of the born
electrons (`electron_measures`), the dopant's weight in each charge state, and the born
electrons themselves (window x, u_x, weight) at the last output.
"""
function pm_ion_output(st, case, k)
    d = ionization_layout(case)
    s = window_shifts(st, k)
    g, n = guards(st.grid), ncells(st.grid)
    I = (g + 1):(g + n[1])
    J = (g + 1):(g + n[2])
    ja = d.jaxis + 1
    if d.N == 2
        Ex, Ey = Array(st.fields.Ex)[I, J], Array(st.fields.Ey)[I, J]
        ex, ey = Ex[:, ja], (Ey[:, ja - 1] .+ Ey[:, ja]) ./ 2
    else
        K = (g + 1):(g + n[3])
        ka = d.kaxis + 1
        Ex, Ey = Array(st.fields.Ex)[I, J, K], Array(st.fields.Ey)[I, J, K]
        ex, ey = Ex[:, ja, ka], (Ey[:, ja - 1, ka] .+ Ey[:, ja, ka]) ./ 2         # E_y is dual along y, primal along z
    end
    out = Dict{String,Any}("step" => k, "t" => k * d.dt, "shifts" => s, "m0" => s,       # node i ↔ m = i − 1 + m0; E_x index i ↔ m = i − 1 + Ex_m0 at x = (m − ½)Δx
                           "Ex_axis" => ex, "Ex_m0" => s + 1, "Ey_axis" => ey, "Ey_absmax" => maximum(abs, Ey))
    out["Ey_envelope"] = running_envelope(ey, round(Int, π / d.dx))
    isempty(st.species) && return out
    area = prod(d.h)
    x, u, w = pm_particles(st.species[1], d.dx)
    out["plasma"] = electron_measures(x, u, w, case, area)
    if ionization_frame(st) !== nothing
        e = ionization_electrons(st)
        x, u, w = pm_particles(e, d.dx)
        out["born"] = electron_measures(x, u, w, case, area)
        a = ionization_state(st)
        b = a.bound
        wa = a.w .* a.alive
        L = length(b)
        pops = [sum(wa .* b[j]) for j in 1:L]
        push!(pops, sum(wa) - sum(pops))
        out["charge_states"] = area .* pops                     # N⁵⁺, N⁶⁺, N⁷⁺ (n_c·(c/ω₀)^N)
        out["charge_state_names"] = [Int(case.dopant.charge) + j - 1 for j in 1:(L + 1)]
        out["lost"] = ionization_lost(st)
        k == d.steps && (out["born_particles"] = Dict("x" => x, "ux" => u[1], "w" => w))
    end
    return out
end
