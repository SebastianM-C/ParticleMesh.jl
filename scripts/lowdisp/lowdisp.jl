# Low-dispersion field solvers in Smilei on the ionization-injection case (WP-095).
#
# WP-065's 2D case (scripts/optim/born2d_case.jl and trapped2d_case.jl at a₀ = 1.9) in Smilei v5.1
# with its Yee, M4 and Lehe Maxwell solvers at λ₀/16 to λ₀/96, in vacuum and in plasma, and the
# dispersion relations of the three stencils. The report is reports/wp-095-field-solver-dispersion.md.
#
#   julia +1.13 --project=scripts scripts/lowdisp/lowdisp.jl namelist <dir> [--ppl 32] [--ny 2]
#           [--solver Yee|M4|Lehe] [--dt yee|magic|<Δt/Δx>] [--vacuum] [--a0scale 1.0]
#           [--ionppc 16x16] [--seed 0] [--tend <t>]     namelist.py, meta.json and run.sh in <dir>
#   julia ... lowdisp.jl collect <runs> <gridppc> <out.json>   every run's numbers, recomputed from its
#           outputs (<runs>/lowdisp-*), ParticleMesh's grid campaign (<gridppc>/{plain,cg}, the
#           unpacked results tarballs of runs/gridppc-gpu) and the dispersion theory, into one JSON
#   julia ... lowdisp.jl table <results.json>          the report's tables
#   julia ... lowdisp.jl pack <run> <dir>               a run directory as the run branches hold it
#   julia ... scripts/lowdisp/figures.jl <results.json> <dir>   the report's figures (CairoMakie)
#   julia ... lowdisp.jl stability                      Δt/Δx at which each stencil's interior turns
#           unstable on the case's cells
#
# Namelist. `namelist` is the generator the runs of runs/lowdisp-smilei-1 were made with, and it
# writes their namelist.py byte for byte (the session that merged it checked all 44). Units are
# Smilei's, normalized with ω₀ (A1). Box and plasma as ParticleMesh's case, box back at x = 0 at
# t = 0. The laser follows scripts/lwfa/lwfa.jl's `smilei_laser` (ghost-node offset, carrier phase
# with the Gouy phase, the narrower waist for the Silver–Müller response); its amplitude is set by
# the vacuum energy calibration (`a0scale`, below), not by the analytic launch factor. Kept apart
# from ParticleMesh on purpose, the same for every solver: Smilei's envelope is timed along the
# curved wavefront (ParticleMesh's grid campaign times it on the axis, which WP-081 found to give
# 0.44 of J_born), the ionization is Monte Carlo ADK with the ionization current, and the
# transverse edges are Silver–Müller. Smilei's M4 and Lehe fall back to Yee's two-point difference
# on the first and last B columns along x (MF_Solver2D_M4.cpp, MF_Solver2D_Lehe.cpp).
#
# Calibration. Each solver and grid has a vacuum run; its plasma run scales a₀ by
# √(U_ref/U), U the E_y energy ½ΣE_y²ΔxΔy in the box at t = 100 and U_ref that of the λ₀/64 M4
# vacuum run (`calibration`), so that every plasma run launches the same energy.
#
# Measures (`summarize`). J as ParticleMesh's `trapped_energy`: Σ w (γ − 1) S(x; 12, 24) R(u_x; 3, 5)
# over born and plasma electrons, Smilei's weights (n·cell area/ppc, so already ParticleMesh's
# ΔxΔy·w), x counted from ParticleMesh's window back, which sits floor((t − 108)/Δx) cells from the
# box's start; S and R are the smoothstep 3s² − 2s³'s quintic sibling s³(10 − 15s + 6s²) over the
# two intervals. From the axis probe every 2.5/ω₀: the laser's centroid (the E_y²-weighted mean x)
# and the zeros of E_x (a 4-point running mean of it) behind the laser, in ParticleMesh's window
# coordinates. The vacuum velocity is the slope of the centroid over t ∈ [150, 290]; the wake's
# phase velocity the slope of the first-bucket zero (window x ∈ (20, 34)) over t ∈ [150, 300]; the
# bucket's back its zero interpolated to t = 297.
#
# Checks. Vacuum runs named lowdisp-vac-*-check (grids, time steps, cell shapes and boundaries
# outside the study's, made for its review) are kept apart from the study's vacuum set: each gets
# `stability_run`'s growth measures, the interior limits of its stencil and of Yee's on its cells,
# and, when its field energy did not grow, the vacuum measures against the λ₀/64 M4 reference
# (`check_run`). `lehe_onset` brackets, per grid, the Δt/Δx at which Lehe with Silver–Müller edges
# starts to diverge.
#
# Dispersion. `rhs` is the right side of sin²(ωΔt/2)/Δt² = F_x(k)A_x(k) + F_y(k)A_y(k), with F the
# solver's Faraday difference and A Yee's Ampère difference along each axis (Smilei's coefficients:
# Lehe from Lehe et al., PRSTAB 16, 021301 (2013); M4 from Lu et al., J. Comput. Phys. 413, 109388
# (2020), as in lib/ParticleMeshElectromagnetic/src/m4.jl). Leapfrog is stable when the right side
# times Δt²/4 stays in [0, 1] for every k (`stability`). The laser's on-axis group velocity is
# dω/dk at k = ω₀, k_y = 0 (`velocities`); `yee_error` gives it for other cell shapes and in 3D,
# where on the axis only the time step changes.

module LowDisp

using HDF5, JSON, Printf, Statistics

export CASE, derived, smilei_laser, namelist, pyrepr, coeffs, rhs, omega, stability, stability_limit, velocities,
       yee_error, m4_error, smooth_rise, objective, summarize, calibration, collect_results, tables, pack, check_run, lehe_onset

const CASE = (waist = 10.0, delay = 54.0, focus = 80.0, vacuum = 64.0, ramp = 40.0, start = 108.0, a0 = 1.9, duration = 6.0,
              density = 0.072, length_wavelengths = 14, rows = 128, ppc = (2, 2), t_end = 300.0, dopant_fraction = 0.01,
              section = (108.0, 132.0, 4.0), half_rows = 18, wavelength = 0.8e-6, antenna_x = 12 * 2 * π / 32)
const GHOST = 2
const SOLVERS = ("Yee", "M4", "Lehe")

# ---------------------------------------------------------------------------------------------
# Namelists

"""
    pyrepr(x) -> String

`x` as Python's `repr` prints it (the namelists were written by Python): the shortest digits that
round-trip, fixed-point with at least one decimal for 10⁻⁴ ≤ |x| < 10¹⁶, otherwise `d.ddde±XX`.
"""
function pyrepr(x::Float64)
    isfinite(x) || error("pyrepr: $x")
    x == 0 && return signbit(x) ? "-0.0" : "0.0"
    s = string(abs(x))                       # Julia's shortest round-trip digits
    if occursin('e', s)                      # d.ddde±X: one digit before the point
        m, e = split(s, 'e')
        digits, exp10 = replace(m, "." => ""), parse(Int, e)
    else
        ip, fp = split(s, '.')
        if ip != "0"
            digits, exp10 = ip * fp, length(ip) - 1
        else
            z = length(fp) - length(lstrip(fp, '0'))
            digits, exp10 = fp[z+1:end], -(z + 1)
        end
    end
    digits = rstrip(digits, '0')
    sign = x < 0 ? "-" : ""
    if -4 <= exp10 < 16
        n = exp10 + 1                        # digits before the point
        body = n <= 0 ? "0." * "0"^(-n) * digits :
               length(digits) <= n ? digits * "0"^(n - length(digits)) * ".0" : digits[1:n] * "." * digits[n+1:end]
        return sign * body
    end
    mant = length(digits) == 1 ? digits : digits[1:1] * "." * digits[2:end]
    return sign * mant * "e" * (exp10 < 0 ? "-" : "+") * lpad(string(abs(exp10)), 2, '0')
end
pyrepr(x::Integer) = string(x)

"The grid, time step and step count of a run: `ppl` cells per λ₀ along x, `ny` times the base rows (Δy = π/4/ny)."
function derived(ppl::Integer, ny::Integer, dtmode::AbstractString)
    dx = 2 * π / ppl
    dy = π / 4 / ny
    nx, nyc = CASE.length_wavelengths * ppl, CASE.rows * ny
    dt_yee = 0.95 / sqrt(1 / dx^2 + 1 / dy^2)
    dt = dtmode == "yee" ? dt_yee : dtmode == "magic" ? dx : parse(Float64, dtmode) * dx
    nsteps = ceil(Int, CASE.t_end / dt)
    return (; dx, dy, nx, ny = nyc, dt, dt_yee, nsteps, yc = nyc * dy / 2)
end

"""
    smilei_laser(d, a0scale) -> NamedTuple

As scripts/lwfa/lwfa.jl's `smilei_laser`, with the case's antenna plane x_a = 12Δx at λ₀/32 (box
coordinates): the axis peak crosses x = 0 at delay − x_a, and the focus is 80 from x = 0.
"""
function smilei_laser(d, a0scale)
    back = GHOST * d.dx
    focus = CASE.focus + back
    w0 = CASE.waist
    waist = sqrt(w0^2 - 1)
    zR = waist^2 / 2
    c0 = π / 2 - atan(focus / zR) / 2
    delay = CASE.delay - CASE.antenna_x
    center = c0 + 2 * π * ceil((delay - c0) / (2 * π))
    return (; a0 = CASE.a0 * a0scale * w0 / waist, waist, focus, center, duration = 2 * center,
            fwhm = 2 * CASE.duration * sqrt(log(2)), phase_offset = center - (delay - back))
end

"""
    namelist(ppl, ny, solver, dtmode; vacuum = false, a0scale = 1.0, ionppc = (16, 16), seed = 0,
             probe_every_t = 2.5, t_end = nothing) -> (text, meta)

The Smilei v5.1 namelist of the case and the run's `meta.json` contents (the module header).
"""
function namelist(ppl::Integer, ny::Integer, solver::AbstractString, dtmode::AbstractString; vacuum::Bool = false,
                  a0scale::Float64 = 1.0, ionppc = (16, 16), seed::Integer = 0, probe_every_t = 2.5, t_end = nothing)
    solver in SOLVERS || throw(ArgumentError("solver $solver is not one of $SOLVERS"))
    d = derived(ppl, ny, dtmode)
    t_end === nothing || (d = merge(d, (; nsteps = ceil(Int, t_end / d.dt))))
    las = smilei_laser(d, a0scale)
    n = d.nsteps
    pe = max(1, round(Int, probe_every_t / d.dt))
    cal = round(Int, 100.0 / d.dt)
    x0, x1, xr = CASE.section
    yc = d.yc
    rows = CASE.half_rows * ny * d.dy
    r = pyrepr
    ionstr = "(" * join(ionppc, ", ") * ")"
    s = """# Smilei namelist generated by gen.py: ppl=$ppl ny=$ny solver=$solver dt=$dtmode vacuum=$(vacuum ? "True" : "False")
# a0scale=$(r(a0scale)) ionppc=$ionstr seed=$seed. Units: omega_0 reference (A1).
import math
import numpy as np

Main(
    geometry = "2Dcartesian",
    interpolation_order = 2,
    maxwell_solver = "$solver",
    cell_length = [$(r(d.dx)), $(r(d.dy))],
    number_of_cells = [$(d.nx), $(d.ny)],
    timestep = $(r(d.dt)),
    simulation_time = $(r((n + 0.5) * d.dt)),
    number_of_patches = [32, 4],
    EM_boundary_conditions = [["silver-muller"], ["silver-muller"]],
    solve_poisson = False,
    reference_angular_frequency_SI = $(r(2 * π * 299792458.0 / CASE.wavelength)),
    random_seed = $seed,
    print_every = 500,
)

MovingWindow(time_start = $(r(CASE.start)), velocity_x = 1.0)

LaserGaussian2D(
    box_side = "xmin",
    a0 = $(r(las.a0)),
    omega = 1.0,
    focus = [$(r(las.focus)), $(r(yc))],
    waist = $(r(las.waist)),
    polarization_phi = 0.0,
    time_envelope = tgaussian(start = 0.0, duration = $(r(las.duration)), fwhm = $(r(las.fwhm)), center = $(r(las.center))),
    phase_offset = $(r(las.phase_offset)),
)

DiagScalar(every = $pe, precision = 12)

DiagProbe(
    every = $pe,
    origin = [0.0, $(r(yc))],
    corners = [[$(r(d.nx * d.dx)), $(r(yc))]],
    number = [$(4 * d.nx)],
    fields = ["Ex", "Ey", "Bz", "Rho"],
)

DiagFields(every = [$cal, $cal, 1], fields = ["Ex", "Ey", "Bz_m"], datatype = "double")
"""
    if !vacuum
        ix, iy = ionppc
        s *= """

def plasma_density(x, y):
    s = np.clip((x - $(r(CASE.vacuum))) / $(r(CASE.ramp)), 0.0, 1.0)
    return $(r(CASE.density)) * np.sin(0.5 * math.pi * s)**2

def rise(s):
    return np.sin(0.5 * math.pi * np.clip(s / $(r(xr)), 0.0, 1.0))**2

def dopant_density(x, y):
    sec = rise(x - $(r(x0))) * (1.0 - rise(x - $(r(x1))))
    return $(r(CASE.dopant_fraction * CASE.density)) * plasma_density(x, y) / $(r(CASE.density)) * sec * (np.abs(y - $(r(yc))) < $(r(rows)))

Species(
    name = "electron",
    position_initialization = "regular",
    regular_number = [2, 2],
    momentum_initialization = "cold",
    particles_per_cell = 4,
    mass = 1.0, charge = -1.0,
    number_density = plasma_density,
    boundary_conditions = [["remove", "remove"], ["remove", "remove"]],
)

Species(
    name = "born",
    position_initialization = "regular",
    momentum_initialization = "cold",
    particles_per_cell = 0,
    mass = 1.0, charge = -1.0,
    number_density = 0.0,
    boundary_conditions = [["remove", "remove"], ["remove", "remove"]],
)

Species(
    name = "nitrogen",
    position_initialization = "regular",
    regular_number = [$ix, $iy],
    momentum_initialization = "cold",
    particles_per_cell = $(ix * iy),
    atomic_number = 7,
    charge = 5.0,
    mass = $(r(14 * 1836.15267343)),
    number_density = dopant_density,
    time_frozen = 1.0e9,
    ionization_model = "tunnel",
    ionization_electrons = "born",
    boundary_conditions = [["remove", "remove"], ["remove", "remove"]],
)

DiagTrackParticles(species = "born", every = [$n, $n, 1], attributes = ["x", "y", "px", "py", "pz", "w"])

def fast(particles):
    return particles.px > 1.5

DiagTrackParticles(species = "electron", every = [$n, $n, 1], filter = fast, attributes = ["x", "y", "px", "py", "pz", "w"])

DiagParticleBinning(deposited_quantity = "weight", every = [$n, $n, 1], species = ["born"],
                    axes = [["moving_x", 0.0, $(r(d.nx * d.dx)), $(d.nx ÷ 4)]])
"""
    end
    meta = Dict{String,Any}("ppl" => ppl, "nyfac" => ny, "solver" => solver, "dtmode" => dtmode, "vacuum" => vacuum,
                            "a0scale" => a0scale, "ionppc" => collect(ionppc), "seed" => seed, "probe_every" => pe,
                            "cal_step" => cal, "laser" => Dict(string(k) => v for (k, v) in pairs(las)))
    for (k, v) in pairs(d)
        meta[string(k)] = v
    end
    return s, meta
end

"The command a CPU-box `smilei` step or a local run starts in the run directory: Smilei on `threads` OpenMP threads."
run_script(threads = 4) = """
#!/usr/bin/env bash
# Smilei on $threads OpenMP threads; the end and the wall time go to container.txt.
set -u
cd "\$(dirname "\$0")"
start=\$(date +%s)
OMP_NUM_THREADS=\${THREADS:-$threads} \${SMILEI:-smilei} namelist.py > smilei.log 2>&1
st=\$?
echo "# end: exit \$st, \$(( \$(date +%s) - start )) s" > container.txt
exit \$st
"""

# ---------------------------------------------------------------------------------------------
# Dispersion of Smilei's 2D stencils

"""
    coeffs(solver, dx, dy, dt) -> (; ax, bxy, dlx, ay, byx, dly)

The Faraday coefficients of Smilei's 2D `solver` (MF_Solver2D_<solver>.cpp in v5.1): the x
difference is ax·D⁺ + bxy·(D⁺ on the rows y ± 1) + dlx·(F[i+1] − F[i−2]), the y difference likewise.
"""
function coeffs(solver::AbstractString, dx, dy, dt)
    rx, ry = dt / dx, dt / dy
    if solver == "Yee"
        return (; ax = 1.0, bxy = 0.0, dlx = 0.0, ay = 1.0, byx = 0.0, dly = 0.0)
    elseif solver == "Lehe"
        byx = 1 / 8
        bxy = (dx / dy)^2 / 8
        dlx = 0.25 * (1 - (sin(π * rx / 2) / rx)^2)
        return (; ax = 1 - 2 * bxy - 3 * dlx, bxy, dlx, ay = 1 - 2 * byx, byx, dly = 0.0)
    elseif solver == "M4"
        byx = rx^2 / 12
        bxy = ry^2 / 12
        dlx = byx - 1 / 12
        dly = bxy - 1 / 12
        return (; ax = 1 - 2 * bxy - 3 * dlx, bxy, dlx, ay = 1 - 2 * byx - 3 * dly, byx, dly)
    end
    throw(ArgumentError("solver $solver is not one of $SOLVERS"))
end

"The right side Fx·Ax + Fy·Ay of the relation sin²(ωΔt/2)/Δt² = Fx·Ax + Fy·Ay at (kx, ky)."
function rhs(solver::AbstractString, dx, dy, dt, kx, ky)
    c = coeffs(solver, dx, dy, dt)
    sx, sy = sin(kx * dx / 2), sin(ky * dy / 2)
    Fx = (2 / dx) * ((c.ax + 2 * c.bxy * cos(ky * dy)) * sx + c.dlx * sin(3 * kx * dx / 2))
    Fy = (2 / dy) * ((c.ay + 2 * c.byx * cos(kx * dx)) * sy + c.dly * sin(3 * ky * dy / 2))
    return Fx * (2 / dx) * sx + Fy * (2 / dy) * sy
end

"The discrete ω(kx, ky) of the stencil (real where the step is stable for that k)."
omega(solver, dx, dy, dt, kx, ky = 0.0) = 2 / dt * asin(sqrt(clamp(rhs(solver, dx, dy, dt, kx, ky) * dt^2 / 4, 0.0, 1.0)))

"The largest rhs·Δt²/4 over the Brillouin zone on an `n × n` grid of k: leapfrog is stable when it is at most 1."
function stability(solver, dx, dy, dt; n = 400)
    m = -Inf
    for kx in range(0, π / dx; length = n), ky in range(0, π / dy; length = n)
        m = max(m, rhs(solver, dx, dy, dt, kx, ky) * dt^2 / 4)
    end
    return m
end

"""
The Δt/Δx (to `tol`) above which `stability` exceeds 1 on Δx × Δy cells, by bisection on [lo, hi];
`hi` itself when the stencil is still stable there (Lehe's, whose coefficients follow Δt).
"""
function stability_limit(solver, dx, dy; lo = 0.5, hi = 1.2, tol = 1e-5, n = 200)
    stability(solver, dx, dy, lo * dx; n) <= 1 || return lo
    stability(solver, dx, dy, hi * dx; n) <= 1 + 1e-12 && return hi
    while hi - lo > tol
        mid = (lo + hi) / 2
        stability(solver, dx, dy, mid * dx; n) <= 1 + 1e-12 ? (lo = mid) : (hi = mid)
    end
    return lo
end

"The laser's phase and group velocity along x (in c) at wavenumber `k` (ω₀/c by default), k_y = 0."
function velocities(solver, dx, dy, dt; k = 1.0, h = 1e-5)
    w = omega(solver, dx, dy, dt, k)
    vg = (omega(solver, dx, dy, dt, k + h) - omega(solver, dx, dy, dt, k - h)) / (2 * h)
    return (; vphi = w / k, vg)
end

"Yee's 1 − v_g of the laser on the axis at λ₀/`ppl`, Δy = Δz = `ratio`·Δx, Δt = `cfl` of the `ndim`-dimensional Courant limit; and Δt/Δx."
function yee_error(ppl, ratio, ndim = 2; cfl = 0.95)
    dx = 2 * π / ppl
    dy = ratio * dx
    dt = cfl / sqrt(1 / dx^2 + (ndim - 1) / dy^2)
    return (; err = 1 - velocities("Yee", dx, dy, dt).vg, dt_over_dx = dt / dx)
end

"M4's 1 − v_g of the laser on the axis in 2D at λ₀/`ppl`, Δy = `ratio`·Δx, Δt = `cfl` of Yee's limit."
function m4_error(ppl, ratio; cfl = 0.95)
    dx = 2 * π / ppl
    dy = ratio * dx
    return 1 - velocities("M4", dx, dy, cfl / sqrt(1 / dx^2 + 1 / dy^2)).vg
end

# ---------------------------------------------------------------------------------------------
# Measures of one run

"The quintic smoothstep from 0 at `lo` to 1 at `hi`."
function smooth_rise(x, lo, hi)
    s = clamp((x - lo) / (hi - lo), 0.0, 1.0)
    return s^3 * (10 - 15 * s + 6 * s^2)
end

"ParticleMesh's window back at time `t`: the window starts at t = 108 and moves by whole cells."
pm_back(t, dx) = max(0, floor((t - CASE.start) / dx)) * dx

"""
    objective(P, back; fade = (12, 24), rise = (3, 5)) -> Dict

The trapped-energy objective of the particles `P` (Dict of vectors x, px, py, pz, w) with x counted
from `back`: J = Σ c, c = w (γ − 1) S(x) R(u_x); the weight, the trapped weight Σ w S R, the mean
γ − 1 of the trapped electrons J/(Σ w S R), the largest u_x and the effective count (Σc)²/Σc².
"""
function objective(P, back; fade = (12.0, 24.0), rise = (3.0, 5.0))
    if P === nothing || isempty(P["w"])
        return Dict{String,Any}("J" => 0.0, "weight" => 0.0, "n" => 0, "weight_trapped" => 0.0, "n_trapped" => 0,
                                "mean_energy" => 0.0, "ux_max" => 0.0, "neff" => 0.0)
    end
    xw = P["x"] .- back
    g = sqrt.(1 .+ P["px"] .^ 2 .+ P["py"] .^ 2 .+ P["pz"] .^ 2)
    sel = smooth_rise.(xw, fade...) .* smooth_rise.(P["px"], rise...)
    c = P["w"] .* (g .- 1) .* sel
    J = sum(c)
    wt = sum(P["w"] .* sel)
    return Dict{String,Any}("J" => J, "weight" => sum(P["w"]), "n" => length(P["w"]), "weight_trapped" => wt,
                            "n_trapped" => count(>(0), c), "mean_energy" => J > 0 ? J / wt : 0.0,
                            "ux_max" => maximum(P["px"]), "neff" => J > 0 ? J^2 / sum(abs2, c) : 0.0)
end

"The tracked particles of `species` at the last dump of a TrackParticlesDisordered file, and that step."
function tracks(path, species)
    isfile(path) || return nothing, nothing
    h5open(path) do f
        k = sort(keys(f["data"]))[end]
        g = f["data"][k]["particles"][species]
        P = Dict("x" => read(g["position"]["x"]), "y" => read(g["position"]["y"]), "px" => read(g["momentum"]["x"]),
                 "py" => read(g["momentum"]["y"]), "pz" => read(g["momentum"]["z"]), "w" => read(g["weight"]))
        return Dict(k => Float64.(v) for (k, v) in P), parse(Int, k)
    end
end

"x where `f` changes sign between neighbouring samples, linearly interpolated."
function crossings(x, f)
    z = Float64[]
    for i in 1:length(f)-1
        f[i] * f[i+1] < 0 && push!(z, x[i] - f[i] * (x[i+1] - x[i]) / (f[i+1] - f[i]))
    end
    return z
end

"numpy's convolve(a, ones(4)/4, mode = \"same\"): mean of a[i−2:i+1], zero beyond the ends."
running4(a) = [sum(a[j] for j in max(1, i - 2):min(length(a), i + 1); init = 0.0) / 4 for i in eachindex(a)]

"""
    probe_series(file, meta) -> Vector{Dict}

The axis probe over time: t, the window's shift, ParticleMesh's window back, the laser's centroid
(lab x) and the E_x zeros behind the laser (ParticleMesh's window x, at most six, front first).
"""
function probe_series(file, meta)
    dt, dx = meta["dt"], meta["dx"]
    out = Dict{String,Any}[]
    h5open(file) do f
        pos = Float64.(read(f["positions"])[1, :])
        for k in sort(filter(k -> all(isdigit, k), keys(f)))
            d = Float64.(read(f[k]))                     # (points, fields): Ex, Ey, Bz, Rho
            xm = Float64(read_attribute(f[k], "x_moved"))
            step = parse(Int, k)
            t = step * dt
            Ex, Ey = d[:, 1], d[:, 2]
            I = Ey .^ 2
            tot = sum(I)
            tot > 0 || continue
            xc = sum(pos .* I) / tot
            back = pm_back(t, dx)
            xl = pos .+ xm .- back
            z = crossings(xl, running4(Ex))
            z = sort(filter(q -> q < xc + xm - back - 4 && q > 1.0, z); rev = true)
            push!(out, Dict{String,Any}("step" => step, "t" => t, "x_moved" => xm, "pm_back" => back,
                                        "centroid_lab" => xc + xm, "Ex_zeros" => z[1:min(6, end)]))
        end
    end
    return out
end

"""
    spectral_vg(file, meta; t = 150.0, ks = 0.2:0.005:2.0) -> (; vg, k2)

The stencil's on-axis group velocity averaged over the pulse's spectrum: the axis probe's E_y at
the output nearest `t`, its power |Ê(k)|² by a direct transform on `ks`, and Σ|Ê|²v_g(k)/Σ|Ê|²
with v_g from the stencil's relation at k_y = 0 (an intensity centroid moves at that mean in a
linear medium); also the spectrum's mean k².
"""
function spectral_vg(file, meta; t = 150.0, ks = 0.2:0.005:2.0)
    E, x = h5open(file) do f
        pos = Float64.(read(f["positions"])[1, :])
        k = argmin(k -> abs(parse(Int, k) * meta["dt"] - t), filter(k -> all(isdigit, k), keys(f)))
        Float64.(read(f[k])[:, 2]), pos
    end
    P = [abs2(sum(E .* cis.(-k .* x))) for k in ks]
    vg = [velocities(meta["solver"], meta["dx"], meta["dy"], meta["dt"]; k).vg for k in ks]
    return (; vg = sum(P .* vg) / sum(P), k2 = sum(P .* ks .^ 2) / sum(P))
end

"Least-squares line through (x, y): (slope, intercept)."
function line_fit(x, y)
    xm, ym = mean(x), mean(y)
    a = sum((x .- xm) .* (y .- ym)) / sum(abs2, x .- xm)
    return a, ym - a * xm
end

"The wake's 1 − v_phi: slope of the first-bucket zero (window x in `band`) in lab x over t ∈ [lo, hi]."
function wake_fit(series; lo = 150.0, hi = 300.0, band = (20.0, 34.0))
    t, z = Float64[], Float64[]
    for e in series
        lo <= e["t"] <= hi || continue
        zs = filter(q -> band[1] < q < band[2], e["Ex_zeros"])
        isempty(zs) && continue
        push!(t, e["t"]); push!(z, zs[1] + e["pm_back"])
    end
    length(t) >= 5 || return nothing
    return 1 - line_fit(t, z)[1]
end

"The first-bucket zero (window x in `band`) interpolated to time `T`."
function zero_at(series; T = 297.0, band = (20.0, 34.0))
    pts = Tuple{Float64,Float64}[]
    for e in series
        zs = filter(q -> band[1] < q < band[2], e["Ex_zeros"])
        !isempty(zs) && abs(e["t"] - T) < 6 && push!(pts, (e["t"], zs[1]))
    end
    sort!(pts)
    for ((t0, z0), (t1, z1)) in zip(pts, pts[2:end])
        t0 <= T <= t1 && return z0 + (T - t0) / (t1 - t0) * (z1 - z0)
    end
    return nothing
end

"The E_y energy ½ΣE_y²ΔxΔy of a vacuum run at its field dump (t = 100) over the case's target πa₀²wτ/8."
function calibration(run)
    meta = JSON.parsefile(joinpath(run, "meta.json"))
    file = isfile(joinpath(run, "Fields0-f32.h5")) ? joinpath(run, "Fields0-f32.h5") : joinpath(run, "Fields0.h5")
    U = h5open(file) do f
        k = first(keys(f["data"]))
        0.5 * sum(abs2, Float64.(read(f["data"][k]["Ey"]))) * meta["dx"] * meta["dy"]
    end
    return U / (π * CASE.a0^2 * CASE.waist * CASE.duration / 8)
end

"""
    stability_run(run) -> Dict

A vacuum run checked for growth: Δt/Δx, the field energy Uelm from scalars.txt at the output
nearest t = 100 and at the last, and where |E_y| peaks in the t = 100 field dump (the x column and
the y row, counted from 0, and the value).
"""
function stability_run(run)
    meta = JSON.parsefile(joinpath(run, "meta.json"))
    names, rows = String[], Vector{Float64}[]
    last = ""
    for l in eachline(joinpath(run, "scalars.txt"))
        isempty(strip(l)) && continue
        startswith(l, "#") && (last = l; continue)
        isempty(names) && (names = split(strip(last[2:end])))
        push!(rows, parse.(Float64, split(l)))
    end
    i = findfirst(==("Uelm"), names)
    t = [r[1] for r in rows]
    U = [r[i] for r in rows]
    k = argmin(abs.(t .- 100))
    file = isfile(joinpath(run, "Fields0-f32.h5")) ? joinpath(run, "Fields0-f32.h5") : joinpath(run, "Fields0.h5")
    Ey = h5open(f -> Float64.(read(f["data"][first(keys(f["data"]))]["Ey"])), file)   # (y, x) in Julia's order
    j = argmax(abs.(Ey))
    return Dict{String,Any}("dt_over_dx" => meta["dt"] / meta["dx"], "U100" => U[k], "U_end" => U[end], "t_end" => t[end],
                            "peak_x_column" => j[2] - 1, "peak_y_row" => j[1] - 1, "peak_Ey" => abs(Ey[j]), "x_columns" => size(Ey, 2))
end

"""
    pack(src, dst)

A run directory as the run branches hold it: text files copied, the probe and the field dump
repacked into `Probes0-f32.h5` and `Fields0-f32.h5` (Float32 where every value fits, gzip),
the other HDF5 files gzipped at their own precision, a plasma run's field dump and Smilei's
`info.shelf*` left out (runs/lowdisp-smilei-1 was packed the same way).
"""
function pack(src, dst)
    mkpath(dst)
    vacuum = JSON.parsefile(joinpath(src, "meta.json"))["vacuum"]
    function copyh5(a, b; f32)
        h5open(a) do fa
            h5open(b, "w") do fb
                for (k, v) in attrs(fa)
                    attributes(fb)[k] = v
                end
                function visit(ga, gb)
                    for k in keys(ga)
                        o = ga[k]
                        if o isa HDF5.Group
                            g = create_group(gb, k)
                            for (n, v) in attrs(o)
                                attributes(g)[n] = v
                            end
                            visit(o, g)
                        else
                            x = read(o)
                            if f32 && x isa AbstractArray{Float64} && length(x) > 64 && all(q -> abs(q) <= floatmax(Float32), x)
                                x = Float32.(x)
                            end
                            x isa AbstractArray && length(x) > 64 ? (gb[k, chunk = size(x), deflate = 4] = x) : (gb[k] = x)
                            for (n, v) in attrs(o)
                                attributes(gb[k])[n] = v
                            end
                        end
                    end
                end
                visit(fa, fb)
            end
        end
    end
    for f in sort(readdir(src))
        p = joinpath(src, f)
        (startswith(f, "info.shelf") || (f == "Fields0.h5" && !vacuum)) && continue
        if f in ("Probes0.h5", "Fields0.h5")
            copyh5(p, joinpath(dst, replace(f, ".h5" => "-f32.h5")); f32 = true)
        elseif endswith(f, ".h5")
            copyh5(p, joinpath(dst, f); f32 = false)
        elseif isfile(p)
            cp(p, joinpath(dst, f); force = true)
        end
    end
    return dst
end

"Whether a vacuum run's fields stayed the laser's: |E_y| at t = 100 below 10 a₀ and the field energy at the end below twice that at t = 100."
did_not_grow(st) = st["peak_Ey"] !== nothing && st["peak_Ey"] < 10 * CASE.a0 && st["U_end"] !== nothing && st["U_end"] < 2 * st["U100"]

"The edges of a check run, from its directory name (`-allpml`, `-xpml`, `-ypml`, `-yperiodic`; Silver–Müller otherwise)."
boundary_label(d) = occursin("-allpml", d) ? "PML on x and y" : occursin("-xpml", d) ? "PML on x" :
                    occursin("-ypml", d) ? "PML on y" : occursin("-yperiodic", d) ? "periodic in y" : "Silver–Müller"

"""
    check_run(run, ref) -> Dict

A vacuum check: its grid, cell shape, Δt and edges, `stability_run`'s growth measures, the interior
stability limits of its stencil (scanned to Δt = 2Δx) and of Yee's on its cells, whether its field
energy stayed below twice its t = 100 value, and then the vacuum measures: the centroid's velocity
against the reference `ref` with its spread (`slope_difference`), the relation at k = ω₀ and over
the pulse's spectrum, and the calibration ratio.
"""
function check_run(run, ref)
    meta = JSON.parsefile(joinpath(run, "meta.json"))
    st = stability_run(run)
    finite = all(isfinite, (st["U100"], st["U_end"], st["peak_Ey"]))
    for k in ("U100", "U_end", "peak_Ey")
        isfinite(st[k]) || (st[k] = nothing)      # past Float64's range: JSON holds no Inf
    end
    dx, dy = meta["dx"], meta["dy"]
    out = merge(st, Dict{String,Any}("solver" => meta["solver"], "dtmode" => meta["dtmode"], "ppl" => meta["ppl"],
                                     "grid" => gridname(meta["ppl"], meta["nyfac"]), "dy_over_dx" => dy / dx,
                                     "boundaries" => boundary_label(basename(run)), "yee_limit" => stability_limit("Yee", dx, dy),
                                     "limit" => stability_limit(meta["solver"], dx, dy; hi = 2.0),
                                     "stable" => finite && did_not_grow(st)))
    if out["stable"]
        s = summarize(run)
        v = Dict{String,Any}("t" => [e["t"] for e in s["series"]], "centroid" => [e["centroid_lab"] for e in s["series"]])
        out["v"] = s["v"]
        out["dv"], out["dv_spread"] = slope_difference(v, ref)
        out["vg_theory"] = velocities(meta["solver"], dx, dy, meta["dt"]).vg
        out["vg_spectral"], out["k2_spectral"] = s["spectral"].vg, s["spectral"].k2
        out["calibration"] = s["calibration"]
    end
    return out
end

"""
    lehe_onset(res) -> Vector

Per grid, Lehe with Silver–Müller edges in vacuum (the checks and the study's reruns at λ₀/32):
the largest Δt/Δx that stayed stable to t = 300 and the smallest that diverged, beside Yee's and
Lehe's interior limits on those cells.
"""
function lehe_onset(res)
    runs = [v for (_, v) in res["checks"] if v["solver"] == "Lehe" && v["boundaries"] == "Silver–Müller"]
    out = Dict{String,Any}[]
    for g in unique(r["grid"] for r in runs)
        rs = [r for r in runs if r["grid"] == g]
        g == "r32x2" && append!(rs, [merge(v, Dict("stable" => did_not_grow(v))) for v in values(res["lehe_reruns"])])
        st = [r["dt_over_dx"] for r in rs if r["stable"]]
        dv = [r["dt_over_dx"] for r in rs if !r["stable"]]
        isempty(dv) && continue
        r1 = first(r for r in rs if haskey(r, "yee_limit"))
        push!(out, Dict{String,Any}("grid" => g, "ppl" => r1["ppl"], "dy_over_dx" => r1["dy_over_dx"], "stable" => isempty(st) ? nothing : maximum(filter(<(minimum(dv)), st)),
                                    "diverges" => minimum(dv), "yee_limit" => r1["yee_limit"], "lehe_limit" => r1["limit"]))
    end
    return sort(out; by = r -> (r["dy_over_dx"], r["ppl"]))
end

"The wall time in seconds that run.sh wrote to container.txt."
seconds(run) = parse(Int, split(split(read(joinpath(run, "container.txt"), String), ",")[2])[1])

"""
    summarize(run) -> Dict

Every measure of one run directory (namelist.py, meta.json, the probe, and for a plasma run the
tracks): meta, the probe series, and for a plasma run J, J_born, J_plasma, the born and the plasma
electrons' `objective`, the wake's 1 − v_phi and the bucket's back at t = 297; for a vacuum run
the centroid's velocity over t ∈ [150, 290] and the calibration ratio.
"""
function summarize(run)
    meta = JSON.parsefile(joinpath(run, "meta.json"))
    probe = isfile(joinpath(run, "Probes0-f32.h5")) ? joinpath(run, "Probes0-f32.h5") : joinpath(run, "Probes0.h5")
    series = probe_series(probe, meta)
    out = Dict{String,Any}("meta" => meta, "series" => series, "seconds" => seconds(run))
    if meta["vacuum"]
        t = [e["t"] for e in series]
        c = [e["centroid_lab"] for e in series]
        k = 150 .<= t .<= 290
        out["v"] = line_fit(t[k], c[k])[1]
        out["calibration"] = calibration(run)
        out["spectral"] = spectral_vg(probe, meta)
    else
        Pb, sb = tracks(joinpath(run, "TrackParticlesDisordered_born.h5"), "born")
        Pe, se = tracks(joinpath(run, "TrackParticlesDisordered_electron.h5"), "electron")
        step = something(sb, se)
        t = step * meta["dt"]
        back = pm_back(t, meta["dx"])
        ob, oe = objective(Pb, back), objective(Pe, back)
        merge!(out, Dict("t_end" => t, "pm_back" => back, "J" => ob["J"] + oe["J"], "J_born" => ob["J"], "J_plasma" => oe["J"],
                         "born" => ob, "plasma" => oe, "wake" => wake_fit(series), "zback" => zero_at(series)))
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# Collection

"`r<ppl>x<ny>` of a meta or a ParticleMesh result."
gridname(ppl, ny) = "r$(ppl)x$(ny)"
config(meta) = "$(meta["solver"])-$(meta["dtmode"])"

"""
    collect_results(runs, gridppc) -> Dict

Every run of `runs` (directories lowdisp-vac-* and lowdisp-pl-*) summarized, ParticleMesh's grid
campaign at the same grids (J, wake, bucket back; plain gather from `gridppc`/plain/grid, the
compensated gather from `gridppc`/cg/cg), and the dispersion theory on the case's cells.
"""
function collect_results(runs, gridppc)
    res = Dict{String,Any}("vacuum" => Dict{String,Any}(), "plasma" => Dict{String,Any}(), "pm" => Dict{String,Any}(),
                           "theory" => Dict{String,Any}(), "regimes" => Dict{String,Any}(), "stability" => Dict{String,Any}())
    res["pm_solver"] = Dict{String,Any}()
    for d in sort(filter(d -> startswith(d, "lowdisp-pm-"), readdir(runs)))
        p = JSON.parsefile(joinpath(runs, d, "summary.json"))
        res["pm_solver"][d] = Dict{String,Any}("solver" => p["solver"], "gather" => p["gather"], "grid" => gridname(p["ppl"], p["ny"]), "J" => p["J"],
                                               "dt_over_dx" => p["dt"] / (2π / p["ppl"]), "seconds" => p["seconds"], "float" => p["float"])
    end
    res["lehe_reruns"] = Dict{String,Any}(d => stability_run(joinpath(runs, d))
                                          for d in filter(d -> startswith(d, "lowdisp-vac-") && endswith(d, "-rerun"), readdir(runs)))
    dirs = sort(filter(d -> startswith(d, "lowdisp-") && !startswith(d, "lowdisp-pm-") && !endswith(d, "-rerun") && !endswith(d, "-check"), readdir(runs)))
    for d in dirs
        s = summarize(joinpath(runs, d))
        m = s["meta"]
        g = gridname(m["ppl"], m["nyfac"])
        vg = velocities(m["solver"], m["dx"], m["dy"], m["dt"])
        if m["vacuum"]
            res["vacuum"][d] = Dict{String,Any}("config" => config(m), "grid" => g, "dt_over_dx" => m["dt"] / m["dx"],
                                                "v" => s["v"], "vg_theory" => vg.vg, "vg_spectral" => s["spectral"].vg,
                                                "k2_spectral" => s["spectral"].k2, "calibration" => s["calibration"],
                                                "t" => [e["t"] for e in s["series"]], "centroid" => [e["centroid_lab"] for e in s["series"]],
                                                "seconds" => s["seconds"])
        else
            res["plasma"][d] = Dict{String,Any}("config" => config(m), "grid" => g, "seed" => m["seed"], "dt_over_dx" => m["dt"] / m["dx"],
                                                "a0scale" => m["a0scale"], "J" => s["J"], "J_born" => s["J_born"], "J_plasma" => s["J_plasma"],
                                                "born" => s["born"], "plasma" => s["plasma"], "wake" => s["wake"], "zback" => s["zback"],
                                                "seconds" => s["seconds"], "vg_theory" => vg.vg)
        end
    end
    # the reference of the slips: the λ₀/64 M4 vacuum run
    ref = res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]
    for (_, v) in res["vacuum"]
        v["slip280"] = interp(v["t"], v["centroid"], 280.0) - interp(ref["t"], ref["centroid"], 280.0)
        v["dv"], v["dv_spread"] = slope_difference(v, ref)
    end
    res["checks"] = Dict{String,Any}(d => check_run(joinpath(runs, d), ref)
                                     for d in filter(d -> startswith(d, "lowdisp-vac-") && endswith(d, "-check"), readdir(runs)))
    for (label, dir, prefix) in (("plain", joinpath(gridppc, "plain", "grid"), "grid-"), ("compensated", joinpath(gridppc, "cg", "cg"), "cg-grid-"))
        isdir(dir) || continue
        for g in ("r16x1", "r32x2", "r48x3", "r64x4", "r96x4", "r128x4")
            f = joinpath(dir, prefix * g * ".json")
            isfile(f) || continue
            p = JSON.parsefile(f)
            series = [Dict{String,Any}("t" => e["t"], "Ex_zeros" => e["Ex_zeros"], "pm_back" => get(e, "pm_back", get(e, "x0", 0.0)))
                      for e in p["series"]]
            res["pm"]["$label-$g"] = Dict{String,Any}("gather" => label, "grid" => g, "J" => p["J"], "dt_over_dx" => p["dt"] / p["dx"],
                                                     "wake" => wake_fit(series), "zback" => zero_at(series))
        end
    end
    for s in SOLVERS
        pts = Dict{String,Any}[]
        for ppl in 12:4:160
            dx = 2 * π / ppl
            dy = 2 * dx
            dty = 0.95 / sqrt(1 / dx^2 + 1 / dy^2)
            for (lab, dt) in (("yee", dty), ("0.92", 0.92 * dx))
                (s != "Lehe" && lab != "yee") && continue
                v = velocities(s, dx, dy, dt)
                push!(pts, Dict("ppl" => ppl, "dt" => lab, "one_minus_vg" => 1 - v.vg, "one_minus_vphi" => 1 - v.vphi))
            end
        end
        res["theory"][s] = pts
        res["stability"][s] = stability_limit(s, 2π / 32, 2 * 2π / 32)
    end
    for (label, ratio, nd) in (("2D, Δy = 2Δx", 2, 2), ("2D, Δy = 8Δx", 8, 2), ("3D, Δy = Δz = 2Δx", 2, 3))
        res["regimes"][label] = [Dict("ppl" => p, "yee" => yee_error(p, ratio, nd).err, "m4" => nd == 2 ? m4_error(p, ratio) : nothing)
                                 for p in 12:4:160]
    end
    return res
end

"""
    slope_difference(v, ref; window = (150, 290)) -> (dv, spread)

The reference's centroid velocity less the run's, fitted over `window` (`dv`), and how far the
same difference fitted over either half of the window lies from it (`spread`): the measurement's
own uncertainty, since the centroids' velocities drift over time (the focused beam's offset decays).
"""
function slope_difference(v, ref; window = (150.0, 290.0))
    function d(lo, hi)
        kv = lo .<= v["t"] .<= hi
        kr = lo .<= ref["t"] .<= hi
        return line_fit(ref["t"][kr], ref["centroid"][kr])[1] - line_fit(v["t"][kv], v["centroid"][kv])[1]
    end
    lo, hi = window
    mid = (lo + hi) / 2
    full = d(lo, hi)
    return full, max(abs(d(lo, mid) - full), abs(d(mid, hi) - full))
end

"Linear interpolation of (x, y) at `x0`, clamped to the ends (numpy's interp)."
function interp(x, y, x0)
    x0 <= x[1] && return y[1]
    x0 >= x[end] && return y[end]
    i = searchsortedlast(x, x0)
    return y[i] + (x0 - x[i]) / (x[i+1] - x[i]) * (y[i+1] - y[i])
end

# ---------------------------------------------------------------------------------------------
# Tables and figures

const CONFIGS = (("Yee-yee", "Yee"), ("M4-yee", "M4"), ("Lehe-yee", "Lehe, Δt as Yee"), ("Lehe-0.92", "Lehe, Δt = 0.92Δx"),
                 ("Yee-0.5", "Yee, Δt = 0.5Δx"), ("M4-0.5", "M4, Δt = 0.5Δx"))
const GRIDS = ("r16x1", "r32x2", "r48x3", "r64x4", "r96x4")

fmt(x; d = 3) = x === nothing ? "–" : @sprintf("%.*f", d, x)
g4(x; d = 4) = x === nothing ? "beyond Float64" : @sprintf("%.*g", d, x)

"The plasma runs of `config` at `grid`."
plasma_rows(res, config, grid) = [v for (_, v) in sort(collect(res["plasma"]); by = first) if v["config"] == config && v["grid"] == grid]

"Mean and (for more than one) sample standard deviation of the runs' `key`."
function stat(rows, key)
    x = [r[key] for r in rows]
    return mean(x), length(x) > 1 ? std(x) : nothing, length(x)
end

"The converged J: the mean of the λ₀/96 Yee and M4 runs."
reference_J(res) = mean([stat(plasma_rows(res, c, "r96x4"), "J")[1] for c in ("Yee-yee", "M4-yee")])

"""
    tables(res) -> String

The report's tables: J per solver and grid over the converged J with the seed spread, the wake and
the bucket's back; the vacuum velocities against theory; ParticleMesh's J over its own λ₀/128 run.
"""
function tables(res)
    io = IOBuffer()
    R = reference_J(res)
    println(io, "| solver | grid | Δt/Δx | runs | J (10⁻²) | J / converged | seed spread of J (%) | trapped weight (10⁻³) | mean γ − 1 | bucket back at t = 297 |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|")
    for (c, name) in CONFIGS, g in GRIDS
        rows = plasma_rows(res, c, g)
        isempty(rows) && continue
        m, s, n = stat(rows, "J")
        wt = mean(r["born"]["weight_trapped"] for r in rows)
        me = mean(r["born"]["mean_energy"] for r in rows)
        zb = mean(r["zback"] for r in rows)
        println(io, "| $name | λ₀/$(split(g[2:end], 'x')[1]) | $(fmt(rows[1]["dt_over_dx"])) | $n | $(fmt(100m)) | $(fmt(m / R)) | $(s === nothing ? "–" : fmt(100s / m; d = 1)) | $(fmt(1e3wt)) | $(fmt(me; d = 2)) | $(fmt(zb; d = 2)) |")
    end
    println(io)
    ref = res["vacuum"]["lowdisp-vac-r64x4-M4-yee"]
    println(io, "| vacuum run | grid | Δt/Δx | v_ref − v measured (10⁻⁴) | its spread over the window's halves (10⁻⁴) | theory at k = ω₀ (10⁻⁴) | theory over the pulse's spectrum (10⁻⁴) | slip at t = 280 (c/ω₀) | U(t = 100) / target |")
    println(io, "|---|---|---|---|---|---|---|---|---|")
    for (c, name) in CONFIGS, g in GRIDS
        k = "lowdisp-vac-$g-$c"
        haskey(res["vacuum"], k) || continue
        v = res["vacuum"][k]
        println(io, "| $name | λ₀/$(split(g[2:end], 'x')[1]) | $(fmt(v["dt_over_dx"])) | $(fmt(1e4 * v["dv"]; d = 2)) | $(fmt(1e4 * v["dv_spread"]; d = 2)) | ",
                "$(fmt(1e4 * (ref["vg_theory"] - v["vg_theory"]); d = 2)) | $(fmt(1e4 * (ref["vg_spectral"] - v["vg_spectral"]); d = 2)) | ",
                "$(fmt(v["slip280"]; d = 3)) | $(fmt(v["calibration"]; d = 4)) |")
    end
    println(io)
    println(io, "The reference run (λ₀/64 M4) moves at 1 − v = $(fmt(1e4 * (1 - ref["v"]); d = 1))·10⁻⁴; its own theory gives $(fmt(1e4 * (1 - ref["vg_theory"]); d = 3))·10⁻⁴.")
    println(io)
    pmref = get(res["pm"], "plain-r128x4", nothing)
    if pmref !== nothing
        println(io, "| ParticleMesh, Yee | grid | Δt/Δx | J (10⁻²) | J / its λ₀/128 run | bucket back at t = 297 |")
        println(io, "|---|---|---|---|---|---|")
        for gather in ("plain", "compensated"), g in ("r16x1", "r32x2", "r48x3", "r64x4", "r96x4", "r128x4")
            p = get(res["pm"], "$gather-$g", nothing)
            p === nothing && continue
            println(io, "| $(gather) gather | λ₀/$(split(g[2:end], 'x')[1]) | $(fmt(p["dt_over_dx"])) | $(fmt(100 * p["J"])) | $(fmt(p["J"] / pmref["J"])) | $(fmt(p["zback"]; d = 2)) |")
        end
        println(io)
    end
    if !isempty(get(res, "pm_solver", Dict()))
        println(io, "| ParticleMesh on the CPU | gather | grid | element type | Δt/Δx | J (10⁻²) | J / its λ₀/128 run |")
        println(io, "|---|---|---|---|---|---|---|")
        for gather in ("plain", "compensated"), sv in ("Yee", "M4"), g in GRIDS, T in ("Float64", "Float32")
            for (_, p) in sort(collect(res["pm_solver"]); by = first)
                (p["solver"], p["gather"], p["grid"], p["float"]) == (sv, gather, g, T) || continue
                println(io, "| $sv | $gather | λ₀/$(split(g[2:end], 'x')[1]) | $T | $(fmt(p["dt_over_dx"])) | $(T == "Float64" ? fmt(100 * p["J"]) : @sprintf("%.6f", 100 * p["J"])) | $(fmt(p["J"] / pmref["J"])) |")
            end
        end
        println(io)
    end
    if !isempty(get(res, "lehe_reruns", Dict()))
        println(io, "| Smilei Lehe in vacuum, λ₀/32 | Δt/Δx | field energy at t = 100 | at the end | largest abs E_y at t = 100 | its x column of $(first(values(res["lehe_reruns"]))["x_columns"]) |")
        println(io, "|---|---|---|---|---|---|")
        for (_, v) in sort(collect(res["lehe_reruns"]); by = x -> x[2]["dt_over_dx"])
            println(io, "| rerun | $(fmt(v["dt_over_dx"])) | $(@sprintf("%.4g", v["U100"])) | $(@sprintf("%.4g", v["U_end"])) | $(@sprintf("%.3g", v["peak_Ey"])) | $(v["peak_x_column"]) |")
        end
        println(io)
    end
    checks = sort([v for (_, v) in get(res, "checks", Dict())]; by = v -> (v["solver"], v["dy_over_dx"], v["ppl"], v["dt_over_dx"], v["boundaries"]))
    if !isempty(checks)
        println(io, "| vacuum check | grid | Δy/Δx | Δt/Δx | v_ref − v measured (10⁻⁴) | its spread (10⁻⁴) | theory over the pulse's spectrum (10⁻⁴) | (measured − theory) / spread |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for v in checks
            (v["stable"] && v["boundaries"] == "Silver–Müller") || continue
            th = ref["vg_spectral"] - v["vg_spectral"]
            println(io, "| $(v["solver"]) | λ₀/$(v["ppl"]) | $(fmt(v["dy_over_dx"]; d = 2)) | $(fmt(v["dt_over_dx"])) | $(fmt(1e4 * v["dv"]; d = 2)) | ",
                    "$(fmt(1e4 * v["dv_spread"]; d = 2)) | $(fmt(1e4 * th; d = 2)) | $(v["dv_spread"] > 1e-12 ? fmt((v["dv"] - th) / v["dv_spread"]; d = 2) : "–") |")
        end
        println(io)
        println(io, "| stability check | grid | Δy/Δx | Δt/Δx | edges | Yee's interior limit | the stencil's | field energy at t = 100 | at the end | largest abs E_y at t = 100 | its x column |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
        for v in checks
            v["dtmode"] == "yee" && continue
            lim = v["limit"] >= 2 ? "≥ 2" : fmt(v["limit"]; d = 4)
            println(io, "| $(v["solver"]) | λ₀/$(v["ppl"]) | $(fmt(v["dy_over_dx"]; d = 2)) | $(fmt(v["dt_over_dx"])) | $(v["boundaries"]) | $(fmt(v["yee_limit"]; d = 4)) | $lim | ",
                    "$(g4(v["U100"])) | $(g4(v["U_end"])) | $(g4(v["peak_Ey"]; d = 3)) | $(v["peak_x_column"]) |")
        end
        println(io)
        println(io, "| Lehe, Silver–Müller edges | Δy/Δx | stable to t = 300 at Δt/Δx | diverges at | Yee's interior limit | onset over Yee's limit | Lehe's interior limit |")
        println(io, "|---|---|---|---|---|---|---|")
        for o in lehe_onset(res)
            lim = o["lehe_limit"] >= 2 ? "≥ 2" : fmt(o["lehe_limit"]; d = 4)
            println(io, "| λ₀/$(o["ppl"]) | $(fmt(o["dy_over_dx"]; d = 2)) | $(fmt(o["stable"])) | $(fmt(o["diverges"])) | $(fmt(o["yee_limit"]; d = 4)) | ",
                    "$(fmt(o["stable"] / o["yee_limit"])) to $(fmt(o["diverges"] / o["yee_limit"])) | $lim |")
        end
        println(io)
    end
    println(io, "Interior stability limit Δt/Δx on Δy = 2Δx cells, from the relations: " *
                join(["$s $(res["stability"][s] >= 1.2 ? "≥ 1.2 (stable over the whole scan)" : fmt(res["stability"][s]; d = 4))" for s in SOLVERS], ", ") * ".")
    return String(take!(io))
end

end # module

# ---------------------------------------------------------------------------------------------
# Command line

if abspath(PROGRAM_FILE) == @__FILE__
    using .LowDisp, JSON
    cmd = isempty(ARGS) ? "" : ARGS[1]
    opt(name, default) = (i = findfirst(==("--" * name), ARGS); i === nothing ? default : ARGS[i+1])
    if cmd == "namelist"
        dir = ARGS[2]
        ionppc = Tuple(parse.(Int, split(opt("ionppc", "16x16"), 'x')))
        tend = opt("tend", nothing)
        s, meta = LowDisp.namelist(parse(Int, opt("ppl", "32")), parse(Int, opt("ny", "2")), opt("solver", "Yee"), opt("dt", "yee");
                                   vacuum = "--vacuum" in ARGS, a0scale = parse(Float64, opt("a0scale", "1.0")), ionppc,
                                   seed = parse(Int, opt("seed", "0")), t_end = tend === nothing ? nothing : parse(Float64, tend))
        mkpath(dir)
        write(joinpath(dir, "namelist.py"), s)
        open(io -> JSON.print(io, meta, 1), joinpath(dir, "meta.json"), "w")
        write(joinpath(dir, "run.sh"), LowDisp.run_script())
        chmod(joinpath(dir, "run.sh"), 0o755)
        println(dir, " steps ", meta["nsteps"], " dt ", meta["dt"])
    elseif cmd == "collect"
        res = LowDisp.collect_results(ARGS[2], ARGS[3])
        open(io -> JSON.print(io, res), ARGS[4], "w")
        println("wrote ", ARGS[4])
    elseif cmd == "pack"
        LowDisp.pack(ARGS[2], ARGS[3])
        println("packed ", ARGS[2], " into ", ARGS[3])
    elseif cmd == "table"
        print(LowDisp.tables(JSON.parsefile(ARGS[2])))
    elseif cmd == "stability"
        for ppl in (16, 32, 64), s in LowDisp.SOLVERS
            dx = 2π / ppl
            println("λ₀/$ppl Δy = 2Δx $s: stable up to Δt/Δx = ", round(LowDisp.stability_limit(s, dx, 2dx); digits = 4))
        end
    else
        println(stderr, "usage: lowdisp.jl namelist|collect|table|pack|stability ... (header of scripts/lowdisp/lowdisp.jl)")
        exit(64)
    end
end
