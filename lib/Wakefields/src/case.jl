# The case type and its files (WP-092): one value that holds everything a run of an LWFA case
# needs, read from a versioned TOML file and built into the module's problem and numerics.

"""
    LWFACase{N}

A laser-wakefield case in `N` dimensions, in the units of A1, as [`read_case`](@ref) reads it
from a file of the schema `"wakefields-1"`. Its parts are named tuples with the keys of the
file's tables (arrays become tuples, inline tables named tuples):

- `grid`: `cells_per_wavelength` along x, `y_cells_per_wavelength` (the cells of the base Δy per
  λ₀), `length_wavelengths` of the window (or, in a case run in other codes too, its `columns`
  at Δx), `rows` along y at the base Δy, `y_refine` (that many
  times the rows at the same width, 1 by default), `extend_wavelengths` (whole wavelengths added
  behind the window, its start delayed by as much, 0 by default) and `transverse` (`"open"` or
  `"periodic"`); in 3D also `z_cells_per_wavelength`, `z_rows` and optionally `mirror = "z"`, which
  computes the half of the box on one side of its middle plane in z (`z_rows` stays the whole box's; WP-125). x = 0 is the box's back edge,
  or with `origin = "injection_plane"` the laser's injection plane (A5's coordinates), the box
  then holding the antenna's columns behind `length_wavelengths`.
- `time`: `courant`, and the read-out time `t_end` or the run's `steps`; `outputs` (the steps then
  a multiple of them, the last output at the read-out) or `fields_every` steps between outputs.
- `laser`: `duration`, `waist`, `delay` and `focus` of a `GaussianLaser`, the vacuum
  `wavelength` in m (for the ionization rates and the other codes' SI inputs), the `antenna`'s
  offset from the back edge as `(; cells, cells_per_wavelength)` (and `min_cells` at a
  resolution of its own), either `a0` or the `energy` per unit length in z that the pulse
  carries, from which a₀ follows ([`a0_for_energy`](@ref)), and optionally `polarization`
  (`"y"`) and `envelope` (`"axis"`, the default, or `"wavefront"`).
- `window`: the moving window's `start`.
- `plasma`: `density`, the `vacuum` ahead of the `ramp`, or in place of both a `profile` through points
  `(; positions, values)` (a [`TabulatedProfile`](@ref) of factors on the density, for a measured gas),
  `particles_per_cell`, and optionally the load's `seed`.
- `dopant`, or `nothing` without one: the `element` and its ionization `levels` (optionally the
  `charge` it is loaded with), their rate `law` ([`case_levels`](@ref): `"adk"`, the default, or
  `"tong-lin"`), the rate's `cutoff`, either a `density` or a `fraction` of the
  plasma's, the `section` along x as `(; start, stop, ramp)`, `half_rows` around the axis (at
  `y_refine = 1`), `particles_per_cell`, the born electrons' `capacity` and the ionization's
  `every`.
- `objective`, or `nothing`: the position weight `fade`, the momentum `u_fast` of the tables, and
  for an objective over trapped electrons the trapping weight `rise`.
- `witness`, or `nothing`: a bunch of test particles on the axis ([`WitnessBunch`](@ref), 2D
  only): the time `inject`, the lattice's `region` along x and its `half_rows` around the axis (at
  the run's own Δy) with `particles_per_cell`, the `momentum` along x, and the averaging
  weights' `center` and rms `length` along x. Both places are from the window's back edge, so the
  case has `extend_wavelengths = 0`.
- `numerics`: `mode` (`"reference"`), the PMLs it names: `pml_cells` at the y edges (times
  `y_refine`), and at the window's back `back_pml_wavelengths`, at least `back_pml_min_cells`;
  and the particles' `gather` ([`case_gather`](@ref): `"compensated"`, the default, or
  `"plain"`, the default of a case with `codes`, whose other codes gather the grid's fields).
- `optimization`, or `nothing`: the `parameters` an optimizer sees, their `scale`, the `free`
  ones with their box `lo` and `hi`, and optionally the study's `budgets` (a₀ at the base pulse).
- `diagnostics`, `comparison` and `codes`, or `nothing`: what a cross-code run writes
  (`spectrum_ekin`, `map_stride`, `map_outputs`, `wake_outputs`), the measured ratios of the
  other codes' launched fields to ParticleMesh's (`smilei_field_ratio`,
  `picongpu_field_ratio`), and the other codes' own settings (`smilei_patches`,
  `picongpu_devices`, the Monte Carlo dopant's `mc_particles_per_cell`). A case with `codes` is
  run in Smilei and PIConGPU too, so its grid and its time step are those of Float64 in every
  element type, the numbers the other codes take.
- `pulse`, or `nothing`: a shaped pulse in place of the Gaussian (WP-087), whose parameters an
  optimizer moves: a super-Gaussian near field (`radius`, `order`) through a lens of numerical
  aperture `na`, with the `profile` `"pupil"` in 2D (Legendre `modes`, a pupil sum of `samples`
  rays) or `"zernike"` in 3D (OSA Zernike `modes`, `radial` × `angular` samples, and the mode
  `balance`d against defocus); the base point's `aberrations` of the modes (waves), and a Gaussian
  spectrum of the laser's `duration` with its `gdd` and `tod`, on `spectral_samples` points. Its
  a₀ is the one at which it carries the laser's `energy`, so such a case is built by
  [`pulse_problem`](@ref) or [`pulse3_problem`](@ref), not by `EMProblem`.

A study changes a case with Accessors' `@set`
(`@set case.grid.cells_per_wavelength = 16`), and a dual set into the laser or the densities
carries through to the problem (A3). [`EMProblem`](@ref) and [`EMNumerics`](@ref) of a case build
its run.
"""
struct LWFACase{N,G,Ti,L,W,P,D,O,M,Z,X,C,K,S,B}
    dimensions::Val{N}
    name::String
    description::String
    grid::G
    time::Ti
    laser::L
    window::W
    plasma::P
    dopant::D
    objective::O
    numerics::M
    optimization::Z
    diagnostics::X
    comparison::C
    codes::K
    pulse::S
    witness::B
end

const CASE_SCHEMA = "wakefields-1"

# Each table's keys: those it must have, those it may have (with their default, or `nothing` for
# none), and the pairs of which it has exactly one.
const CASE_TABLES = (
    grid = (need = ("cells_per_wavelength", "y_cells_per_wavelength", "rows", "transverse"),
            may = (y_refine = 1, extend_wavelengths = 0, z_cells_per_wavelength = nothing, z_rows = nothing, mirror = nothing, origin = nothing),
            one = (("length_wavelengths", "columns"),)),
    time = (need = ("courant",), may = (outputs = nothing, fields_every = nothing), one = (("t_end", "steps"),)),
    laser = (need = ("duration", "waist", "delay", "focus", "wavelength", "antenna"), may = (polarization = nothing, envelope = nothing),
             one = (("a0", "energy"),)),
    window = (need = ("start",), may = (;), one = ()),
    plasma = (need = ("density", "particles_per_cell"), may = (seed = nothing,), one = (("vacuum", "profile"), ("ramp", "profile"))),
    dopant = (need = ("element", "levels", "cutoff", "section", "half_rows", "particles_per_cell", "capacity", "every"),
              may = (charge = nothing, law = "adk"), one = (("density", "fraction"),)),
    objective = (need = ("fade", "u_fast"), may = (rise = nothing,), one = ()),
    numerics = (need = ("mode",), may = (pml_cells = nothing, back_pml_wavelengths = nothing, back_pml_min_cells = nothing, gather = nothing),
                one = ()),
    optimization = (need = ("parameters", "scale", "free", "lo", "hi"), may = (budgets = nothing,), one = ()),
    diagnostics = (need = (), may = (spectrum_ekin = nothing, map_stride = nothing, map_outputs = nothing, wake_outputs = nothing), one = ()),
    comparison = (need = (), may = (smilei_field_ratio = nothing, picongpu_field_ratio = nothing), one = ()),
    codes = (need = (), may = (smilei_patches = nothing, picongpu_devices = nothing, mc_particles_per_cell = nothing), one = ()),
    pulse = (need = ("profile", "na", "radius", "order", "spectral_samples", "modes", "aberrations", "gdd", "tod"),
             may = (samples = nothing, radial = nothing, angular = nothing, balance = nothing), one = ()),
    witness = (need = ("inject", "region", "half_rows", "particles_per_cell", "momentum", "center", "length"), may = (;), one = ()),
)
const OPTIONAL_TABLES = (:dopant, :objective, :optimization, :diagnostics, :comparison, :codes, :pulse, :witness)

# A TOML value as the case holds it: an array as a tuple, a table as a named tuple in key order.
case_value(v::AbstractVector) = Tuple(map(case_value, v))
case_value(d::AbstractDict) = NamedTuple{Tuple(Symbol.(sort!(collect(keys(d)))))}(Tuple(case_value(d[k]) for k in sort!(collect(keys(d)))))
case_value(v) = v

function case_table(path, name, d)
    spec = CASE_TABLES[name]
    known = (spec.need..., String.(keys(spec.may))..., Iterators.flatten(spec.one)...)
    extra = setdiff(keys(d), known)
    isempty(extra) || throw(ArgumentError("$path: [$name] has no key $(join(sort!(collect(extra)), ", ")); it takes $(join(known, ", "))"))
    missed = filter(k -> !haskey(d, k), spec.need)
    isempty(missed) || throw(ArgumentError("$path: [$name] needs $(join(missed, ", "))"))
    for pair in spec.one
        count(k -> haskey(d, k), pair) == 1 || throw(ArgumentError("$path: [$name] takes exactly one of $(join(pair, " and "))"))
    end
    full = copy(d)
    for (k, v) in pairs(spec.may)
        v === nothing || haskey(full, String(k)) || (full[String(k)] = v)
    end
    return case_value(full)
end

"""
    read_case(path) -> LWFACase

The case in the TOML file at `path`, of the schema `"wakefields-1"` ([`LWFACase`](@ref) lists
its tables and keys). A missing key, a key the schema does not know, or both or neither of a
pair such as `a0` and `energy` is an error that names the file and the table. A file of the
layouts that published cross-code runs keep (`"lwfa-proposal-1"`, A5, and
`"lwfa-ionization-1"`, WP-081) reads as [`upgrade_case`](@ref) writes it in the schema.
"""
read_case(path) = parse_case(TOML.parsefile(path); source = path)

"""
    parse_case(d; source = "case") -> LWFACase

The case of a parsed TOML dictionary `d`, as [`read_case`](@ref) reads it from a file; `source`
names it in the errors.
"""
function parse_case(d::AbstractDict; source = "case")
    schema = get(d, "schema", nothing)
    schema in LEGACY_SCHEMAS && (d = upgrade_case(d))
    get(d, "schema", nothing) == CASE_SCHEMA ||
        throw(ArgumentError("$source: schema = $(repr(schema)), this reader reads $(join(repr.((CASE_SCHEMA, LEGACY_SCHEMAS...)), ", "))"))
    path = source
    top = ("schema", "name", "description", "dimensions", String.(keys(CASE_TABLES))...)
    extra = setdiff(keys(d), top)
    isempty(extra) || throw(ArgumentError("$path: no top-level key or table $(join(sort!(collect(extra)), ", ")); a case has $(join(top, ", "))"))
    for k in ("name", "description", "dimensions")
        haskey(d, k) || throw(ArgumentError("$path: the case needs `$k`"))
    end
    N = d["dimensions"]
    N in (2, 3) || throw(ArgumentError("$path: dimensions = $N, a case has 2 or 3"))
    table(name) = haskey(d, String(name)) ? case_table(path, name, d[String(name)]) :
                  name in OPTIONAL_TABLES ? nothing : throw(ArgumentError("$path: the case needs the table [$name]"))
    haskey(d, "numerics") && !haskey(d["numerics"], "gather") &&
        (d = merge(d, Dict{String,Any}("numerics" => merge(d["numerics"], Dict{String,Any}("gather" => default_gather(haskey(d, "codes")))))))
    c = LWFACase(Val(N), String(d["name"]), String(d["description"]), map(table, keys(CASE_TABLES))...)
    try
        c.dopant === nothing || case_law(c.dopant)
        case_gather(c)
        c.pulse === nothing || check_pulse(c)
        check_profile_table(c)
    catch err
        err isa ArgumentError ? throw(ArgumentError("$path: $(err.msg)")) : rethrow()
    end
    return c
end

"The plasma's longitudinal profile in the element type `T`: the ramp behind its vacuum, or the table of a `profile`."
case_profile(::Type{T}, P) where {T} =
    haskey(P, :profile) ? TabulatedProfile(; positions = T.(P.profile.positions), values = T.(P.profile.values)) :
    DensityRamp(; vacuum = T(P.vacuum), ramp = T(P.ramp))

# The numbers of a table, whose duals set the problem's element type as the density's do.
profile_numbers(P) = haskey(P, :profile) ? (P.profile.positions..., P.profile.values...) : ()

# A table's keys and its numbers, at the reading of the file; a case run in other codes too has the ramp those codes' inputs write.
function check_profile_table(c::LWFACase)
    haskey(c.plasma, :profile) || return nothing
    c.codes === nothing || throw(ArgumentError("a case run in other codes too has a vacuum and a ramp, not [plasma] profile"))
    t = c.plasma.profile
    t isa NamedTuple && Set(keys(t)) == Set((:positions, :values)) || throw(ArgumentError("[plasma] profile is a table of positions and values, got $t"))
    all(v -> v isa Tuple && all(x -> x isa Real, v), t) || throw(ArgumentError("[plasma] profile's positions and values are arrays of numbers"))
    case_profile(Float64, c.plasma)
    return nothing
end

const LEGACY_SCHEMAS = ("lwfa-proposal-1", "lwfa-ionization-1")

const PULSE_PROFILES = (pupil = 2, zernike = 3)

# A case's shaped pulse: a profile of its dimensions, with that profile's samples, an aberration
# for each mode, and in 3D a balanced mode among them.
function check_pulse(c::LWFACase{N}) where {N}
    u = c.pulse
    get(PULSE_PROFILES, Symbol(u.profile), 0) == N ||
        throw(ArgumentError("[pulse] profile = $(repr(u.profile)): a $(N)D case's is $(repr(String(findfirst(==(N), PULSE_PROFILES))))"))
    for k in (N == 2 ? (:samples,) : (:radial, :angular))
        haskey(u, k) || throw(ArgumentError("[pulse] needs `$k` for the profile $(repr(u.profile))"))
    end
    for k in (N == 2 ? (:radial, :angular, :balance) : (:samples,))
        haskey(u, k) && throw(ArgumentError("[pulse] has no `$k` for the profile $(repr(u.profile))"))
    end
    length(u.aberrations) == length(u.modes) || throw(ArgumentError("[pulse] has $(length(u.modes)) modes and $(length(u.aberrations)) aberrations"))
    !haskey(u, :balance) || u.balance in u.modes || throw(ArgumentError("[pulse] balance = $(u.balance) is not one of its modes"))
    return nothing
end

# The cells of λ₀ of a spacing that is 2π/n in Float64.
function cells_of(h, what)
    n = round(Int, 2π / h)
    2π / n == h || throw(ArgumentError("$what = $h is not 2π/n for a whole n"))
    return n
end

"""
    upgrade_case(d) -> Dict

A cross-code case of the layouts `"lwfa-proposal-1"` (A5) and `"lwfa-ionization-1"` (WP-081) as
a `"wakefields-1"` dictionary of the same numbers: the spacings as cells per wavelength, the
cell counts as the window's wavelengths and rows, x = 0 on the injection plane for A5's layout,
`lambda0_um` as the laser's `wavelength`, the antenna's columns as the laser's `antenna`, the
PMLs into `[numerics]`, the objective's weights of `[diagnostics]` into `[objective]`, and the
other codes' settings into `[codes]`. The rewritten case files in `scripts/lwfa/cases/` are
these dictionaries (a test checks that), and the cases of published runs read through it.
"""
function upgrade_case(d::AbstractDict)
    s = d["schema"]
    s in LEGACY_SCHEMAS || throw(ArgumentError("schema = $(repr(s)), a layout to upgrade is one of $(join(repr.(LEGACY_SCHEMAS), ", "))"))
    g = d["grid"]
    cells = g["cells"]
    N = length(cells)
    N in (2, 3) || throw(ArgumentError("a case is 2D or 3D, got $N cell counts"))
    ppl = cells_of(g["dx"], "dx")
    cells[1] % ppl == 0 || throw(ArgumentError("the window's $(cells[1]) cells are not whole wavelengths of $ppl cells"))
    grid = Dict{String,Any}("cells_per_wavelength" => ppl, "y_cells_per_wavelength" => cells_of(g["dy"], "dy"),
                            "length_wavelengths" => cells[1] ÷ ppl, "rows" => cells[2], "transverse" => g["transverse"])
    if N == 3
        grid["z_cells_per_wavelength"] = cells_of(get(g, "dz", g["dy"]), "dz")
        grid["z_rows"] = cells[3]
    end
    s == "lwfa-proposal-1" && (grid["origin"] = "injection_plane")
    laser = merge(d["laser"], Dict{String,Any}("wavelength" => Float64(d["lambda0_um"]) * 1e-6,
                                               "antenna" => Dict{String,Any}("cells" => g["antenna_cells"], "cells_per_wavelength" => ppl)))
    numerics = Dict{String,Any}("mode" => "reference")
    haskey(g, "pml_cells") && (numerics["pml_cells"] = g["pml_cells"])
    haskey(g, "back_pml_cells") && (numerics["back_pml_wavelengths"] = g["back_pml_cells"] / ppl)
    codes = Dict{String,Any}(k => g[k] for k in ("smilei_patches", "picongpu_devices") if haskey(g, k))
    out = Dict{String,Any}("schema" => CASE_SCHEMA, "name" => d["name"], "description" => d["description"], "dimensions" => N,
                           "grid" => grid, "time" => d["time"], "laser" => laser, "window" => d["window"], "plasma" => d["plasma"],
                           "numerics" => numerics)
    if haskey(d, "dopant")
        D = copy(d["dopant"])
        haskey(D, "mc_particles_per_cell") && (codes["mc_particles_per_cell"] = pop!(D, "mc_particles_per_cell"))
        a, b, r = D["section"]
        D["section"] = Dict{String,Any}("start" => a, "stop" => b, "ramp" => r)
        D["capacity"] = get(D, "capacity", 400_000)
        D["every"] = 1
        out["dopant"] = D
    end
    if haskey(d, "diagnostics")
        G = copy(d["diagnostics"])
        O = Dict{String,Any}(k => pop!(G, k) for k in ("fade", "rise", "u_fast") if haskey(G, k))
        isempty(O) || (out["objective"] = O)
        isempty(G) || (out["diagnostics"] = G)
    end
    haskey(d, "comparison") && (out["comparison"] = d["comparison"])
    isempty(codes) || (out["codes"] = codes)
    return out
end

const CASES_DIR = joinpath(dirname(@__DIR__), "cases")

"The path of the package's case file `name` (`\"born-2d\"`, `\"trapped-2d\"`, `\"wake-2d\"`, ...), for [`read_case`](@ref) and a run's manifest."
case_file(name) = joinpath(CASES_DIR, name * ".toml")

# A copy of a case with one part replaced.
function with_part(c::LWFACase, part::Symbol, value)
    names = fieldnames(typeof(c))
    part in names || throw(ArgumentError("a case has no part $part"))
    return LWFACase(map(n -> n === part ? value : getfield(c, n), names)...)
end

# The short keywords of `born_problem`, `trapped_problem` and `trapped3d_problem`, and where each sits in a case.
const CASE_KEYWORDS = (a0 = (:laser, :a0), energy = (:laser, :energy), duration = (:laser, :duration), waist = (:laser, :waist),
                       delay = (:laser, :delay), focus = (:laser, :focus), phase = (:laser, :phase), density = (:plasma, :density), ramp = (:plasma, :ramp),
                       ppc = (:plasma, :particles_per_cell), dopant = (:dopant, :density), section = (:dopant, :section),
                       capacity = (:dopant, :capacity), law = (:dopant, :law), every = (:dopant, :every), ion_ppc = (:dopant, :particles_per_cell),
                       ppl = (:grid, :cells_per_wavelength), ny = (:grid, :y_refine), rows = (:grid, :rows), z_rows = (:grid, :z_rows), mirror = (:grid, :mirror),
                       extend = (:grid, :extend_wavelengths), y_cells = (:grid, :y_cells_per_wavelength), wavelengths = (:grid, :length_wavelengths),
                       courant = (:time, :courant), t_end = (:time, :t_end), steps = (:time, :steps), window_start = (:window, :start),
                       center = (:witness, :center), inject = (:witness, :inject))

# The laser's a₀ and its energy are alternatives, and so are the read-out time and the run's steps: setting one drops the other.
const CASE_ALTERNATIVES = (a0 = :energy, energy = :a0, t_end = :steps, steps = :t_end)

"""
    case_with(c; kw...) -> LWFACase

The case `c` with the values of the keywords of [`born_problem`](@ref) and
[`trapped3d_problem`](@ref) (`ppl`, `ny`, `a0`, `dopant`, `ppc`, `courant`, ...) in their places.
`a0` and `energy` are alternatives, and so are `t_end` and `steps`: setting one drops the other, and
a call takes at most one of each pair.
"""
function case_with(c::LWFACase; kw...)
    haskey(kw, :a0) && haskey(kw, :energy) && throw(ArgumentError("a0 follows from the energy: pass one of a0 and energy"))
    haskey(kw, :t_end) && haskey(kw, :steps) && throw(ArgumentError("the steps follow from t_end: pass one of t_end and steps"))
    for (k, v) in pairs(kw)
        haskey(CASE_KEYWORDS, k) || throw(ArgumentError("no case keyword $k; the keywords are $(join(keys(CASE_KEYWORDS), ", "))"))
        part, key = CASE_KEYWORDS[k]
        old = getfield(c, part)
        old === nothing && throw(ArgumentError("the case $(c.name) has no $part, so it takes no keyword $k"))
        k === :ramp && haskey(old, :profile) && throw(ArgumentError("the case $(c.name)'s plasma follows a density table (`profile`), so it takes no keyword ramp"))
        haskey(CASE_ALTERNATIVES, k) && (old = Base.structdiff(old, NamedTuple{(CASE_ALTERNATIVES[k],)}((nothing,))))
        c = with_part(c, part, merge(old, NamedTuple{(key,)}((v,))))
    end
    return c
end

# The laser's a₀: the case's, or the one at which the pulse carries the case's energy.
function case_a0(L)
    haskey(L, :a0) && haskey(L, :energy) && throw(ArgumentError("the laser has both a0 and energy; a0 follows from the energy"))
    return haskey(L, :energy) ? a0_for_energy(L.duration, L.waist; energy = L.energy) : L.a0
end

# A number's value in Float64, without the derivatives of a dual, nested ones too (a Hessian's).
plain_value(x::ForwardDiff.Dual) = plain_value(ForwardDiff.value(x))
plain_value(x::Real) = Float64(x)

# The steps of a run at the time step `dt`: the case's, or those that reach its read-out time.
function case_steps(Ti, dt)
    haskey(Ti, :steps) && haskey(Ti, :t_end) && throw(ArgumentError("the run has both steps and t_end; the steps follow from t_end"))
    return haskey(Ti, :steps) ? Int(Ti.steps) : ceil(Int, Ti.t_end / plain_value(dt))
end

"The box of a case's optimizer over its free parameters, in physical units, with their scales: `(; lo, hi, scale)` from its `optimization`."
case_box(case) = (o = case.optimization; (lo = collect(o.lo), hi = collect(o.hi), scale = [o.scale[findfirst(==(n), o.parameters)] for n in o.free]))

# The dopant's density: the case's, or its fraction of the plasma's (the fraction in the
# density's own precision, so that a dual of Float32 stays one).
function case_dopant_density(D, P)
    haskey(D, :density) && haskey(D, :fraction) && throw(ArgumentError("the dopant has both density and fraction"))
    haskey(D, :density) && return D.density
    return convert(typeof(float(ForwardDiff.value(P.density))), D.fraction) * P.density
end

"""
    EMProblem(case::LWFACase; float = Float64, shape = nothing, plasma = true, dopant = true, levels = nothing, envelope = nothing) -> EMProblem

The problem of a case. Of a 2D case at a resolution (a `grid` of `cells_per_wavelength`): a window `cells_per_wavelength` cells per λ₀ along x and the rows of
Δy = λ₀/`y_cells_per_wavelength` divided by `y_refine` along y, its laser, the plasma's
electrons behind their density ramp, and the dopant's field ionization when the case has one.
The element type is `float`, with every plain float of the laser and the densities taken in it,
or that number's own type when it is a dual (a dual of `float` keeps the run in `float`). With
`shape = (; profile, envelope)` of [`PulseShapes`](@ref) (and optionally a carrier `phase`) the
laser is a [`ShapedLaser`](@ref) of that profile and envelope at the case's a₀, delay and focus
in place of the Gaussian (`waist` and `duration` then unused, WP-087). The Gaussian takes the
laser's carrier-envelope `phase` when the case has one (the keyword `phase`, WP-104; 0 otherwise);
with `shape` the case must have none, nor an `envelope`, the time of the Gaussian's envelope
(`"axis"`, the default, or `"wavefront"`, as in a case run in other codes too). A 3D case likewise, with Δz and `z_rows` along z
(`trapped-3d.toml`, WP-084), and without a carrier phase.
"""
function resolution_problem(case::LWFACase{2}; float::Type{<:AbstractFloat} = Float64, shape = nothing)
    G, L, P, D, W = case.grid, case.laser, case.plasma, case.dopant, case.witness
    ppl, ycpl, ny, extend = G.cells_per_wavelength, G.y_cells_per_wavelength, G.y_refine, G.extend_wavelengths
    for (k, v) in pairs((; ppl, y_cells_per_wavelength = ycpl, ny, extend, rows = G.rows))
        v isa Integer || throw(ArgumentError("$k must be an integer, got $(repr(v))"))
    end
    ppl % ycpl == 0 || throw(ArgumentError("ppl must be a multiple of $ycpl to keep Δy = λ₀/$ycpl, got $ppl"))
    ny >= 1 || throw(ArgumentError("ny must be at least 1, got $ny"))
    extend >= 0 || throw(ArgumentError("extend must be at least 0, got $extend"))
    # the witness's places are measured from the back edge, which `extend` moves away from the pulse
    W === nothing || extend == 0 || throw(ArgumentError("the case $(case.name): a case with a witness bunch has extend_wavelengths = 0"))
    shape === nothing || !haskey(L, :envelope) || throw(ArgumentError("a shaped laser has no `envelope` time (the case's laser `envelope`)"))
    a0 = case_a0(L)
    dopant = D === nothing ? nothing : case_dopant_density(D, P)
    base(x) = x isa AbstractFloat ? float : typeof(x)
    shaped = shape === nothing ? () : (PulseShapes.parameter_values(shape.profile)..., PulseShapes.parameter_values(shape.envelope)...)
    densities = dopant === nothing ? (P.density,) : (dopant, P.density)
    phase = get(L, :phase, 0.0)
    shape === nothing || !haskey(L, :phase) ||
        throw(ArgumentError("a shaped laser takes its carrier phase from `shape.phase`, not from the case's laser `phase`"))
    T = promote_type(base(a0), map(base, densities)..., map(base, profile_numbers(P))..., base(L.duration), base(L.waist), base(L.delay), base(L.focus), base(phase),
                     map(base, shaped)..., (W === nothing ? () : (base(W.center),))..., float)
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    hy = (ppl ÷ ycpl) * h / ny
    cells = ((G.length_wavelengths + extend) * ppl, G.rows * ny)
    dt = T(case.time.courant) / sqrt(1 / h^2 + 1 / hy^2)
    nsteps = case_steps(case.time, dt)
    hy64 = plain_value(hy)
    yc = cells[2] * hy64 / 2
    A = L.antenna
    position, center = max(A.cells, A.min_cells * A.cells_per_wavelength ÷ ppl) * (2 * T(π) / A.cells_per_wavelength), cells[2] * hy / 2
    pulse = shape === nothing ?
            GaussianLaser(; a0 = T(a0), waist = T(L.waist), duration = T(L.duration), delay = T(L.delay), focus = T(L.focus), phase = T(phase), position, center,
                          envelope = case_envelope(L)) :
            ShapedLaser(; a0 = T(a0), delay = T(L.delay), focus = T(L.focus), position, center, profile = PulseShapes.convert_eltype(T, shape.profile),
                        envelope = PulseShapes.convert_eltype(T, shape.envelope), phase = T(get(shape, :phase, 0)))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P.density), zero(T), (1, 0), P.particles_per_cell, z3, z3, 1)
    ion = nothing
    if D !== nothing
        levels = case_levels(T, D, L.wavelength)
        s = D.section
        ion = FieldIonization(; density = T(dopant), levels, capacity = D.capacity, every = D.every, ppc = D.particles_per_cell,
                              rows = (yc - D.half_rows * ny * hy64, yc + D.half_rows * ny * hy64),
                              section = DopantSection(; start = T(s.start), stop = T(s.stop), ramp = T(s.ramp)))
    end
    witness = W === nothing ? nothing :
              WitnessBunch(; inject = W.inject, region = (W.region, (yc - W.half_rows * hy64, yc + W.half_rows * hy64)), ppc = W.particles_per_cell,
                           momentum = T(W.momentum), center = (T(W.center), T(yc)), length = T(W.length))
    return EMProblem(case.name, (cells[1] * h, cells[2] * hy), cells, dt, nsteps, (e,), 1, (1, 0);
                     lasers = (pulse,), boundaries = (:window, Symbol(G.transverse)), window = MovingWindow(; start = T(case.window.start) + extend * 2 * T(π)),
                     profile = case_profile(T, P), ionization = ion, witness)
end

"""
The problem of a 3D case at a resolution, as of a 2D one: Δx = λ₀/`cells_per_wavelength`, Δy =
λ₀/`y_cells_per_wavelength` and Δz = λ₀/`z_cells_per_wavelength`, both divided by `y_refine` on
`rows` and `z_rows` times as many cells; the laser's centre on the box's axis, the dopant in a
tube of `half_rows` rows of the base Δy and Δz about it. Every number of the laser and the
densities is taken in the element type before a₀ follows from the energy, and the dopant's
fraction is taken in it, as the 3D case of WP-084 was built (`trapped3d_problem`, T-1247).

With `mirror = "z"` in the case's grid the problem is the half of the box above its middle plane in z (WP-125):
half the cells along z, that plane at the grid's z = 0 as a mirror (`EMProblem`'s boundary `:mirror`), with
the laser's centre and the dopant's tube on it. The pulse must be symmetric about the plane, which one polarized along y is
without the wavefront's modes odd in z.
"""
function resolution_problem(case::LWFACase{3}; float::Type{<:AbstractFloat} = Float64, shape = nothing)
    G, L, P, D = case.grid, case.laser, case.plasma, case.dopant
    haskey(G, :z_cells_per_wavelength) && haskey(G, :z_rows) ||
        throw(ArgumentError("the case $(case.name): a 3D case has z_cells_per_wavelength and z_rows"))
    ppl, ycpl, zcpl, nt = G.cells_per_wavelength, G.y_cells_per_wavelength, G.z_cells_per_wavelength, G.y_refine
    for (k, v) in pairs((; ppl, y_cells_per_wavelength = ycpl, z_cells_per_wavelength = zcpl, y_refine = nt, rows = G.rows, z_rows = G.z_rows,
                          length_wavelengths = G.length_wavelengths))
        v isa Integer || throw(ArgumentError("$k must be an integer, got $(repr(v))"))
    end
    ppl % ycpl == 0 && ppl % zcpl == 0 ||
        throw(ArgumentError("ppl must be a multiple of $ycpl and $zcpl to keep Δy = λ₀/$ycpl and Δz = λ₀/$zcpl, got $ppl"))
    nt >= 1 || throw(ArgumentError("y_refine must be at least 1, got $nt"))
    G.extend_wavelengths == 0 || throw(ArgumentError("the case $(case.name): a 3D case has extend_wavelengths = 0"))
    haskey(L, :phase) && throw(ArgumentError("the case $(case.name): a 3D case has no carrier phase yet (WP-104 added it in 2D)"))
    shape === nothing || !haskey(L, :envelope) || throw(ArgumentError("a shaped laser has no `envelope` time (the case's laser `envelope`)"))
    haskey(L, :a0) && haskey(L, :energy) && throw(ArgumentError("the laser has both a0 and energy; a0 follows from the energy"))
    base(x) = x isa AbstractFloat ? float : typeof(x)
    shaped = shape === nothing ? () : (PulseShapes.parameter_values(shape.profile)..., PulseShapes.parameter_values(shape.envelope)...)
    T = promote_type(base(L.duration), base(L.waist), base(L.focus), base(L.delay), base(P.density), map(base, profile_numbers(P))..., (haskey(L, :a0) ? (base(L.a0),) : ())...,
                     map(base, shaped)..., float)
    R(x) = x isa AbstractFloat ? T(x) : convert(T, x)
    a0 = haskey(L, :a0) ? R(L.a0) : a0_for_energy3(R(L.duration), R(L.waist); energy = convert(T, L.energy))
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    hy, hz = 2 * T(π) / ycpl / nt, 2 * T(π) / zcpl / nt
    mirror = get(G, :mirror, nothing)
    mirror in (nothing, "z") || throw(ArgumentError("the case $(case.name): grid.mirror = $(repr(mirror)); the pulse is polarized along y, so the mirror plane is \"z\""))
    half = mirror !== nothing
    half && G.transverse != "open" && throw(ArgumentError("the case $(case.name): a mirror plane needs grid.transverse = \"open\", got $(repr(G.transverse))"))
    half && isodd(G.z_rows * nt) && throw(ArgumentError("the case $(case.name): a mirror plane needs an even number of layers along z, got $(G.z_rows * nt)"))
    cells = (G.length_wavelengths * ppl, G.rows * nt, half ? G.z_rows * nt ÷ 2 : G.z_rows * nt)
    dt = T(case.time.courant) / sqrt(1 / h^2 + (1 / hy^2 + 1 / hz^2))
    nsteps = case_steps(case.time, dt)
    yc, zc = cells[2] * plain_value(hy) / 2, half ? 0.0 : cells[3] * plain_value(hz) / 2
    A = L.antenna
    position = max(A.cells, A.min_cells * A.cells_per_wavelength ÷ ppl) * (2 * T(π) / A.cells_per_wavelength)
    center = (cells[2] * hy / 2, half ? zero(T) : cells[3] * hz / 2)
    pulse = shape === nothing ?
            GaussianLaser(; a0, waist = R(L.waist), duration = R(L.duration), delay = R(L.delay), focus = R(L.focus), position, center,
                          envelope = case_envelope(L)) :
            ShapedLaser(; a0, delay = R(L.delay), focus = R(L.focus), position, center, profile = PulseShapes.convert_eltype(T, shape.profile),
                        envelope = PulseShapes.convert_eltype(T, shape.envelope), phase = R(get(shape, :phase, 0)))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), R(P.density), zero(T), (1, 0, 0), Tuple(P.particles_per_cell), z3, z3, 1)
    ion = nothing
    if D !== nothing
        haskey(D, :density) && haskey(D, :fraction) && throw(ArgumentError("the dopant has both density and fraction"))
        density = haskey(D, :density) ? R(D.density) : convert(T, D.fraction) * R(P.density)
        s = D.section
        ry, rz = D.half_rows * (2π / ycpl), D.half_rows * (2π / zcpl)
        ion = FieldIonization(; density, levels = case_levels(T, D, L.wavelength), capacity = D.capacity, every = D.every, ppc = Tuple(D.particles_per_cell),
                              rows = ((yc - ry, yc + ry), (half ? 0.0 : zc - rz, zc + rz)),
                              section = DopantSection(; start = T(s.start), stop = T(s.stop), ramp = T(s.ramp)))
    end
    return EMProblem(case.name, (cells[1] * h, cells[2] * hy, cells[3] * hz), cells, dt, nsteps, (e,), 1, (1, 0, 0);
                     lasers = (pulse,), boundaries = (:window, Symbol(G.transverse), half ? :mirror : Symbol(G.transverse)), window = MovingWindow(; start = T(case.window.start)),
                     profile = case_profile(T, P), ionization = ion)
end

"""
The rate laws a case's dopant may name (WP-101), each building one level per entry of `levels`:

- `"adk"`: [`adk_level`](@ref), the tunnelling rate with FBPIC's conventions (l* from the neutral
  atom, one electron per level) and no barrier suppression, the rate of WP-059 to WP-065.
- `"tong-lin"`: [`tong_lin_level`](@ref), the tunnelling rate times Tong and Lin's
  barrier-suppression factor, with the conventions its α were fitted with (l* = 0, both 1s
  electrons of a helium-like ion counted). It needs an α for each level: `tong_lin.toml` has
  hydrogen-like and helium-like ions (nitrogen's K shell, levels 6 and 7), and any other level
  is an `ArgumentError` when the problem is built.

For N⁵⁺ in a vacuum pulse of a₀ = 1.7 to 2.2 at 0.8 µm, `"tong-lin"` releases within 5.3 % of what
the MCTDHF rates of Lötstedt et al. release, `"adk"` from 14 % less to 2 % more (T-1361).
"""
const CASE_LAWS = ("adk", "tong-lin")

"The dopant's rate law, checked against [`CASE_LAWS`](@ref)."
function case_law(D)
    law = D.law
    law in CASE_LAWS || throw(ArgumentError("[dopant] law = $(repr(law)): a case's rate law is one of $(join(map(repr, CASE_LAWS), ", "))"))
    return law
end

"""
    case_levels(T, dopant, wavelength) -> Tuple

The ionization levels of a case's `dopant` table in element type `T` for a laser of vacuum
`wavelength` (m), by its `law` ([`CASE_LAWS`](@ref)), each with the table's `cutoff`.
"""
function case_levels(::Type{T}, D, wavelength) where {T}
    el, law = Symbol(D.element), case_law(D)
    law == "adk" && return map(l -> adk_level(T, el, l; wavelength, cutoff = D.cutoff), D.levels)
    return map(l -> tong_lin_level(T, el, l; wavelength, cutoff = D.cutoff), D.levels)
end

"""
The particles' gathers a case may name (WP-101): `"compensated"` (the default), a
`CompensatedGather` at the laser's wavenumber (WP-067), which gives the particles and the
ionization rates back the laser field that the particle shape removes, or `"plain"`, the grid's
fields (the runs of WP-064 and WP-065, and the cross-code comparisons, whose codes gather that
way). The compensation is made for Yee's laser: with M4 it overshoots the converged J (WP-095),
so a study that changes the solver names its gather.
"""
const CASE_GATHERS = (compensated = CompensatedGather(; k = 1), plain = nothing)

# The gather a case's file need not name: compensated, but the grid's fields in a case run in other codes too, as they gather.
default_gather(other_codes::Bool) = other_codes ? "plain" : "compensated"

"The particles' gather of a case's `numerics` table ([`CASE_GATHERS`](@ref))."
function case_gather(case::LWFACase)
    g = get(case.numerics, :gather, default_gather(case.codes !== nothing))
    g isa AbstractString && haskey(CASE_GATHERS, Symbol(g)) ||
        throw(ArgumentError("[numerics] gather = $(repr(g)): a case's gather is one of $(join(map(k -> repr(String(k)), keys(CASE_GATHERS)), ", "))"))
    return CASE_GATHERS[Symbol(g)]
end

function ParticleMeshElectromagnetic.EMProblem(case::LWFACase; float::Type{<:AbstractFloat} = Float64, shape = nothing,
                                               plasma::Bool = true, dopant::Bool = true, levels = nothing, envelope = nothing)
    case.pulse === nothing ||
        throw(ArgumentError("the case $(case.name) has a shaped pulse, whose a₀ follows from its energy: pulse_problem (2D) or pulse3_problem (3D) builds it"))
    if case.codes === nothing
        plasma && dopant && levels === nothing && envelope === nothing ||
            throw(ArgumentError("the case $(case.name): `plasma`, `dopant`, `levels` and `envelope` are for a case run in other codes too (one with [codes])"))
        G, Ti, L = case.grid, case.time, case.laser
        for (part, k) in ((G, :origin), (G, :columns), (Ti, :outputs), (Ti, :fields_every),
                          (L, :polarization), (case.plasma, :seed))
            haskey(part, k) && throw(ArgumentError("the case $(case.name): `$k` is for a case run in other codes too (one with [codes])"))
        end
        if case isa LWFACase{2}
            for k in (:z_cells_per_wavelength, :z_rows, :mirror)
                haskey(G, k) && throw(ArgumentError("the case $(case.name): `$k` is for a 3D case"))
            end
        else
            case.witness === nothing || throw(ArgumentError("the case $(case.name): a 3D case has no witness bunch"))
        end
        return resolution_problem(case; float, shape)
    end
    shape === nothing || throw(ArgumentError("the case $(case.name): `shape` is for a case of ParticleMesh alone"))
    case.witness === nothing || throw(ArgumentError("the case $(case.name): a case run in other codes too has no witness bunch"))
    G = case.grid
    haskey(G, :mirror) && throw(ArgumentError("the case $(case.name): a case run in other codes too has no `mirror`"))
    G.y_refine == 1 && G.extend_wavelengths == 0 ||
        throw(ArgumentError("the case $(case.name): a case run in other codes too has y_refine = 1 and extend_wavelengths = 0"))
    origin = get(G, :origin, "box")
    origin == "box" && return box_problem(case, float; plasma, dopant, levels, envelope)
    if origin == "injection_plane"
        case.dopant === nothing && levels === nothing ||
            throw(ArgumentError("the case $(case.name): a case with x = 0 on the injection plane has no dopant"))
        return injection_problem(case, float; plasma, envelope)
    end
    throw(ArgumentError("the case $(case.name): grid origin $(repr(origin)), \"box\" or \"injection_plane\""))
end

"""
    crosscode_grid(case) -> (; h, cells, antenna)

The grid of a case run in other codes too, in Float64 as those codes take it: the spacings `h`
(Δx = λ₀/`cells_per_wavelength`, Δy and in 3D Δz likewise), the `cells` of the window (with
`origin = "injection_plane"` those ahead of that plane), and the `antenna`'s columns at Δx.
"""
function crosscode_grid(case::LWFACase{N}) where {N}
    G, A = case.grid, case.laser.antenna
    for k in (:cells_per_wavelength, :y_cells_per_wavelength, haskey(G, :columns) ? :columns : :length_wavelengths, :rows)
        getfield(G, k) isa Integer || throw(ArgumentError("grid.$k must be an integer, got $(repr(getfield(G, k)))"))
    end
    ppl = G.cells_per_wavelength
    N == 3 && !(haskey(G, :z_cells_per_wavelength) && haskey(G, :z_rows)) &&
        throw(ArgumentError("the case $(case.name): a 3D case has z_cells_per_wavelength and z_rows"))
    h = N == 2 ? (2π / ppl, 2π / G.y_cells_per_wavelength) : (2π / ppl, 2π / G.y_cells_per_wavelength, 2π / G.z_cells_per_wavelength)
    nx = haskey(G, :columns) ? G.columns : G.length_wavelengths * ppl
    cells = N == 2 ? (nx, G.rows) : (nx, G.rows, Int(G.z_rows))
    A.cells * ppl % A.cells_per_wavelength == 0 ||
        throw(ArgumentError("the antenna's $(A.cells) cells of λ₀/$(A.cells_per_wavelength) are no whole number of λ₀/$ppl"))
    return (; h, cells, antenna = A.cells * ppl ÷ A.cells_per_wavelength)
end

# The laser's polarization angle in the simulation plane, and its envelope's time (A5's
# `polarization` and `envelope`: "wavefront", the pulse of all three codes, or "axis",
# ParticleMesh's default when the key is absent).
case_polarization(L) = get(L, :polarization, "y") == "y" ? 0.0 : throw(ArgumentError("polarization $(L.polarization): only \"y\" is matched"))
function case_envelope(L)
    e = get(L, :envelope, "axis")
    return e == "wavefront" ? WavefrontTime() : e == "axis" ? AxisTime() : throw(ArgumentError("laser.envelope = $e: \"wavefront\" or \"axis\""))
end

"""
The dopant's ionization levels of a case run in other codes too: each made in Float64 by its
`law` ([`case_levels`](@ref)) and taken in `T` (`level_as`).
"""
case_dopant_levels(::Type{T}, case) where {T} =
    map(l -> level_as(T, l), case_levels(Float64, merge(case.dopant, (; cutoff = Float64(case.dopant.cutoff), levels = Int.(case.dopant.levels))),
                                         case.laser.wavelength))

# A case run in other codes too with x = 0 at the box's back edge (the ionization cases of WP-081
# and WP-082, 2D or 3D): the run's steps reach `t_end` in `outputs` equal parts, the antenna sits
# its columns into the box, the dopant on `half_rows` around the axis. `plasma =
# false` leaves the electrons and the dopant out, `dopant = false` the dopant; `levels` replaces
# the dopant's levels (another code's rate convention), `envelope` the laser's.
function box_problem(case, ::Type{T}; plasma, dopant, levels, envelope) where {T}
    g, L, P, D = case.grid, case.laser, case.plasma, case.dopant
    (; h, cells, antenna) = crosscode_grid(case)
    N = length(cells)
    dx, dy = h[1], h[2]
    dz = N == 3 ? h[3] : dy
    dt = Float64(case.time.courant) / sqrt(sum(1 ./ h .^ 2))
    nout = Int(case.time.outputs)
    steps = round(Int, ceil(Int, Float64(case.time.t_end) / dt) / nout) * nout
    all(iseven, cells[2:end]) || throw(ArgumentError("the axis must be a node row: an even number of transverse cells, got $cells"))
    na = antenna
    yc, zc = cells[2] * dy / 2, N == 3 ? cells[3] * dz / 2 : 0.0
    z3 = (zero(T), zero(T), zero(T))
    center = N == 2 ? T(yc) : (T(yc), T(zc))
    pulse = GaussianLaser(; a0 = T(L.a0), waist = T(L.waist), duration = T(L.duration), delay = T(L.delay),
                          focus = T(L.focus), position = na * (T(2) * T(π) / T(g.cells_per_wavelength)), center,
                          polarization = T(case_polarization(L)), envelope = envelope === nothing ? case_envelope(L) : envelope)
    ppc = Tuple(Int.(P.particles_per_cell))
    length(ppc) == N || throw(ArgumentError("plasma.particles_per_cell needs $N entries, got $ppc"))
    kmode = ntuple(i -> i == 1 ? 1 : 0, N)
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P.density), zero(T), kmode, ppc, z3, z3, 1)
    ion = nothing
    if plasma && dopant && D !== nothing
        r = Int(D.half_rows) * dy
        rows = (yc - r, yc + r)
        rz = N == 3 ? Int(D.half_rows) * dz : 0.0
        s = D.section
        ion = FieldIonization(; density = T(D.density), levels = levels === nothing ? case_dopant_levels(T, case) : levels,
                              capacity = Int(D.capacity), every = Int(D.every), ppc = Tuple(Int.(D.particles_per_cell)),
                              rows = N == 2 ? rows : (rows, (zc - rz, zc + rz)),
                              section = DopantSection(; start = T(Float64(s.start)), stop = T(Float64(s.stop)), ramp = T(Float64(s.ramp))))
    end
    hT = T.(h)
    box = ntuple(i -> cells[i] * hT[i], N)
    boundaries = (:window, ntuple(_ -> Symbol(g.transverse), N - 1)...)
    return EMProblem(case.name, box, cells, T(dt), steps, plasma ? (e,) : (), Int(get(P, :seed, 1)), kmode;
                     lasers = (pulse,), boundaries, window = MovingWindow(; start = T(case.window.start)),
                     profile = DensityRamp(; vacuum = T(P.vacuum), ramp = T(P.ramp)), ionization = ion)
end

# A 2D case run in other codes too with x = 0 on the laser's injection plane (A5's case): the
# box holds the antenna's columns behind that plane, the run takes the case's `steps`.
function injection_problem(case, ::Type{T}; plasma, envelope) where {T}
    case isa LWFACase{2} || throw(ArgumentError("the case $(case.name): a case with x = 0 on the injection plane is 2D"))
    g, L, P = case.grid, case.laser, case.plasma
    (; h, cells, antenna) = crosscode_grid(case)
    dx, dy = h
    nx, ny = cells
    na = antenna
    dt = Float64(case.time.courant) / sqrt(1 / dx^2 + 1 / dy^2)
    iseven(ny) || throw(ArgumentError("the axis must be a node row: an even number of transverse cells, got $ny"))
    xa, yc = na * dx, ny * dy / 2
    laser = GaussianLaser(; a0 = T(L.a0), waist = T(L.waist), duration = T(L.duration), delay = T(L.delay),
                          focus = T(L.focus + xa), position = T(xa), center = T(yc),
                          polarization = T(case_polarization(L)), envelope = envelope === nothing ? case_envelope(L) : envelope)
    z = (zero(T), zero(T), zero(T))
    e = SpeciesDescription{T}(:electron, -one(T), one(T), T(P.density), zero(T), (1, 0), Tuple(Int.(P.particles_per_cell)), z, z, 1)
    n = (nx + na, ny)
    return EMProblem(case.name, (T(n[1] * dx), T(n[2] * dy)), n, T(dt), Int(case.time.steps), plasma ? (e,) : (),
                     Int(get(P, :seed, 1)), (1, 0); lasers = (laser,), boundaries = (:window, Symbol(g.transverse)),
                     window = MovingWindow(; start = T(case.window.start)),
                     profile = DensityRamp(; vacuum = T(P.vacuum + xa), ramp = T(P.ramp)))
end

const CASE_MODES = (reference = Reference(),)

"""
    EMNumerics(case::LWFACase; gather = :case, mode = nothing, solver = Yee(), particle_shape = nothing, tile = 0) -> EMNumerics

The numerics of a case: its mode (`mode` replaces it), the field `solver`, the PMLs it names: of `pml_cells`
(times `y_refine`) at the transverse edges, and of `back_pml_wavelengths` (at least
`back_pml_min_cells` cells) at the window's back; and the particles' gather: the case's
([`case_gather`](@ref)) with `gather = :case`, otherwise the one given, the grid's fields
(`nothing`) or a `CompensatedGather` (WP-067). `particle_shape` replaces the module's default
particle shape (`Quadratic`), e.g. by `Linear` (WP-104). `tile` is the module's: how the current adds the particles (WP-122).
"""
function ParticleMeshElectromagnetic.EMNumerics(case::LWFACase; gather = :case, mode = nothing, solver = Yee(), particle_shape = nothing, tile = 0)
    n, G = case.numerics, case.grid
    gather === :case && (gather = case_gather(case))
    name = Symbol(n.mode)
    haskey(CASE_MODES, name) || throw(ArgumentError("numerics mode $(repr(n.mode)): a case runs in $(join(map(repr ∘ String, keys(CASE_MODES)), ", "))"))
    mode = mode === nothing ? CASE_MODES[name] : mode
    absorber = haskey(n, :pml_cells) ? PML(; cells = Int(n.pml_cells) * G.y_refine) : nothing
    back_absorber = haskey(n, :back_pml_wavelengths) ?
                    PML(; cells = max(Int(get(n, :back_pml_min_cells, 0)), round(Int, n.back_pml_wavelengths * G.cells_per_wavelength))) : nothing
    shape = particle_shape === nothing ? (;) : (; shape = particle_shape)
    return EMNumerics(; mode, solver, absorber, back_absorber, gather, tile, shape...)
end
