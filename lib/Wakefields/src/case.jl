# The case type and its files (WP-092): one value that holds everything a run of an LWFA case
# needs, read from a versioned TOML file and built into the module's problem and numerics.

"""
    LWFACase{N}

A laser-wakefield case in `N` dimensions, in the units of A1, as [`read_case`](@ref) reads it
from a file of the schema `"wakefields-1"`. Its parts are named tuples with the keys of the
file's tables (arrays become tuples, inline tables named tuples):

- `grid`: `cells_per_wavelength` along x, `y_cells_per_wavelength` (the cells of the base Δy per
  λ₀), `length_wavelengths` of the window, `rows` along y at the base Δy, `y_refine` (that many
  times the rows at the same width, 1 by default), `extend_wavelengths` (whole wavelengths added
  behind the window, its start delayed by as much, 0 by default) and `transverse` (`"open"`).
- `time`: `courant` and the read-out time `t_end`.
- `laser`: `duration`, `waist`, `delay` and `focus` of a `GaussianLaser`, the vacuum
  `wavelength` in m (for the ionization rates), the `antenna`'s offset from the back edge as
  `(; cells, cells_per_wavelength, min_cells)`, and either `a0` or the `energy` per unit length
  in z that the pulse carries, from which a₀ follows ([`a0_for_energy`](@ref)).
- `window`: the moving window's `start`.
- `plasma`: `density`, the `vacuum` ahead of the `ramp`, and `particles_per_cell`.
- `dopant`, or `nothing` without one: the `element` and its ionization `levels`, their rate
  `law` ([`case_levels`](@ref): `"adk"`, the default, or `"tong-lin"`), the rate's `cutoff`,
  either a `density` or a `fraction` of the plasma's, the `section` along x as
  `(; start, stop, ramp)`, `half_rows` around the axis (at `y_refine = 1`),
  `particles_per_cell`, the born electrons' `capacity` and the ionization's `every`.
- `objective`: the position weight `fade`, the momentum `u_fast` of the tables, and for an
  objective over trapped electrons the trapping weight `rise`.
- `numerics`: `mode` (`"reference"`), `pml_cells` at the y edges (times `y_refine`), at the
  window's back `back_pml_wavelengths`, at least `back_pml_min_cells`, and the particles'
  `gather` ([`case_gather`](@ref): `"compensated"`, the default, or `"plain"`).
- `optimization`, or `nothing`: the `parameters` an optimizer sees, their `scale`, the `free`
  ones with their box `lo` and `hi`, and the study's `budgets` (a₀ at the base pulse).

`name`, `description` and `schema` are the file's. The cross-code cases of A5 and WP-081
(`scripts/lwfa/cases/`, schemas `"lwfa-proposal-1"` and `"lwfa-ionization-1"`) read into the
same type as their files lay them out: a `grid` of the given `dx`, `dy` (and `dz`), `cells`
and `antenna_cells`, with `origin` `"injection_plane"` (A5: x = 0 on the antenna plane, which
sits `antenna_cells` columns into the box) or `"box"` (x = 0 at the box's back edge), the
PMLs' `pml_cells` and `back_pml_cells` and the Smilei and PIConGPU keys beside them; a `time`
of `courant` with `steps` or with `t_end` and `outputs`; a laser `polarization` and
`envelope`; the dopant's `section` as `(; start, stop, ramp)`; and their `diagnostics` and
`comparison` tables as they are (`nothing` in a `"wakefields-1"` case). The laser's
`wavelength` is the file's `lambda0_um` in m. Their dopant has ADK's levels with FBPIC's
conventions and their particles gather the grid's fields, as the codes they are compared with do.

A study changes a case with Accessors' `@set`
(`@set case.grid.cells_per_wavelength = 16`), and a dual set into the laser or the densities
carries through to the problem (A3). [`EMProblem`](@ref) and [`EMNumerics`](@ref) of a case build
its run.
"""
struct LWFACase{N,G,Ti,L,W,P,D,O,M,Z,X,C}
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
    schema::String
    diagnostics::X
    comparison::C
end

const CASE_SCHEMA = "wakefields-1"

# Each table's keys: those it must have, those it may have (with their default, or `nothing` for
# none), and the pairs of which it has exactly one.
const CASE_TABLES = (
    grid = (need = ("cells_per_wavelength", "y_cells_per_wavelength", "length_wavelengths", "rows", "transverse"),
            may = (y_refine = 1, extend_wavelengths = 0), one = ()),
    time = (need = ("courant", "t_end"), may = (;), one = ()),
    laser = (need = ("duration", "waist", "delay", "focus", "wavelength", "antenna"), may = (;), one = (("a0", "energy"),)),
    window = (need = ("start",), may = (;), one = ()),
    plasma = (need = ("density", "vacuum", "ramp", "particles_per_cell"), may = (;), one = ()),
    dopant = (need = ("element", "levels", "cutoff", "section", "half_rows", "particles_per_cell", "capacity", "every"),
              may = (law = "adk",), one = (("density", "fraction"),)),
    objective = (need = ("fade", "u_fast"), may = (rise = nothing,), one = ()),
    numerics = (need = ("mode", "pml_cells", "back_pml_wavelengths", "back_pml_min_cells"), may = (gather = "compensated",), one = ()),
    optimization = (need = ("parameters", "scale", "free", "lo", "hi", "budgets"), may = (;), one = ()),
)
const OPTIONAL_TABLES = (:dopant, :optimization)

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

The case in the TOML file at `path`: of the schema `"wakefields-1"` ([`LWFACase`](@ref) lists
its tables and keys), or one of the cross-code schemas `"lwfa-proposal-1"` (A5) and
`"lwfa-ionization-1"` (WP-081), read as their files lay them out. In a `"wakefields-1"` file a
missing key, a key the schema does not know, or both or neither of a pair such as `a0` and
`energy` is an error that names the file and the table.
"""
read_case(path) = parse_case(TOML.parsefile(path); source = path)

"""
    parse_case(d; source = "case") -> LWFACase

The case of a parsed TOML dictionary `d`, as [`read_case`](@ref) reads it from a file; `source`
names it in the errors.
"""
function parse_case(d::AbstractDict; source = "case")
    schema = get(d, "schema", nothing)
    schema in LEGACY_SCHEMAS && return legacy_case(source, d)
    schema == CASE_SCHEMA ||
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
    c = LWFACase(Val(N), String(d["name"]), String(d["description"]), map(table, keys(CASE_TABLES))..., CASE_SCHEMA, nothing, nothing)
    try
        c.dopant === nothing || case_law(c.dopant)
        case_gather(c)
    catch err
        err isa ArgumentError ? throw(ArgumentError("$path: $(err.msg)")) : rethrow()
    end
    return c
end

const LEGACY_SCHEMAS = ("lwfa-proposal-1", "lwfa-ionization-1")

# A cross-code case as its file lays it out (see `LWFACase`).
function legacy_case(source, d)
    for k in ("name", "description", "lambda0_um", "grid", "time", "laser", "window", "plasma")
        haskey(d, k) || throw(ArgumentError("$source: the case needs `$k`"))
    end
    g = case_value(d["grid"])
    N = length(g.cells)
    N in (2, 3) || throw(ArgumentError("$source: a case is 2D or 3D, got $(length(g.cells)) cell counts"))
    grid = merge(g, (; origin = d["schema"] == "lwfa-proposal-1" ? "injection_plane" : "box"))
    laser = merge(case_value(d["laser"]), (; wavelength = Float64(d["lambda0_um"]) * 1e-6))
    dopant = nothing
    if haskey(d, "dopant")
        D = case_value(d["dopant"])
        s = D.section
        dopant = merge(D, (; section = (start = s[1], stop = s[2], ramp = s[3])))
    end
    numerics = (; mode = "reference")
    table(k) = haskey(d, k) ? case_value(d[k]) : nothing
    return LWFACase(Val(N), String(d["name"]), String(d["description"]), grid, case_value(d["time"]), laser, case_value(d["window"]),
                    case_value(d["plasma"]), dopant, nothing, numerics, nothing, String(d["schema"]), table("diagnostics"), table("comparison"))
end

const CASES_DIR = joinpath(dirname(@__DIR__), "cases")

"The path of the package's case file `name` (`\"born-2d\"`, `\"trapped-2d\"`), for [`read_case`](@ref) and a run's manifest."
case_file(name) = joinpath(CASES_DIR, name * ".toml")

# A copy of a case with one part replaced.
function with_part(c::LWFACase, part::Symbol, value)
    names = fieldnames(typeof(c))
    part in names || throw(ArgumentError("a case has no part $part"))
    return LWFACase(map(n -> n === part ? value : getfield(c, n), names)...)
end

# The short keywords of `born_problem` and `trapped_problem`, and where each sits in a case.
const CASE_KEYWORDS = (a0 = (:laser, :a0), energy = (:laser, :energy), duration = (:laser, :duration), waist = (:laser, :waist),
                       delay = (:laser, :delay), focus = (:laser, :focus), density = (:plasma, :density), ramp = (:plasma, :ramp),
                       dopant = (:dopant, :density), section = (:dopant, :section), capacity = (:dopant, :capacity), law = (:dopant, :law),
                       every = (:dopant, :every), ppl = (:grid, :cells_per_wavelength), ny = (:grid, :y_refine),
                       rows = (:grid, :rows), extend = (:grid, :extend_wavelengths), t_end = (:time, :t_end))

"The case `c` with the values of the keywords of [`born_problem`](@ref) (`ppl`, `ny`, `a0`, `dopant`, ...) in their places."
function case_with(c::LWFACase; kw...)
    for (k, v) in pairs(kw)
        haskey(CASE_KEYWORDS, k) || throw(ArgumentError("no case keyword $k; the keywords are $(join(keys(CASE_KEYWORDS), ", "))"))
        part, key = CASE_KEYWORDS[k]
        old = getfield(c, part)
        old === nothing && throw(ArgumentError("the case $(c.name) has no $part, so it takes no keyword $k"))
        c = with_part(c, part, merge(old, NamedTuple{(key,)}((v,))))
    end
    return c
end

# The laser's a₀: the case's, or the one at which the pulse carries the case's energy.
function case_a0(L)
    haskey(L, :a0) && haskey(L, :energy) && throw(ArgumentError("the laser has both a0 and energy; a0 follows from the energy"))
    return haskey(L, :energy) ? a0_for_energy(L.duration, L.waist; energy = L.energy) : L.a0
end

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
in place of the Gaussian (`waist` and `duration` then unused, WP-087).
"""
function resolution_problem(case::LWFACase{2}; float::Type{<:AbstractFloat} = Float64, shape = nothing)
    G, L, P, D = case.grid, case.laser, case.plasma, case.dopant
    ppl, ycpl, ny, extend = G.cells_per_wavelength, G.y_cells_per_wavelength, G.y_refine, G.extend_wavelengths
    for (k, v) in pairs((; ppl, ny, extend, rows = G.rows))
        v isa Integer || throw(ArgumentError("$k must be an integer, got $(repr(v))"))
    end
    ppl % ycpl == 0 || throw(ArgumentError("ppl must be a multiple of $ycpl to keep Δy = λ₀/$ycpl, got $ppl"))
    ny >= 1 || throw(ArgumentError("ny must be at least 1, got $ny"))
    extend >= 0 || throw(ArgumentError("extend must be at least 0, got $extend"))
    a0 = case_a0(L)
    dopant = D === nothing ? nothing : case_dopant_density(D, P)
    base(x) = x isa AbstractFloat ? float : typeof(x)
    shaped = shape === nothing ? () : (PulseShapes.parameter_values(shape.profile)..., PulseShapes.parameter_values(shape.envelope)...)
    densities = dopant === nothing ? (P.density,) : (dopant, P.density)
    T = promote_type(base(a0), map(base, densities)..., base(L.duration), base(L.waist), base(L.delay), base(L.focus), map(base, shaped)..., float)
    z3 = (zero(T), zero(T), zero(T))
    h = 2 * T(π) / ppl
    hy = (ppl ÷ ycpl) * h / ny
    cells = ((G.length_wavelengths + extend) * ppl, G.rows * ny)
    dt = T(case.time.courant) / sqrt(1 / h^2 + 1 / hy^2)
    nsteps = ceil(Int, case.time.t_end / Float64(ForwardDiff.value(dt)))
    hy64 = Float64(ForwardDiff.value(hy))
    yc = cells[2] * hy64 / 2
    A = L.antenna
    position, center = max(A.cells, A.min_cells * A.cells_per_wavelength ÷ ppl) * (2 * T(π) / A.cells_per_wavelength), cells[2] * hy / 2
    pulse = shape === nothing ?
            GaussianLaser(; a0 = T(a0), waist = T(L.waist), duration = T(L.duration), delay = T(L.delay), focus = T(L.focus), position, center) :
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
    return EMProblem(case.name, (cells[1] * h, cells[2] * hy), cells, dt, nsteps, (e,), 1, (1, 0);
                     lasers = (pulse,), boundaries = (:window, Symbol(G.transverse)), window = MovingWindow(; start = T(case.window.start) + extend * 2 * T(π)),
                     profile = DensityRamp(; vacuum = T(P.vacuum), ramp = T(P.ramp)), ionization = ion)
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

"The particles' gather of a case's `numerics` table ([`CASE_GATHERS`](@ref))."
function case_gather(case::LWFACase)
    haskey(case.numerics, :gather) || return nothing     # a cross-code case: its codes gather the grid's fields
    g = case.numerics.gather
    g isa AbstractString && haskey(CASE_GATHERS, Symbol(g)) ||
        throw(ArgumentError("[numerics] gather = $(repr(g)): a case's gather is one of $(join(map(k -> repr(String(k)), keys(CASE_GATHERS)), ", "))"))
    return CASE_GATHERS[Symbol(g)]
end

function ParticleMeshElectromagnetic.EMProblem(case::LWFACase; float::Type{<:AbstractFloat} = Float64, shape = nothing,
                                               plasma::Bool = true, dopant::Bool = true, levels = nothing, envelope = nothing)
    if haskey(case.grid, :cells_per_wavelength)
        case isa LWFACase{2} || throw(ArgumentError("the case $(case.name): a case at a resolution is 2D"))
        plasma && dopant && levels === nothing && envelope === nothing ||
            throw(ArgumentError("the case $(case.name): `plasma`, `dopant`, `levels` and `envelope` are for a case on a given grid"))
        return resolution_problem(case; float, shape)
    end
    shape === nothing || throw(ArgumentError("the case $(case.name): `shape` is for a case at a resolution"))
    origin = case.grid.origin
    origin == "box" && return box_problem(case, float; plasma, dopant, levels, envelope)
    if origin == "injection_plane"
        case.dopant === nothing && levels === nothing ||
            throw(ArgumentError("the case $(case.name): a case with x = 0 on the injection plane has no dopant"))
        return injection_problem(case, float; plasma, envelope)
    end
    throw(ArgumentError("the case $(case.name): grid origin $(repr(origin)), \"box\" or \"injection_plane\""))
end

# The laser's polarization angle in the simulation plane, and its envelope's time (A5's
# `polarization` and `envelope`: "wavefront", the pulse of all three codes, or "axis",
# ParticleMesh's default when the key is absent).
case_polarization(L) = L.polarization == "y" ? 0.0 : throw(ArgumentError("polarization $(L.polarization): only \"y\" is matched"))
function case_envelope(L)
    e = get(L, :envelope, "axis")
    return e == "wavefront" ? WavefrontTime() : e == "axis" ? AxisTime() : throw(ArgumentError("laser.envelope = $e: \"wavefront\" or \"axis\""))
end

"""
The dopant's ionization levels of a case on a given grid: each made in Float64 from the
element's ionization energy at the laser's wavelength and taken in `T` (`level_as`).
"""
case_adk_levels(::Type{T}, case) where {T} =
    Tuple(map(z -> level_as(T, adk_level(Float64, Symbol(case.dopant.element), Int(z);
                                                                     wavelength = case.laser.wavelength, cutoff = Float64(case.dopant.cutoff))),
              case.dopant.levels))

# A case on a given grid with x = 0 at the box's back edge (the ionization cases of WP-081 and
# WP-082, 2D or 3D): the run's steps reach `t_end` in `outputs` equal parts, the antenna sits
# `antenna_cells` columns into the box, the dopant on `half_rows` around the axis. `plasma =
# false` leaves the electrons and the dopant out, `dopant = false` the dopant; `levels` replaces
# the dopant's levels (another code's rate convention), `envelope` the laser's.
function box_problem(case, ::Type{T}; plasma, dopant, levels, envelope) where {T}
    g, L, P, D = case.grid, case.laser, case.plasma, case.dopant
    cells = Tuple(Int.(g.cells))
    N = length(cells)
    dx, dy = Float64(g.dx), Float64(g.dy)
    dz = N == 3 ? Float64(get(g, :dz, dy)) : dy
    h = N == 2 ? (dx, dy) : (dx, dy, dz)
    dt = Float64(case.time.courant) / sqrt(sum(1 ./ h .^ 2))
    nout = Int(case.time.outputs)
    steps = round(Int, ceil(Int, Float64(case.time.t_end) / dt) / nout) * nout
    all(iseven, cells[2:end]) || throw(ArgumentError("the axis must be a node row: an even number of transverse cells, got $cells"))
    na = Int(g.antenna_cells)
    yc, zc = cells[2] * dy / 2, N == 3 ? cells[3] * dz / 2 : 0.0
    z3 = (zero(T), zero(T), zero(T))
    center = N == 2 ? T(yc) : (T(yc), T(zc))
    pulse = GaussianLaser(; a0 = T(L.a0), waist = T(L.waist), duration = T(L.duration), delay = T(L.delay),
                          focus = T(L.focus), position = na * (T(2) * T(π) / T(round(Int, 2π / dx))), center,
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
        ion = FieldIonization(; density = T(D.density), levels = levels === nothing ? case_adk_levels(T, case) : levels,
                              capacity = Int(get(D, :capacity, 400_000)), every = 1, ppc = Tuple(Int.(D.particles_per_cell)),
                              rows = N == 2 ? rows : (rows, (zc - rz, zc + rz)),
                              section = DopantSection(; start = T(Float64(s.start)), stop = T(Float64(s.stop)), ramp = T(Float64(s.ramp))))
    end
    hT = T.(h)
    box = ntuple(i -> cells[i] * hT[i], N)
    boundaries = (:window, ntuple(_ -> Symbol(g.transverse), N - 1)...)
    return EMProblem(case.name, box, cells, T(dt), steps, plasma ? (e,) : (), Int(P.seed), kmode;
                     lasers = (pulse,), boundaries, window = MovingWindow(; start = T(case.window.start)),
                     profile = DensityRamp(; vacuum = T(P.vacuum), ramp = T(P.ramp)), ionization = ion)
end

# A 2D case on a given grid with x = 0 on the laser's injection plane (A5's case): the box
# holds `antenna_cells` columns behind that plane, the run takes the file's `steps`.
function injection_problem(case, ::Type{T}; plasma, envelope) where {T}
    case isa LWFACase{2} || throw(ArgumentError("the case $(case.name): a case with x = 0 on the injection plane is 2D"))
    g, L, P = case.grid, case.laser, case.plasma
    dx, dy = Float64(g.dx), Float64(g.dy)
    nx, ny = Int.(g.cells)
    na = Int(g.antenna_cells)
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
                     Int(P.seed), (1, 0); lasers = (laser,), boundaries = (:window, Symbol(g.transverse)),
                     window = MovingWindow(; start = T(case.window.start)),
                     profile = DensityRamp(; vacuum = T(P.vacuum + xa), ramp = T(P.ramp)))
end

const CASE_MODES = (reference = Reference(),)

"""
    EMNumerics(case::LWFACase; gather = :case, mode = nothing) -> EMNumerics

The numerics of a case: its mode (`mode` replaces it), its PMLs, and the particles' gather. A
case at a resolution has PMLs of `pml_cells` (times `y_refine`) at the y edges and of
`back_pml_wavelengths` (at least `back_pml_min_cells` cells) at the window's back; a case on a
given grid has those of `pml_cells` and `back_pml_cells` where its file names them. The gather is
the case's ([`case_gather`](@ref); the grid's fields for a cross-code case) with `gather = :case`,
otherwise the one given, the grid's fields (`nothing`) or a `CompensatedGather` (WP-067).
"""
function ParticleMeshElectromagnetic.EMNumerics(case::LWFACase; gather = :case, mode = nothing)
    n, G = case.numerics, case.grid
    gather === :case && (gather = case_gather(case))
    name = Symbol(n.mode)
    haskey(CASE_MODES, name) || throw(ArgumentError("numerics mode $(repr(n.mode)): a case runs in $(join(map(repr ∘ String, keys(CASE_MODES)), ", "))"))
    mode = mode === nothing ? CASE_MODES[name] : mode
    haskey(G, :cells_per_wavelength) &&
        return EMNumerics(; mode, absorber = PML(; cells = n.pml_cells * G.y_refine),
                          back_absorber = PML(; cells = max(n.back_pml_min_cells, round(Int, n.back_pml_wavelengths * G.cells_per_wavelength))), gather)
    return EMNumerics(; mode, absorber = haskey(G, :pml_cells) ? PML(; cells = Int(G.pml_cells)) : nothing,
                      back_absorber = haskey(G, :back_pml_cells) ? PML(; cells = Int(G.back_pml_cells)) : nothing, gather)
end
