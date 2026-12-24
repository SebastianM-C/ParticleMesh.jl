# Half a box with a mirror plane (WP-125): a problem that is symmetric about a transverse plane is
# computed on one side of it, with half the cells and half the particles. The plane is the lower
# face of the axis d of the problem's boundary `:mirror` (its first node, coordinate 0); the upper
# face is open.
#
# Which problems are symmetric. The reflection x_d → −x_d takes E_d and J_d to their negatives and
# leaves the other components of E and J as they are; of B, an axial vector, it leaves B_d and turns
# the others. A laser whose E lies in the plane (no component along d) and whose beam is the same on
# both sides is its own image, and so is a cold plasma at rest with a density that does not depend on x_d;
# a laser polarized along d changes sign and is not. On the Yee grid every even component sits at
# `Node()` along d (E and J across d, B_d, ρ) and every odd one at `Center()` (E_d, J_d, B across d),
# which is the engine's convention (`fill_mirror!`). A thermal load is symmetric in its distribution only: the half box
# draws one half's particles, whose images are the other half, so near the plane its noise adds up with its image's
# (about twice the power in the even components on the plane).
#
# What the step does. The guards below the plane hold the images of the interior after every
# sub-step (`MirrorEdges`, the last modifier but the window's edges), so the interior's update, the
# gathers and the filter find the fields of the whole box there. A particle that goes through the plane is
# replaced by its image, which comes through it from the other side at the same place, before the
# current (`mirror_particles!`); the current's and the charge's deposits below the plane go to their
# images above it, and those on the plane count twice (`fold_deposit!`). At the open face the PML is the upper
# half of the slab that an open axis has at its seam, and behind it E and B are zero, as behind the
# window's x edges: a wave that crosses the layer is reflected there and crosses it again, as it
# crosses both layers of an open axis before it comes back into the box. So the half box is the whole box to
# roundoff but for what comes through the absorbing layers. A particle that crosses that face is retired before its
# last current is deposited, as at the window's x edges.

"""
    MirrorEdges{D}()

The mirror plane at the lower face of the transverse axis `D` of a state (the problem's boundary
`:mirror`), a [`FieldModifier`](@ref): after each sub-step and every other modifier's correction,
the guards along `D` of the components it updated take the mirror images below the plane, and zero
past the open face across from it (`fill_mirror!`). It has no arrays and no parameter half. The
state holds half of a symmetric box: its cells, particles, charge and energies are those of the half, and
[`mirror_copies`](@ref) says how many of it make the whole.
"""
struct MirrorEdges{D} <: FieldModifier end

"The mirror plane of a state ([`MirrorEdges`](@ref)), or `nothing`."
mirror_edges(st::EMState) = pick_modifier(MirrorEdges, st.modifiers)
mirror_axis(::Nothing) = nothing
mirror_axis(::MirrorEdges{D}) where {D} = D

"""
    mirror_copies(state) -> Int

How many copies of the state's box make the whole box: 2 with a mirror plane ([`MirrorEdges`](@ref)), 1 without. A sum over the
state's particles times this is the sum over the whole box's.
"""
mirror_copies(st::EMState) = mirror_edges(st) === nothing ? 1 : 2

mirror_guards!(::Nothing, a, grid, stagger; workgroupsize = nothing) = a
mirror_guards!(::MirrorEdges{D}, a, grid, stagger; workgroupsize = nothing) where {D} = fill_mirror!(a, grid, Val(D), stagger; workgroupsize)
fold_mirror_edges!(::Nothing, a, grid, stagger; workgroupsize = nothing) = a
fold_mirror_edges!(::MirrorEdges{D}, a, grid, stagger; workgroupsize = nothing) where {D} = fold_mirror!(a, grid, Val(D), stagger; workgroupsize)

function after_substep!(m::MirrorEdges, mp, f, grid::PeriodicGrid{N}, ::BHalf, wgs) where {N}
    L = gather_layout(Val(N))
    mirror_guards!(m, f.Bx, grid, L.Bx; workgroupsize = wgs)
    mirror_guards!(m, f.By, grid, L.By; workgroupsize = wgs)
    mirror_guards!(m, f.Bz, grid, L.Bz; workgroupsize = wgs)
    return nothing
end
function after_substep!(m::MirrorEdges, mp, f, grid::PeriodicGrid{N}, ::EStep, wgs) where {N}
    L = gather_layout(Val(N))
    mirror_guards!(m, f.Ex, grid, L.Ex; workgroupsize = wgs)
    mirror_guards!(m, f.Ey, grid, L.Ey; workgroupsize = wgs)
    mirror_guards!(m, f.Ez, grid, L.Ez; workgroupsize = wgs)
    return nothing
end

# After the push: the particles that went through the plane become their images, those that crossed the open face go.
mirror_particles!(::Nothing, st) = nothing
function mirror_particles!(::MirrorEdges{D}, st) where {D}
    for s in deposited_species(st)
        mirror_species!(s, st.grid, Val(D); workgroupsize = st.numerics.workgroupsize)
    end
    return nothing
end

# --- which problems have the symmetry -------------------------------------------------------------

"""
    mirror_asymmetry(laser, d) -> nothing or String

Why `laser` is not its own image under the reflection of the transverse axis `d` at 0, or `nothing` where it is: its
center must be 0 along `d`, its polarization in the plane (0, along y, for d = 3; π/2, along z, for d = 2), and
its beam even in x_d: of a [`ZernikeBeam`](@ref) the aberrations of the odd modes zero (for d = 3 the
sine modes, m < 0; for d = 2 the cosine modes of odd m and the sine modes of even m), of a
[`PupilBeam`](@ref) those of odd n. A profile of another type is refused until it has a method of `odd_aberrations`. A number
counts as zero only without a derivative: the half box has none by an odd mode. That holds for duals; a reverse pass
through the half box carries no such mark, and its derivative by a center, a polarization, a drift across the plane or an
odd mode is not the whole box's.
"""
function mirror_asymmetry(l, d::Integer)
    c = Tuple(l.center)[d - 1]
    iszero(c) || return "its center along axis $d is $c, not 0 (the plane)"
    θ = l.polarization
    iszero(d == 3 ? θ : θ - oftype(θ, π) / 2) ||
        return "its polarization $θ is not in the plane ($(d == 3 ? "0, along y" : "π/2, along z"))"
    odd = l isa ShapedLaser ? odd_aberrations(table_beam(l.profile), d) : ()
    odd === nothing && return "whether its $(nameof(typeof(l.profile))) is even in axis $d is unknown: a profile states its odd aberrations with a method of `odd_aberrations`"
    return isempty(odd) ? nothing : "its wavefront has the modes $(join(odd, ", ")), odd in axis $d"
end

"The indices of a beam's aberrations that are not zero (or have a derivative) and odd under the reflection of the transverse axis `d`; `nothing` for a profile that does not say."
odd_aberrations(::TransverseProfile, d) = nothing
odd_aberrations(::GaussianBeam, d) = ()
odd_aberrations(b::PupilBeam, d) = filter(n -> isodd(n) && !iszero(b.aberrations[n]), 1:length(b.aberrations))
odd_aberrations(b::ZernikeBeam, d) = filter(j -> zernike_odd(j, d) && !iszero(b.aberrations[j]), 1:length(b.aberrations))

"""
    zernike_odd(j, d) -> Bool

Whether the Zernike mode `j` (OSA/ANSI) is odd under the reflection of the pupil's axis y (`d = 2`) or z (`d = 3`): its
angular part is cos mθ for m ≥ 0 and sin |m|θ for m < 0, with θ from y towards z.
"""
function zernike_odd(j::Integer, d::Integer)
    _, m = PulseShapes.zernike_index(j)
    return d == 3 ? m < 0 : (m >= 0 ? isodd(m) : iseven(m))
end

# The parameters of a problem with a mirror plane on axis d (`nothing`: without one).
check_mirror(::Nothing, species, lasers) = nothing
function check_mirror(d::Integer, species, lasers)
    for l in lasers
        why = mirror_asymmetry(l, d)
        why === nothing || throw(ArgumentError("a mirror plane on axis $d needs lasers that are symmetric about it: $why"))
    end
    for s in species
        iszero(s.drift[d]) || throw(ArgumentError("a mirror plane on axis $d needs species without a drift along it, got $(s.drift)"))
    end
    return nothing
end

# What an `EMProblem` with a boundary `:mirror` may have.
function check_mirror_problem(boundaries, species, lasers, witness)
    n = count(==(:mirror), boundaries)
    n == 0 && return nothing
    n == 1 || throw(ArgumentError("boundaries = $boundaries: one mirror plane at most (a laser is polarized in one plane)"))
    first(boundaries) === :window ||
        throw(ArgumentError("boundaries = $boundaries: a mirror plane needs the window's edges along axis 1 (:window with a MovingWindow, start = Inf for a box at rest), whose plasma starts neutral; the initial solve is periodic"))
    witness === nothing || throw(ArgumentError("a witness bunch in half a box with a mirror plane is not implemented"))
    return check_mirror(findfirst(==(:mirror), boundaries), species, lasers)
end

# What the numerics and the recorder of a state with a mirror plane may be: a PML at the open face (the
# absorbing layer damps guard rows as the images of the other side's), and no record of the field
# energies and modes, whose sums over the half box count the plane's nodes whole.
check_mirror_numerics(::Nothing, numerics, record) = nothing
function check_mirror_numerics(d::Integer, numerics, record)
    numerics.absorber isa PML ||
        throw(ArgumentError("the open face across from the mirror plane of axis $d takes absorber = PML(...), got $(numerics.absorber)"))
    return check_mirror_record(d, record)
end

check_mirror_record(::Nothing, record) = nothing
function check_mirror_record(d::Integer, record)
    record = record isa Symbol ? (record,) : record
    isempty(intersect(record, (:field_energy, :modes))) ||
        throw(ArgumentError("record = $record: a state with a mirror plane records :kinetic (of its half of the box) or nothing, record = (:kinetic,) or ()"))
    return nothing
end
