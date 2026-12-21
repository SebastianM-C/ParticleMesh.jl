# WP-105: the PML's current in its layer and its frequency shift at the layer's outer face, the
# problems and runs of pml_current.jl (T-1380 to T-1386). After pml_back_cases.jl, whose
# `back_lwfa` and `back_state` it uses, and boundaries_cases.jl (`open_plasma_2d`, `open_state`).

using ParticleMeshElectromagnetic: FieldModifier, EStep, PlacedPML, pml_j!

"""
    FixedCurrent(j)

A static source in place of the particles' current: before every E step J is set to `j`
(`(Jx, Jy, Jz)`, arrays of the fields' layout). A [`FieldModifier`](@ref) of the tests only.
"""
struct FixedCurrent{A} <: FieldModifier
    j::A
end
function ParticleMeshElectromagnetic.before_substep!(m::FixedCurrent, mp, f, grid, ::EStep, wgs)
    copyto!(f.Jx, m.j[1])
    copyto!(f.Jy, m.j[2])
    copyto!(f.Jz, m.j[3])
    return nothing
end

"""
    open_vacuum(T, cells; absorber, nsteps, open = (2,) or (2, 3), back = nothing) -> (prob, st)

An empty box open along the axes `open` (2 at N = 2; 2 and 3 at N = 3), λ₀/8 cells, 0.9 of the
Courant limit, with `absorber` on them; with a `back` absorber axis 1 is a moving window that never
moves (start at infinity) with `back` on its back edge.
"""
function open_vacuum(::Type{T}, cells::NTuple{N,Int}; absorber, nsteps, open = N == 2 ? (2,) : (2, 3), back = nothing) where {T,N}
    h = 2 * T(π) / 8
    L = map(n -> n * h, cells)
    dt = 9 * inv(sqrt(N * inv(h)^2)) / 10
    bounds = ntuple(d -> d == 1 && back !== nothing ? :window : d in open ? :open : :periodic, N)
    kmode = ntuple(d -> d == 1 ? 1 : 0, N)
    window = back === nothing ? nothing : MovingWindow(; start = T(Inf))
    prob = EMProblem("open-vacuum", L, cells, T(dt), nsteps, (), 1, kmode; boundaries = bounds, window)
    st = EMState(prob, EMNumerics(; mode = Reference(), current = Esirkepov(), absorber, back_absorber = back); backend = CPU())
    initialize!(st, prob)
    return prob, st
end

"""
    current_loop(st, at; plane = (1, 2)) -> (Jx, Jy, Jz)

A unit current circulating around the face of one cell in `plane` (two axes), at the interior
node `at` (0-based, one entry per axis): +1 along the first axis on its lower edge, −1 on the
upper, and the matching two along the second, on the Yee staggers, so that D⁻·J = 0 on every
node. A magnetic dipole: in free space its field is static and bounded.
"""
function current_loop(st, at::NTuple{N,Int}; plane = (1, 2)) where {N}
    g = guards(st.grid)
    J = ntuple(_ -> zero(st.fields.Jx), 3)
    a, b = plane
    I(o) = CartesianIndex(ntuple(d -> g + 1 + at[d] + get(o, d, 0), N))
    Ja, Jb = Array(J[a]), Array(J[b])
    Ja[I(Dict{Int,Int}())] = 1
    Ja[I(Dict(b => 1))] = -1
    Jb[I(Dict{Int,Int}())] = -1
    Jb[I(Dict(a => 1))] = 1
    copyto!(J[a], Ja)
    copyto!(J[b], Jb)
    return J
end

"The field energy ½Σ(E² + B²) over the interior cells of a state, in Float64."
function interior_energy(st)
    g, n = guards(st.grid), ncells(st.grid)
    I = CartesianIndices(ntuple(d -> (g + 1):(g + n[d]), length(n)))
    return sum(c -> sum(x -> Float64(value_of(x))^2, view(Array(getfield(st.fields, c)), I)), (:Ex, :Ey, :Ez, :Bx, :By, :Bz)) / 2
end

"""
    loop_energies(prob, st, j, marks) -> Vector{Float64}

The field energy of `st` driven by the fixed current `j` from rest, at the steps `marks`
(ascending).
"""
function loop_energies(prob, st, j, marks)
    st = with_modifiers(st, (FixedCurrent(j), st.modifiers...))
    p = params(prob)
    out = Float64[]
    for k in 1:last(marks)
        step!(st, p, k)
        k in marks && push!(out, interior_energy(st))
    end
    return out
end

"""
    plasma_layer_run(absorber; nsteps = 6000, every = 1000) -> (; free, layer)

#343's run: `open_plasma_2d` on 16 × 32 cells, 2 × 2 particles per cell per species, Float64,
Reference, with `absorber`; the field energy on the rows off the layer and on the layer rows,
every `every` steps.
"""
function plasma_layer_run(absorber; nsteps = 6000, every = 1000)
    prob, _ = open_plasma_2d(Float64; cells = (16, 32), ppc = (2, 2), nsteps)
    st = open_state(prob, absorber)
    g, n = guards(st.grid), ncells(st.grid)
    L = absorber.cells
    I1 = (g + 1):(g + n[1])
    free = (g + 1 + L):(g + n[2] - L)
    lay = setdiff((g + 1):(g + n[2]), free)
    W(rows) = sum(c -> sum(abs2, view(Array(getfield(st.fields, c)), I1, rows)), (:Ex, :Ey, :Ez, :Bx, :By, :Bz)) / 2
    p = params(prob)
    out = (free = Float64[], layer = Float64[])
    for k in 1:nsteps
        step!(st, p, k)
        if k % every == 0
            push!(out.free, W(free))
            push!(out.layer, W(lay))
        end
    end
    return out
end
