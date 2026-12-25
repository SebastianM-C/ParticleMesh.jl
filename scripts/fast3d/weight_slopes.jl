# Prototype, not engine code: the 3D current deposit and the particles' field gather with every shape weight as a value and a
# slope. A `Dual` weight carries its value and P partials, but those are only the slope times the P partials of the
# particle's offset. Here the kernels keep the two numbers and bring the offsets' partials in where a node takes a value,
# or once a gathered field is summed, by the product rule.
#
#   julia +1.13 --project=scripts scripts/fast3d/weight_slopes.jl check                       # CPU: against the engine, to rounding
#   julia +1.13 --project=scripts scripts/fast3d/weight_slopes.jl steps [steps=20]            # CPU: whole steps against the engine's
#   julia +1.13 --project=scripts scripts/fast3d/weight_slopes.jl run <cpu|cuda> <run dir> [key=value ...]
#   julia +1.13 --project=scripts scripts/fast3d/weight_slopes.jl kernels <cpu|cuda> <out.toml> [at=600 partials=4 repeats=9]
#
# `run` is trapped.jl's with the slopes in place of the engine's deposit and gathers (push, ionization) for duals, and with
# `plain=1` for plain numbers as well; compare it with the same `trapped.jl run`, whose keys it takes. `deposit=engine` keeps
# the engine's deposit, and `gather=axes` sums the gather axis by axis like the slopes but with whole duals as weights. `kernels`
# times the deposit's and the push's launch in both forms on the same particles of the trapped 3D case at step `at`.
#
# Only N = 3, one shape for every axis, and the deposit that adds to the grid (`tile = 0`).
include(joinpath(@__DIR__, "trapped.jl"))
length(ARGS) >= 2 && ARGS[1] == "kernels" && ARGS[2] == "cuda" && @eval using CUDACore: CUDACore, CUDABackend
using KernelAbstractions: @kernel, @index
using ParticleMesh.ParticleMeshCore: ALIVE, IntegerNodes, ScaledNodes, Shape, Species, Stagger, UnsafeAtomics, dense_index, flag_long_move!,
    from_scalars, loaded, old_position, particle_cell, particle_offset, scalar_count, shape_slopes, shape_weights, takes, transverse_axes

@inline scalar_value(x) = first(PMC.scalars(x))
@inline scalar_partials(x) = Base.tail(PMC.scalars(x))

# --- the deposit ---------------------------------------------------------------------------------------------------
# The old cell relative to the new one, and a stencil's values on the frame's nodes, by selects: an index computed from the
# particle puts the tuple on a GPU's stack (WP-127, whose functions of the same names these are).
@inline function cell_step(c0::Int32, c::Int32, n::Int32)
    d = c0 - c
    return ifelse(d == n - Int32(1), Int32(-1), ifelse(d == Int32(1) - n, Int32(1), clamp(d, Int32(-1), Int32(1))))
end
@inline on_frame(w::NTuple{M,T}, late::Bool) where {M,T} =
    (ifelse(late, zero(T), w[1]), ntuple(m -> ifelse(late, w[m], w[m + 1]), Val(M - 1))..., ifelse(late, w[M], zero(T)))

"One axis of a particle's flux stencil, in plain numbers: `flux_axis_frame`'s first node and old and new weights, their slopes, and `flux_full`."
@inline function slope_axis(shape::Shape, st::Stagger, c::Int32, δ, c0::Int32, δ0, n::Int32)
    x, x0 = scalar_value(δ), scalar_value(δ0)
    f1, w1 = shape_weights(shape, st, x)
    fo, w0 = shape_weights(shape, st, x0)
    _, d1 = shape_slopes(shape, st, x)
    _, d0 = shape_slopes(shape, st, x0)
    f0 = fo + cell_step(c0, c, n)
    f = min(f1, f0)
    return (; f, full = f1 != f0, Wo = on_frame(w0, f0 > f), Wn = on_frame(w1, f1 > f), dWo = on_frame(d0, f0 > f), dWn = on_frame(d1, f1 > f))
end

# Node `I`'s scalars `x`, already times their scales: those are powers of two, so it changes no bit where they are applied.
@inline round_add!(q, l, x) =
    (UnsafeAtomics.modify!(pointer(q, l), +, unsafe_trunc(Int64, round(x)), UnsafeAtomics.monotonic, UnsafeAtomics.device); nothing)
@generated function node_add!(J::ScaledNodes{L,S}, x::NTuple{S,Any}, I::NTuple{3,Int}) where {L,S}
    adds = map(1:S) do k
        L == 1 ? :(round_add!(q[$k], l, x[$k])) :
        :(round_add!(q[$k], l, x[$k]); round_add!(q[$(S + k)], l, (x[$k] - round(x[$k])) * J.nodes.limb))
    end
    return Expr(:block, Expr(:meta, :inline), :(q = J.nodes.q), :(l = dense_index(J, I)), adds..., :(return nothing))
end

"""
    add_slopes!(J, Val(C), ax, pn, po, k, kp, b, full)

Component `C`'s adds: `ax` the [`slope_axis`](@ref) of each axis, `pn[d]`, `po[d]` the partials of the new and the old offset,
`k` and `kp` the value and partials of the component's scale `-(q·w·sx)`, `b` the field index of the frame's first node. The
value on a node is `(k·p[m])·t`, with `p` the prefix sums of the weight changes along `C` and, across it,

    t = Wn_a·(Wn_b/3 + Wo_b/6) + Wo_a·(Wn_b/6 + Wo_b/3),

Esirkepov's weight with the old and new weights collected. Partial `j` is `(k·p[m])_j·t + (k·p[m])·t_j`, `t_j` the four slopes of
`t` times the partials of the four offsets it depends on.
"""
@generated function add_slopes!(J::ScaledNodes, ::Val{C}, ax, pn, po, k, kp::NTuple{P,Any}, b::NTuple{3,Int}, full::NTuple{3,Bool}) where {C,P}
    W = fieldcount(fieldtype(fieldtype(ax, 1), :Wn))
    a, o = transverse_axes(Val(C))
    body = Expr[:(s = J.scale), :(third = one(k) / 3), :(sixth = one(k) / 6)]
    # along C: q[m] = k·p[m], its scaled value v[m] and scaled partials q[m]_j; gn, go the prefix sums of the slopes
    for m in 1:(W - 1)
        p, gn, go, q, v = (Symbol(x, m) for x in (:p, :gn, :go, :q, :v))
        sum_to(x, y) = m == 1 ? :($(Symbol(x, m)) = $y) : :($(Symbol(x, m)) = $(Symbol(x, m - 1)) + $y)
        push!(body, sum_to(:p, :(ax[$C].Wn[$m] - ax[$C].Wo[$m])), :($q = k * $p), :($v = s[1] * $q))
        P == 0 || push!(body, sum_to(:gn, :(ax[$C].dWn[$m])), sum_to(:go, :(ax[$C].dWo[$m])))
        for j in 1:P
            push!(body, :($(Symbol(q, :_, j)) = s[$(j + 1)] * muladd(kp[$j], $p, k * muladd($gn, pn[$C][$j], -($go * po[$C][$j])))))
        end
    end
    # one line of nodes along C at a time
    for mo in 1:W
        plane = Expr[:(hn = muladd(third, ax[$o].Wn[$mo], sixth * ax[$o].Wo[$mo])), :(ho = muladd(sixth, ax[$o].Wn[$mo], third * ax[$o].Wo[$mo]))]
        for ma in 1:W
            line = Expr[:(t = muladd(ax[$a].Wn[$ma], hn, ax[$a].Wo[$ma] * ho))]
            P == 0 || push!(line, :(tan = ax[$a].dWn[$ma] * hn), :(tao = ax[$a].dWo[$ma] * ho),
                            :(ton = ax[$o].dWn[$mo] * muladd(third, ax[$a].Wn[$ma], sixth * ax[$a].Wo[$ma])),
                            :(too = ax[$o].dWo[$mo] * muladd(sixth, ax[$a].Wn[$ma], third * ax[$a].Wo[$ma])))
            for j in 1:P
                push!(line, :($(Symbol(:t_, j)) = s[$(j + 1)] * muladd(tan, pn[$a][$j], muladd(tao, po[$a][$j], muladd(ton, pn[$o][$j], too * po[$o][$j])))))
            end
            for m in 1:(W - 1)
                i = ntuple(d -> (d == C ? m : d == a ? ma : mo) - 1, 3)
                x = [:($(Symbol(:v, m)) * t); [:(muladd($(Symbol(:q, m, :_, j)), t, $(Symbol(:q, m)) * $(Symbol(:t_, j)))) for j in 1:P]]
                add = :(node_add!(J, ($(x...),), (b[1] + $(i[1]), b[2] + $(i[2]), b[3] + $(i[3]))))
                push!(line, m == W - 1 ? :(if full[$C]; $add; end) : add)
            end
            append!(plane, ma == W ? [:(if full[$a]; $(line...); end)] : line)
        end
        append!(body, mo == W ? [:(if full[$o]; $(plane...); end)] : plane)
    end
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(body...)
        end
        return nothing
    end
end

"Particle `i`'s flux into the integer sums `targets`."
@inline function flux_slopes!(targets, s, i, shape, st, n, g, sx)
    c, δ = particle_cell(s, i, Val(3)), particle_offset(s, i, Val(3))
    c0, δ0 = old_position(s, i)
    ax = (slope_axis(shape, st[1], c[1], δ[1], c0[1], δ0[1], n[1]), slope_axis(shape, st[2], c[2], δ[2], c0[2], δ0[2], n[2]),
          slope_axis(shape, st[3], c[3], δ[3], c0[3], δ0[3], n[3]))
    full = (ax[1].full, ax[2].full, ax[3].full)
    b = (Int(c[1] + ax[1].f + g), Int(c[2] + ax[2].f + g), Int(c[3] + ax[3].f + g))
    pn, po = map(scalar_partials, δ), map(scalar_partials, δ0)
    slope_component!(targets[1], Val(1), s, i, ax, pn, po, sx, b, full)
    slope_component!(targets[2], Val(2), s, i, ax, pn, po, sx, b, full)
    slope_component!(targets[3], Val(3), s, i, ax, pn, po, sx, b, full)
    return nothing
end
@inline function slope_component!(J, vC::Val{C}, s, i, ax, pn, po, sx, b, full) where {C}
    k = @inbounds -(s.q * s.w[i] * sx[C])
    add_slopes!(loaded(J), vC, ax, pn, po, scalar_value(k), scalar_partials(k), b, full)
    return nothing
end

# `flux_kernel!` with the slopes.
@kernel function flux_slopes_kernel!(targets, s, shape, st::NTuple{3,Stagger}, n::NTuple{3,Int32}, g::Int32, sx, flags)
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        flag_long_move!(flags, s, i, n)
        takes(loaded(targets[1]), s, i) && flux_slopes!(targets, s, i, shape, st, n, g, sx)
    end
end
launch_slopes!(targets, s, shape, st, grid, ws, sx, workgroupsize) =
    PMC.launcher(flux_slopes_kernel!, get_backend(s), workgroupsize)(targets, s, shape, st, Int32.(grid.n), Int32(PMC.guards(grid)), sx, ws.flags;
                                                                     ndrange = PMC.capacity(s))

# --- the gather ----------------------------------------------------------------------------------------------------
"""
    gather_slopes(a, c, δ, shape, stagger, g)

`gather_at` for one shape at N = 3: the sums run along axis 1, then 2, then 3, over the field's scalars times the weights and
over its value times one axis' slopes (`G1`, `G2`, `G3`, the gathered field's derivatives by the offsets), and the partials of the offsets
multiply the three derivatives at the end.
"""
@inline gather_slopes(a, c, δ::NTuple{3,T}, shape, st, g) where {T} = gather_slopes(a, c, δ, shape, st, g, Val(scalar_count(T)))
@generated function gather_slopes(a, c::NTuple{3,Int32}, δ::NTuple{3,T}, shape::Shape{P}, st::NTuple{3,Stagger}, g::Int32, ::Val{S}) where {T,P,S}
    sums = Expr[]
    add!(m, name, w, x) = push!(sums, m == 1 ? :($name = $w * $x) : :($name = muladd($w, $x, $name)))
    for m3 in 1:(P + 1)
        for m2 in 1:(P + 1)
            for m1 in 1:(P + 1)
                push!(sums, :(f = PMC.scalars(a[i1 + $(m1 - 1), i2 + $(m2 - 1), i3 + $(m3 - 1)])))
                foreach(k -> add!(m1, Symbol(:line, k), :(w1[$m1]), :(f[$k])), 1:S)
                S > 1 && add!(m1, :line_d1, :(d1[$m1]), :(f[1]))
            end
            foreach(k -> add!(m2, Symbol(:plane, k), :(w2[$m2]), Symbol(:line, k)), 1:S)
            S > 1 && (add!(m2, :plane_d1, :(w2[$m2]), :line_d1); add!(m2, :plane_d2, :(d2[$m2]), :line1))
        end
        foreach(k -> add!(m3, Symbol(:sum, k), :(w3[$m3]), Symbol(:plane, k)), 1:S)
        S > 1 && (add!(m3, :G1, :(w3[$m3]), :plane_d1); add!(m3, :G2, :(w3[$m3]), :plane_d2); add!(m3, :G3, :(d3[$m3]), :plane1))
    end
    out = [:sum1; [:(muladd(G1, p1[$j], muladd(G2, p2[$j], muladd(G3, p3[$j], $(Symbol(:sum, j + 1)))))) for j in 1:(S - 1)]]
    return quote
        $(Expr(:meta, :inline))
        x1, x2, x3 = scalar_value(δ[1]), scalar_value(δ[2]), scalar_value(δ[3])
        (f1, w1), (f2, w2), (f3, w3) = shape_weights(shape, st[1], x1), shape_weights(shape, st[2], x2), shape_weights(shape, st[3], x3)
        d1, d2, d3 = shape_slopes(shape, st[1], x1)[2], shape_slopes(shape, st[2], x2)[2], shape_slopes(shape, st[3], x3)[2]
        p1, p2, p3 = scalar_partials(δ[1]), scalar_partials(δ[2]), scalar_partials(δ[3])
        i1, i2, i3 = c[1] + f1 + g, c[2] + f2 + g, c[3] + f3 + g
        @inbounds begin
            $(sums...)
        end
        return from_scalars(T, ($(out...),))
    end
end
"`gather_at` for one shape at N = 3 with the sums along axis 1, then 2, then 3, and nothing else changed: a `Dual` weight stays whole."
@generated function gather_axes(a, c::NTuple{3,Int32}, δ::NTuple{3,T}, shape::Shape{P}, st::NTuple{3,Stagger}, g::Int32) where {T,P}
    sums = Expr[]
    add!(m, name, w, x) = push!(sums, m == 1 ? :($name = $w * $x) : :($name += $w * $x))
    for m3 in 1:(P + 1)
        for m2 in 1:(P + 1)
            foreach(m1 -> add!(m1, :line, :(w1[$m1]), :(a[i1 + $(m1 - 1), i2 + $(m2 - 1), i3 + $(m3 - 1)])), 1:(P + 1))
            add!(m2, :plane, :(w2[$m2]), :line)
        end
        add!(m3, :total, :(w3[$m3]), :plane)
    end
    return quote
        $(Expr(:meta, :inline))
        (f1, w1), (f2, w2), (f3, w3) = shape_weights(shape, st[1], δ[1]), shape_weights(shape, st[2], δ[2]), shape_weights(shape, st[3], δ[3])
        i1, i2, i3 = c[1] + f1 + g, c[2] + f2 + g, c[3] + f3 + g
        @inbounds begin
            $(sums...)
        end
        return total
    end
end
@inline function fields_slopes(f, c, δ, shape::Shape, g, gather = gather_slopes)
    L = PME.gather_layout(Val(3))
    return ((gather(f.Ex, c, δ, shape, L.Ex, g), gather(f.Ey, c, δ, shape, L.Ey, g), gather(f.Ez, c, δ, shape, L.Ez, g)),
            (gather(f.Bx, c, δ, shape, L.Bx, g), gather(f.By, c, δ, shape, L.By, g), gather(f.Bz, c, δ, shape, L.Bz, g)))
end

# `push_kernel!` with the slopes.
@kernel function push_slopes_kernel!(s, f, pusher, shape, g::Int32, qm_h, dt_dx::NTuple{3}, n::NTuple{3,Int32})
    i = @index(Global, Linear)
    @inbounds if s.status[i] == ALIVE
        c = particle_cell(s, i, Val(3))
        δ = particle_offset(s, i, Val(3))
        PMC.store_old_position!(s, i, c, δ)
        E, B = fields_slopes(f, c, δ, shape, g)
        u = PME.push_momentum(pusher, (s.u[1][i], s.u[2][i], s.u[3][i]), E, B, qm_h)
        s.u[1][i] = u[1]
        s.u[2][i] = u[2]
        s.u[3][i] = u[3]
        c′, δ′ = PME.moved(c, δ, u, dt_dx, n)
        PME.set_position!(s, i, c′, δ′)
    end
end

"""
From here on this process' steps take the slopes for element types `<: U`: every 3D gather with one shape (or `gather` there), and
unless `deposit` is false the 3D `Reference()` deposit onto the grid.
"""
function use_slopes!(U; gather = gather_slopes, deposit = true)
    @eval @inline PMC.gather_at(a, c::NTuple{3,Int32}, δ::NTuple{3,T}, shape::Shape{P}, st::NTuple{3,Stagger}, g::Int32) where {T<:$U,P} =
        $gather(a, c, δ, shape, st, g)
    deposit && @eval begin
        PMC.launch_flux!(targets::NTuple{3,IntegerNodes}, s::Species{3,<:$U}, shape, st, grid, ws, sx, quantities, workgroupsize) =
            launch_slopes!(targets, s, shape, st, grid, ws, sx, workgroupsize)
    end
    return nothing
end

# --- against the engine --------------------------------------------------------------------------------------------
parameters(V, P) = P == 0 ? V[TCASE.x0[i] for i in TCASE.free] : [Dual{StepTag}(V(TCASE.x0[i]), ntuple(m -> V(m == j), P)...) for (j, i) in enumerate(TCASE.free)]
digits64(x) = collect(Float64, PMC.scalars(x))
"Per scalar, the largest difference of `a` and `b` over the largest value of `a`."
function deviation(a, b)
    x, y = reduce(hcat, map(digits64, vec(a))), reduce(hcat, map(digits64, vec(b)))
    return vec(maximum(abs.(x .- y); dims = 2) ./ maximum(abs.(x); dims = 2))
end

"""
Every seventh particle of the small trapped case, set to moves of up to 0.95 cells that cross nodes, and with large partials of its
weight and its old and new offsets: the gathered fields and the current's sums of the slopes against the engine's device functions, on the host.
"""
function check(V, P)
    st, _, _ = start(parameters(V, P), parse_step("reference-sort4"); N = 3, V, small_case(3)..., t_end = 300.0, backend = CPU())
    T, s, ws, g = eltype(st.ρ), PME.deposited_species(st)[1], PME.deposited_workspaces(st)[1], Int32(PMC.guards(st.grid))
    n, sts, shape = Int32.(st.grid.n), PMC.flux_staggers(PME.rho_stagger(Val(3)), Val(3)), st.numerics.shape
    number(x, partial) = P == 0 ? x : Dual{StepTag}(x, ntuple(j -> V(partial(j)), P)...)
    alive = findall(==(ALIVE), s.status)[1:7:end]
    for d in 1:3, i in alive
        x = V(mod(0.61803398 * i + 0.3 * d, 1))
        x0 = x - V(0.95 * sinpi(0.7 * i + 0.37 * d * i))
        k = floor(Int32, x0)
        s.offset[d][i] = number(min(x, prevfloat(one(V))), j -> 0.4 * sinpi(0.017 * i * j + d))
        PMC.old_offsets(s)[d][i] = number(min(x0 - k, prevfloat(one(V))), j -> 0.4 * sinpi(0.017 * i * j + d + 0.02))
        PMC.old_cells(s)[d][i] = mod1(s.cell[d][i] + k, n[d])
        d == 1 && (w = scalar_value(s.w[i]); s.w[i] = number(w, j -> 0.3 * w * cospi(0.011 * i * j)))
    end
    f = map(a -> map(l -> a[l] + number(V(0.3 * sinpi(0.123 * l)), j -> 0.2 * cospi(0.31 * l * j)), reshape(eachindex(a), size(a))), PME.particle_fields(st))
    at(i) = (particle_cell(s, i, Val(3)), particle_offset(s, i, Val(3)))
    gathered(gather) = [(x = gather(f, at(i)..., shape, g); (x[1]..., x[2]...)) for i in first(alive, 20_000)]
    a = gathered(PME.fields_at)
    worst = map((gather_slopes, gather_axes)) do gather
        b = gathered((x...) -> fields_slopes(x..., gather))
        maximum(k -> deviation(getindex.(a, k), getindex.(b, k)), 1:6)
    end |> collect
    sx = map(h -> h / st.dt, st.grid.dx)
    sums, h = ws.flux, Base.top_set_bit(PMC.capacity(s) - 1)
    slopes = PMC.relative_slopes(map(x -> convert(T, x), sx))
    sums.exponents .= mapreduce(i -> collect(map(PMC.biased_exponent, PMC.particle_bounds(s, i, (), slopes))), (x, y) -> max.(x, y), alive)
    nodes = ntuple(C -> PMC.integer_nodes(sums, T, C, 0, sx[C], h, size(st.ρ)), 3)
    J = map(loaded, nodes)
    function current(add!)
        foreach(q -> foreach(x -> fill!(x, 0), q), sums.q)
        foreach(add!, alive)
        return [map(l -> PMC.node_value(J[C], T, l), eachindex(st.ρ)) for C in 1:3]
    end
    engine = current() do i
        ax, full = PMC.particle_axes(s, i, shape, sts, n), PMC.particle_full(s, i, shape, sts, n)
        base = map((c, x) -> Int(c + x[1] + g), particle_cell(s, i, Val(3)), ax)
        foreach(C -> PMC.add_component!(J[C], Val(C), s, i, ax, base, sx, PMC.NoQuantity(), full), 1:3)
    end
    ours = current(i -> flux_slopes!(nodes, s, i, shape, sts, n, g, sx))
    append!(worst, map(deviation, engine, ours))
    crossing = count(i -> any(PMC.particle_full(s, i, shape, sts, n)), alive)
    println("$T, $(length(alive)) particles, $crossing of them across a node: largest deviation in eps($V), value then partials")
    foreach((name, x) -> println("  ", rpad(name, 8), join(round.(x ./ eps(V); digits = 1), "  ")), ("E, B", "by axes", "Jx", "Jy", "Jz"), worst)
    ok = all(x -> maximum(x) < 16 * eps(V), worst) && crossing > length(alive) ÷ 2
    ok || error("the slopes do not agree with the engine")
    return ok
end

"""
`nsteps` steps of a small uniform warm plasma (its density and thermal speeds carry the partials) on the CPU backend, with the engine's
kernels, then with the slopes: the fields and the momenta agree to rounding.
"""
function check_steps(nsteps, V, P)
    θ, uniform = parameters(V, P), (; cells = 16, ppc = 2, steps = nsteps)
    function ending()
        st, p, _ = start(θ, parse_step("reference-sort4"); N = 3, V, small_case(3)..., t_end = 300.0, backend = CPU(), uniform)
        foreach(k -> step!(st, p, k; observer = nothing), 1:nsteps)
        sort_by_cell!(st.species[1], st.grid, st.ws[1])
        return (; map(Array, st.fields[(:Ex, :By, :Jx, :Jz)])..., u1 = Array(st.species[1].u[1]))
    end
    a = ending()
    use_slopes!(Dual)
    b = Base.invokelatest(ending)
    println("$nsteps steps, Dual{$V,$P}: largest deviation in eps($V), value then partials")
    worst = map(k -> deviation(a[k], b[k]), keys(a))
    foreach((k, x) -> println("  ", rpad(k, 4), join(round.(x ./ eps(V); sigdigits = 2), "  ")), keys(a), worst)
    a == b && error("the steps did not take the slopes")
    all(x -> maximum(x) < 1000 * eps(V), worst) || error("the steps with the slopes do not agree with the engine's")
    return true
end

# --- times ---------------------------------------------------------------------------------------------------------
"The median ms of `n` launches of `f`, `before` each of them outside the clock."
function launch_ms(f, be, n; before = () -> nothing)
    ts = map(0:n) do _
        before()
        sync(be)
        t = time_ns()
        f()
        sync(be)
        (time_ns() - t) / 1e6
    end
    return sort(ts[2:end])[(n + 1) ÷ 2]                       # the first compiles
end

function time_kernels(backend_name, out, kv)
    be = backend_name == "cuda" ? CUDABackend() : CPU()
    int(k, d) = parse(Int, get(kv, k, d))
    at, P, n = int("at", "600"), int("partials", "4"), int("repeats", "9")
    case = haskey(kv, "small") ? small_case(3) : (; ppl = 16, rows = 128, ny = 1)
    st, p, _ = start(parameters(Float32, P), parse_step("reference-sort4"); N = 3, V = Float32, case..., t_end = 300.0, backend = be)
    run!(st, p, at - 1; observer = nothing)
    (; numerics, grid, dt) = st
    T, wgs, cells, g = eltype(st.ρ), numerics.workgroupsize, Int32.(grid.n), Int32(PMC.guards(grid))
    s, ws = PME.deposited_species(st)[1], PME.deposited_workspaces(st)[1]
    res = Dict{String,Any}("gpu" => be isa CPU ? "none" : string(CUDACore.name(CUDACore.device())), "type" => string(T), "step" => at, "alive" => alive_count(s))
    # the push, each launch from the same particles
    moved = (s.cell..., s.offset..., s.u...)
    kept = map(copy, moved)
    restore() = foreach(copyto!, moved, kept)
    push!_(kernel) = PMC.launcher(kernel, be, wgs)(s, PME.particle_fields(st), numerics.pusher, PME.read_shape(numerics), g, s.q / s.m * dt / 2, map(h -> dt / h, grid.dx), cells;
                                                   ndrange = PMC.capacity(s))
    for (name, kernel) in ("push" => PME.push_kernel!, "push_slopes" => push_slopes_kernel!, "push_again" => PME.push_kernel!)
        res[name] = launch_ms(() -> push!_(kernel), be, n; before = restore)
    end
    # the deposit of the particles as that push leaves them, in the order of the last sort, on one set of scales
    sts, sx, h = PMC.flux_staggers(PME.rho_stagger(Val(3)), Val(3)), map(h -> h / dt, grid.dx), Base.top_set_bit(PMC.capacity(s) - 1)
    PME.current!(numerics.current, st)
    nodes = ntuple(C -> PMC.integer_nodes(ws.flux, T, C, 0, sx[C], h, size(st.ρ)), 3)
    none = ntuple(_ -> PMC.NoQuantity(), 3)
    zero_sums() = foreach(q -> foreach(x -> fill!(x, 0), q), ws.flux.q)
    engine() = PMC.launch_flux!(nodes, s, numerics.shape, sts, grid, ws, sx, none, wgs)
    ours() = launch_slopes!(nodes, s, numerics.shape, sts, grid, ws, sx, wgs)
    totals = map(("deposit" => engine, "deposit_slopes" => ours, "deposit_again" => engine)) do (name, launch)
        res[name] = launch_ms(launch, be, n; before = zero_sums)
        [Array(q) for q in ws.flux.q[1]]
    end
    difference(a, b) = maximum(abs.(a .- b)) / maximum(abs.(a))
    res["deposit_difference"] = [difference(a, b) for (a, b) in zip(totals[1], totals[2])]
    res["deposit_again_same"] = totals[1] == totals[3]
    open(io -> TOML.print(io, res; sorted = true), out, "w")
    TOML.print(stdout, res; sorted = true)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    cmd = isempty(ARGS) ? "check" : ARGS[1]
    if cmd == "check"
        foreach(x -> check(x...), ((Float64, 4), (Float32, 4), (Float32, 0)))
    elseif cmd == "steps"
        check_steps(parse(Int, get(parse_kv(ARGS[2:end]), "steps", "20")), Float64, 4)
    elseif cmd == "run"
        kv = parse_kv(ARGS[4:end])
        use_slopes!(get(kv, "plain", "0") == "1" ? Real : Dual; gather = Dict("slopes" => gather_slopes, "axes" => gather_axes)[get(kv, "gather", "slopes")],
                    deposit = get(kv, "deposit", "slopes") == "slopes")
        Base.invokelatest(run_case, ARGS[2], ARGS[3], kv)
    elseif cmd == "kernels"
        time_kernels(ARGS[2], ARGS[3], parse_kv(ARGS[4:end]))
    else
        error("weight_slopes.jl: check, steps, run or kernels")
    end
end
