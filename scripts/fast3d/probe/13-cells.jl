# The integer deposit with a work item per bin of the last sort: it adds its particles' integers in registers and
# adds the sums to the grid once. Particles that left the bin's stencil since, or that cross a node boundary in
# this step, add one by one, as do those in slots behind the sorted ones (refills, births).
struct Part{KS,X}                    # the scalars KS of a component's sums only
    J::X
end
Part{KS}(J::X) where {KS,X} = Part{KS,X}(J)
@generated function PMC.atomic_add!(t::Part{KS}, x, I::NTuple{3,Int}) where {KS}
    ex = [:(UA.modify!(pointer(t.J.nodes.q[$k], l), +, native(v[$k] * t.J.scale[$k]), UA.monotonic, UA.device)) for k in KS]
    return Expr(:block, Expr(:meta, :inline), :(l = PMC.dense_index(t.J, I)), :(v = PMC.scalars(x)), ex..., :(return nothing))
end
inner(D) = [k for (k, c) in enumerate(CartesianIndices(D)) if !any(d -> c[d] == D[d], 1:3)]
@generated function acc_add(acc::NTuple{M,Int64}, J, vals::NTuple{K,Any}, ::Val{D}, ::Val{KS}, ::Val{conv}) where {M,K,D,KS,conv}
    nd = inner(D)
    ex = [:(acc[$(m + length(nd) * (j - 1))] + $conv(PMC.scalars(vals[$k])[$q] * J.scale[$q])) for (j, q) in enumerate(KS) for (m, k) in enumerate(nd)]
    return Expr(:block, Expr(:meta, :inline), :(@inbounds r = ($(ex...),)), :(return r))
end
@generated function acc_flush!(J, acc, b, ::Val{D}, ::Val{KS}) where {D,KS}
    nd = inner(D)
    ci = CartesianIndices(D)
    ex = Expr(:block, Expr(:meta, :inline))
    for (m, k) in enumerate(nd)
        push!(ex.args, :(l = PMC.dense_index(J, (b[1] + $(ci[k][1] - 1), b[2] + $(ci[k][2] - 1), b[3] + $(ci[k][3] - 1)))))
        for (j, q) in enumerate(KS)
            push!(ex.args, :(UA.modify!(pointer(J.nodes.q[$q], l), +, @inbounds(acc[$(m + length(nd) * (j - 1))]), UA.monotonic, UA.device)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end
frame_dims(C) = ntuple(d -> d == C ? 3 : 4, 3)      # order 2 in 3D
@generated function cell_add(acc, J, s, i, ax, sx, qs, ::Val{CS}, vK::Val, vc::Val) where {CS}
    ex = [quote
              kind = PMC.flux_kind(Val($C), Val(3))
              $(Symbol(:r, m)) = @inline acc_add(acc[$m], J[$C], (@inline PMC.flux_values(kind, @inline PMC.flux_parts(kind, s, i, ax, sx, qs[$C]))), Val($(frame_dims(C))), vK, vc)
          end for (m, C) in enumerate(CS)]
    return Expr(:block, Expr(:meta, :inline), ex..., :(return ($([Symbol(:r, m) for m in 1:length(CS)]...),)))
end
@generated cell_flush!(J, acc, b, ::Val{CS}, vK::Val) where {CS} =
    Expr(:block, Expr(:meta, :inline), [:(@inline acc_flush!(J[$C], acc[$m], b, Val($(frame_dims(C))), vK)) for (m, C) in enumerate(CS)]..., :(return nothing))
@generated cell_single!(J, s, i, ax, b, sx, qs, full, ::Val{CS}, ::Val{KS}) where {CS,KS} =
    Expr(:block, Expr(:meta, :inline), [:(@inline PMC.add_component!(Part{$KS}(J[$C]), Val($C), s, i, ax, b, sx, qs[$C], full)) for C in CS]..., :(return nothing))
@generated zero_acc(::Val{CS}, ::Val{KS}) where {CS,KS} = ntuple(_ -> ntuple(_ -> Int64(0), 18length(KS)), length(CS))
@kernel function cell_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, @Const(seg_start), @Const(seg_stop), nb::NTuple{3,Int}, off::NTuple{3,Int}, vC::Val, vK::Val, vc::Val)
    c = @index(Global, Linear)
    @inbounds begin
        i, last = Int(seg_start[c]), Int(seg_stop[c])
        if i <= last
            c0 = c - 1
            b0 = (c0 % nb[1] + 1 + off[1], (c0 ÷ nb[1]) % nb[2] + 1 + off[2], c0 ÷ (nb[1] * nb[2]) + 1 + off[3])
            J = map(PMC.loaded, targets)
            acc = zero_acc(vC, vK)
            some, left = false, 0
            j = i
            while j <= last
                if s.status[j] == PMC.ALIVE
                    ax = @inline PMC.particle_axes(s, j, shape, st, n)
                    if node_base(s, j, ax, g) == b0 && !crosses(@inline PMC.particle_full(s, j, shape, st, n))
                        acc = @inline cell_add(acc, J, s, j, ax, sx, qs, vC, vK, vc)
                        some = true
                    else
                        left += 1
                    end
                end
                j += 1
            end
            some && @inline cell_flush!(J, acc, b0, vC, vK)
            j = i
            while left > 0 && j <= last
                if s.status[j] == PMC.ALIVE
                    ax = @inline PMC.particle_axes(s, j, shape, st, n)
                    b = node_base(s, j, ax, g)
                    full = @inline PMC.particle_full(s, j, shape, st, n)
                    if !(b == b0 && !crosses(full))
                        @inline cell_single!(J, s, j, ax, b, sx, qs, full, vC, vK)
                        left -= 1
                    end
                end
                j += 1
            end
        end
    end
end
# slots behind those of the last sort
@kernel function tail_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, i0::Int)
    i = i0 + @index(Global, Linear)
    @inbounds s.status[i] == PMC.ALIVE && @inline one_particle!(map(PMC.loaded, targets), s, i, shape, st, n, g, sx, qs)
end
@kernel function match_kernel!(out, s, shape, st, n, g::Int32, @Const(seg_start), @Const(seg_stop), nb, off)
    c = @index(Global, Linear)
    @inbounds begin
        c0 = c - 1
        b0 = (c0 % nb[1] + 1 + off[1], (c0 ÷ nb[1]) % nb[2] + 1 + off[2], c0 ÷ (nb[1] * nb[2]) + 1 + off[3])
        k = Int32(0)
        for j in Int(seg_start[c]):Int(seg_stop[c])
            s.status[j] == PMC.ALIVE || continue
            ax = PMC.particle_axes(s, j, shape, st, n)
            k += Int32(node_base(s, j, ax, g) == b0 && !crosses(PMC.particle_full(s, j, shape, st, n)))
        end
        out[c] = k
    end
end
lows(a) = (a.ws.seg_start, a.ws.seg_stop, Int.(PMC.nbins(a.ws.bins, a.grid.n)))
# the bins' offset on the field, with the window's shifts since the sort: the one that most particles match
function bin_offset(a, sorted)
    ss, sp, nb = lows(a)
    g = PMC.guards(a.grid)
    out = CUDA.zeros(Int32, prod(nb))
    best, frac = (0, 0, 0), -1.0
    for h in 0:4, lo in (-1, 0)
        off = (g + lo - h, g + lo, g + lo)
        match_kernel!(CUDABackend())(out, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(g), ss, sp, nb, off; ndrange = prod(nb))
        f = sum(Int64, out) / sorted
        f > frac && ((best, frac) = (off, f))
    end
    return best, frac
end
function tail!(a, sorted)
    m = Int(Array(a.s.count)[1]) - sorted
    m > 0 && tail_kernel!(CUDABackend())(common(a)..., sorted; ndrange = m)
end
function cells!(a, off, sorted, sets, conv)
    ss, sp, nb = lows(a)
    for (CS, KS) in sets
        cell_kernel!(CUDABackend())(common(a)..., ss, sp, nb, off, Val(CS), Val(KS), Val(conv); ndrange = prod(nb))
    end
    tail!(a, sorted)
end
