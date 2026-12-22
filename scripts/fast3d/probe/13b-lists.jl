# The deposit per cell again, with the electrons that do not fit their bin's stencil put on a list, which a second
# launch adds one by one with full warps (in cell_kernel! they run in a loop where most lanes wait)
@kernel function cell_list_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, @Const(seg_start), @Const(seg_stop), nb::NTuple{3,Int}, off::NTuple{3,Int}, list, len, vL::Val{L}, vC::Val, vK::Val, vc::Val) where {L}
    c = @index(Global, Linear)
    @inbounds begin
        i, stop = Int(seg_start[c]), Int(seg_stop[c])
        if i <= stop
            c0 = c - 1
            b0 = (c0 % nb[1] + 1 + off[1], (c0 ÷ nb[1]) % nb[2] + 1 + off[2], c0 ÷ (nb[1] * nb[2]) + 1 + off[3])
            J = map(PMC.loaded, targets)
            acc = zero_acc(vC, vK)
            some = false
            j = i
            while j <= stop
                if s.status[j] == PMC.ALIVE
                    ax = @inline PMC.particle_axes(s, j, shape, st, n)
                    if node_base(s, j, ax, g) == b0 && !crosses(@inline PMC.particle_full(s, j, shape, st, n))
                        acc = @inline cell_add(acc, J, s, j, ax, sx, qs, vC, vK, vc)
                        some = true
                    elseif L
                        l = last(UA.modify!(pointer(len), +, Int32(1), UA.monotonic, UA.device))
                        list[l] = j % Int32
                    end
                end
                j += 1
            end
            some && @inline cell_flush!(J, acc, b0, vC, vK)
        end
    end
end
@kernel function list_kernel!(targets, s, shape, st, n, g::Int32, sx, qs, @Const(list))
    i = Int(@inbounds list[@index(Global, Linear)])
    @inline one_particle!(map(PMC.loaded, targets), s, i, shape, st, n, g, sx, qs)
end
const LEN = CUDA.zeros(Int32, 1)
function lists!(a, off, sorted, sets, conv)
    ss, sp, nb = lows(a)
    fill!(LEN, Int32(0))
    for (m, (CS, KS)) in enumerate(sets)
        cell_list_kernel!(CUDABackend())(common(a)..., ss, sp, nb, off, a.ws.perm, LEN, Val(m == 1), Val(CS), Val(KS), Val(conv); ndrange = prod(nb))
    end
    list_kernel!(CUDABackend())(common(a)..., a.ws.perm; ndrange = Int(Array(LEN)[1]))
    tail!(a, sorted)
end
