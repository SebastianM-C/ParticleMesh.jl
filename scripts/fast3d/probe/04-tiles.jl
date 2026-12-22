# The integer deposit with a workgroup per tile of B^3 cells, that sums its particles in shared memory and adds
# the sums to the grid once. Particles that left their tile since the sort add to the grid directly.
const PAD = 2                      # nodes before the tile's first cell; the box is B + 4 nodes per axis
struct TileNodes{B,W,J,Q}
    J::J                           # ScaledNodes
    p::Q                           # pointer to this component's shared sums
    o::NTuple{3,Int32}             # field index of the box's first node, less one
end
@inline function PMC.atomic_add!(t::TileNodes{B,W}, x, I::NTuple{3,Int}) where {B,W}
    l = (I[1] - t.o[1] - 1) + W * ((I[2] - t.o[2] - 1) + W * (I[3] - t.o[3] - 1))
    v = PMC.scalars(x)
    ntuple(k -> (CUDA.atomic_add!(t.p + 8 * (l + W^3 * (k - 1)), toint(t.J, v, k)); nothing), Val(length(v)))
    return nothing
end
function tile_kernel!(nodes, s, shape, sts, n, g::Int32, sx, qs, tstart, tstop, nt::NTuple{3,Int32}, ::Val{B}, ::Val{S}, ::Val{CS}) where {B,S,CS}
    W = B + 4
    NC = length(CS)
    M = W^3 * S * NC
    sh = CuStaticSharedArray(Int64, (M,))
    t = blockIdx().x % Int32
    lid = (threadIdx().x - 1) % Int32
    G = blockDim().x % Int32
    j = lid
    while j < M
        @inbounds sh[j + 1] = 0
        j += G
    end
    CUDA.sync_threads()
    t0 = t - Int32(1)
    tc = (t0 % nt[1], (t0 ÷ nt[1]) % nt[2], t0 ÷ (nt[1] * nt[2]))
    o = map(a -> a * Int32(B) + g - Int32(PAD), tc)          # box nodes o+1 .. o+W
    J = map(PMC.loaded, nodes)
    TN(m) = TileNodes{B,W,typeof(J[1]),typeof(pointer(sh))}(J[CS[m]], pointer(sh) + 8 * W^3 * S * (m - 1), o)
    i = Int(@inbounds tstart[t]) + Int(lid)
    stop = Int(@inbounds tstop[t])
    while i <= stop
        let i = i                      # the closures below capture it
        @inbounds if s.status[i] == PMC.ALIVE
            ax = PMC.particle_axes(s, i, shape, sts, n)
            full = PMC.particle_full(s, i, shape, sts, n)
            b = map((c, a) -> Int(c + a[1] + g), PMC.particle_cell(s, i, Val(3)), ax)
            inside = all(ntuple(d -> b[d] > o[d] && b[d] + 2 + full[d] <= o[d] + W, Val(3)))
            if inside
                ntuple(m -> (PMC.add_component!(TN(m), Val(CS[m]), s, i, ax, b, sx, qs[CS[m]], full); nothing), Val(NC))
            else
                ntuple(m -> (PMC.add_component!(J[CS[m]], Val(CS[m]), s, i, ax, b, sx, qs[CS[m]], full); nothing), Val(NC))
            end
        end
        end
        i += G
    end
    CUDA.sync_threads()
    j = lid
    while j < M
        v = @inbounds sh[j + 1]
        if v != 0
            jj = Int(j)
            l = jj % W^3
            k = (jj ÷ W^3) % S + 1
            m = jj ÷ (W^3 * S) + 1
            I = (o[1] + l % W + 1, o[2] + (l ÷ W) % W + 1, o[3] + l ÷ W^2 + 1)
            ntuple(Val(NC)) do mm
                if mm == m
                    q = J[CS[mm]].nodes.q
                    d = J[CS[mm]].nodes.dims
                    L = I[1] + ((I[2] - 1) + (I[3] - 1) * d[2]) * d[1]
                    ntuple(kk -> (kk == k && (@inbounds UA.modify!(pointer(q[kk], L), +, v, UA.monotonic, UA.device)); nothing), Val(S))
                end
                nothing
            end
        end
        j += G
    end
    return nothing
end
# the particles in the order of their tiles, then their cells in it; free slots last
function tile_order!(a, B)
    s = a.s
    n = Int64.(a.grid.n)
    nt = cld.(n, B)
    st, (c1, c2, c3) = s.status, s.cell
    key = map(st, c1, c2, c3) do x, i, j, k
        i, j, k = Int64(i) - 1, Int64(j) - 1, Int64(k) - 1
        t = i ÷ B + nt[1] * (j ÷ B + nt[2] * (k ÷ B))
        x == PMC.ALIVE ? t * B^3 + i % B + B * (j % B + B * (k % B)) : typemax(Int64)
    end
    perm = sortperm(key)
    a.ws.perm .= Int32.(perm)
    PMC.permute_species!(s, a.ws, nothing)
    kt = Array(key[perm]) .÷ B^3
    ntot = prod(nt)
    tstart, tstop = ones(Int32, ntot), zeros(Int32, ntot)
    for (i, t) in enumerate(kt)
        t < ntot || break
        tstop[t + 1] == 0 && (tstart[t + 1] = i)
        tstop[t + 1] = i
    end
    return CuArray(tstart), CuArray(tstop), Int32.(nt)
end
function tiles!(a, tl, B, S, comps; threads)
    tstart, tstop, nt = tl
    for CS in comps
        @cuda threads = threads blocks = length(tstart) tile_kernel!(a.nodes, a.s, a.shape, a.sts, Int32.(a.grid.n), Int32(PMC.guards(a.grid)), a.sx, a.q,
                                                                      tstart, tstop, nt, Val(B), Val(S), Val(CS))
    end
end
same(x, y) = all(map((p, q) -> all(map(isequal, p, q)), x, y))
function tile_table(a, S, comps; Bs = (4,), threads = (64, 128, 256))
    zero!(a); flux!(a, a.nodes); ref = snapshot(a)
    for B in Bs
        tl = tile_order!(a, B)
        occ = Array(tl[2]) .- Array(tl[1]) .+ 1
        println("B = $B: ", length(occ), " tiles, ", round(sum(occ) / count(>(0), occ); digits = 1), " particles per filled tile, most ", maximum(occ))
        println("  engine kernel in tile order ", tm(() -> flux!(a, a.nodes)))
        zero!(a); flux!(a, a.nodes)
        println("  same sums in this order: ", same(ref, snapshot(a)))
        println("  no adds, tile order         ", tm(() -> flux!(a, map(Sink{:none}, a.nodes))))
        for G in threads
            zero!(a); tiles!(a, tl, B, S, comps; threads = G)
            ok = same(ref, snapshot(a))
            println("  tiles, $G threads  ", tm(() -> tiles!(a, tl, B, S, comps; threads = G)), "  same sums: ", ok)
        end
    end
end
tile_table(a0, 1, ((1, 2, 3),); Bs = (4, 3, 6))
