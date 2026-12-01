using HDF5, Printf

const NX, NY, NZ = 128, 1104, 128

function load(path, step)
    h5open(path, "r") do f
        g = f["data/$step/particles/e"]
        ox = read(g["positionOffset/x"]); oy = read(g["positionOffset/y"]); oz = read(g["positionOffset/z"])
        px = read(g["position/x"]); py = read(g["position/y"]); pz = read(g["position/z"])
        w = read(g["weighting"])
        info = (eltype(ox), eltype(px), eltype(w),
                [read_attribute(g["positionOffset/$a"], "unitSI") for a in ("x", "y", "z")],
                [read_attribute(g["position/$a"], "unitSI") for a in ("x", "y", "z")])
        (; ox, oy, oz, px, py, pz, w, info)
    end
end

function main(dir)
a = load(joinpath(dir, "simData_000000.h5"), 0)
b = load(joinpath(dir, "simData_000005.h5"), 5)
println("types (offset, position, weighting): ", a.info[1:3])
println("unitSI positionOffset x,y,z: ", a.info[4], "  position x,y,z: ", a.info[5])
println("particles: step0 ", length(a.w), ", step5 ", length(b.w))
for (n, v) in (("x", a.ox), ("y", a.oy), ("z", a.oz))
    println("positionOffset $n range at step 0: ", extrema(v))
end

lin(ox, oy, oz) = Int(ox) + NX * (Int(oy) + NY * Int(oz)) + 1
idx = zeros(Int32, NX * NY * NZ)
dup = 0
for i in eachindex(a.w)
    k = lin(a.ox[i], a.oy[i], a.oz[i])
    idx[k] != 0 && (dup += 1)
    idx[k] = i
end
println("cells with more than one particle at step 0: ", dup)

ratio = fill(NaN, length(a.w))
cell = zeros(Int, 3, length(a.w))
matched = 0; posmismatch = 0; maxdpos = 0.0; unmatched = 0
for j in eachindex(b.w)
    k = lin(b.ox[j], b.oy[j], b.oz[j])
    i = idx[k]
    if i == 0
        unmatched += 1; continue
    end
    d = max(abs(a.px[i] - b.px[j]), abs(a.py[i] - b.py[j]), abs(a.pz[i] - b.pz[j]))
    maxdpos = max(maxdpos, d)
    d > 1e-3 && (posmismatch += 1)
    ratio[i] = (Float64(b.w[j]) / Float64(a.w[i]))^(1 / 5)
    cell[:, i] .= (a.ox[i], a.oy[i], a.oz[i])
    matched += 1
end
println("matched ", matched, ", unmatched at step 5 ", unmatched, ", in-cell position differs by >1e-3: ", posmismatch,
        ", max in-cell position change ", maxdpos)
ok = .!isnan.(ratio)
println("factor over all matched: min ", minimum(ratio[ok]), " max ", maximum(ratio[ok]))
nfin0 = count(!isfinite, a.w); nfin5 = count(!isfinite, b.w)
println("non-finite weights: step0 ", nfin0, " step5 ", nfin5, "; weight range step0 ", extrema(a.w), " step5 ", extrema(b.w))

function table(axis, bins)
    println("\n-- factor (w5/w0)^(1/5) along ", ("x", "y", "z")[axis], " (cell index; count, min, mean, max)")
    for (lo, hi) in bins
        sel = ok .& (lo .<= view(cell, axis, :) .<= hi)
        n = count(sel)
        if n == 0
            @printf("%4d-%4d  n=0\n", lo, hi)
        else
            r = ratio[sel]
            @printf("%4d-%4d  n=%8d  min %.9f  mean %.9f  max %.9f\n", lo, hi, n, minimum(r), sum(r) / n, maximum(r))
        end
    end
end
ybins = vcat([(i, i) for i in 0:19], [(lo, min(lo + 49, NY - 21)) for lo in 20:50:(NY - 21)], [(i, i) for i in (NY - 20):(NY - 1)])
xbins = vcat([(i, i) for i in 0:14], [(15, NX - 16)], [(i, i) for i in (NX - 15):(NX - 1)])
table(2, ybins); table(1, xbins); table(3, xbins)

low = ok .& (ratio .< 0.999)
println("\nparticles with factor < 0.999: ", count(low))
if any(low)
    for (ax, n) in ((1, "x"), (2, "y"), (3, "z"))
        c = view(cell, ax, low)
        u = sort(unique(c))
        println("  $n: min ", first(u), " max ", last(u), " extent ", last(u) - first(u) + 1, " cells, distinct ", length(u),
                length(u) <= 30 ? " -> $(u)" : "")
    end
end
end
main(ARGS[1])
