# Weighting ratio between openPMD steps, per cell, for PIConGPU species e (same cells, resting particles).
using HDF5
h = h5open(ARGS[1], "r")
function wmap(it)
    s = h["data"][string(it)]["particles"]["e"]
    c = (; (Symbol(k) => read(s["positionOffset"][k]) .+ read(s["position"][k]) for k in ("x","y","z"))...)
    w = read(s["weighting"]); px = read(s["momentum"]["x"]); py = read(s["momentum"]["y"])
    Dict((c.x[i], c.y[i], c.z[i]) => (w[i], px[i], py[i]) for i in eachindex(w))
end
m0, m5, m10 = wmap(0), wmap(5), wmap(10)
println("cells step0 $(length(m0)), step10 $(length(m10)), common $(length(intersect(keys(m0), keys(m10))))")
ys = sort(unique(k[2] for k in keys(m0)))
println("y range of particles: ", extrema(ys), " count of y rows ", length(ys))
r = [(k, m10[k][1] / v[1]) for (k, v) in m0 if haskey(m10, k)]
changed = filter(p -> abs(p[2] - 1) > 1e-5, r)
println("cells whose weighting changed 0→10: $(length(changed)) of $(length(r))")
if !isempty(changed)
    for (d, nm) in ((1, "x"), (2, "y"), (3, "z"))
        println("  $nm range of changed cells: ", extrema(getindex.(first.(changed), d)))
    end
    println("  min ratio ", minimum(last.(changed)), ", max ratio ", maximum(last.(changed)))
end
for y in (331.5, 335.5, 400.5), z in (0.5, 5.5, 11.5, 12.5, 63.5)
    row = [(x, get(m0, (x, y, z), (NaN,))[1], get(m5, (x, y, z), (NaN,))[1], get(m10, (x, y, z), (NaN,))[1]) for x in (0.5, 1.5, 5.5, 11.5, 12.5, 63.5, 127.5)]
    println("y=$y z=$z (x, w0, w5, w10): ", row)
end
pm = maximum(abs(v[2]) + abs(v[3]) for v in values(m10)); println("max |px|+|py| at step 10: ", pm)
