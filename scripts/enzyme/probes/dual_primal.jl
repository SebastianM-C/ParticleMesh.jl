# WP-088 (#566), on any backend without Enzyme: the step of trapped_pieces.jl's state piece by piece
# in Float32 and in Dual, with a random tangent on every non-scratch float array but the births' kinks
# (as the dot-product check sets it; PM_CHECK_KINKS=1 keeps them), and after each piece the species' counts
# and the arrays whose values differ between the two runs. PM_CHECK_ONLY=<text> puts the tangent only on
# the arrays whose path contains <text> (e.g. `pending`).
#     JULIA_LOAD_PATH=@:<repo>:<repo>/lib/Wakefields:@stdlib julia +1.13 --project=lib/ParticleMeshElectromagnetic/test \
#       scripts/enzyme/probes/dual_primal.jl [tmid] [ppl]
tm = get(ARGS, 1, "180"); pp = get(ARGS, 2, "8")
empty!(ARGS); append!(ARGS, ["step", tm, pp, "2", "lib"])
include(joinpath(@__DIR__, "trapped_pieces.jl"))
using Random: Xoshiro
struct PTag end
std, pd, _ = start_of(trapped_problem(trapped_point([ForwardDiff.Dual{PTag}(F(x), zero(F)) for x in θ])...; energy = F(budget(1.9)), ppl, ny, float = F, law = "adk");
                      ppl, ny, backend = backend(), gather = CompensatedGather(; k = 1))
run!(std, pd, kmid; observer = ())
allarr!(out, path, x::AbstractArray) = (any(y -> y === x, values(out)) || (out[path] = x); out)
allarr!(out, path, x::Union{Tuple,NamedTuple}) = (foreach(k -> allarr!(out, "$path.$k", x[k]), keys(x)); out)
function allarr!(out, path, x)
    (isstructtype(typeof(x)) && !(x isa Module) && !(x isa Type)) || return out
    foreach(f -> isdefined(x, f) && allarr!(out, "$path.$f", getfield(x, f)), fieldnames(typeof(x)))
    return out
end
scratch(k) = occursin(".ws.", k) || occursin("_ws.", k) || occursin("flux_patch", k) || occursin(".scratch", k) || k == "st.ρ"
A, Ad = allarr!(Dict{String,Any}(), "st", st), allarr!(Dict{String,Any}(), "st", std)
L = leaves(st)
rng = Xoshiro(11)
fr = PEM.ionization_frame(st)
k1 = kmid + 1
# kinks
s = deepcopy(st); piece!(s, p, k1, Val(:sharpen)); c00 = Int(fr.electrons.count[1]); piece!(s, p, k1, Val(:ionize))
al = fr.atoms.status .== PEM.ALIVE
cap = PEM.capacity(fr.electrons)
born = [al[i] && c00 + i <= cap && PEM.ionization_frame(s).electrons.status[c00 + i] == PEM.ALIVE && fr.electrons.status[c00 + i] != PEM.ALIVE for i in eachindex(al)]
kink = al .& .!born
kinkarrs = Set(objectid.((fr.atoms.extras.pending, fr.atoms.w, PEM.bound_populations(fr.atoms.extras, Val(length(p.ionization.levels)))...)))
nokinks = get(ENV, "PM_CHECK_KINKS", "0") == "1"
only = get(ENV, "PM_CHECK_ONLY", "")
for k in intersect(keys(A), keys(Ad))
    size(A[k]) == size(Ad[k]) || continue
    if eltype(Ad[k]) <: ForwardDiff.Dual && haskey(L, k)
        v = randn(rng, F, size(A[k])); (scratch(k) || !occursin(only, k)) && fill!(v, 0)
        !nokinks && objectid(A[k]) in kinkarrs && (v[kink] .= 0)
        Ad[k] .= ForwardDiff.Dual{PTag}.(A[k], v)
    elseif eltype(Ad[k]) == eltype(A[k])
        copyto!(Ad[k], A[k])
    end
end
println("kinks excluded: ", !nokinks, " (", count(kink), " atoms, ", count(born), " births)", isempty(only) ? "" : "; tangent only on arrays matching $only")
count(born) == 0 && @warn "no births at this step: the kink mask covers every alive atom"
function compare(tag)
    Lp, Ld = allarr!(Dict{String,Any}(), "st", st), allarr!(Dict{String,Any}(), "st", std)
    rows = []
    for k in keys(Lp)
        haskey(Ld, k) || continue
        x, y = Ld[k], Lp[k]
        size(x) == size(y) || continue
        xv = eltype(x) <: ForwardDiff.Dual ? ForwardDiff.value.(x) : x
        scratch(k) && continue
        n = count(.!isequal.(xv, y))
        n > 0 && push!(rows, (k, n))
    end
    sp = [(Int(s.count[1]), count(==(PEM.ALIVE), s.status)) for s in (st.species..., PEM.ionization_frame(st).electrons)]
    sd = [(Int(s.count[1]), count(==(PEM.ALIVE), s.status)) for s in (std.species..., PEM.ionization_frame(std).electrons)]
    println("after $tag: (count, alive) Float32 $sp Dual $sd; arrays differing $(length(rows))")
    for r in sort(rows; by = r -> -r[2])[1:min(end, 8)]
        println("    ", r[1], " ", r[2])
    end
    flush(stdout)
end
compare("start")
for q in STEP_ORDER
    piece!(st, p, k1, Val(q)); piece!(std, pd, k1, Val(q))
    compare(string(q))
end
