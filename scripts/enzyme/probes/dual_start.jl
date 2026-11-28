# #622: where a Dual run of the trapped-beam case leaves the Float32 run when both start from the
# case (not from a state copied in, as dual_primal.jl does). Builds the start in Float32 and in
# Dual{N}, compares the two starts, then runs `nsteps` steps piece by piece and, after each piece,
# prints the species' counts and the arrays whose values differ (count, largest |Δ|).
#     JULIA_LOAD_PATH=@:<repo>:<repo>/lib/Wakefields:@stdlib julia +1.13 --project=lib/ParticleMeshElectromagnetic/test \
#       scripts/enzyme/probes/dual_start.jl [N] [tangent] [nsteps] [ppl]
# N: partials (default 1); tangent: zero (default) or a free parameter's index j (partial 1 seeded
# in it, as `trapped.jl cost method=dual1 dir=j`) or `all` (partial i in parameter i, as Dual{4});
# PM_BACKEND=cuda for the GPU; PM_DUAL_TRIG=split gives the Duals `sin` and `cos` of their value instead of
# ForwardDiff's `sincos` (`scripts/enzyme/split_trig.jl`). PM_DUAL_EVERY=m: whole steps instead, the states
# compared every m steps; at the first comparison that differs, both runs start again, step to the last
# one that agreed, and go on piece by piece until the first piece that differs.
N = parse(Int, get(ARGS, 1, "1"))
tangent = get(ARGS, 2, "zero")
nsteps = parse(Int, get(ARGS, 3, "3"))
pp = get(ARGS, 4, "8")
empty!(ARGS); append!(ARGS, ["step", "0", pp, "2", "lib"])
include(joinpath(@__DIR__, "trapped_pieces.jl"))
struct PTag end
include(joinpath(@__DIR__, "..", "split_trig.jl"))
const TRIG = get(ENV, "PM_DUAL_TRIG", "sincos")
TRIG == "split" && split_trig!(PTag)
seedof(j, i) = tangent == "zero" ? false : tangent == "all" ? i == j : (i == 1 && j == parse(Int, tangent))
θd = [ForwardDiff.Dual{PTag}(F(θ[j]), ntuple(i -> F(seedof(j, i)), N)...) for j in eachindex(θ)]
start(θ) = start_of(trapped_problem(trapped_point(θ)...; energy = F(budget(1.9)), ppl, ny, float = F);
                   ppl, ny, backend = backend(), gather = CompensatedGather(; k = 1))
std, pd, _ = start(θd)
sync()
println("Dual{$N}, tangent $tangent, trig $TRIG, $nsteps step(s), ppl $ppl, backend ", backend())
allarr!(out, path, x::AbstractArray) = (any(y -> y === x, values(out)) || (out[path] = x); out)
allarr!(out, path, x::Union{Tuple,NamedTuple}) = (foreach(k -> allarr!(out, "$path.$k", x[k]), keys(x)); out)
function allarr!(out, path, x)
    (isstructtype(typeof(x)) && !(x isa Module) && !(x isa Type)) || return out
    foreach(f -> isdefined(x, f) && allarr!(out, "$path.$f", getfield(x, f)), fieldnames(typeof(x)))
    return out
end
scratch(k) = occursin(".spectral.", k) || occursin(".ws.", k) || occursin("_ws.", k) || occursin("flux_patch", k) || occursin(".scratch", k) || k == "st.ρ"
value(x) = eltype(x) <: ForwardDiff.Dual ? ForwardDiff.value.(x) : x
first_diff = Ref("")
function compare(tag)
    Lp, Ld = allarr!(Dict{String,Any}(), "st", st), allarr!(Dict{String,Any}(), "st", std)
    rows = []
    for k in keys(Lp)
        (haskey(Ld, k) && !scratch(k)) || continue
        x, y = Array(value(Ld[k])), Array(Lp[k])
        size(x) == size(y) || continue
        bad = .!isequal.(x, y)
        n = count(bad)
        n == 0 && continue
        d = eltype(y) <: AbstractFloat ? maximum(abs.(Float64.(x[bad]) .- Float64.(y[bad]))) : NaN
        push!(rows, (k, n, d))
    end
    sp = [(Int(Array(s.count)[1]), count(==(PEM.ALIVE), Array(s.status))) for s in (st.species..., PEM.ionization_frame(st).electrons)]
    sd = [(Int(Array(s.count)[1]), count(==(PEM.ALIVE), Array(s.status))) for s in (std.species..., PEM.ionization_frame(std).electrons)]
    println("$tag: (count, alive) Float32 $sp Dual $sd; arrays differing $(length(rows))")
    for r in sort(rows; by = r -> -r[2])[1:min(end, 8)]
        @printf("    %-60s %8d  max |Δ| %.3e\n", r[1], r[2], r[3])
    end
    isempty(rows) || isempty(first_diff[]) && (first_diff[] = tag)
    flush(stdout)
    return length(rows)
end
every = parse(Int, get(ENV, "PM_DUAL_EVERY", "0"))
compare("start")
if every == 0
    for k in 1:nsteps, q in STEP_ORDER
        piece!(st, p, k, Val(q)); piece!(std, pd, k, Val(q)); sync()
        compare("step $k $q")
    end
else
    clean, dirty = 0, 0
    for k in 1:nsteps
        step!(st, p, k; observer = ()); step!(std, pd, k; observer = ()); sync()
        (k % every == 0 || k == nsteps) || continue
        if compare("after step $k") > 0
            global dirty = k
            break
        end
        global clean = k
    end
    if dirty > 0
        println("again from the start: $clean whole steps, then piece by piece to step $dirty")
        global st, p = start(F.(θ))[1:2]
        global std, pd = start(θd)[1:2]
        for k in 1:clean
            step!(st, p, k; observer = ()); step!(std, pd, k; observer = ())
        end
        sync()
        first_diff[] = ""
        done = false
        for k in (clean + 1):dirty, q in STEP_ORDER
            done && break
            piece!(st, p, k, Val(q)); piece!(std, pd, k, Val(q)); sync()
            global done = compare("step $k $q") > 0
        end
    end
end
println("first difference: ", isempty(first_diff[]) ? "none" : first_diff[])
