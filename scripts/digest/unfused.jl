# Whether two trees whose CUDA digests differ (digest.jl) differ only by the multiplies and adds that the compilers fuse. LLVM
# turns `muladd` into a fused operation and ptxas contracts others, and which ones depends on the code around them, so the same
# arithmetic can round differently, mostly in partials. On both trees, as compiled and with every fused operation of the PTX
# that rounds to nearest written as a multiply and an add (and `ptxas --fmad=false`): the digests of some families, and the
# flux cases with partials, compared between the trees and with the CPU's.
#
#   julia +1.13 --project=scripts scripts/digest/unfused.jl <cpu|cuda> <run dir> <other tree> [family,...]
#
# Both trees' scripts and electromagnetic test environments are instantiated. It starts one process per tree and compilation,
# two at a time, and writes result.toml and the manifest; `<tree>-<kind>/` keep each process' digests and log. `cpu` only
# checks this script, since nothing is rewritten there.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const KINDS = ("cpu", "compiled", "unfused")

if ARGS[1] == "worker"
    using Serialization
    include("digest.jl")
    const WHERE, KIND, DIR, FAMILIES = ARGS[2:5]
    const SUITES = DigestDriver.load_suites()                   # the tree whose test environment is active
    const CORE, EM = last(SUITES[1]), last(SUITES[2])
    if KIND == "unfused" && WHERE == "cuda"
        # A script in the place of ptxas: it rewrites the PTX of every kernel, and logs its calls and the fused operations left.
        jll = EM.CUDACore.CUDA_Compiler
        script = joinpath(DIR, "ptxas.sh")
        write(script, """
            #!/bin/sh
            echo call >> '$DIR/calls'
            for a; do f=\$a; done
            sed -E -i 's/^([[:space:]]*)fma\\.rn(\\.ftz)?\\.(f32|f64)[[:space:]]+([^,]+), ([^,]+), ([^,]+), ([^;]+);/\\1{ .reg .\\3 unfused; mul.rn\\2.\\3 unfused, \\5, \\6; add.rn\\2.\\3 \\4, unfused, \\7; }/' "\$f"
            grep -E '^[[:space:]]*(@[^ ]+ )?fma\\.' "\$f" >> '$DIR/left'
            exec '$(jll.ptxas_path)' --fmad=false "\$@"
            """)
        chmod(script, 0o755)
        Core.eval(parentmodule(typeof(jll.ptxas)), :(ptxas_path = $script))
    end
    const BE = KIND == "cpu" || WHERE == "cpu" ? CORE.CPU() : CORE.GPU_BACKEND
    BE === nothing && error("unfused.jl: no GPU: ", EM.GPU_SWITCH.reason)
    "A component's value and partials, one row each."
    rows(a) = reduce(hcat, [Float64[CORE.ForwardDiff.value(x), CORE.ForwardDiff.partials(x)...] for x in vec(Array(a))])
    const T = CORE.TYPES[findfirst(T -> T <: CORE.ForwardDiff.Dual, CORE.TYPES)]
    fluxes = Dict{String,Any}()
    for (N, f, sts) in ((2, CORE.continuity_case_2d, CORE.FLUX2D_DIGEST_PAIRS), (3, CORE.continuity_case_3d, CORE.FLUX3D_DIGEST_TRIPLES)), shape in CORE.SHAPES, st in sts
        c = f(T, CORE.Reference(), shape, st; workgroupsize = nothing, be = BE)
        fluxes["$(N)D order $(CORE.order(shape)) $(CORE.stagger_label(st))"] = map(rows, (c.Jx, c.Jy, c.Jz))
    end
    serialize(joinpath(DIR, "fluxes.jls"), fluxes)
    KIND == "cpu" || open(io -> DigestDriver.main(SUITES, [WHERE, FAMILIES]; io), joinpath(DIR, "digests.txt"), "w")
    exit()
end

using Serialization, TOML
using CUDACore: CUDACore, CUDABackend
using RunManifests: write_manifest, file_hash, git_commit, backend_named
const WHERE, DIR, OTHER = ARGS[1], abspath(ARGS[2]), abspath(ARGS[3])
const FAMILIES = length(ARGS) > 3 ? ARGS[4] : "flux2d_digests,flux3d_digests,m4_digests"
const TREES = ("other" => OTHER, "this" => ROOT)
out(tree, kind) = joinpath(DIR, "$tree-$kind")

function work(tree, path, kind)
    dir = mkpath(out(tree, kind))
    foreach(f -> rm(joinpath(dir, f); force = true), ("calls", "left"))
    cmd = `$(Base.julia_cmd()[1]) --project=$path/lib/ParticleMeshElectromagnetic/test -t 2 $(@__FILE__) worker $WHERE $kind $dir $FAMILIES`
    run(pipeline(addenv(cmd, "PM_TEST_GPU" => WHERE == "cuda" ? "1" : "0"); stdout = joinpath(dir, "log"), stderr = joinpath(dir, "log")))
end
asyncmap(((tree, path, kind),) -> work(tree, path, kind), [(t, p, k) for k in KINDS for (t, p) in TREES]; ntasks = 2)

"The largest difference of a component's value or partial, in eps(Float32) of that value's or partial's largest entry in `y`."
distance(x, y) = maximum(maximum(abs, a[q, :] - b[q, :]) / maximum(abs, b[q, :]) for (a, b) in zip(x, y) for q in axes(b, 1) if any(!iszero, b[q, :])) / eps(Float32)
lines_of(file) = isfile(file) ? countlines(file) : 0
result = Dict{String,Any}("this" => git_commit(ROOT).commit, "other" => git_commit(OTHER).commit, "families" => split(FAMILIES, ','))
flux(tree, kind) = deserialize(joinpath(out(tree, kind), "fluxes.jls"))
for kind in KINDS[2:3]
    a, b = (readlines(joinpath(out(t, kind), "digests.txt")) for t in ("other", "this"))
    length(a) == length(b) || error("$kind: $(length(a)) and $(length(b)) digests")
    fs = Dict{String,Any}()
    o, t, co, ct = flux("other", kind), flux("this", kind), flux("other", "cpu"), flux("this", "cpu")
    println(kind, ": ", count(a .!= b), " of ", length(a), " digests differ between the trees")
    println(rpad("flux with partials", 30), lpad("this - other", 14), lpad("other - CPU", 14), lpad("this - CPU", 14), "   entries that differ between the trees")
    for k in sort!(collect(keys(t)))
        d = (distance(t[k], o[k]), distance(o[k], co[k]), distance(t[k], ct[k]))
        n, values = sum(count(x .!= y) for (x, y) in zip(t[k], o[k])), sum(count(x[1, :] .!= y[1, :]) for (x, y) in zip(t[k], o[k]))
        fs[k] = Dict("this_other" => d[1], "other_cpu" => d[2], "this_cpu" => d[3], "entries" => sum(length, t[k]), "differ" => n, "values_differ" => values)
        println(rpad(k, 30), join(lpad(round(x; digits = 2), 14) for x in d), "   $n of $(sum(length, t[k])), values $values")
    end
    result[kind] = Dict{String,Any}("digests" => length(a), "digests_differ" => count(a .!= b), "flux" => fs,
                                    "ptxas_rewritten" => [lines_of(joinpath(out(t, kind), "calls")) for (t, _) in TREES],
                                    "fused_left" => [lines_of(joinpath(out(t, kind), "left")) for (t, _) in TREES])
end
result["digests_changed_by_unfusing"] = [count(readlines(joinpath(out(t, "compiled"), "digests.txt")) .!= readlines(joinpath(out(t, "unfused"), "digests.txt"))) for (t, _) in TREES]
result["cpu_fluxes_equal"] = flux("this", "cpu") == flux("other", "cpu")
println("the trees' fluxes are the same on the CPU: ", result["cpu_fluxes_equal"], "; digests that writing the operations apart changed, other and this: ", result["digests_changed_by_unfusing"])
open(io -> TOML.print(io, result; sorted = true), joinpath(DIR, "result.toml"), "w")
outputs = Dict{String,Any}(f => "sha256:" * file_hash(joinpath(DIR, f)) for f in ["result.toml"; ["$t-$k/digests.txt" for (t, _) in TREES for k in KINDS[2:3]]])
write_manifest(DIR; root = ROOT, backend = backend_named(WHERE),
               extra = Dict{String,Any}("run_id" => basename(normpath(DIR)), "generator" => "scripts/digest/unfused.jl", "families" => FAMILIES, "outputs" => outputs,
                                        "other_tree" => Dict{String,Any}("commit" => git_commit(OTHER).commit, "dirty" => git_commit(OTHER).dirty)))
