# WP-119: what the reverse pass of the 3D trapped-beam case (`../trapped3d.jl`) spends in garbage
# collections and in host checkpoints, when the reverse rule frees its tape and when the host
# checkpoints are page-locked.
#
#     PM_BACKEND=cuda JULIA_LOAD_PATH=@:<repo>:<repo>/lib/Wakefields:<repo>/lib/RunManifests:@stdlib \
#       julia +1.13 -t 2 --project=lib/ParticleMeshElectromagnetic/test scripts/enzyme/probes/reverse_memory.jl <run dir> \
#       [runs=300:base,300:free,300:free-pin,985:free-pin] [warm=1] [c=12] [the case's keys of trapped3d.jl]
#
# Each run is `<steps>:<variant>` of the case with `c` checkpoints in host memory:
#
#   base      the rule as the KernelAbstractions fork has it: the tape of each kernel and the
#             adjoint buffers of its Active arguments are garbage until a collection finds them;
#   free      `unsafe_free!` on both once the reverse kernel that reads them is launched;
#   pin       the host checkpoints page-locked (`KernelAbstractions.pagelock!`) as they are allocated;
#   free-pin  both.
#
# The variants are read at run time by one override each of the rule and of the checkpoint's save
# and load, so that one compilation of the reverse pass serves all of them. The overrides are
# defined before the first reverse pass: a method defined later makes Enzyme compile it again
# (about 14 minutes). The warm-up compiles everything on trapped3d.jl's small box and checks its
# gradient against Dual{Float32,4}, with the `free-pin` variant.
#
# Per run: the seconds, those in collections and the number of full ones (`Base.gc_num`), the
# seconds in the checkpoints' saves and loads (the device synchronized around each), the peak of
# device memory, and the gradient of the summand after those steps with respect to the four free
# parameters. Writes result.toml after every run and manifest.toml into the run directory.
isempty(ARGS) && error("reverse_memory.jl <run dir> [key=value ...]")
include(joinpath(@__DIR__, "..", "trapped3d.jl"))
include(joinpath(REPO, "lib", "ParticleMeshCore", "test", "gpu_switch.jl"))    # gpu_turn
using RunManifests: write_manifest, file_hash

const DIR = ARGS[1]
const FREE = Ref(false)
const PIN = Ref(false)
const COPY_SECONDS = Dict("save" => 0.0, "load" => 0.0)
const KAX = ka_rule_ext()
const CPX = Base.get_extension(ParticleMeshElectromagnetic, :ParticleMeshElectromagneticCheckpointingExt)

free!(::Nothing) = nothing
free!(a::AbstractArray) = KernelAbstractions.unsafe_free!(a)
free!(tape) = hasproperty(tape, :words) ? free!(tape.words) : nothing    # a `ColumnTape`

# the fork's `EnzymeRules.reverse` for a kernel launch, with `free!` after the launch that reads the tape
@eval KAX function EnzymeRules.reverse(config::RevConfig, func::Const{<:Kernel}, ::Type{<:EnzymeCore.Annotation}, tape,
                                       args::Vararg{Any,N}; ndrange = nothing, workgroupsize = nothing) where {N}
    subtape, (nthreads,), tape_type = tape
    args2 = map(a -> _mixed_as_duplicated(func, a), args)
    kernel = func.val
    f = kernel.f
    be = backend(kernel)
    bufs = map(a -> _adjoint_buffer(be, a, nthreads), args2)
    ModifiedBetween = Val(_modified_between(config, args, Val(N)))
    Mode = split_mode(config, ModifiedBetween)
    rev_kernel = similar(kernel, rev)
    rev_kernel(f, Mode, subtape, Val(tape_type), bufs, args2...; ndrange, workgroupsize)
    (REVERSE_OPTIONS[].sync === :each || be isa KernelAbstractions.CPU) && synchronize(be)
    $FREE[] && $free!(subtape)
    adjoints = map(_reduce_adjoint, bufs, args2)
    $FREE[] && foreach($free!, bufs)
    return adjoints
end

"Run `f()` with the device synchronized around it and add its seconds to the copies' `name`."
function copy_time(f, name)
    sync()
    t0 = time_ns()
    f()
    sync()
    COPY_SECONDS[name] += (time_ns() - t0) / 1e9
    return nothing
end
function save_slot!(s, body, i)
    arrays = ParticleMeshElectromagnetic.evolved(body.state)
    if s.slots[i] === nothing
        # the slot's memory outside the copy's time
        s.slots[i] = map(arrays) do a
            h = Array{eltype(a)}(undef, size(a))
            PIN[] && !isempty(h) && KernelAbstractions.pagelock!(backend(), h)
            fill!(reinterpret(UInt8, vec(h)), 0x00)
            h
        end
    end
    copy_time(() -> ParticleMeshElectromagnetic.copy_arrays!(s.slots[i], arrays), "save")
    return s
end
@eval CPX Checkpointing.save!(s::EvolvedStorage{FT,true}, body::FT, i::Integer) where {FT<:StepBody} = $save_slot!(s, body, i)
@eval CPX function Checkpointing.load!(body::FT, s::EvolvedStorage{FT,true}, i::Integer) where {FT<:StepBody}
    $copy_time(() -> restore!(body.state, s.slots[i]), "load")
    return body
end

"One reverse pass of `n` steps of the case `o` (described by `d`) in the variant `v`, as a table of its numbers."
function reverse_case(o, d, n, v; c)
    v in ("base", "free", "pin", "free-pin") || error("variant $v: base, free, pin or free-pin")
    FREE[] = startswith(v, "free")
    PIN[] = endswith(v, "pin")
    foreach(k -> COPY_SECONDS[k] = 0.0, keys(COPY_SECONDS))
    sref = Ref{Any}(start_state(F.(THETA), o))
    (r, gc), t, peak, base = measured() do
        s = sref[]
        sref[] = nothing
        g0 = Base.gc_num()
        r = reverse_run(s, d.p, n; c, host = true)
        (r, Base.GC_Diff(Base.gc_num(), g0))
    end
    row = Dict{String,Any}("variant" => v, "steps" => n, "seconds" => t, "gc_seconds" => gc.total_time / 1e9, "gc_full" => gc.full_sweep,
                           "save_seconds" => COPY_SECONDS["save"], "load_seconds" => COPY_SECONDS["load"], "peak_bytes" => peak,
                           "base_bytes" => base, "J" => r.J)
    dst, dp = r.dst, r.dp
    r = nothing
    reclaim()
    g_state, g_params = gradient_from(dst, dp, o, d.v)
    row["gradient"] = g_state .+ g_params
    mark(@sprintf("%d steps, %s: %.1f s (collections %.1f s, %d full; saves %.1f s, loads %.1f s), peak %.2f GiB, J %.8g, gradient %s",
                  n, v, t, row["gc_seconds"], gc.full_sweep, row["save_seconds"], row["load_seconds"], gib(peak), row["J"], string(row["gradient"])))
    return row
end

function plain_case(o, d, n)
    st = start_state(F.(THETA), o)
    run!(st, d.p, 5; observer = ())
    _, t = measured(() -> run!(st, d.p, n - 5; first = 6, observer = ()))
    mark(@sprintf("plain steps 6 to %d: %.2f ms each", n, 1e3 * t / (n - 5)))
    return 1e3 * t / (n - 5)
end

function main_memory()
    runs = map(split(opt("runs", "300:base,300:free,300:free-pin,985:free-pin"), ',')) do r
        n, v = split(r, ':')
        (parse(Int, n), String(v))
    end
    c = parse(Int, opt("c", "12"))
    result = Dict{String,Any}("checkpoints" => c)
    write_out() = open(io -> TOML.print(io, result), joinpath(DIR, "result.toml"), "w")
    mkpath(DIR)
    write_manifest(DIR; root = REPO, backend = backend(),
                   extra = Dict{String,Any}("run_id" => basename(normpath(DIR)), "generator" => "scripts/enzyme/probes/reverse_memory.jl",
                                            "work_package" => "WP-119", "args" => join(ARGS, ' '), "ka_reverse_rule" => ka_rule_manifest()))
    if opt("warm", "1") == "1"
        FREE[] = PIN[] = true
        result["warm"] = sequence(case_opts(; warm = true); c = 4, host = true, duals = Int[], dual4 = true, primal = true, label = "warm-up")
        write_out()
    end
    o = case_opts()
    d = describe(o)
    reclaim()
    all(r -> r[1] <= d.n, runs) || error("the case has $(d.n) steps")
    result["steps_of_the_case"] = d.n
    result["checkpoint_bytes"] = d.checkpoint
    # the warm-up needs no turn at a shared card; the timed runs take one (PM_GPU_HOLD)
    gpu_turn() do
        result["plain_ms"] = plain_case(o, d, min(300, d.n))
        result["runs"] = Dict{String,Any}[]
        for (n, v) in runs
            push!(result["runs"], reverse_case(o, d, n, v; c))
            write_out()
        end
    end
    write_manifest(DIR; extra = Dict{String,Any}("outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(DIR, "result.toml")))))
    return nothing
end

main_memory()
