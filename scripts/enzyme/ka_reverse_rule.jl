# WP-098: the one patch of KernelAbstractions' Enzyme reverse rule for kernels, which every reverse
# gradient of scripts/enzyme/ runs through (common.jl installs it). KernelAbstractions 0.10's rule
# refuses an Active kernel argument (a scalar or isbits struct derived from differentiated data, such
# as the antenna's laser or the window's refill densities) and fails on a MixedDuplicated one (#546).
# Here each thread of the reverse kernel writes its adjoint of every Active argument into a
# per-thread buffer, and the rule returns the buffer's sum: on the device for a float, on the host,
# field by field, for an isbits struct (small launches). A MixedDuplicated argument (a struct holding
# arrays and scalars, such as a species) passes as Duplicated with its shadow struct: the adjoints of
# its arrays are kept and those of its scalar fields (charge, mass) are dropped, which A3 allows
# (charge and mass are never differentiated); the kernels it reaches are listed in the run manifest
# (`ka_rule_manifest`).
#
# Delete this file once a release of KernelAbstractions carries JuliaGPU/KernelAbstractions.jl#979
# and one of Enzyme carries EnzymeAD/Enzyme.jl#3704 (MixedDuplicatedPtr), which #979 needs.
#
# `install_ka_reverse_rule!` refuses versions of Enzyme, EnzymeCore and KernelAbstractions other
# than those the GPU test (T-1332) passed on, and a KernelAbstractions whose Enzyme extension
# differs from the one checked by its sha256. To admit a new version: run T-1332 on a GPU with it
# (the electromagnetic test suite's gpu.jl), then add it to `KA_RULE_CHECKED`.
#
# Its two switches, driver options that common.jl takes out of ARGS and the manifest records:
#   overwritten=all (default) | enzyme  every argument of every kernel counts as overwritten between
#       the augmented forward and the reverse kernel, so Enzyme caches every value a reverse kernel
#       needs instead of reading it again from memory a later kernel may have changed. Enzyme's own
#       `overwritten` (`enzyme`) does not see writes into arrays reached through a struct, such as a
#       species, nor writes by later kernels: the ionization's birth slots read the electrons'
#       count, which the next kernel advances.
#   kaconst=plain (default) | ka  `plain` makes KernelAbstractions' `@Const` a plain argument. A
#       `@Const` array is read through the read-only (invariant) path, and Enzyme's reverse kernel
#       then reads it again instead of caching the value, which is wrong wherever a later kernel
#       changes the array (the electrons' count after the births, the sharpened fields at the next
#       step). Plain loads give the same bits. The switch changes every kernel in the process.
using KernelAbstractions, Enzyme
using Enzyme: EnzymeCore
using SHA: sha256

"The versions the GPU test of this patch (T-1332) passed on, and the sha256 of KernelAbstractions' Enzyme extension files."
const KA_RULE_CHECKED = (; enzyme = [v"0.13.221"], enzymecore = [v"0.8.28"], kernelabstractions = [v"0.10.8"],
                          ext_sha256 = Dict("EnzymeExt.jl" => "7361ee163c7124039816bc13c39a874e4753ae32b086212d1928d11519ea9a8e",
                                            "EnzymeCore08Ext.jl" => "d0fd32d23363fa0789cf9beaa195c49c8ac7f7c1c34cd6759c1478f6fd5f42b9"))

"The versions in this process and the sha256 of KernelAbstractions' Enzyme extension files."
function ka_rule_versions()
    ext = joinpath(pkgdir(KernelAbstractions), "ext")
    return (; enzyme = pkgversion(Enzyme), enzymecore = pkgversion(EnzymeCore), kernelabstractions = pkgversion(KernelAbstractions),
            ext_sha256 = Dict(f => (isfile(joinpath(ext, f)) ? bytes2hex(open(sha256, joinpath(ext, f))) : "missing")
                              for f in keys(KA_RULE_CHECKED.ext_sha256)))
end

"Why the patch refuses the versions `v` (a message), or `nothing` when they are the checked ones."
function ka_rule_refusal(v = ka_rule_versions(); checked = KA_RULE_CHECKED)
    bad = String[]
    for k in (:enzyme, :enzymecore, :kernelabstractions)
        getfield(v, k) in getfield(checked, k) ||
            push!(bad, "$k $(getfield(v, k)) (checked: $(join(getfield(checked, k), ", ")))")
    end
    for (f, h) in checked.ext_sha256
        get(v.ext_sha256, f, "missing") == h || push!(bad, "KernelAbstractions' ext/$f has sha256 $(get(v.ext_sha256, f, "missing")) (checked: $h)")
    end
    isempty(bad) && return nothing
    return "scripts/enzyme/ka_reverse_rule.jl was not checked against " * join(bad, "; ") *
           ". Run T-1332 (the electromagnetic suite's gpu.jl) on a GPU with these versions, then add them to KA_RULE_CHECKED."
end

"The options of the installed patch (`nothing` before `install_ka_reverse_rule!`)."
const KA_RULE_STATE = Ref{Any}(nothing)
"The kernels whose MixedDuplicated arguments lost their scalar adjoints in this process."
const KA_RULE_DROPPED = Set{String}()

"""
    ka_rule_options!(args = ARGS; env = ENV) -> (; overwritten, kaconst)

The patch's switches from the driver's arguments `overwritten=all|enzyme` and `kaconst=plain|ka`,
which are removed from `args` (so a driver's own parsing never sees them). The environment
variables that used to choose a patch file or the switches are refused.
"""
function ka_rule_options!(args = ARGS; env = ENV)
    for k in ("PM_ENZYME_PATCH", "PM_ENZYME_ALL_OVERWRITTEN", "PM_ENZYME_NO_CONST")
        haskey(env, k) && error("$k is not read any more: the drivers include scripts/enzyme/ka_reverse_rule.jl by name, " *
                                "and its switches are the driver options overwritten=all|enzyme and kaconst=plain|ka")
    end
    opts = Dict("overwritten" => "all", "kaconst" => "plain")
    keep = String[]
    for a in args
        k = first(split(a, "="; limit = 2))
        if occursin("=", a) && haskey(opts, k)
            opts[k] = String(last(split(a, "="; limit = 2)))
        else
            push!(keep, a)
        end
    end
    opts["overwritten"] in ("all", "enzyme") || throw(ArgumentError("overwritten=$(opts["overwritten"]): use all or enzyme"))
    opts["kaconst"] in ("plain", "ka") || throw(ArgumentError("kaconst=$(opts["kaconst"]): use plain or ka"))
    append!(empty!(args), keep)
    return (; overwritten = Symbol(opts["overwritten"]), kaconst = Symbol(opts["kaconst"]))
end

"""
    install_ka_reverse_rule!(; overwritten = :all, kaconst = :plain, versions = ka_rule_versions())

Replace KernelAbstractions' reverse rule for kernels in this process (see the file's header). It
refuses unchecked `versions` (`ka_rule_refusal`), and a second call with other options: the rule
and the `@Const` change apply to every kernel of the process, so one process has one setting.
"""
function install_ka_reverse_rule!(; overwritten::Symbol = :all, kaconst::Symbol = :plain, versions = ka_rule_versions())
    overwritten in (:all, :enzyme) || throw(ArgumentError("overwritten = $overwritten: use :all or :enzyme"))
    kaconst in (:plain, :ka) || throw(ArgumentError("kaconst = $kaconst: use :plain or :ka"))
    cur = KA_RULE_STATE[]
    if cur !== nothing
        cur == (; overwritten, kaconst) && return cur
        error("the KernelAbstractions reverse rule is installed with $cur already; one process has one setting")
    end
    msg = ka_rule_refusal(versions)
    msg === nothing || error(msg)
    KAExt = Base.get_extension(KernelAbstractions, :EnzymeExt)
    KAExt === nothing && error("KernelAbstractions' Enzyme extension is not loaded")
    all_ow = overwritten === :all
    dropped = KA_RULE_DROPPED
    @eval KAExt begin
        function _mixed_as_duplicated(func, a::EnzymeCore.MixedDuplicated)
            push!($dropped, string(nameof(func.val.f)) * " :: " * string(nameof(typeof(a.val))))
            return EnzymeCore.Duplicated(a.val, a.dval[])
        end
        _mixed_as_duplicated(func, a) = a

        # what the reverse kernel must take as changed since the forward one: an Active argument is
        # passed by value and never changes (taken as changed, Enzyme tapes it, and a laser struct's
        # tape type then holds `Any`, which a device array cannot)
        function _modified_between(config, args, ::Val{N}) where {N}
            ow = overwritten(config)
            rest = ntuple(i -> $all_ow ? !(args[i] isa EnzymeCore.Active) : (ow[i + 1] && !(args[i] isa EnzymeCore.Active)), Val(N))
            return ($all_ow || ow[1], false, rest...)
        end

        # the per-thread adjoint buffer of an Active argument, zeroed
        function _adjoint_buffer(be, a::EnzymeCore.Active, n)
            b = allocate(be, Core.Typeof(a.val), n)
            fill!(b, EnzymeCore.make_zero(a.val))
            return b
        end
        _adjoint_buffer(be, a, n) = nothing

        # the sum of the adjoints: real and complex float fields added; an integer or Bool field has
        # no adjoint (zero, the reduction's start); any other number is refused rather than reduced wrongly
        _radd(a::T, b::T) where {T<:Union{AbstractFloat,Complex{<:AbstractFloat}}} = a + b
        _radd(a::T, b::T) where {T<:Union{Integer,Complex{<:Integer}}} = a
        _radd(a::T, b::T) where {T<:Tuple} = map(_radd, a, b)
        @generated function _radd(a::T, b::T) where {T}
            T <: Number && return :(throw(ArgumentError(string("ka_reverse_rule.jl: no adjoint sum for a field of type ", $T))))
            fieldcount(T) == 0 && return :(a)
            return Expr(:new, T, [:(_radd(getfield(a, $i), getfield(b, $i))) for i in 1:fieldcount(T)]...)
        end
        _reduce_adjoint(::Nothing, a) = nothing
        _reduce_adjoint(b, a::EnzymeCore.Active{T}) where {T<:Union{AbstractFloat,Complex{<:AbstractFloat}}} = (isempty(b) ? zero(T) : sum(b))::T
        # the rule's return type must be inferred: assert it; `init` for an empty launch
        _reduce_adjoint(b, a::EnzymeCore.Active{T}) where {T} = foldl(_radd, Array(b); init = EnzymeCore.make_zero(a.val))::T

        @inline _store_adjoints!(::Tuple{}, ::Tuple{}, I) = nothing
        @inline function _store_adjoints!(bufs::Tuple, d::Tuple, I)
            b = first(bufs)
            b === nothing || (@inbounds b[I] = first(d))
            return _store_adjoints!(Base.tail(bufs), Base.tail(d), I)
        end

        function rev_active(ctx, f::FT, mode::Mode, subtape, ::Val{TapeType}, bufs, args...) where {Mode, FT, TapeType}
            ctx isa ConstArgs && return nothing
            checked = checked_context(ctx)
            _, reverse = EnzymeCore.autodiff_deferred_thunk(mode, TapeType, Const{Core.Typeof(f)}, Const{Nothing},
                                                            Const{Core.Typeof(checked)}, map(Core.Typeof, args)...)
            if __validindex(ctx)
                I = __index_Global_Linear(ctx)
                tp = subtape[I]
                d = reverse(Const(f), Const(checked), args..., tp)[1]
                # one entry per argument of the kernel body: the context, then `args`
                _store_adjoints!(bufs, Base.tail(d), I)
            end
            return nothing
        end

        function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:Kernel}, ::Type{Const{Nothing}}, args::Vararg{Any, N};
                                              ndrange = nothing, workgroupsize = nothing) where {N}
            args2 = map(a -> _mixed_as_duplicated(func, a), args)
            kernel = func.val
            f = kernel.f
            ndrange, workgroupsize, iterspace, dynamic = launch_config(kernel, ndrange, workgroupsize)
            ctx = _enzyme_mkcontext(kernel, ndrange, workgroupsize, iterspace)
            ctxTy = Core.Typeof(ctx)
            ModifiedBetween = Val(_modified_between(config, args, Val(N)))
            FT = Const{Core.Typeof(f)}
            Mode = split_mode(config, ModifiedBetween)
            TapeType, subtape, aug_kernel = _create_tape_kernel(kernel, Mode, FT, ctxTy, ndrange, iterspace, args2...)
            aug_kernel(f, Mode, subtape, Val(TapeType), args2...; ndrange, workgroupsize)
            return _augmented_return(kernel, subtape, (_ka_nthreads(ndrange, iterspace),), TapeType)
        end

        function EnzymeRules.reverse(config::RevConfig, func::Const{<:Kernel}, ::Type{<:EnzymeCore.Annotation}, tape, args::Vararg{Any, N};
                                     ndrange = nothing, workgroupsize = nothing) where {N}
            subtape, (nthreads,), tape_type = tape
            args2 = map(a -> _mixed_as_duplicated(func, a), args)
            kernel = func.val
            f = kernel.f
            be = backend(kernel)
            bufs = map(a -> _adjoint_buffer(be, a, nthreads), args2)
            ModifiedBetween = Val(_modified_between(config, args, Val(N)))
            Mode = split_mode(config, ModifiedBetween)
            rev_kernel = similar(kernel, rev_active)
            rev_kernel(f, Mode, subtape, Val(tape_type), bufs, args2...; ndrange, workgroupsize)
            synchronize(be)
            return map(_reduce_adjoint, bufs, args2)
        end
    end
    kaconst === :plain && @eval KernelAbstractions constify(arg) = arg
    KA_RULE_STATE[] = (; overwritten, kaconst)
    return KA_RULE_STATE[]
end

"What a run manifest records of the patch: its file's sha256, its switches, the versions, and the kernels whose struct arguments lost their scalar adjoints."
function ka_rule_manifest()
    st = KA_RULE_STATE[]
    v = ka_rule_versions()
    return Dict{String,Any}("file" => "scripts/enzyme/ka_reverse_rule.jl", "sha256" => bytes2hex(open(sha256, @__FILE__)),
                            "installed" => st !== nothing,
                            "overwritten" => st === nothing ? "" : string(st.overwritten),
                            "kaconst" => st === nothing ? "" : string(st.kaconst),
                            "versions" => Dict("Enzyme" => string(v.enzyme), "EnzymeCore" => string(v.enzymecore),
                                               "KernelAbstractions" => string(v.kernelabstractions)),
                            "scalar_adjoints_dropped" => sort!(collect(KA_RULE_DROPPED)))
end
