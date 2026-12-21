# The options of the reverse rule for KernelAbstractions kernels, which every reverse gradient of
# scripts/enzyme/ runs through, and what a run manifest records of it. The rule itself comes with
# the package: the electromagnetic test environment, where the drivers run, and scripts/ take
# KernelAbstractions from the fork SebastianM-C/KernelAbstractions.jl (branch `particlemesh`,
# pinned by commit in the [sources] of lib/ParticleMeshElectromagnetic/test/Project.toml, which the
# workspace's manifest follows, and of scripts/Project.toml), whose Enzyme
# extension takes Active kernel arguments (a scalar or isbits struct derived from differentiated
# data, such as the antenna's laser or the window's refill densities), passes a MixedDuplicated one
# (a species) as Duplicated with its shadow struct, dropping the adjoints of its scalar fields,
# which A3 allows (charge and mass are never differentiated; the kernels it reaches are listed in
# the run manifest), and stores the per-thread tape column by column (#546).
#
# The driver options, which common.jl takes out of ARGS and the manifest records:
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
#       step). Plain loads give the same bits. The option changes every kernel in the process.
#   tape=columns (default) | records  the per-thread tape by 32-bit words, word w of every thread
#       contiguous, or as an array of the tape type (one record per thread).
#   sync=host (default) | each  on a GPU the rule waits for nothing the host does not read; `each`
#       waits after every reverse kernel.
# One process has one setting.
using KernelAbstractions, Enzyme
using SHA: sha256
using TOML

"The fork's Enzyme extension of KernelAbstractions, which carries the reverse rule."
function ka_rule_ext()
    ext = Base.get_extension(KernelAbstractions, :EnzymeExt)
    ext === nothing && error("KernelAbstractions' Enzyme extension is not loaded")
    isdefined(ext, :set_reverse_options!) ||
        error("this KernelAbstractions ($(pkgdir(KernelAbstractions))) has no reverse rule for Active kernel arguments: " *
              "the drivers take KernelAbstractions from the fork that lib/ParticleMeshElectromagnetic/test/Project.toml pins; run from that environment")
    return ext
end

"The options the drivers installed (`nothing` before `install_ka_reverse_rule!`)."
const KA_RULE_STATE = Ref{Any}(nothing)

const KA_RULE_CHOICES = (; overwritten = ("all", "enzyme"), kaconst = ("plain", "ka"), tape = ("columns", "records"), sync = ("host", "each"))

"""
    ka_rule_options!(args = ARGS; env = ENV) -> (; overwritten, kaconst, tape, sync)

The rule's options from the driver's arguments `overwritten=`, `kaconst=`, `tape=` and `sync=`,
which are removed from `args` (so a driver's own parsing never sees them). The environment
variables that once chose a patch file or the options are refused.
"""
function ka_rule_options!(args = ARGS; env = ENV)
    for k in ("PM_ENZYME_PATCH", "PM_ENZYME_ALL_OVERWRITTEN", "PM_ENZYME_NO_CONST")
        haskey(env, k) && error("$k is not read any more: the reverse rule comes with the KernelAbstractions fork, " *
                                "and its options are the driver options overwritten=, kaconst=, tape=, sync=")
    end
    opts = Dict(string(k) => first(v) for (k, v) in pairs(KA_RULE_CHOICES))
    keep = String[]
    for a in args
        k = first(split(a, "="; limit = 2))
        if occursin("=", a) && haskey(opts, k)
            opts[k] = String(last(split(a, "="; limit = 2)))
        else
            push!(keep, a)
        end
    end
    for (k, v) in pairs(KA_RULE_CHOICES)
        opts[string(k)] in v || throw(ArgumentError("$k=$(opts[string(k)]): use $(join(v, " or "))"))
    end
    append!(empty!(args), keep)
    return NamedTuple{keys(KA_RULE_CHOICES)}(Tuple(Symbol(opts[string(k)]) for k in keys(KA_RULE_CHOICES)))
end

"""
    install_ka_reverse_rule!(; overwritten = :all, kaconst = :plain, tape = :columns, sync = :host)

Set the reverse rule's options for this process (see the file's header); a second call with other
options is refused, since `kaconst = :plain` changes every kernel of the process.
"""
function install_ka_reverse_rule!(; overwritten::Symbol = :all, kaconst::Symbol = :plain, tape::Symbol = :columns, sync::Symbol = :host)
    opts = (; overwritten, kaconst, tape, sync)
    cur = KA_RULE_STATE[]
    if cur !== nothing
        cur == opts && return cur
        error("the KernelAbstractions reverse rule is set up with $cur already; one process has one setting")
    end
    for (k, v) in pairs(KA_RULE_CHOICES)
        string(opts[k]) in v || throw(ArgumentError("$k = $(opts[k]): use $(join(map(x -> ":" * x, v), " or "))"))
    end
    ka_rule_ext().set_reverse_options!(; overwritten, kaconst = kaconst === :plain ? :plain : :ka, tape, sync)
    KA_RULE_STATE[] = opts
    return opts
end

"Where this process's KernelAbstractions comes from: the manifest entry of the active environment (repository, revision, tree hash) and the version."
function ka_rule_source()
    d = Dict{String,Any}("version" => string(pkgversion(KernelAbstractions)))
    mf = Base.project_file_manifest_path(Base.active_project())    # a workspace's manifest is its root's
    (mf === nothing || !isfile(mf)) && return d
    entries = get(get(TOML.parsefile(mf), "deps", Dict()), "KernelAbstractions", Any[])
    isempty(entries) && return d
    for k in ("repo-url", "repo-rev", "git-tree-sha1")
        haskey(entries[1], k) && (d[k] = entries[1][k])
    end
    return d
end

"What a run manifest records of the rule: this file's sha256, the options, where KernelAbstractions comes from, the versions, and the kernels whose struct arguments lost their scalar adjoints."
function ka_rule_manifest()
    st = KA_RULE_STATE[]
    ext = Base.get_extension(KernelAbstractions, :EnzymeExt)
    dropped = ext !== nothing && isdefined(ext, :DROPPED) ? sort!(collect(ext.DROPPED)) : String[]
    return Dict{String,Any}("file" => "scripts/enzyme/ka_reverse_rule.jl", "sha256" => bytes2hex(open(sha256, @__FILE__)),
                            "installed" => st !== nothing,
                            (string(k) => (st === nothing ? "" : string(st[k])) for k in keys(KA_RULE_CHOICES))...,
                            "kernelabstractions" => ka_rule_source(),
                            "versions" => Dict("Enzyme" => string(pkgversion(Enzyme)), "EnzymeCore" => string(pkgversion(Enzyme.EnzymeCore)),
                                               "KernelAbstractions" => string(pkgversion(KernelAbstractions))),
                            "scalar_adjoints_dropped" => dropped)
end
