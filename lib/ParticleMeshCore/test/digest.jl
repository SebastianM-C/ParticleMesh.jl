"The bytes of an array's entries, on the host: its bits, not its values (`-0.0` and a dual's partials count)."
bits(a::AbstractArray) = reinterpret(UInt8, vec(collect(a)))

"""
    fnv_digest(arrays...)

64-bit FNV-1a over the bytes of the arrays in order (on any backend). Unlike `hash`, it is fixed by
its definition, so a recorded value stays valid across Julia versions (T-260).
"""
function fnv_digest(arrays::AbstractArray...)
    h = 0xcbf29ce484222325
    for a in arrays
        h = fnv_bytes(h, bits(a))
    end
    return h
end

function fnv_bytes(h::UInt64, bytes)
    for b in bytes
        h = (h ⊻ UInt64(b)) * 0x00000100000001b3
    end
    return h
end

# The permutation as the digests were recorded, as `Int` (WP-041 made `ws.perm` `Int32`; its
# values are unchanged, so the recorded digests of the sort hold).
perm_digest(ws) = Int.(ws.perm)

"Digest lines (`kind|type|case|launch shape|digest`) grouped by everything except the launch shape: the digests of each case."
function by_case(lines)
    groups = Dict{String,Vector{String}}()
    for l in lines
        f = split(l, '|')
        push!(get!(groups, join(f[[1, 2, 3]], '|'), String[]), f[5])
    end
    return groups
end

"The functions named `*_digests` of the module `m` that a file `*cases.jl` of the directory `dir` defines: the digest families a suite's cases files hold."
function cases_digest_functions(m::Module, dir)
    fs = Function[]
    for n in names(m; all = true)
        endswith(string(n), "_digests") && isdefined(m, n) || continue
        f = getfield(m, n)
        f isa Function || continue
        any(mt -> (p = String(mt.file); dirname(p) == dir && endswith(p, "cases.jl")), methods(f)) && push!(fs, f)
    end
    return fs
end
