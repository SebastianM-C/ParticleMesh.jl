# The launch that adds the particles of the Reference() flux, for one state of a run, in several variants (WP-127). A variant
# is lib/ParticleMeshCore/src/flux_tiles.jl, with or without flux.jl, of this checkout or of a commit, with some of its text
# replaced, compiled in a module of its own, so one process times all of them on the same particles. Per species, right after
# a sort and in the three steps after it; the default deposit is the first, and each variant's sums are compared with its.
#
#   PM_GPU_HOLD="<queue> --hold -t tiles" julia +1.13 --project=scripts scripts/fast3d/tile_variants.jl \
#       <cpu|cuda> <case> <32|64> <partials> <run dir> [first steps]
#
# Outputs: result.toml and the manifest in the run directory.
#
# Cases: 3d (trapped 3D, step 600 on, tiles of 4), 2d (trapped 2D at λ₀/32, ny = 2, steps 1200 and 1600 on, tiles of 8),
# 3d8 (uniform, 128³ at 8 per cell), 2d16 (uniform, 1024² at 16 per cell). The particles are sorted by tiles, or by the default's
# bins with PLAIN=1, which times variants of the default deposit alone. It compiles on a small case of the same types
# first and takes its turn on the card (PM_GPU_HOLD) for the rest. ONLY=<regex> keeps some variants, SMALL_ONLY=1 stops
# after the small case. PROFILE=<regex> times nothing and opens one hardware-counter window per variant it names, for
# `ncu --profile-from-start off`, right after a sort and two steps later (tile_variants.sh).
const BACKEND, CASE = ARGS[1], ARGS[2]
const COMMAND = join([ARGS[1:4]; ARGS[6:end]], ' ')
const V, NP, OUT = ARGS[3] == "64" ? Float64 : Float32, parse(Int, ARGS[4]), mkpath(abspath(ARGS[5]))
const STEPS = length(ARGS) > 5 ? parse.(Int, split(ARGS[6], ',')) : CASE == "3d" ? [600] : CASE == "2d" ? [1200, 1600] : [20]
append!(empty!(ARGS), ["run", BACKEND])
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "scripts", "fast3d", "trapped.jl"))
include(joinpath(ROOT, "lib", "ParticleMeshCore", "test", "gpu_switch.jl"))
const PROFILE = haskey(ENV, "PROFILE") ? Regex(ENV["PROFILE"]) : nothing
PROFILE === nothing || (using CUDA; using GPUDiagnostics: hw_counter_window)
const BE = BACKEND == "cuda" ? CUDABackend() : CPU()
const N = startswith(CASE, "3d") ? 3 : 2
const B = haskey(ENV, "PLAIN") ? 0 : N == 3 ? 4 : 8
const T = NP == 0 ? V : Dual{StepTag,V,NP}
wait_be() = KernelAbstractions.synchronize(BE)
function tm(f, n)
    f(); wait_be()
    ts = map(1:n) do _
        wait_be(); t = time_ns(); f(); wait_be(); (time_ns() - t) / 1e6
    end
    return sort(ts)[(n + 1) ÷ 2]
end

# --- the variants --------------------------------------------------------------------------------------------------
source(file, commit) = commit === nothing ? read(joinpath(ROOT, "lib", "ParticleMeshCore", "src", file), String) :
                       read(Cmd(`git show $commit:lib/ParticleMeshCore/src/$file`; dir = ROOT), String)
# What flux.jl defines for plain arrays and other files of the engine extend: a variant calls the engine's.
const EXTENDED = (r"^@inline function atomic_add!\(J::DenseArray.*?^end\n"ms, r"^Base.@propagate_inbounds atomic_add!.*\n"m,
                  r"^@inline loaded\(.*\n"m, r"^@inline takes\(.*\n"m)
"""
A module with the tile kernel of `tiles` and, unless `flux` is `missing`, the plain kernel and the values of `flux`: commits, or
`nothing` for this checkout, with `patches` made in the text of the tile kernel.
"""
function variant(name, tiles, patches...; flux = missing)
    s = source("flux_tiles.jl", tiles)
    s = s[first(findfirst("# The most shared memory a workgroup", s)):end]
    for (a, b) in patches
        occursin(a, s) || error("$name: no $(repr(a))")
        s = replace(s, a => b)
    end
    f = flux === missing ? "" : foldl((t, r) -> occursin(r, t) ? replace(t, r => "") : error("$name: no $r"), EXTENDED; init = source("flux.jl", flux))
    M = Module(Symbol(name))
    own = Set(Symbol(m[1]) for m in eachmatch(r"^(?:@inline |@generated |@kernel |const |struct |function )*([A-Za-z_]+!?)(?:\(| =|\{| end)"m, f * s))
    setdiff!(own, (:atomic_add!, :loaded, :takes))
    union!(own, [Symbol(p, n) for n in own for p in ("gpu_", "_")])      # the names @kernel makes from a kernel's
    Core.eval(M, :(const Engine = $PMC))
    for n in names(PMC; all = true, imported = true, usings = true)
        startswith(string(n), '#') || n in own || n in (:eval, :include, :Engine, Symbol(name)) || !isdefined(PMC, n) || Core.eval(M, :(import .Engine: $n))
    end
    Base.include_string(M, f, name * "_flux")
    Base.include_string(M, s, name)
    for k in (flux === missing ? (:flux_tiles_kernel!,) : (:flux_tiles_kernel!, :flux_kernel!))
        Core.eval(M, :(parentmodule(typeof($k(CPU()).f)))) === M || error("$name: $k is not its own")
    end
    return M
end
by_tiles(name, args...; kw...) = (M = variant(name, args...; kw...); name => (a -> M.launch_sums!(a.ws.bins, a.nodes, a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, a.items)))
plain(name, flux) = (M = variant(name, nothing; flux); name => (a -> M.launch_flux!(a.nodes, a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing)))
const MAIN = "869e961d"                                  # before WP-127
slots(n) = "const TILE_SLOTS = 512" => "const TILE_SLOTS = $n"
items(n) = "tile_items(N) = N == 3 ? 64 : 128" => "tile_items(N) = $n"
const FEW, MANY = N == 3 ? (32, 128) : (64, 256)
const VARIANTS = Pair{String,Any}["default" => (a -> PMC.launch_flux!(a.nodes, a.s, a.shape, a.sts, a.grid, a.ws, a.sx, a.q, nothing))]
if B == 0
    append!(VARIANTS, [plain("default_main", MAIN), plain("default_again", nothing)])
else
    append!(VARIANTS, [
        by_tiles("main", MAIN; flux = MAIN),
        by_tiles("main_values", MAIN),
        by_tiles("list", nothing),
        by_tiles("list_main_values", nothing; flux = MAIN),
        by_tiles("list_in_slot_order", nothing, "crosses = any(particle_full(s, i, shape, st, n))" => "crosses = false"),
        by_tiles("list_1024", nothing, slots(1024)),
        by_tiles("list_2048", nothing, slots(2048)),
        by_tiles("list_items_$FEW", nothing, items(FEW)),
        by_tiles("list_items_$MANY", nothing, items(MANY)),
    ])
end

haskey(ENV, "ONLY") && filter!(v -> v[1] == "default" || occursin(Regex(ENV["ONLY"]), v[1]), VARIANTS)

# --- the states ---------------------------------------------------------------------------------------------------
const STEP = parse_step(B == 0 ? "reference-sort4" : "reference-sort4-tile$B")
θ0 = [TCASE.x0[i] for i in TCASE.free]
const θ = NP == 0 ? V.(θ0) : [Dual{StepTag}(V(θ0[j]), ntuple(i -> V(i == j), NP)...) for j in eachindex(θ0)]
function state(small)
    uniform = CASE == "3d8" ? (; cells = small ? 16 : 128, ppc = 2, steps = 100) : CASE == "2d16" ? (; cells = small ? 32 : 1024, ppc = 4, steps = 100) : nothing
    kw = small ? (; small_case(N)...) : (; ppl = N == 3 ? 16 : 32, rows = 128, ny = N == 3 ? 1 : 2)
    st, p, prob = start(θ, STEP; N, V, kw..., t_end = 300.0, backend = BE, uniform)
    eltype(st.ρ) === T || error("the state is in $(eltype(st.ρ))")
    return st, p, prob.nsteps
end
function half!(st, p, k)                                 # step k up to its current
    (; numerics, grid, dt) = st
    PME.sort_species!(st, k)
    PME.sharpen_gather!(st)
    PME.ionize!(PME.ionization_frame(st), st, p, k)
    pf = PME.particle_fields(st)
    for s in PME.deposited_species(st)
        PMC.launcher(PME.push_kernel!, BE, nothing)(s, pf, numerics.pusher, PME.read_shape(numerics), Int32(PMC.guards(grid)), s.q / s.m * dt / 2,
                                                    map(h -> dt / h, grid.dx), Int32.(grid.n); ndrange = PMC.capacity(s))
    end
    PME.retire_x!(PME.window_frame(st), st)
    return nothing
end
function finish!(st, p, k)                               # the rest of step k
    PME.current!(st.numerics.current, st)
    PME.retire_open!(PME.open_absorbers(st), st)
    PME.solve_fields!(st.numerics.solver, st.fields, st.grid, st.dt, st.modifiers, p, k)
    PME.advance_window!(PME.window_frame(st), st, p, k)
end
function fluxargs(st, m)
    s, ws = PME.deposited_species(st)[m], PME.deposited_workspaces(st)[m]
    vN = Val(N)
    sts = PMC.flux_staggers(PME.rho_stagger(vN), vN)
    q = PMC.flux_quantities(vN, get(PME.transverse_currents(vN), :quantity_y, PMC.NoQuantity()), get(PME.transverse_currents(vN), :quantity_z, PMC.NoQuantity()))
    sx = map(h -> h / st.dt, st.grid.dx)
    h = Base.top_set_bit(sum(PMC.capacity, PME.deposited_species(st)) - 1)
    nodes = ntuple(C -> PMC.integer_nodes(ws.flux, T, C, max(C - N, 0), C <= N ? sx[C] : one(T), h, size(st.fields.Jx), ws.flags), 3)
    # the exponents of the bounds, which a deposit leaves in the sums that the species share
    PMC.deposit_flux!(Reference(), st.fields.Jx, st.fields.Jy, st.fields.Jz, PME.deposited_species(st), st.numerics.shape, PME.rho_stagger(vN), st.grid,
                      PME.deposited_workspaces(st); dt = st.dt, PME.transverse_currents(vN)...)
    return (; s, ws, sts, q, sx, nodes, grid = st.grid, shape = st.numerics.shape, items = nothing)
end
zero!(a) = foreach(q -> foreach(x -> fill!(x, 0), q), a.ws.flux.q)
snapshot(a) = map(q -> map(Array, q), a.ws.flux.q)
"The largest difference of the first integers over the largest of them."
function differs(x, y)
    d = maximum(maximum(Float64.(abs.(widen.(p) .- widen.(q)))) for (a, b) in zip(x, y) for (p, q) in zip(a[1:(NP + 1)], b[1:(NP + 1)]))
    d == 0 && return 0.0
    return d / maximum(Float64(maximum(abs, p)) for a in x for p in a[1:(NP + 1)])
end

function runs((name, f), a)
    try
        f(a); wait_be()
        return true
    catch e
        println("$name fails: ", first(sprint(showerror, e), 1500)); flush(stdout)
        return false
    end
end

"Times of every variant from step `at` (a sort's) on over the four steps to the next sort, and the counts per tile."
function measure!(st, p, at, n, res)
    for k in at:(at + 3)
        half!(st, p, k)
        for m in eachindex(PME.deposited_species(st))
            a = fluxargs(st, m)
            r = get!(res, "species$m", Dict{String,Any}())
            if k == at
                r["alive"], r["capacity"] = alive_count(a.s), PMC.capacity(a.s)
                c = B == 0 ? Int32[] : sort(filter(>(0), diff(Array(a.ws.tiles.start))); rev = true)
                r["filled_tiles"], r["tiles"], r["largest_tiles"] = length(c), B == 0 ? 0 : length(a.ws.tiles.start) - 1, c[1:min(end, 8)]
            end
            r["alive"] == 0 && continue
            n == 1 && filter!(v -> runs(v, a), VARIANTS)      # the small case drops a variant that fails, not the others with it
            if PROFILE !== nothing
                for (name, f) in VARIANTS
                    occursin(PROFILE, name) && k - at in (0, 2) || continue
                    zero!(a); f(a); wait_be()
                    n == 1 || hw_counter_window(() -> (f(a); wait_be()), CUDABackend())
                    println("window: $CASE $V $NP step $k species $m $name"); flush(stdout)
                end
                continue
            end
            zero!(a); VARIANTS[1][2](a); wait_be(); ref = snapshot(a)
            for (name, f) in VARIANTS
                zero!(a); f(a); wait_be()
                d = differs(ref, snapshot(a))
                push!(get!(() -> Float64[], get!(() -> Dict{String,Any}(), r, "ms"), name), round(tm(() -> f(a), n); digits = 4))
                push!(get!(() -> Float64[], get!(() -> Dict{String,Any}(), r, "difference"), name), d)
            end
        end
        finish!(st, p, k)
    end
    return res
end

function go()
    t0 = time()
    st, p, last = state(true)                            # compile everything on the small case
    foreach(k -> step!(st, p, k; observer = nothing), 1:(last ÷ 2))
    small = Dict{String,Any}()
    measure!(st, p, first(k for k in (last ÷ 2 + 1):last if (k - 1) % 4 == 0), 1, small)
    st = p = nothing
    release(BE)
    println("compiled in ", round(time() - t0), " s"); flush(stdout)
    res = Dict{String,Any}("case" => CASE, "float" => string(V), "partials" => NP, "tile" => B, "gpu" => BE isa CPU ? "none" : string(CUDACore.name(CUDACore.device())),
                           "commit" => readchomp(Cmd(`git rev-parse HEAD`; dir = ROOT)), "main" => MAIN)
    haskey(ENV, "SMALL_ONLY") && return println(small)
    gpu_turn() do
        st, p, last = state(false)
        k = 1
        for at in STEPS
            at = first(j for j in at:last if (j - 1) % 4 == 0)
            foreach(j -> step!(st, p, j; observer = nothing), k:(at - 1))
            r = measure!(st, p, at, 15, Dict{String,Any}())
            res["step$at"] = r
            k = at + 4
            open(io -> TOML.print(io, res; sorted = true), joinpath(OUT, "result.toml"), "w")
            for (sp, x) in sort(collect(r); by = first)
                haskey(x, "ms") || continue
                println("$CASE $V $NP partials, step $at, $sp: alive $(x["alive"]), $(x["filled_tiles"]) of $(x["tiles"]) tiles filled, largest $(x["largest_tiles"])")
                for (name, _) in VARIANTS
                    ms = x["ms"][name]
                    println("  ", rpad(name, 26), lpad(round(sum(ms) / length(ms); digits = 3), 9), " ms  ", ms, "  difference ", round(maximum(x["difference"][name]); sigdigits = 2))
                end
                flush(stdout)
            end
        end
    end
    write_manifest(OUT; root = ROOT, backend = BE,
                   extra = Dict{String,Any}("run_id" => basename(normpath(OUT)), "generator" => "scripts/fast3d/tile_variants.jl", "work_package" => "WP-127", "args" => COMMAND,
                                            "env" => Dict{String,Any}(k => ENV[k] for k in ("ONLY", "PLAIN", "PROFILE") if haskey(ENV, k)),
                                            "outputs" => Dict{String,Any}("result.toml" => "sha256:" * file_hash(joinpath(OUT, "result.toml")))))
    println("DONE after ", round(time() - t0), " s")
    return res
end
go()
