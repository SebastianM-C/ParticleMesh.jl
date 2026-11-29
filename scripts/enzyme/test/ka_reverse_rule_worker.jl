# WP-098: the subprocess of T-1331 (CPU) and T-1332 (CUDA), which runs Enzyme's reverse mode through
# KernelAbstractions kernels first with KernelAbstractions' own rule and then through
# scripts/enzyme/ka_reverse_rule.jl, and prints one `KARULE|<key>|<value>` line per result for the
# parent testset (lib/ParticleMeshElectromagnetic/test/ka_reverse_rule.jl) to check. Its own process,
# since the patch replaces the rule for every kernel of the process it is installed in.
#
#     julia +1.13 --project=lib/ParticleMeshElectromagnetic/test scripts/enzyme/test/ka_reverse_rule_worker.jl cpu|cuda [quick] [overwritten=... kaconst=...]
#
# It loads the patch as the drivers do, through scripts/enzyme/common.jl, which takes the switches
# out of ARGS. `quick`: only the installation, the switches as installed and the manifest.
#
# The cases: #546's two examples (an Active scalar and an Active isbits struct, a struct of an
# array and a scalar as MixedDuplicated), a reduction over 1000 threads with a struct that holds an
# integer field, and on CUDA one engine step, the 2D step with a laser antenna in vacuum, whose
# reverse gradient with respect to the laser's a₀ (an isbits struct the antenna's kernel takes as
# an Active argument) is compared with a forward-mode dual. On the CPU the engine step is left
# out: Enzyme does not differentiate the CPU backend's math builtins (#509).
const WHERE = get(ARGS, 1, "cpu")
WHERE in ("cpu", "cuda") || error("the worker's argument is cpu or cuda, not $WHERE")
const QUICK = "quick" in ARGS
using KernelAbstractions, Enzyme, Printf
if WHERE == "cuda"
    using CUDA, CUDACore
end
out(key, value) = (println("KARULE|", key, "|", value); flush(stdout))
const BE = WHERE == "cuda" ? CUDACore.CUDABackend() : CPU()
dev(x) = (a = KernelAbstractions.allocate(BE, eltype(x), size(x)); copyto!(a, x); a)

struct S
    b::Float32
end
struct Coeffs{T}
    b::T
    c::T
    n::Int32
end
struct P{A}
    v::A
    c::Float32
end
KernelAbstractions.Adapt.@adapt_structure P

@kernel function k!(y, @Const(x), a, s)
    i = @index(Global)
    @inbounds y[i] = a * x[i] + s.b * x[i]^2
end
g!(y, x, a, s) = (k!(get_backend(y))(y, x, a, s; ndrange = length(y)); nothing)
@kernel function toy!(y, @Const(x), a, s)
    i = @index(Global, Linear)
    @inbounds y[i] = a * x[i] + s.b * x[i]^2 + s.c * s.n
end
toy_f!(y, x, a, s) = (toy!(get_backend(y))(y, x, a, s; ndrange = length(y)); nothing)
@kernel function km!(y, p)
    i = @index(Global)
    @inbounds y[i] = p.c * p.v[i]
end
gm!(y, p) = (km!(get_backend(y))(y, p; ndrange = length(y)); nothing)
gm2!(y, v, c) = gm!(y, P(v, c))

"#546's first example: (da, ds.b) with y = a·x + s.b·x², x = 1:4 and ȳ = 1."
function mwe1()
    x = dev(Float32[1, 2, 3, 4]); y = similar(x); dy = dev(ones(Float32, 4))
    r = Enzyme.autodiff(Reverse, g!, Const, Duplicated(y, dy), Const(x), Active(0.5f0), Active(S(0.25f0)))
    KernelAbstractions.synchronize(BE)
    return r[1][3], r[1][4].b
end

# 1. KernelAbstractions' own rule refuses an Active argument (#546)
msg = try
    mwe1(); "no error"
catch e
    sprint(showerror, e)
end
out("unpatched_refuses", occursin("Active kernel arguments not supported", msg))

# 2. the patch, through the drivers' loader: common.jl includes it and installs it with the switches
# it takes out of ARGS
ENV["PM_BACKEND"] = WHERE
include(joinpath(@__DIR__, "..", "common.jl"))
st = KA_RULE_STATE[]
out("installed", st === nothing ? "nothing" : "$(st.overwritten);$(st.kaconst)")
out("args_left", join(ARGS, " "))
out("same_options_again", install_ka_reverse_rule!(; st...) == st)
out("other_options_refused", try
    install_ka_reverse_rule!(; overwritten = st.overwritten === :all ? :enzyme : :all); false
catch e
    occursin("one process has one setting", sprint(showerror, e))
end)
# the switches as installed: what the rule takes as overwritten for a kernel with a Const and an
# Active argument when Enzyme marks nothing overwritten, and where `@Const`'s constify comes from
let KAExt = Base.get_extension(KernelAbstractions, :EnzymeExt)
    config = Enzyme.EnzymeRules.RevConfig{false, false, 1, (false, false, false), false, false}()
    out("modified_between", repr(KAExt._modified_between(config, (Const(1.0), Active(2.0)), Val(2))))
end
out("constify_from", basename(string(which(KernelAbstractions.constify, Tuple{Any}).file)))
m = ka_rule_manifest()
out("manifest", join((m["installed"], m["overwritten"], m["kaconst"], m["versions"]["KernelAbstractions"], m["versions"]["Enzyme"],
                      m["versions"]["EnzymeCore"], m["sha256"] == bytes2hex(open(sha256, joinpath(@__DIR__, "..", "ka_reverse_rule.jl")))), ";"))
QUICK && (out("done", true); exit(0))

# 3. #546's first example: da = Σx = 10, ds.b = Σx² = 30, exactly in Float32
da, dsb = mwe1()
out("mwe1_da", repr(da)); out("mwe1_dsb", repr(dsb))

# 4. 1000 threads, a struct with two floats and an integer: the reduction against Float64 sums
n = 1000
xh = Float32.(range(-0.5, 1; length = n))
x = dev(xh); y = similar(x); dy = dev(ones(Float32, n))
r = Enzyme.autodiff(Reverse, toy_f!, Const, Duplicated(y, dy), Const(x), Active(0.5f0), Active(Coeffs(0.25f0, 2.0f0, Int32(3))))
KernelAbstractions.synchronize(BE)
da, ds = r[1][3], r[1][4]
out("toy_da_rel", abs(Float64(da) - sum(Float64, xh)) / abs(sum(Float64, xh)))
out("toy_dsb_rel", abs(Float64(ds.b) - sum(Float64.(xh) .^ 2)) / sum(Float64.(xh) .^ 2))
out("toy_dsc", repr(ds.c))           # Σ s.n·ȳ = 3n
out("toy_dsn", repr(ds.n))           # an integer field has no adjoint: zero

# 5. a complex field and an empty launch (ndrange 0): the adjoints Σ x·ȳ (real part) and zero
struct Z
    z::ComplexF32
    n::Int32
end
@kernel function kz!(y, @Const(x), s)
    i = @index(Global)
    @inbounds y[i] = real(s.z) * x[i] + imag(s.z) * x[i]^2 + s.n
end
kz_f!(y, x, s, n) = (kz!(get_backend(y))(y, x, s; ndrange = n); nothing)
x = dev(Float32[1, 2, 3, 4]); y = similar(x); dy = dev(ones(Float32, 4))
r = Enzyme.autodiff(Reverse, kz_f!, Const, Duplicated(y, dy), Const(x), Active(Z(ComplexF32(0.5, 0.25), Int32(2))), Const(4))
KernelAbstractions.synchronize(BE)
out("complex_dz", repr(r[1][3].z))   # (Σx, Σx²) = (10, 30)
r = Enzyme.autodiff(Reverse, toy_f!, Const, Duplicated(similar(x, 0), similar(x, 0)), Const(similar(x, 0)), Active(0.5f0),
                    Active(Coeffs(0.25f0, 2.0f0, Int32(3))))
out("empty_launch", repr((r[1][3], r[1][4].b, r[1][4].c)))

# 6. #546's second example: the array's adjoint c·ȳ is kept, the scalar c's dropped and recorded
x = dev(Float32[1, 2, 3, 4]); y = similar(x); dy = dev(ones(Float32, 4))
dv = dev(zeros(Float32, 4))
r = Enzyme.autodiff(Reverse, gm2!, Const, Duplicated(y, dy), Duplicated(x, dv), Active(0.5f0))
KernelAbstractions.synchronize(BE)
out("mwe2_dv", repr(Array(dv)))
out("mwe2_dc", repr(r[1][3]))
out("dropped", join(ka_rule_manifest()["scalar_adjoints_dropped"], ";"))

# 7. on CUDA: one engine step through the patch against a forward-mode dual
if WHERE == "cuda"
    include(joinpath(@__DIR__, "..", "contract.jl"))       # scalar_dot
    # common.jl's steps_density!: `k` steps from the start, then the field energy density per node into E2
    # (its adjoint seeded with ones: J = ΣE2)
    # a 2D vacuum box with one antenna, the pulse's envelope at its peak at t = 0 (delay 0), so that the
    # first steps already radiate; every laser parameter may be a dual (A3)
    # (the problem's element type is a₀'s, so the dual run's state holds duals)
    function antenna_box(a0::R) where {R}
        n = (64, 32); L = (R(n[1] * 2π / 16), R(n[2] * 2π / 8))
        dt = R(95 // 100) / sqrt(1 / (L[1] / n[1])^2 + 1 / (L[2] / n[2])^2)
        laser = GaussianLaser(; a0, waist = R(6), duration = R(8), delay = R(0), focus = R(10), position = 10.0,
                              center = n[2] * 2π / 8 / 2, chirp = R(0), polarization = R(0), phase = R(0))
        return EMProblem("antenna", L, n, dt, 4, (), 1, (1, 0); lasers = (laser,))
    end
    function state(prob)
        st = EMState(prob, EMNumerics(; mode = Reference(), current = Esirkepov()); backend = backend())
        initialize!(st, prob)
        return st
    end
    function engine_step_check(k)
        prob = antenna_box(1.0)
        s, p = state(prob), params(prob)
        E2 = similar(s.fields.Ex); fill!(E2, 0); dE2 = similar(E2); fill!(dE2, 1)
        ds = Enzyme.make_zero(s)
        r = Enzyme.autodiff(set_runtime_activity(Reverse), steps_density!, Const, Duplicated(E2, dE2), Duplicated(s, ds), Active(p), Const(k))
        KernelAbstractions.synchronize(BE)
        J = sum(Float64, Array(E2))
        # the dual: a₀ with one partial; the vacuum start does not depend on a₀, so the state's term is zero
        probd = antenna_box(ForwardDiff.Dual{Nothing}(1.0, 1.0))
        sd, pd = state(probd), params(probd)
        E2d = similar(sd.fields.Ex); fill!(E2d, 0)
        steps_density!(E2d, sd, pd, k)
        KernelAbstractions.synchronize(BE)
        Jd = sum(Array(E2d))
        fwd = ForwardDiff.partials(Jd, 1)
        rev = scalar_dot(r[1][3], pd, 1)
        @printf("  engine step k = %d: J %.16e (dual's value %.16e), dJ/da0 forward %.16e reverse %.16e\n", k, J, ForwardDiff.value(Jd), fwd, rev)
        out("step$(k)_J_gap", abs(J - ForwardDiff.value(Jd)) / abs(J))
        out("step$(k)_rel", abs(rev - fwd) / abs(fwd))
        out("step$(k)_fwd", fwd)
        out("step$(k)_quadratic", abs(fwd - 2J) / abs(2J))    # in vacuum J ∝ a₀², so dJ/da₀ = 2J at a₀ = 1
    end
    foreach(engine_step_check, (1, 3))
end
out("done", true)
