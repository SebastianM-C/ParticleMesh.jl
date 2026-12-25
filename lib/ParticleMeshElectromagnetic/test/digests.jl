# WP-108: one digest of a state and one driver for the digests of both suites, T-1411 to T-1413.
# `state_digest` (em_helpers.jl) is the one digest of a state at any N and with any modifier; the
# families of the cases files (cases.jl's `DIGEST_FAMILIES`) are what the digest driver
# (scripts/digest/digest.jl) prints, so a family left out of the list is a family no comparison
# between two trees sees.

include(joinpath(REPO, "scripts", "digest", "digest.jl"))

@testset "T-1411 every digest family of the module's cases files is in DIGEST_FAMILIES once, and takes the backend [A4, WP-108]" begin
    fams = collect(DIGEST_FAMILIES)
    @test allunique(fams)
    @test Set(fams) == Set(cases_digest_functions(@__MODULE__, @__DIR__))
    @test all(f -> hasmethod(f, Tuple{}, (:be, :workgroupsize)), fams)
end

"The states of T-1412: the 2D window with field ionization, the 2D window with the back-edge PML, the 3D window open along y and z with the PML on them and on its back edge."
function digest_states()
    a = ion_window(Float64; nsteps = 40)
    sa = ion_state(a)
    run!(sa, params(a), 40)
    b = back_lwfa(Float64; nsteps = 20)
    sb = back_state(b; back = PML(; cells = 6, kappa_max = 2, alpha_max = 0.1))
    run!(sb, params(b), 20)
    c = window_lwfa_3d(Float64; nsteps = 12, bd = (:open, :open))
    sc = window_state_3d(c; absorber = PML(; cells = 4, kappa_max = 2, alpha_max = 0.1), back = PML(; cells = 6, alpha_max = 0.2))
    run!(sc, params(c), 12)
    return (("2d window ionization", sa), ("2d back PML", sb), ("3d window PML", sc))
end

# The digest reads every byte of everything a state evolves (the restart's list, `evolved`), K and the
# histories, and not the push's scratch, the species' old positions: one flipped bit at the first, the middle or the last byte of
# any one of those arrays, the lowest or the highest bit (a sign bit at the last byte of a Float64
# array), changes it, and flipping the bit back restores it.
@testset "T-1412 state_digest changes with one bit of any evolved array, K or history, and not with the push's scratch [A4, WP-108, WP-129]" begin
    for (label, st) in digest_states()
        arrays = (evolved(st)..., st.K, values(st.recorder.hist)...)
        scratch = [a for s in st.species for a in values(s.extras)]
        @test length(arrays) > 20
        d = state_digest(st)
        @test state_digest(st) == d
        seen = 0
        for a in arrays
            v = reinterpret(UInt8, vec(a))
            isempty(v) && continue
            for k in unique((1, cld(length(v), 2), length(v))), bit in (0x01, 0x80)
                v[k] ⊻= bit
                changed = state_digest(st) != d
                v[k] ⊻= bit
                @test changed
            end
            seen += 1
        end
        foreach(a -> fill!(a, one(eltype(a))), scratch)
        @test !isempty(scratch) && state_digest(st) == d
        @info "T-1412" label arrays = length(arrays) flipped = seen
    end
end

# The driver loads a suite's cases.jl into a module of its own and prints a family's result as one
# line each, `<suite> <family> <fields>`, the digest last: here ParticleMeshCore's spectral family and
# the module's back-edge PML family, each line the one this process computes. Its command line
# (`main`) takes the backend and a list of families, and refuses another backend or an unknown family.
@testset "T-1413 the digest driver prints a family of either suite from its cases.jl, with this process' bits [A4, WP-108]" begin
    suites = DigestDriver.load_suites(REPO)
    core, em = last.(suites)
    io = IOBuffer()
    DigestDriver.main(suites, ["cpu", "spectral_digests,back_digests"]; io)
    lines = split(String(take!(io)), '\n'; keepempty = false)
    @test lines == ["core spectral_digests " .* core.spectral_digests(); "em back_digests Float64 $(only(back_digests())[2])"]
    @test Set(nameof.(DigestDriver.families(core, CPU(), String[]))) ==
          Set(nameof.((core.DIGEST_FAMILIES..., core.CPU_DIGEST_FAMILIES...)))
    @test Set(nameof.(DigestDriver.families(em, CPU(), String[]))) == Set(nameof.(em.DIGEST_FAMILIES))
    @test DigestDriver.parse_args(String[]) == ("cpu", String[])
    @test_throws "cpu or cuda" DigestDriver.parse_args(["rocm"])
    @test_throws "no family named nosuch" DigestDriver.main(suites, ["cpu", "back_digests,nosuch"]; io)
end
