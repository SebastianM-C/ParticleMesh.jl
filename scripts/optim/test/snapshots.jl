# Tests of the snapshot driver behind the Objectives page (scripts/optim/snapshots.jl):
#   julia +1.13 --project=scripts scripts/optim/test/snapshots.jl
using Test
include(joinpath(@__DIR__, "..", "snapshots.jl"))

@testset "T-1305 the page's byte maps and frame blobs: lo to 0, hi to 254, a missing value to 255, column-major; Int16 little-endian [WP-096]" begin
    M = [0.0 1.0 NaN; 0.5 -3.0 7.0]
    b = bytes(M, 0.0, 1.0)
    @test b["n"] == [2, 3] && b["lo"] == 0.0 && b["hi"] == 1.0
    @test base64decode(b["b64"]) == UInt8[0, 127, 254, 0, 0xff, 254]      # column-major, clamped, 0.5 rounds to 127
    @test bytes([-0.6 0.6], -0.6, 0.6)["b64"] == base64encode(UInt8[0, 254])
    @test byte8(0.7, 0.0, 1.0) == 178 && byte8(0.3, 0.0, 1.0) == 76 && byte8(-Inf, 0.0, 1.0) == 0xff    # 177.8 and 76.2 round to the nearest
    # the frames' blobs: the same bytes, one frame after another; Int16 little-endian of round(v·scale), clamped
    b = Blobs()
    put8!(b, "m", M, 0.0, 1.0)
    put8!(b, "m", 2 .* M, 0.0, 1.0)
    @test b.data["m"] == [base64decode(bytes(M, 0.0, 1.0)["b64"]); base64decode(bytes(2 .* M, 0.0, 1.0)["b64"])]
    @test b.index["m"]["frames"] == 2 && b.index["m"]["n"] == [2, 3]
    put16!(b, "v", [1.5, -2.3, 1e9], 2)
    @test b.data["v"] == UInt8[0x03, 0x00, 0xfb, 0xff, 0xff, 0x7f]
end

@testset "T-1306 the running envelope of a carrier over half a wavelength is its amplitude, also where the amplitude changes [WP-096]" begin
    ppl = 16                                                             # points per wavelength, as the lineouts use them
    A(i) = 1 + i / 400                                                   # a slowly growing amplitude
    v = [A(i) * sin(2π * i / ppl + 0.3) for i in 1:400]
    env = running_envelope(v, ppl ÷ 2)
    inner = (ppl + 1):(400 - ppl)
    @test all(i -> A(i - ppl ÷ 2) * cos(π / ppl) <= env[i] <= A(i + ppl ÷ 2), inner)
    @test maximum(abs.(env[inner] .- A.(inner)) ./ A.(inner)) < 0.05
    @test running_envelope([-2.0, -1.0, -3.0, -1.0], 1) == [2.0, 3.0, 3.0, 3.0]       # of |v|, also where v is negative throughout
end

@testset "T-1307 the sensitivity's case rebuilt with every parameter free is the witness case at WP-052's optimum, bit for bit [WP-096, WP-052, A3]" begin
    # A horizon of 470 steps: 56 past the injection at t = 150 (the full run has 830).
    nsteps = 470
    τ, n0, xc = SENS_P0[2], SENS_P0[7], SENS_P0[11]
    opt = JSON.parsefile(joinpath(@__DIR__, "..", "..", "..", "reports", "wp-052-fixed-energy-optimization", "witness2d.json"))["optimizer"][1]
    @test (τ, n0, xc) == Tuple(opt["phys"])                              # WP-052's recorded optimum, as recorded
    @test SENS_P0[1] == a0_at_energy(τ)
    @test energy_of(1.5, 6.0) == WITNESS_CASE.laser.energy
    @test SENS_P0[1] ≈ opt["a0"] rtol = 1e-12
    J = gain_of(ones(length(SENS_NAMES)); nsteps)
    @test J === witness_gain(τ, n0, xc; nsteps)
    @test J > 0
    # A parameter that the case holds fixed reaches the gain: a 1 % longer ramp changes it.
    z = ones(length(SENS_NAMES))
    z[findfirst(==(:ramp), SENS_NAMES)] = 1.01
    @test gain_of(z; nsteps) != J
end
