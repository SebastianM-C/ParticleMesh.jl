# Tests of the deposition study's prototypes (scripts/deposition/README.md), on the CPU backend:
#   julia +1.13 --project=scripts scripts/deposition/test/runtests.jl
# They run check.jl's checks, one testset per element type: the study's sorts give the engine's
# arrays, segments and permutation bit for bit, every deposit variant holds discrete continuity
# and agrees with the engine's Reference deposit_flux! to roundoff (at N = 2 the 2D deposit, at
# N = 3 the 3D one by cells and by nearest-node bins), and the variants that claim the engine's
# bits or bits independent of the launch have them.
using Test
include(joinpath(@__DIR__, "..", "check.jl"))
VERBOSE[] = false

const IDS = Dict(Float32 => "T-1300", Float64 => "T-1301", Dual{Nothing,Float32,3} => "T-1302")

for (T, tol) in TOLERANCES
    label = T <: Dual ? "Dual{Float32,3}" : string(T)
    @testset "$(IDS[T]) the deposition study's sorts and deposits against the engine and continuity, $label, N = 2 and 3 [WP-096, A2, A4, A8]" begin
        checks = check_all(T, tol)
        @test length(checks) >= 70
        @test any(c -> occursin("engine Reference, by node bins", c[1]) && occursin("N = 3", c[1]), checks)
        for (name, value, bound) in checks
            @testset "$name" begin
                @test value <= bound
            end
        end
    end
end
