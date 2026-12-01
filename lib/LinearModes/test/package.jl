# The package itself (WP-113). Included by runtests.jl.
using Aqua

@testset "T-1462 LinearModes passes Aqua's checks and reads no output format and loads no simulation code [A6, A9, WP-113]" begin
    Aqua.test_all(LinearModes)
    # the theory and the fits need only these; EM's tests depend on the package, so anything more
    # would load into every EM test job
    deps = keys(TOML.parsefile(joinpath(pkgdir(LinearModes), "Project.toml"))["deps"])
    @test Set(deps) == Set(["JSON", "LinearAlgebra", "SpecialFunctions", "Statistics"])
end
