# T-218: the Reference mode is bitwise reproducible across reruns and launch shapes (A4).

@testset "T-218 Reference mode is bitwise identical across reruns and launch shapes [A4, WP-014]" begin
    first = determinism_digests()
    second = determinism_digests()
    @test first == second
    # two explicit launch shapes give the same bits as the backend default
    for wgs in (32, 256)
        @test determinism_digests(; workgroupsize = wgs) == first
    end
end
