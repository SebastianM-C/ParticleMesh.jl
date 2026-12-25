# Reference digests recorded on a commit (WP-042), as recorded_2d.jl does for the 2D engine: the
# periodic solve at N = 1 and 2 (`spectral_digests`, checked by T-312) and the engine at N = 3
# (`engine3d_digests`, checked by T-875). Needs recorded_2d.jl (`recorded_2d_lines`), which drops
# the launch shape from each line. SPECTRAL_RECORDED was computed on 2cfcf7a (main before the solve
# was written over N) and E3D_RECORDED on 67db321, both in this package's test environment (the
# committed manifest) on the CPU backend with Julia 1.13 at 1 and 4 threads (identical), the gather
# lines with WP-132's sum axis by axis. The Dual
# lines also depend on the versions of the environment's packages: a scratch environment resolved
# afresh gave other bits for them, and the same bits for Float32 and Float64. A change to these bits is a change of a Reference result (A4):
# replace the lines only when the change is intended, and say so in the PR.

"""
    @test_recorded ex

`@test ex` on Julia 1.13, the release these digests were recorded with, and `@test_skip ex`
(recorded as broken) on later ones: the 1.14 pre-release gives other bits for the periodic solve
on the CPU (CI's `Julia pre` job on #471), while 1.13 gives the recorded ones on CI's machine and
on the one they were recorded on.
"""
macro test_recorded(ex)
    skip = Expr(:macrocall, Symbol("@test_skip"), __source__, ex)
    test = Expr(:macrocall, Symbol("@test"), __source__, ex)
    esc(:(VERSION >= v"1.14-" ? $skip : $test))
end

const SPECTRAL_RECORDED = String[
    "psolve|Float32|n=64|15989489460706605151",
    "psolve|Float32|n=37|14655268538146931380",
    "psolve|Float32|n=16x12|3260098323264257435",
    "psolve|Float32|n=13x7|14835322963947162698",
    "psolve|Float64|n=64|9596312669317177417",
    "psolve|Float64|n=37|7345340208687254874",
    "psolve|Float64|n=16x12|17230274763175838616",
    "psolve|Float64|n=13x7|14864212835172890851",
    "psolve|Dual{Float32,3}|n=64|1549872158457539797",
    "psolve|Dual{Float32,3}|n=37|8921437862240547629",
    "psolve|Dual{Float32,3}|n=16x12|12629066738373965354",
    "psolve|Dual{Float32,3}|n=13x7|10629577619240822537",
]

const E3D_RECORDED = String[
    "sort3d|Float32|extras|9154943829664418911",
    "deposit3d|Float32|1,Node,Node,Node|17692279121060832377",
    "gather3d|Float32|1,Node,Node,Node|6596482482897996207",
    "deposit3d|Float32|1,Center,Node,Node|15513734885588352013",
    "gather3d|Float32|1,Center,Node,Node|5520516921726693167",
    "deposit3d|Float32|2,Node,Node,Node|1007225971199532416",
    "gather3d|Float32|2,Node,Node,Node|1759978141870173600",
    "deposit3d|Float32|2,Center,Node,Node|17260641613893443213",
    "gather3d|Float32|2,Center,Node,Node|2968126593629365174",
    "fill3d|Float32|9x4x5|4283539803141469205",
    "fold3d|Float32|9x4x5|2335167567549140956",
    "load3d|Float32|ppc=2x1x3|12956367016357345857",
    "load3d|Float32|juttner|6843120863903443674",
    "psolve3d|Float32|n=8x6x5|10002232549544533799",
    "psolve3d|Float32|n=5x7x4|3346632857450206989",
    "sort3d|Float64|extras|8975370192918249787",
    "deposit3d|Float64|1,Node,Node,Node|16365539351784255318",
    "gather3d|Float64|1,Node,Node,Node|16308645604889037661",
    "deposit3d|Float64|1,Center,Node,Node|6074709075110948435",
    "gather3d|Float64|1,Center,Node,Node|7289958665453325084",
    "deposit3d|Float64|2,Node,Node,Node|14236548370331148625",
    "gather3d|Float64|2,Node,Node,Node|17010087753927607356",
    "deposit3d|Float64|2,Center,Node,Node|991056312743835627",
    "gather3d|Float64|2,Center,Node,Node|14840759555307742411",
    "fill3d|Float64|9x4x5|12168854357664917973",
    "fold3d|Float64|9x4x5|2282974716356012998",
    "load3d|Float64|ppc=2x1x3|5744449131121402333",
    "load3d|Float64|juttner|11630773828338041590",
    "psolve3d|Float64|n=8x6x5|14436748299744139850",
    "psolve3d|Float64|n=5x7x4|7157723751675553277",
    "sort3d|Dual{Float32,3}|extras|8532657984681010351",
    "deposit3d|Dual{Float32,3}|1,Node,Node,Node|18081136578803115232",
    "gather3d|Dual{Float32,3}|1,Node,Node,Node|7402421890406476671",
    "deposit3d|Dual{Float32,3}|1,Center,Node,Node|14497373129847720742",
    "gather3d|Dual{Float32,3}|1,Center,Node,Node|3526150964088226730",
    "deposit3d|Dual{Float32,3}|2,Node,Node,Node|8427611095033277498",
    "gather3d|Dual{Float32,3}|2,Node,Node,Node|7633824269782404083",
    "deposit3d|Dual{Float32,3}|2,Center,Node,Node|562215819691948550",
    "gather3d|Dual{Float32,3}|2,Center,Node,Node|6588672350221772007",
    "fill3d|Dual{Float32,3}|9x4x5|961921931305847525",
    "fold3d|Dual{Float32,3}|9x4x5|18314611366232433080",
    "load3d|Dual{Float32,3}|ppc=2x1x3|11666521483459799670",
    "load3d|Dual{Float32,3}|juttner|17696970653906030783",
    "psolve3d|Dual{Float32,3}|n=8x6x5|6158026272795281876",
    "psolve3d|Dual{Float32,3}|n=5x7x4|4155450022843091785",
]

# The 3D flux digests (`flux3d_digests`, checked by T-945), of WP-116's integer sums, recorded as E3D_RECORDED was.
const F3D_RECORDED = String[
    "flux3d|Float32|1,Node,Node,Node|11359234744193514227",
    "flux3d|Float32|1,Center,Node,Center|15583943609222001950",
    "flux3d|Float32|2,Node,Node,Node|59469404207475374",
    "flux3d|Float32|2,Center,Node,Center|1662697983085198378",
    "flux3d|Float64|1,Node,Node,Node|9536832411286503086",
    "flux3d|Float64|1,Center,Node,Center|14943347470666702860",
    "flux3d|Float64|2,Node,Node,Node|4428293601745294083",
    "flux3d|Float64|2,Center,Node,Center|17554831764625315372",
    "flux3d|Dual{Float32,3}|1,Node,Node,Node|6481088522976776448",
    "flux3d|Dual{Float32,3}|1,Center,Node,Center|13922957194148148301",
    "flux3d|Dual{Float32,3}|2,Node,Node,Node|16296944677749974426",
    "flux3d|Dual{Float32,3}|2,Center,Node,Center|6209556505502367496",
]
