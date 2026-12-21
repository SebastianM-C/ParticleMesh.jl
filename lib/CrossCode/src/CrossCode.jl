"""
    CrossCode

The other codes of the cross-code comparisons (A5), Smilei v5.1 and PIConGPU 0.8.0, on the
cases of `scripts/crosscode/cases/`: their input generators and the readers of their output.

- `SmileiDeck`: the case files (`load_case`, `case_view`, `case_seeds`), the unit conversion to
  Smilei (`smilei_parameters`), the namelist (`namelist`), and a run directory with its
  `run.sh` and manifest (`prepare_run`), for the CPU and GPU builds.
- `PIConGPUDeck`: the conversion to PIConGPU's SI input (`picongpu_parameters`), the `.param`
  files (`param_files`), the run arguments and script, and a run directory (`prepare_run`).
- `SmileiRead`, `PIConGPURead`: Smilei's `scalars.txt` and `Fields<n>.h5`, PIConGPU's openPMD
  and energy files, as arrays with their positions.
- `LWFA`: the two codes on Wakefields' LWFA and ionization cases (`scripts/lwfa/`), with their
  methods in the extension `CrossCodeWakefieldsExt`, which loads with Wakefields.

The package loads no simulation code. The cases, the container recipes and the run directories
stay where the repository keeps them: `scripts/crosscode/cases/`, `scripts/crosscode/containers/`
and `scripts/runs/` (`CROSSCODE`, `SCRIPTS`, `ROOT` below); a path given to `load_case` or
`runs` given to `prepare_run` overrides them. The command lines are `scripts/crosscode/smilei.jl`
and `scripts/crosscode/picongpu.jl`; the observables of the runs are `LinearModes`'.
"""
module CrossCode

"The repository's `scripts/crosscode/` (cases, container recipes), `scripts/` (run directories) and root (relative paths in manifests)."
const ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRIPTS = joinpath(ROOT, "scripts")
const CROSSCODE = joinpath(SCRIPTS, "crosscode")

include("smilei.jl")
include("read.jl")
include("picongpu.jl")
include("lwfa.jl")

end
