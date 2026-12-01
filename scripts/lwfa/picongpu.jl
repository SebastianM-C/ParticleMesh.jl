# The PIConGPU 0.8.0 column of the LWFA case (included by scripts/lwfa/lwfa.jl): its run directory.
# The deck, the run script and the reader are `CrossCode.LWFA`'s (lib/CrossCode/ext/CrossCodeWakefieldsExt/
# picongpu.jl, whose header says how PIConGPU is matched to the case).

const PIC_KINDS = ("picongpu-vacuum", "picongpu-plasma")

"Write a PIConGPU run directory (params/, run.sh, case.toml, kind.txt, the manifest) into `dir`."
function prepare_picongpu(dir, case_path, case; plasma, tag, kind)
    p = picongpu_parameters(case; plasma)
    files = picongpu_param_files(case; plasma)
    mkpath(joinpath(dir, "params"))
    for (n, text) in files
        write(joinpath(dir, "params", n), text)
    end
    write(joinpath(dir, "run.sh"), picongpu_run_script(p))
    chmod(joinpath(dir, "run.sh"), 0o755)
    lay = p.layout
    write_manifest(dir; root = REPO, inputs = ["case.toml", "kind.txt", "run.sh", ("params/" .* sort(collect(keys(files))))...],
                   extra = Dict{String,Any}("run_id" => "lwfa-$tag/$kind", "code" => "PIConGPU 0.8.0", "case" => case.name,
                                            "generator" => "scripts/lwfa/lwfa.jl", "precision" => p.precision,
                                            "reference_wavelength_m" => p.units.lambda0, "arguments" => picongpu_arguments(p),
                                            "layout" => Dict{String,Any}("devices_y" => lay.devices, "local_y" => lay.local_y,
                                                                         "window_y" => lay.window, "cells" => collect(lay.cells),
                                                                         "j0" => lay.j0, "move_point" => lay.move_point)))
    return dir
end

