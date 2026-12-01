module RunManifestsCUDACoreExt

using RunManifests: RunManifests
using CUDACore: CUDACore, CUDABackend

function RunManifests.backend_named(::Val{:cuda})
    CUDACore.functional() || throw(ArgumentError("backend cuda: CUDA is not functional on this machine"))
    return CUDABackend()
end

RunManifests.hardware(be::CUDABackend) =
    merge!(RunManifests.host_hardware(),
           Dict{String,Any}("backend" => "KernelAbstractions CUDA (CUDACore)", "gpu" => CUDACore.name(CUDACore.device()),
                            "gpu_total_memory_bytes" => Int(CUDACore.totalmem(CUDACore.device())),
                            "cudacore" => string(pkgversion(CUDACore))))

end
