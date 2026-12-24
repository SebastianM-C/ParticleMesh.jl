module RunManifestsAMDGPUExt

using RunManifests: RunManifests
using AMDGPU: AMDGPU, ROCBackend

function RunManifests.backend_named(::Val{:rocm})
    AMDGPU.functional() || throw(ArgumentError("backend rocm: AMDGPU is not functional on this machine"))
    return ROCBackend()
end

RunManifests.hardware(be::ROCBackend) =
    merge!(RunManifests.host_hardware(),
           Dict{String,Any}("backend" => "KernelAbstractions ROCm (AMDGPU)", "gpu" => AMDGPU.HIP.name(AMDGPU.device()),
                            "gpu_total_memory_bytes" => Int(last(AMDGPU.info())),
                            "amdgpu" => string(pkgversion(AMDGPU))))

end
