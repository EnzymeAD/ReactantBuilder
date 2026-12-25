# ROCm distributions for single GPU architecture families.
#
# AMD publishes its TheRock distribution once per architecture family, each
# holding the device kernels of that family only. AMDGPU.jl's ROCm_Runtime
# package lists these tarballs as its artifacts, and its platform augmentation
# tells which family the GPUs of a host belong to. Both are read from the files
# of the package: loading it would download the distribution for this machine.

using TOML

const ROCM_RUNTIME_DIR = let path = Base.find_package("ROCm_Runtime")
    path === nothing && error("ROCm_Runtime is not installed in the active project")
    dirname(dirname(path))
end

"The source code of ROCm_Runtime's platform augmentation."
function rocm_platform_augmentation()
    return read(joinpath(ROCM_RUNTIME_DIR, ".pkg", "platform_augmentation.jl"), String)
end

"""
    rocm_dist_source(rocm_version, rocm_arch, arch)

The tarball of the ROCm `rocm_version` (e.g. `"10.2"`) distribution for the GPU
architecture family `rocm_arch` (e.g. `"gfx110x_all"`) on Linux with the CPU
architecture `arch`, as a `FileSource`.
"""
function rocm_dist_source(rocm_version, rocm_arch, arch)
    artifacts = TOML.parsefile(joinpath(ROCM_RUNTIME_DIR, "Artifacts.toml"))["ROCm_Runtime"]
    dists = filter(artifacts) do entry
        entry["os"] == "linux" && entry["arch"] == arch && entry["rocm"] == rocm_version
    end
    matches = filter(entry -> entry["rocm_arch"] == rocm_arch, dists)
    if length(matches) != 1
        available = sort!([entry["rocm_arch"] for entry in dists])
        error(
            "expected one ROCm $rocm_version distribution for '$rocm_arch' on $arch, " *
            "found $(length(matches)); ROCm_Runtime lists: $(join(available, ", "))",
        )
    end
    download = only(only(matches)["download"])
    return FileSource(download["url"], download["sha256"])
end
