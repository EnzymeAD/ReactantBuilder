using Base.BinaryPlatforms
using Libdl
const Reactant_UUID = Base.UUID("0192cb87-2b54-54ad-80e0-3be72ad8a3c0")
const preferences = Base.get_preferences(Reactant_UUID)
Base.record_compiletime_preference(Reactant_UUID, "mode")
Base.record_compiletime_preference(Reactant_UUID, "gpu")
Base.record_compiletime_preference(Reactant_UUID, "rocm_arch")

const mode_preference = if haskey(preferences, "mode")
    expected = ("opt", "dbg")
    if isa(preferences["mode"], String) && preferences["mode"] in expected
        preferences["mode"]
    else
        @error "Mode preference is not valid; expected $(join(expected, ", ", ", or ")), but got '$(preferences["debug"])'"
        nothing
    end
else
    nothing
end

const gpu_preference = if haskey(preferences, "gpu")
    expected = ("none", "cuda", "rocm")
    if isa(preferences["gpu"], String) && preferences["gpu"] in expected
        preferences["gpu"]
    else
        @error "GPU preference is not valid; expected $(join(expected, ", ", ", or ")), but got '$(preferences["gpu"])'"
        nothing
    end
else
    nothing
end

const gpu_version_preference = if haskey(preferences, "gpu_version")
    expected = ("none", "12.9", "13.1", "10.2")
    if isa(preferences["gpu_version"], String) && preferences["gpu_version"] in expected
        preferences["gpu_version"]
    else
        @error "GPU version preference is not valid; expected $(join(expected, ", ", ", or ")), but got '$(preferences["gpu_version"])'"
        nothing
    end
else
    nothing
end

# `rocm_archs`, defined by build_tarballs.jl ahead of this file, lists what the
# ROCm artifacts were built against: "multiarch" for the ROCm distribution that
# covers every GPU architecture, anything else for the distribution of that one
# GPU architecture family.
const rocm_arch_preference = if haskey(preferences, "rocm_arch")
    if isa(preferences["rocm_arch"], String) && preferences["rocm_arch"] in rocm_archs
        preferences["rocm_arch"]
    else
        @error "ROCm architecture preference is not valid; expected $(join(rocm_archs, ", ", ", or ")), but got '$(preferences["rocm_arch"])'"
        nothing
    end
else
    nothing
end

# The entry of `rocm_archs` to use for the GPUs of this host, or `nothing` if
# no ROCm artifact supports them. `ROCmRuntime`, also defined ahead of this
# file, is the platform augmentation of AMDGPU.jl's ROCm_Runtime.
function rocm_arch_tag()
    rocm_arch_preference === nothing || return rocm_arch_preference
    # A host can hold GPUs of several families; `rocm_arch` lists the newest
    # architecture first.
    for arch in ROCmRuntime.rocm_arch(), family in rocm_archs
        family == "multiarch" && continue
        ROCmRuntime.rocm_arch_comparison_strategy(family, arch, true, false) && return family
    end
    return "multiarch" in rocm_archs ? "multiarch" : nothing
end

# adapted from `cudaRuntimeGetVersion` in CUDA_Runtime_jll
function cuDriverGetVersion(library_handle)
    function_handle = Libdl.dlsym(library_handle, "cuDriverGetVersion"; throw_error=false)
    if function_handle === nothing
        @debug "CUDA Driver library seems invalid (does not contain 'cuDriverGetVersion')"
        return nothing
    end
    version_ref = Ref{Cint}()
    status = ccall(function_handle, Cint, (Ptr{Cint},), version_ref)
    if status != 0
        @debug "Call to 'cuDriverGetVersion' failed with status $(status)"
        return nothing
    end
    major, ver = divrem(version_ref[], 1000)
    minor, patch = divrem(ver, 10)
    version = VersionNumber(major, minor, patch)
    @debug "Detected CUDA Driver version $(version)"
    return version
end

function cuInit(library_handle)
    function_handle = Libdl.dlsym(library_handle, "cuInit"; throw_error=false)
    if function_handle === nothing
        @debug "CUDA Driver library seems invalid (does not contain 'cuInit')"
        return nothing
    end
    status = ccall(function_handle, Cint, (Cuint,), 0)
    if status != 0
        @debug "Call to 'cuInit' failed with status $(status)"
        return nothing
    end
    return 0
end

function cuDeviceGetCount(library_handle)
    status = cuInit(library_handle)
    if status == nothing
	return nothing
    end
    function_handle = Libdl.dlsym(library_handle, "cuDeviceGetCount"; throw_error=false)
    if function_handle === nothing
        @debug "CUDA Driver library seems invalid (does not contain 'cuDeviceGetCount')"
        return nothing
    end
    version_ref = Ref{Cint}()
    status = ccall(function_handle, Cint, (Ptr{Cint},), version_ref)
    if status != 0
        @debug "Call to 'cuDeviceGetCount' failed with status $(status)"
        return nothing
    end
    version = version_ref[]
    @debug "Detected $(version) CUDA devices"
    return version
end

function amdDriverInitialized()::Bool
    amdgpu_module_path = "/sys/module/amdgpu"

    # First, check if the driver's module directory exists.
    if isdir(amdgpu_module_path)
        initstate_path = joinpath(amdgpu_module_path, "initstate")

        if isfile(initstate_path)
            # Case 1: The driver is a loadable module.
            # We need to read its state to see if it's 'live'.
            # The `open...do` block ensures the file is closed automatically.
            found = open(initstate_path) do file
                contains(read(file, String), "live")
            end
	    if found
    		@debug "Detected AMD live driver"
	    end
	    return true
        else
            # Case 2: The directory exists but `initstate` does not.
            # This implies the driver is built into the kernel and is active.
    	    @debug "Detected AMD driver built into kernel"
            return true
        end
    end

    # WSL2 has no amdgpu module: the GPU is reached through /dev/dxg and
    # ROCm's rocdxg backend, so look for a ROCm install instead.
    if ispath("/dev/dxg")
        rocm_path = get(ENV, "ROCM_PATH", "/opt/rocm")
        if isfile(joinpath(rocm_path, "lib", "libamdhip64.so")) ||
           Libdl.find_library(["libamdhip64.so.7", "libamdhip64.so"]) != ""
            @debug "Detected ROCm under WSL2"
            return true
        end
    end

    # If the directory doesn't exist, the driver isn't available.
    return false
end


function augment_platform!(platform::Platform)

    mode = get(ENV, "REACTANT_MODE", something(mode_preference, "opt"))
    if !haskey(platform, "mode")
        platform["mode"] = mode
    end

    # "none" is for no gpu, but use "nothing" here to distinguish the case where the
    # user explicitly asked for no GPU in the preferences.
    gpu = something(gpu_preference, "undecided")

    gpu_version_tag = something(gpu_version_preference, "none")

    # Don't do GPU discovery on platforms for which we don't have GPU builds.
    # Keep this in sync with list of platforms for which we actually build with GPU support.
    if !Sys.isapple(platform) && !Sys.iswindows()

        cuname = if Sys.iswindows()
            Libdl.find_library("nvcuda")
        else
            Libdl.find_library(["libcuda.so.1", "libcuda.so"])
        end

	should_add_cuda_dependency = nothing
	no_cuda_devices = false

        # if we've found a system driver, put a dependency on it,
        # so that we get recompiled if the driver changes.
        if cuname != "" && gpu == "undecided"
            handle = Libdl.dlopen(cuname)
            current_cuda_version = cuDriverGetVersion(handle)
	        device_count = cuDeviceGetCount(handle)
	        path = Libdl.dlpath(handle)
            Libdl.dlclose(handle)

            if gpu_version_tag == "none" && current_cuda_version isa VersionNumber
		        if device_count == nothing || device_count == 0
		            no_cuda_devices = true
		        end
                if v"12" <= current_cuda_version < v"13"
                    gpu_version_tag = "12.9"
                elseif v"13.0" <= current_cuda_version < v"14"
                    gpu_version_tag = "13.1"
                else
                    @warn "CUDA version $(current_cuda_version) in $(path) not supported with this version of Reactant (min supported: 12)"
                end
            end

            if gpu_version_tag != "none"
		        should_add_cuda_dependency = path
                gpu = "cuda"
            end
        end

        # if we've found a system driver, put a dependency on it,
        # so that we get recompiled if the driver changes.
	if amdDriverInitialized() && (gpu == "undecided" || no_cuda_devices)
            if rocm_arch_tag() === nothing
                @debug "Found no ROCm artifact for the AMD GPUs of this host; available: $(join(rocm_archs, ", "))"
            else
                #roname = ""
                #handle = Libdl.dlopen(roname)
                #path = Libdl.dlpath(handle)
                #Libdl.dlclose(handle)
                gpu_version_tag = "10.2"

                #@debug "Adding include dependency on $(path)"
                #Base.include_dependency(path)
                gpu = "rocm"
                should_add_cuda_dependency = nothing
            end
        end

	if should_add_cuda_dependency != nothing
        @debug "Adding include dependency on $(should_add_cuda_dependency)"
        Base.include_dependency(should_add_cuda_dependency)
	end

    end

    # If gpu option is still "undecided" (no preference expressed) at this point, then
    # make it "none" (no GPU support).
    if gpu == "undecided"
        gpu = "none"
    end

    gpu = get(ENV, "REACTANT_GPU", gpu)
    if !haskey(platform, "gpu")
        platform["gpu"] = gpu
    end

    gpu_version_tag = get(ENV, "REACTANT_GPU_VERSION", gpu_version_tag)
    if !haskey(platform, "gpu_version")
        platform["gpu_version"] = gpu_version_tag
    end

    if platform["gpu"] == "rocm" && !haskey(platform, "rocm_arch")
        platform["rocm_arch"] = get(ENV, "REACTANT_ROCM_ARCH", something(rocm_arch_tag(), "none"))
    end

    return platform
end
