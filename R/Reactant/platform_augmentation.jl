using Base.BinaryPlatforms
using Libdl
const Reactant_UUID = Base.UUID("0192cb87-2b54-54ad-80e0-3be72ad8a3c0")
const preferences = Base.get_preferences(Reactant_UUID)
Base.record_compiletime_preference(Reactant_UUID, "mode")
Base.record_compiletime_preference(Reactant_UUID, "gpu")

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

# Compute capability of every visible device. `cuInit` must have succeeded.
function cuDeviceComputeCapabilities(library_handle, device_count)
    capabilities = VersionNumber[]
    get_handle = Libdl.dlsym(library_handle, "cuDeviceGet"; throw_error=false)
    attribute_handle = Libdl.dlsym(library_handle, "cuDeviceGetAttribute"; throw_error=false)
    if get_handle === nothing || attribute_handle === nothing
        @debug "CUDA Driver library seems invalid (does not contain 'cuDeviceGet' or 'cuDeviceGetAttribute')"
        return capabilities
    end
    for ordinal in 0:(device_count - 1)
        device, major, minor = Ref{Cint}(), Ref{Cint}(), Ref{Cint}()
        status = ccall(get_handle, Cint, (Ptr{Cint}, Cint), device, ordinal)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, ..._MINOR = 76
        for (value, attribute) in ((major, 75), (minor, 76))
            status == 0 || break
            status = ccall(attribute_handle, Cint, (Ptr{Cint}, Cint, Cint), value, attribute, device[])
        end
        if status != 0
            @debug "Querying CUDA device $(ordinal) failed with status $(status)"
            continue
        end
        push!(capabilities, VersionNumber(major[], minor[]))
    end
    @debug "Detected CUDA compute capabilities $(join(capabilities, ", "))"
    return capabilities
end

# CUDA 13 dropped the architectures before compute capability 7.5 (Maxwell, Pascal, Volta),
# which need the CUDA 12.9 build even under a CUDA 13 driver. A machine that also has a
# device CUDA 12.9 cannot target gets the CUDA 13 build, in favor of the newer device.
function needs_cuda12(capabilities)
    requires_cuda13(capability) = capability in (v"8.8", v"10.7", v"11.0") || capability > v"12.1"
    return any(<(v"7.5"), capabilities) && !any(requires_cuda13, capabilities)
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
            capabilities = cuDeviceComputeCapabilities(handle, something(device_count, 0))
	        path = Libdl.dlpath(handle)
            Libdl.dlclose(handle)

            if gpu_version_tag == "none" && current_cuda_version isa VersionNumber
		        if device_count == nothing || device_count == 0
		            no_cuda_devices = true
		        end
                if v"12" <= current_cuda_version < v"13"
                    gpu_version_tag = "12.9"
                elseif v"13.0" <= current_cuda_version < v"14"
                    gpu_version_tag = needs_cuda12(capabilities) ? "12.9" : "13.1"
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

    return platform
end
