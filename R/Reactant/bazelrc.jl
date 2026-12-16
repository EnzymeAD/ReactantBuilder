# Helpers to read `deps/ReactantExtra/.bazelrc` of Reactant.jl at the pinned commit while the
# recipe is being evaluated, i.e. before BinaryBuilder fetches the sources.  We need the versions of
# the hermetic NVIDIA libraries it selects (e.g. `HERMETIC_NCCL_VERSION`) to set the compat bounds
# of the JLLs which provide those libraries at runtime.

using Base.BinaryPlatforms: AbstractPlatform
using BinaryBuilderBase: BinaryBuilderBase, storage_dir
using Downloads: Downloads
using LibGit2: LibGit2
using Pkg: Pkg
using SHA: sha256

const BAZELRC_PATH = "deps/ReactantExtra/.bazelrc"

"""
    fetch_bazelrc(repo, commit) -> String

Return the content of `.bazelrc` in `repo` at `commit`.  Use BinaryBuilder's cached clone of the
repository if it already has `commit`, otherwise download the file from GitHub: since `commit` is a
hash, the content is the same either way.
"""
function fetch_bazelrc(repo::String, commit::String)
    clone = joinpath(storage_dir("downloads"), "clones", string(basename(repo), "-", bytes2hex(sha256(repo))))
    if isdir(clone)
        content = LibGit2.with(LibGit2.GitRepo(clone)) do r
            LibGit2.iscommit(commit, r) || return nothing
            LibGit2.with(LibGit2.GitBlob(r, "$(commit):$(BAZELRC_PATH)")) do blob
                String(LibGit2.rawcontent(blob))
            end
        end
        content === nothing || return content
    end
    m = match(r"github\.com[/:]([^/]+/[^/]+?)(?:\.git)?$", repo)
    m === nothing && error("Cannot fetch $(BAZELRC_PATH) from $(repo) at $(commit): not a GitHub repository and no cached clone")
    url = "https://raw.githubusercontent.com/$(m[1])/$(commit)/$(BAZELRC_PATH)"
    return String(take!(Downloads.download(url, IOBuffer())))
end

"""
    parse_bazelrc(content) -> Dict{String,Vector{Vector{String}}}

Map each `--config` name (`""` for lines without one, e.g. `build --foo`) to the list of argument
lists of the lines defining it, in order.  Comments are skipped, quotes are removed.
"""
function parse_bazelrc(content::AbstractString)
    configs = Dict{String,Vector{Vector{String}}}()
    for line in eachline(IOBuffer(content))
        line = strip(line)
        (isempty(line) || startswith(line, '#')) && continue
        words = Base.shell_split(line)
        command, _, config = partition_colon(words[1])
        push!(get!(configs, config, Vector{String}[]), words[2:end])
    end
    return configs
end

function partition_colon(s::AbstractString)
    i = findfirst(':', s)
    i === nothing && return (String(s), "", "")
    return (String(s[1:i-1]), ":", String(s[i+1:end]))
end

"""
    repo_env(configs, config) -> Dict{String,String}

Values of all `--repo_env` variables set by `config`, following `--config=` inclusions in order,
so that later settings win like in Bazel.
"""
function repo_env(configs::Dict, config::String; seen=Set{String}())
    config in seen && error("Cyclic `--config=$(config)` in .bazelrc")
    push!(seen, config)
    env = Dict{String,String}()
    haskey(configs, config) || error(".bazelrc has no config named `$(config)`")
    for args in configs[config]
        i = 1
        while i <= length(args)
            arg = args[i]
            if startswith(arg, "--config=")
                merge!(env, repo_env(configs, arg[length("--config=")+1:end]; seen))
            elseif arg == "--config" && i < length(args)
                i += 1
                merge!(env, repo_env(configs, args[i]; seen))
            elseif startswith(arg, "--repo_env=")
                setenv!(env, arg[length("--repo_env=")+1:end])
            elseif arg == "--repo_env" && i < length(args)
                i += 1
                setenv!(env, args[i])
            end
            i += 1
        end
    end
    delete!(seen, config)
    return env
end

function setenv!(env::Dict{String,String}, assignment::AbstractString)
    name, sep, value = partition_eq(assignment)
    isempty(sep) || (env[name] = value)
    return env
end

function partition_eq(s::AbstractString)
    i = findfirst('=', s)
    i === nothing && return (String(s), "", "")
    return (String(s[1:i-1]), "=", String(s[i+1:end]))
end

"""
    registered_versions(name) -> Vector{VersionNumber}

All versions of package `name` registered in the reachable registries.
"""
function registered_versions(name::String)
    versions = VersionNumber[]
    for reg in Pkg.Registry.reachable_registries(), uuid in Pkg.Registry.uuids_from_name(reg, name)
        append!(versions, keys(Pkg.Registry.registry_info(reg[uuid]).version_info))
    end
    return sort!(unique!(versions))
end

"""
    external_lib_compat(configs, var, bazel_configs, jll; policy=:exact) -> (; version, compat)

The version of the hermetic library selected by `--repo_env=\$var` in `.bazelrc`, and the compat
bound for `jll` that goes with it.  The version must be the same in all `bazel_configs` (a JLL can
have a single compat bound for a dependency), and at least one registered version of `jll` must
satisfy the compat bound.  Throw an error otherwise.

`policy` decides which versions of `jll` are acceptable at runtime:

* `:exact`: exactly the same major.minor.patch version;
* `:minor`: same major version and equal or higher minor version.  This is the rule XLA itself
  enforces for cuDNN when it loads it.
"""
function external_lib_compat(configs::Dict, var::String, bazel_configs, jll::String; policy::Symbol=:exact)
    versions = Dict(c => get(repo_env(configs, c), var, nothing) for c in bazel_configs)
    if any(isnothing, values(versions))
        error("$(var) is not set in all of the configs $(join(bazel_configs, ", ")) in $(BAZELRC_PATH): $(versions)")
    end
    if length(unique(values(versions))) != 1
        error("""
              $(var) differs across configs in $(BAZELRC_PATH): $(versions).
              $(jll) can have a single compat bound, all configs must use the same version.""")
    end
    version = VersionNumber(only(unique(values(versions))))
    compat = if policy === :exact
        "=$(version.major).$(version.minor).$(version.patch)"
    elseif policy === :minor
        "$(version.major).$(version.minor) - $(version.major)"
    else
        throw(ArgumentError("unknown policy $(repr(policy)), expected :exact or :minor"))
    end
    registered = registered_versions(jll)
    spec = Pkg.Types.semver_spec(compat)
    if !any(v -> VersionNumber(v.major, v.minor, v.patch) in spec, registered)
        error("""
              $(BAZELRC_PATH) requires $(var)=$(version), but no version of $(jll) compatible with "$(compat)" is registered.
              Registered versions: $(join(registered, ", ")).
              Build a compatible version of $(jll) in Yggdrasil first (or update your local registry with `Pkg.Registry.update()`).""")
    end
    return (; version, compat)
end
