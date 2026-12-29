
# The MKL/Pardiso path still uses the package-extension mechanism (Pardiso.jl
# is the only consumer-facing way to access the MKL Pardiso solver). The
# Apple Accelerate path no longer does — `AccelerateWrapper` is built in via
# a `@static if Sys.isapple()` gate.

function _has_mkl_pardiso_ext()
    ext = Base.get_extension(@__MODULE__, :MKLPardisoExt)
    return !isnothing(ext)
end

_mkl_pardiso_install_error() =
    """The MKL/Pardiso extension is not available.
    Install the Pardiso package:
    julia> using Pkg; Pkg.add(\"Pardiso\")"""

# Minimum macOS for the AppleAccelerate (libSparse LU) backend. The
# `SparseFactorizationLU` code is API_AVAILABLE(macos(15.5)); older
# libSparse rejects factorization type 80.
const _AA_MIN_MACOS = v"15.5"

# Query the running macOS product version via the `kern.osproductversion`
# sysctl (libc, no subprocess). Returns a VersionNumber, or v"0" if the
# sysctl is unavailable (treated as "too old").
function _macos_product_version()
    Sys.isapple() || return v"0"
    buf = Vector{UInt8}(undef, 64)
    len = Ref{Csize_t}(length(buf))
    rc = ccall(
        :sysctlbyname, Cint,
        (Cstring, Ptr{UInt8}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t),
        "kern.osproductversion", buf, len, C_NULL, 0,
    )
    rc == 0 || return v"0"
    s = String(buf[1:(len[] - 1)])  # NUL-terminated; drop the NUL
    try
        return VersionNumber(s)
    catch
        return v"0"
    end
end

# The platform facts that decide which backend works.
function _host_platform()
    mkl_extension = _has_mkl_pardiso_ext()
    return (;
        apple = Sys.isapple(),
        macos = _macos_product_version(),
        arch = Sys.ARCH,
        mkl_extension = mkl_extension,
        mkl_library = mkl_extension && _mkl_is_available(),
    )
end

# `MKLPardisoExt` defines the method.
function _mkl_is_available end

# The platform rules of the backends. An empty string means that the backend works.
_missing_requirement(::KLUSolver, platform)::String = ""
_missing_requirement(::DenseSolver, platform)::String = ""
_missing_requirement(::SparseQRSolver, platform)::String = ""

function _missing_requirement(::AppleAccelerateLUSolver, platform)::String
    if !platform.apple
        return "The AppleAccelerateLU backend needs macOS. Use the KLU backend."
    elseif platform.macos < _AA_MIN_MACOS
        return "The AppleAccelerateLU backend needs macOS $(_AA_MIN_MACOS.major).$(_AA_MIN_MACOS.minor) " *
               "or newer; this computer has macOS $(platform.macos). Use the KLU backend."
    end
    return ""
end

function _missing_requirement(::MKLPardisoSolver, platform)::String
    if platform.arch !== :x86_64
        return "The MKLPardiso backend needs an x86_64 processor; this computer is " *
               "$(platform.arch). Use the KLU backend."
    elseif !platform.mkl_extension
        return "The MKLPardiso backend needs the Pardiso package. Add it, then run " *
               "`import Pardiso`."
    elseif !platform.mkl_library
        return "The MKLPardiso backend needs the Intel MKL library, and Pardiso cannot " *
               "load it. Use the KLU backend."
    end
    return ""
end

"""
    is_available(backend::LinearSolverType) -> Bool

Return `true` when `backend` works on this computer.
"""
is_available(backend::LinearSolverType) =
    isempty(_missing_requirement(backend, _host_platform()))

"""
    linear_solver_backend(name::AbstractString = default) -> LinearSolverType
    linear_solver_backend(backend::LinearSolverType) -> LinearSolverType

Return the linear solver backend for `name` (`"KLU"`, `"AppleAccelerateLU"`,
`"MKLPardiso"`, `"Dense"` or `"SparseQR"`). Without an argument, return the default backend of
this computer. `"SparseQR"` gives least-squares solutions, also for a singular matrix; the network
matrices do not accept it. Throw an error that says what is missing when the backend does not
work on this computer.
"""
function linear_solver_backend(backend::LinearSolverType)
    requirement = _missing_requirement(backend, _host_platform())
    isempty(requirement) || error(requirement)
    return backend
end

function linear_solver_backend(name::AbstractString)
    name == "SparseQR" && return SparseQRSolver()
    return linear_solver_backend(resolve_linear_solver(String(name)))
end

linear_solver_backend() = linear_solver_backend(_default_linear_solver())

"""
    supports_concurrent_use(backend::LinearSolverType) -> Bool

Return `true` when several tasks can use `backend` at the same time, with one factorization
cache for each task. Only KLU gives this guarantee: concurrent Apple Accelerate calls have
caused segmentation faults, and no test covers the other backends.
"""
supports_concurrent_use(::LinearSolverType) = false
supports_concurrent_use(::KLUSolver) = true

_has_apple_accelerate_backend() = is_available(AppleAccelerateLUSolver())

"""
    _default_linear_solver() -> String

Default sparse linear solver name. Returns "AppleAccelerateLU" on macOS
$(_AA_MIN_MACOS.major).$(_AA_MIN_MACOS.minor)+ (Apple's built-in libSparse LU via `AccelerateWrapper`)
and "KLU" elsewhere (non-Apple, or macOS older than $(_AA_MIN_MACOS.major).$(_AA_MIN_MACOS.minor)).
Used as the default for the `linear_solver` keyword on PTDF / LODF /
VirtualPTDF / VirtualLODF / VirtualMODF constructors.
"""
function _default_linear_solver()
    if _has_apple_accelerate_backend()
        return "AppleAccelerateLU"
    end
    return "KLU"
end
