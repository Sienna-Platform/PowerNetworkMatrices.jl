"""
    PardisoLinSolveCache{T}

The MKL Pardiso [`LinearSolverCache`](@ref), with element type `T` (`Float64` or
`ComplexF64`). The `MKLPardisoExt` extension implements it. Load `Pardiso` to use it. MKL
Pardiso runs on x86_64 Linux and Windows only.

The cache keeps a copy of the factored matrix, because Pardiso reads the matrix again in the
solve phase for iterative refinement. The analysis of Pardiso depends on the values, so the
cache makes it again after `remember_order!` and `start_sequence!`.
"""
mutable struct PardisoLinSolveCache{T <: Union{Float64, ComplexF64}} <: PivotingCache{T}
    # A `Pardiso.MKLPardisoSolver`. Its type is not available without the extension.
    const ps::Any
    # The pattern is never written after construction, so workers share it.
    const A::SparseArrays.SparseMatrixCSC{T, Int32}
    analyzed::Bool
    is_factored::Bool
    scratch::Vector{T}
    scratch_mat::Matrix{T}
    const column_seen::Vector{Bool}
    # Task inside a method; see `_with_owner`.
    const owner::Threads.Atomic{UInt}
end

# One lock for the library.
const _PARDISO_LOCK = ReentrantLock()
_library_lock(::PardisoLinSolveCache) = _PARDISO_LOCK

Base.size(cache::PardisoLinSolveCache) = size(cache.A)
Base.size(cache::PardisoLinSolveCache, d::Integer) = size(cache.A, d)
Base.eltype(::Type{PardisoLinSolveCache{T}}) where {T} = T

function _check_matrix(
    cache::PardisoLinSolveCache,
    A::SparseArrays.SparseMatrixCSC,
    op::AbstractString,
)
    size(A) == size(cache.A) || throw(
        DimensionMismatch("Cannot $op: cache is $(size(cache.A)) but A is $(size(A))."),
    )
    (
        SparseArrays.getcolptr(A) == SparseArrays.getcolptr(cache.A) &&
        rowvals(A) == rowvals(cache.A)
    ) || throw(ArgumentError("Cannot $op: matrix has different sparsity structure."))
    return nothing
end

"""
    PardisoLinSolveCache(A::SparseMatrixCSC{T}) -> PardisoLinSolveCache{T}

A cache for the pattern of the square sparse matrix `A`, without a factorization. Throws when
the `Pardiso` package is not loaded or when MKL is not available on this platform.
"""
function PardisoLinSolveCache(
    A::SparseArrays.SparseMatrixCSC{T},
) where {T <: Union{Float64, ComplexF64}}
    _has_mkl_pardiso_ext() || error(_mkl_pardiso_install_error())
    return _make_pardiso_cache(A)
end

function _make_pardiso_cache end

is_factored(cache::PardisoLinSolveCache) = cache.is_factored

function Base.deepcopy_internal(::PardisoLinSolveCache, ::IdDict)
    return error(
        "deepcopy of a PardisoLinSolveCache is unsafe: the copy would share one native " *
        "MKL Pardiso factorization with the original. Two caches on one factorization " *
        "corrupt it, and the copy would use freed memory after the original is collected. " *
        "Share the owning matrix by reference, or build a new factorization.",
    )
end
