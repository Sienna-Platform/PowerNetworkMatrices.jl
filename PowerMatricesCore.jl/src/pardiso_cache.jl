"""
    PardisoLinSolveCache{T, S}

The MKL Pardiso [`LinearSolverCache`](@ref), with element type `T` (`Float64` or
`ComplexF64`). `S` is the type of the solver object, `Pardiso.MKLPardisoSolver`. The
`MKLPardisoExt` extension implements it. Load `Pardiso` to use it. MKL Pardiso runs on x86_64
Linux and Windows only.

The cache keeps a copy of the factored matrix, because Pardiso reads the matrix again in the
solve phase for iterative refinement. The analysis of Pardiso depends on the values, so the
cache makes it again after `remember_order!` and `start_sequence!`.
"""
mutable struct PardisoLinSolveCache{T <: Union{Float64, ComplexF64}, S} <: PivotingCache{T}
    # A `Pardiso.MKLPardisoSolver`. Its type exists only in the extension, so `S` holds it.
    const ps::S
    # The pattern is never written after construction, so workers share it.
    const A::SparseArrays.SparseMatrixCSC{T, Int32}
    analyzed::Bool
    is_factored::Bool
    scratch::Vector{T}
    scratch_mat::Matrix{T}
    const column_seen::Vector{Bool}
    const probe_v::Vector{T}
    const probe_x::Vector{T}
    # Task inside a method; see `_with_owner`.
    const owner::Threads.Atomic{UInt}
end

# One lock for the library.
const _PARDISO_LOCK = ReentrantLock()
_library_lock(::PardisoLinSolveCache) = _PARDISO_LOCK

Base.size(cache::PardisoLinSolveCache) = size(cache.A)
Base.eltype(::Type{<:PardisoLinSolveCache{T}}) where {T} = T

function _check_matrix(
    cache::PardisoLinSolveCache,
    A::SparseArrays.SparseMatrixCSC,
    op::AbstractString,
)
    _check_size(size(cache.A), A, op)
    (
        SparseArrays.getcolptr(A) == SparseArrays.getcolptr(cache.A) &&
        rowvals(A) == rowvals(cache.A)
    ) || _pattern_mismatch(op)
    return nothing
end

"""
    PardisoLinSolveCache(A::SparseMatrixCSC{T}) -> PardisoLinSolveCache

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
