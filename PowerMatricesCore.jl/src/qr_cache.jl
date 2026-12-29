import SparseArrays: CHOLMOD
import SuiteSparse_jll

# Options of SuiteSparseQR
const _SPQR_ORDERING_DEFAULT = Cint(7)
const _SPQR_DEFAULT_TOL = -2.0
const _SPQR_QT_TIMES_B = Cint(0)
const _SPQR_RX_EQUALS_B = Cint(1)

"""
    QRLinSolveCache(A::SparseMatrixCSC{Float64})

A sparse QR factorization (SuiteSparseQR) that keeps the order of the columns between matrices with
the same pattern. `A` has as many rows as columns, or more. Call `full_factor!`, or
`symbolic_factor!` and `numeric_refactor!`, before `solve!`.

The solution is the least-squares solution. The factorization drops the columns that depend on
others, with the default tolerance of `LinearAlgebra.qr`, so a singular matrix has a solution too.
This tolerance is relative to the largest column, so scale the columns if their sizes are very
different.

Do not use one cache in two tasks at the same time.
"""
mutable struct QRLinSolveCache <: LinearSolverCache
    dims::Tuple{Int, Int}
    # The pattern of the symbolic analysis
    colptr::Vector{Int}
    rowval::Vector{Int}
    factors::Ptr{Cvoid}
    has_values::Bool
end

function QRLinSolveCache(A::SparseArrays.SparseMatrixCSC{Float64})
    size(A, 1) >= size(A, 2) || throw(
        DimensionMismatch(
            "matrix must have at least as many rows as columns; got $(size(A))",
        ),
    )
    cache = QRLinSolveCache(size(A), Int[], Int[], C_NULL, false)
    return finalizer(_finalize_factors!, cache)
end

Base.size(cache::QRLinSolveCache) = cache.dims
Base.size(cache::QRLinSolveCache, d::Integer) = d <= 2 ? cache.dims[d] : 1
Base.eltype(::Type{QRLinSolveCache}) = Float64
Base.deepcopy_internal(::QRLinSolveCache, ::IdDict) =
    error("QRLinSolveCache holds memory of SuiteSparseQR and cannot be copied.")

is_factored(cache::QRLinSolveCache) = cache.has_values

function _free_factors!(cache::QRLinSolveCache)
    cache.has_values = false
    cache.factors == C_NULL && return
    factors = Ref(cache.factors)
    cache.factors = C_NULL
    ccall(
        (:SuiteSparseQR_C_free, SuiteSparse_jll.libspqr),
        Cint,
        (Ptr{Ptr{Cvoid}}, Ptr{CHOLMOD.cholmod_common}),
        factors,
        CHOLMOD.getcommon(Int),
    )
    return
end

# At exit the operating system frees the memory, as for a KLU cache.
_finalize_factors!(cache::QRLinSolveCache) =
    KLUWrapper._PROCESS_EXITING[] || _free_factors!(cache)

function _check_size(cache::QRLinSolveCache, A)
    size(A) == size(cache) || throw(
        DimensionMismatch("the matrix has size $(size(A)), the cache $(size(cache))"),
    )
    return
end

# SuiteSparseQR needs all the entries of a symmetric matrix (`stype = 0`).
_to_cholmod(A) = CHOLMOD.Sparse(SparseArrays.SparseMatrixCSC{Float64, Int}(A), 0)

"""
    symbolic_factor!(cache::QRLinSolveCache, A) -> cache

Find the order of the columns for the pattern of `A`.
"""
function symbolic_factor!(cache::QRLinSolveCache, A::SparseArrays.SparseMatrixCSC{Float64})
    _check_size(cache, A)
    _free_factors!(cache)
    cache.factors = ccall(
        (:SuiteSparseQR_C_symbolic, SuiteSparse_jll.libspqr),
        Ptr{Cvoid},
        (Cint, Cint, Ptr{CHOLMOD.cholmod_sparse}, Ptr{CHOLMOD.cholmod_common}),
        _SPQR_ORDERING_DEFAULT,
        true,
        _to_cholmod(A),
        CHOLMOD.getcommon(Int),
    )
    cache.factors == C_NULL && error("SuiteSparseQR could not analyze the matrix.")
    cache.colptr = copy(SparseArrays.getcolptr(A))
    cache.rowval = copy(rowvals(A))
    return cache
end

"""
    numeric_refactor!(cache::QRLinSolveCache, A) -> cache

Factorize the values of `A`, which has the pattern of the last `symbolic_factor!`.
"""
function numeric_refactor!(cache::QRLinSolveCache, A::SparseArrays.SparseMatrixCSC{Float64})
    cache.factors == C_NULL && error("QRLinSolveCache: call symbolic_factor! first.")
    _check_size(cache, A)
    cache.colptr == SparseArrays.getcolptr(A) && cache.rowval == rowvals(A) ||
        throw(ArgumentError("numeric_refactor!: the matrix has a different pattern."))
    cache.has_values = false
    ok = ccall(
        (:SuiteSparseQR_C_numeric, SuiteSparse_jll.libspqr),
        Cint,
        (Cdouble, Ptr{CHOLMOD.cholmod_sparse}, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_common}),
        _SPQR_DEFAULT_TOL,
        _to_cholmod(A),
        cache.factors,
        CHOLMOD.getcommon(Int),
    )
    isone(ok) || error("SuiteSparseQR could not factorize the matrix.")
    cache.has_values = true
    return cache
end

"""
    full_factor!(cache::QRLinSolveCache, A) -> cache

`symbolic_factor!` and `numeric_refactor!`.
"""
full_factor!(cache::QRLinSolveCache, A::SparseArrays.SparseMatrixCSC{Float64}) =
    numeric_refactor!(symbolic_factor!(cache, A), A)

"""
    solve!(x, cache::QRLinSolveCache, b) -> x

Write in `x` the vector with the smallest `‖A x - b‖₂`. `b` does not change.
"""
function solve!(
    x::StridedVector{Float64},
    cache::QRLinSolveCache,
    b::StridedVector{Float64},
)
    is_factored(cache) || error("QRLinSolveCache: not factored yet.")
    (length(b), length(x)) == size(cache) || throw(
        DimensionMismatch(
            "b and x have $((length(b), length(x))) rows, A has size $(size(cache))",
        ),
    )
    common = CHOLMOD.getcommon(Int)
    GC.@preserve cache begin
        rotated = CHOLMOD.Dense(
            ccall(
                (:SuiteSparseQR_C_qmult, SuiteSparse_jll.libspqr),
                Ptr{CHOLMOD.cholmod_dense},
                (Cint, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_dense}, Ptr{CHOLMOD.cholmod_common}),
                _SPQR_QT_TIMES_B,
                cache.factors,
                CHOLMOD.Dense(reshape(Vector(b), :, 1)),
                common,
            ),
        )
        solution = CHOLMOD.Dense(
            ccall(
                (:SuiteSparseQR_C_solve, SuiteSparse_jll.libspqr),
                Ptr{CHOLMOD.cholmod_dense},
                (Cint, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_dense}, Ptr{CHOLMOD.cholmod_common}),
                _SPQR_RX_EQUALS_B,
                cache.factors,
                rotated,
                common,
            ),
        )
    end
    return copyto!(x, solution)
end
