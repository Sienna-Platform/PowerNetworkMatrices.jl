import SparseArrays: CHOLMOD
import SuiteSparse_jll

# Options of SuiteSparseQR
const _SPQR_ORDERING_DEFAULT = Cint(7)
const _SPQR_DEFAULT_TOL = -2.0
const _SPQR_QT_TIMES_B = Cint(0)
const _SPQR_RX_EQUALS_B = Cint(1)

"""
The sparse QR [`LinearSolverCache`](@ref) (SuiteSparseQR) for `Float64` matrices with as many
rows as columns, or more. Build it with `LinearSolverCache(SparseQRSolver(), A)`.

The solution is the least-squares solution. The factorization drops the columns that depend on
others, with the default tolerance of `LinearAlgebra.qr`, so a singular matrix has a solution too.
This tolerance is relative to the largest column, so scale the columns if their sizes are very
different.

The symbolic analysis depends only on the pattern, so the cache keeps it between two calls of
`factor!`.
"""
mutable struct QRLinSolveCache <: PivotingCache{Float64}
    const dims::Tuple{Int, Int}
    # The 0-based pattern is never written after construction, so workers share it.
    const colptr::Vector{Int}
    const rowval::Vector{Int}
    factors::Ptr{Cvoid}
    is_factored::Bool
    # The arguments of SuiteSparseQR: they point to the arrays of the cache and of the caller.
    const matrix::CHOLMOD.cholmod_sparse
    const rhs::CHOLMOD.cholmod_dense
    const column_seen::Vector{Bool}
    # Task inside a method; see `_with_owner`.
    const owner::Threads.Atomic{UInt}
end

# The values pointer is valid only during a call: `_numeric_factor!` sets it.
function _matrix_argument(dims::Tuple{Int, Int}, colptr::Vector{Int}, rowval::Vector{Int})
    matrix = CHOLMOD.cholmod_sparse()
    matrix.nrow, matrix.ncol = dims
    matrix.nzmax = length(rowval)
    matrix.p = pointer(colptr)
    matrix.i = pointer(rowval)
    matrix.nz = C_NULL
    matrix.x = C_NULL
    matrix.z = C_NULL
    # SuiteSparseQR needs all the entries of a symmetric matrix.
    matrix.stype = 0
    matrix.itype = CHOLMOD.CHOLMOD_LONG
    matrix.xtype = CHOLMOD.CHOLMOD_REAL
    matrix.dtype = CHOLMOD.CHOLMOD_DOUBLE
    matrix.sorted = true
    matrix.packed = true
    return matrix
end

# `solve!` sets the sizes and the values pointer.
function _rhs_argument()
    rhs = CHOLMOD.cholmod_dense()
    rhs.x = C_NULL
    rhs.z = C_NULL
    rhs.xtype = CHOLMOD.CHOLMOD_REAL
    rhs.dtype = CHOLMOD.CHOLMOD_DOUBLE
    return rhs
end

function _new_qr_cache(dims::Tuple{Int, Int}, colptr::Vector{Int}, rowval::Vector{Int})
    cache = QRLinSolveCache(
        dims, colptr, rowval, C_NULL, false, _matrix_argument(dims, colptr, rowval),
        _rhs_argument(), zeros(Bool, dims[2]), Threads.Atomic{UInt}(0),
    )
    return finalizer(_finalize_qr_factors!, cache)
end

function LinearSolverCache(
    ::SparseQRSolver,
    A::SparseArrays.SparseMatrixCSC{Float64};
    single_block::Bool = false,
)
    size(A, 1) >= size(A, 2) || throw(
        DimensionMismatch(
            "matrix must have at least as many rows as columns; got $(size(A))",
        ),
    )
    return _new_qr_cache(
        size(A), Vector{Int}(SparseArrays.getcolptr(A) .- 1), Vector{Int}(rowvals(A) .- 1),
    )
end

worker_cache(F::QRLinSolveCache) = _new_qr_cache(F.dims, F.colptr, F.rowval)

Base.size(F::QRLinSolveCache) = F.dims
Base.eltype(::Type{QRLinSolveCache}) = Float64

is_factored(F::QRLinSolveCache) = F.is_factored

# SuiteSparseQR keeps its state in the `cholmod_common` of the task, so it needs no lock.
_in_library(f, F::QRLinSolveCache) = _with_owner(f, F)

function _check_matrix(
    F::QRLinSolveCache,
    A::SparseArrays.SparseMatrixCSC,
    op::AbstractString,
)
    return _check_pattern(F.dims, F.colptr, F.rowval, A, op)
end

# --- Handle ---

function _free_qr_factors!(F::QRLinSolveCache)
    F.is_factored = false
    F.factors == C_NULL && return nothing
    factors = Ref(F.factors)
    F.factors = C_NULL
    ccall(
        (:SuiteSparseQR_C_free, SuiteSparse_jll.libspqr),
        Cint,
        (Ptr{Ptr{Cvoid}}, Ptr{CHOLMOD.cholmod_common}),
        factors,
        CHOLMOD.getcommon(Int),
    )
    return nothing
end

function _finalize_qr_factors!(F::QRLinSolveCache)
    _PROCESS_EXITING[] && return nothing
    _free_qr_factors!(F)
    return nothing
end

# Without this method, `finalize` removes the finalizer, and a later factor is never freed.
Base.finalize(F::QRLinSolveCache) = _with_owner(() -> _free_qr_factors!(F), F)

function _drop_factor!(F::QRLinSolveCache)
    F.is_factored = false
    return nothing
end

_drop_analysis!(F::QRLinSolveCache) = _drop_factor!(F)

# --- Errors ---

# The error handler of `SparseArrays` throws from inside the library. The library then does not
# restore its workspace, and the next call can crash. Without the handler, the library cleans up
# and reports the error in its return value and in `status`.
function _without_error_handler(f)
    common = CHOLMOD.getcommon(Int)
    handler = common[].error_handler
    common[].error_handler = C_NULL
    try
        return f(common)
    finally
        common[].error_handler = handler
    end
end

function _throw_spqr(op::AbstractString)
    status = CHOLMOD.getcommon(Int)[].status
    status == CHOLMOD.CHOLMOD_OUT_OF_MEMORY && throw(OutOfMemoryError())
    return error("SuiteSparseQR could not $op: status = $status.")
end

# --- Factorization ---

function _analyze!(F::QRLinSolveCache, common)
    F.factors = ccall(
        (:SuiteSparseQR_C_symbolic, SuiteSparse_jll.libspqr),
        Ptr{Cvoid},
        (Cint, Cint, Ptr{CHOLMOD.cholmod_sparse}, Ptr{CHOLMOD.cholmod_common}),
        _SPQR_ORDERING_DEFAULT,
        true,
        Ref(F.matrix),
        common,
    )
    F.factors == C_NULL && _throw_spqr("analyze the matrix")
    return nothing
end

function _numeric_factor!(F::QRLinSolveCache, A::SparseArrays.SparseMatrixCSC{Float64})
    nzval = SparseArrays.nonzeros(A)
    GC.@preserve F nzval _without_error_handler() do common
        F.matrix.x = pointer(nzval)
        F.factors == C_NULL && _analyze!(F, common)
        ok = ccall(
            (:SuiteSparseQR_C_numeric, SuiteSparse_jll.libspqr),
            Cint,
            (Cdouble, Ptr{CHOLMOD.cholmod_sparse}, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_common}),
            _SPQR_DEFAULT_TOL,
            Ref(F.matrix),
            F.factors,
            common,
        )
        isone(ok) || _throw_spqr("factorize the matrix")
        return nothing
    end
    F.is_factored = true
    return nothing
end

# A singular matrix has a least-squares solution, so there is no probe solve.
_check_factor(::QRLinSolveCache, A) = nothing

# --- Solve ---

"""
    solve!(X, F, B) -> X

Write in `X` the least-squares solution of `A * X = B`: each column of `X` has the smallest
`‖A x - b‖₂`. `B` does not change. Only a sparse QR cache has this method. It is the solve for a
matrix with more rows than columns; `solve!(F, B)` needs a square matrix.
"""
function solve!(
    X::StridedVecOrMat{Float64},
    F::QRLinSolveCache,
    B::StridedVecOrMat{Float64},
)
    return _in_library(F) do
        F.is_factored || error("QRLinSolveCache: call factor! before solve!.")
        (size(B, 1), size(X, 1)) == F.dims && size(X, 2) == size(B, 2) || throw(
            DimensionMismatch("A has size $(F.dims), B $(size(B)) and X $(size(X))."),
        )
        isempty(B) && return X
        _least_squares!(X, F, B)
        return X
    end
end

# True when SuiteSparseQR can read `B` in place.
_is_column_major(b::StridedVector) = isone(stride(b, 1))
_is_column_major(B::StridedMatrix) = isone(stride(B, 1)) && stride(B, 2) >= size(B, 1)
_leading_dimension(b::StridedVector) = length(b)
_leading_dimension(B::StridedMatrix) = stride(B, 2)

function _least_squares!(X::StridedVecOrMat, F::QRLinSolveCache, B::StridedVecOrMat)
    _is_column_major(B) || return _least_squares!(X, F, Array(B))
    GC.@preserve F B _without_error_handler() do common
        rhs = F.rhs
        rhs.nrow = size(B, 1)
        rhs.ncol = size(B, 2)
        rhs.d = _leading_dimension(B)
        rhs.nzmax = rhs.d * rhs.ncol
        rhs.x = pointer(B)
        rotated = ccall(
            (:SuiteSparseQR_C_qmult, SuiteSparse_jll.libspqr),
            Ptr{CHOLMOD.cholmod_dense},
            (Cint, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_dense}, Ptr{CHOLMOD.cholmod_common}),
            _SPQR_QT_TIMES_B,
            F.factors,
            Ref(rhs),
            common,
        )
        rotated == C_NULL && _throw_spqr("apply Q to the right side")
        solution = Ptr{CHOLMOD.cholmod_dense}(C_NULL)
        try
            solution = ccall(
                (:SuiteSparseQR_C_solve, SuiteSparse_jll.libspqr),
                Ptr{CHOLMOD.cholmod_dense},
                (Cint, Ptr{Cvoid}, Ptr{CHOLMOD.cholmod_dense}, Ptr{CHOLMOD.cholmod_common}),
                _SPQR_RX_EQUALS_B,
                F.factors,
                rotated,
                common,
            )
            solution == C_NULL && _throw_spqr("solve with R")
            _copy_dense!(X, solution)
        finally
            CHOLMOD.free!(rotated)
            solution == C_NULL || CHOLMOD.free!(solution)
        end
        return nothing
    end
    return nothing
end

# `source` has the size of `X`, and no gap between its columns.
function _copy_dense!(X::StridedVecOrMat{Float64}, source::Ptr{CHOLMOD.cholmod_dense})
    values = Ptr{Float64}(unsafe_load(source).x)
    for (k, i) in enumerate(eachindex(X))
        X[i] = unsafe_load(values, k)
    end
    return nothing
end

function solve!(F::QRLinSolveCache, B::StridedVecOrMat{Float64})
    F.dims[1] == F.dims[2] || throw(
        DimensionMismatch("solve!(F, B) needs a square matrix; use solve!(X, F, B)."),
    )
    return solve!(B, F, B)
end
