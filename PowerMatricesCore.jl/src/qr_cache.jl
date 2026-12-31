import SparseArrays: CHOLMOD
import SuiteSparse_jll

# Options of SuiteSparseQR
const _SPQR_ORDERING_DEFAULT = Cint(7)
const _SPQR_DEFAULT_TOL = -2.0

# The default of the keyword `tol`. A caller cannot give `_SPQR_DEFAULT_TOL`: it throws.
struct _DefaultTol end

_spqr_tol(::_DefaultTol) = _SPQR_DEFAULT_TOL
function _spqr_tol(tol::Real)
    (isfinite(tol) && tol >= 0) ||
        throw(ArgumentError("tol must be finite and zero or more; got $tol."))
    return Float64(tol)
end
const _SPQR_QT_TIMES_B = Cint(0)
const _SPQR_RX_EQUALS_B = Cint(1)

"""
The sparse QR [`LinearSolverCache`](@ref) (SuiteSparseQR) for `Float64` matrices with as many
rows as columns, or more. Build it with `LinearSolverCache(SparseQRSolver(), A)`, or with
`LinearSolverCache(SparseQRSolver(), A; tol)` to set the tolerance of the rank detection.

The solution is the least-squares solution. The factorization drops the columns that depend on
others, so a singular matrix has a solution too. For a singular matrix, `solve!` returns a basic
solution: the unknowns of the dropped columns are zero. It is not the solution with the smallest
norm. `rank(F)` returns the number of columns that the last `factor!` kept. A value below
`size(F, 2)` shows that a column was dropped.

The default tolerance is the one of `LinearAlgebra.qr`. `tol` must be zero or more. A column is
dropped when its norm, after the elimination of the other columns, is not above `tol`. The
default tolerance is relative to the largest column, so scale the columns if their sizes are very
different.

The symbolic analysis depends only on the pattern, so the cache keeps it between two calls of
`factor!`.
"""
mutable struct QRLinSolveCache <: PivotingCache{Float64}
    const dims::Tuple{Int, Int}
    # The 0-based pattern is never written after construction, so workers share it.
    const colptr::Vector{Int}
    const rowval::Vector{Int}
    # `tol` is `_SPQR_DEFAULT_TOL` or a value of zero or more.
    const tol::Float64
    factors::Ptr{Cvoid}
    is_factored::Bool
    # The rank that the last `factor!` estimated. It has a meaning only when `is_factored`.
    rank::Int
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

function _new_qr_cache(
    dims::Tuple{Int, Int},
    colptr::Vector{Int},
    rowval::Vector{Int},
    tol::Float64,
)
    cache = QRLinSolveCache(
        dims, colptr, rowval, tol, C_NULL, false, 0,
        _matrix_argument(dims, colptr, rowval), _rhs_argument(), zeros(Bool, dims[2]),
        Threads.Atomic{UInt}(0),
    )
    return finalizer(_finalize_qr_factors!, cache)
end

function LinearSolverCache(
    ::SparseQRSolver,
    A::SparseArrays.SparseMatrixCSC{Float64};
    single_block::Bool = false,
    tol::Union{Real, _DefaultTol} = _DefaultTol(),
)
    spqr_tol = _spqr_tol(tol)
    size(A, 1) >= size(A, 2) || throw(
        DimensionMismatch(
            "matrix must have at least as many rows as columns; got $(size(A))",
        ),
    )
    return _new_qr_cache(
        size(A), Vector{Int}(SparseArrays.getcolptr(A) .- 1), Vector{Int}(rowvals(A) .- 1),
        spqr_tol,
    )
end

worker_cache(F::QRLinSolveCache) = _new_qr_cache(F.dims, F.colptr, F.rowval, F.tol)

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
    common[].status = CHOLMOD.CHOLMOD_OK
    try
        return f(common)
    finally
        common[].error_handler = handler
        common[].status = CHOLMOD.CHOLMOD_OK
    end
end

function _throw_spqr(common, op::AbstractString)
    status = common[].status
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
    F.factors == C_NULL && _throw_spqr(common, "analyze the matrix")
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
            F.tol,
            Ref(F.matrix),
            F.factors,
            common,
        )
        isone(ok) || _throw_spqr(common, "factorize the matrix")
        # `SPQR_istat[4]` in the C numbering. `common` belongs to this task, so read it now.
        F.rank = Int(common[].SPQR_istat[5])
        return nothing
    end
    F.is_factored = true
    return nothing
end

"""
    rank(F::QRLinSolveCache) -> Int

Return the rank that the last [`factor!`](@ref) of `F` estimated: the number of columns that
SuiteSparseQR kept. A value below `size(F, 2)` shows that it dropped a column, and `solve!`
gave the unknown of that column the value zero. The estimate depends on the `tol` of the cache.
Throws an error when `F` has no factor.
"""
function LinearAlgebra.rank(F::QRLinSolveCache)
    F.is_factored || error("QRLinSolveCache: call factor! before rank.")
    return F.rank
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
        rotated == C_NULL && _throw_spqr(common, "apply Q to the right side")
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
            solution == C_NULL && _throw_spqr(common, "solve with R")
            _copy_dense!(X, solution)
        finally
            CHOLMOD.free!(rotated)
            solution == C_NULL || CHOLMOD.free!(solution)
        end
        return nothing
    end
    return nothing
end

function _is_contiguous(X::StridedVecOrMat)
    return _is_column_major(X) && _leading_dimension(X) == size(X, 1)
end

# `source` has the size of `X`. Its leading dimension can differ from the number of rows.
function _copy_dense!(X::StridedVecOrMat{Float64}, source::Ptr{CHOLMOD.cholmod_dense})
    header = unsafe_load(source)
    (header.nrow, header.ncol) == (size(X, 1), size(X, 2)) || error(
        "SuiteSparseQR returned a $((header.nrow, header.ncol)) solution for X of size $(size(X)).",
    )
    values = Ptr{Float64}(header.x)
    if _is_contiguous(X) && header.d == header.nrow
        GC.@preserve X unsafe_copyto!(pointer(X), values, length(X))
    else
        for j in axes(X, 2), i in axes(X, 1)
            X[i, j] = unsafe_load(values, (j - 1) * Int(header.d) + i)
        end
    end
    return nothing
end

# The right side becomes dense: SuiteSparseQR has no sparse right side.
function solve_sparse!(
    F::QRLinSolveCache,
    B::SparseArrays.SparseMatrixCSC,
    out::StridedMatrix{Float64},
)
    size(out) == (F.dims[2], size(B, 2)) || throw(
        DimensionMismatch(
            "out has size $(size(out)); expected $((F.dims[2], size(B, 2))).",
        ),
    )
    return solve!(out, F, Matrix{Float64}(B))
end

function solve!(F::QRLinSolveCache, B::StridedVecOrMat{Float64})
    F.dims[1] == F.dims[2] || throw(
        DimensionMismatch("solve!(F, B) needs a square matrix; use solve!(X, F, B)."),
    )
    return solve!(B, F, B)
end
