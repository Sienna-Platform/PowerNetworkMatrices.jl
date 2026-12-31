# The common rules of all linear solver caches. It is included before the backend wrappers, so
# that each backend adds methods to one function.

"""
Supertype of the cached sparse factorizations (`KLULinSolveCache`, `AAFactorCache`,
`PardisoLinSolveCache`, `QRLinSolveCache`). Build one with
`LinearSolverCache(backend, A; single_block = false)`, which does not factor. The sparsity pattern of `A` is then fixed. `single_block = true` makes
KLU factor `A` as one block, which `HalfSolves` needs; the other backends ignore it.

One object is for one task at a time: a second task gets an error.
"""
abstract type LinearSolverCache end

"""
    Pivoting

The pivots that [`factor!`](@ref PowerMatricesCore.factor!) used, as `Pivoting.Value`:
`REUSED`, `REPLACED` or `FRESH`.
"""
module Pivoting
@enum Value REUSED REPLACED FRESH
end

"""
    factor!(F, A) -> Pivoting.Value

Factor `A`, which has the pattern of `F`:

  - `REUSED`: the current pivots passed the test. The call does not allocate.
  - `REPLACED`: they failed. The call selected new pivots, which stay until the next
    sequence.
  - `FRESH`: there were no pivots to test.

Only KLU reuses pivots. The other backends always return `FRESH`.

A sparse QR cache accepts a singular matrix: `solve!` then gives a basic solution, where the
unknowns of the dropped columns are zero. It is not the solution with the smallest norm.
`LinearAlgebra.rank(F)` returns the number of columns that the factorization kept. For the other
backends, these rules apply.

`A` is singular when a pivot is exactly zero, or when a probe solve fails: `A x = A v` for a
known `v` must return `v`. KLU probes new pivots only with a ratio below `eps(Float64)`, so it
can reject a regular matrix whose rows and columns both have scales that differ by a factor of
1e16 or more. Accelerate and MKL Pardiso probe every factorization, so they also reject a regular
matrix with a condition number above about 1e11 to 1e12. A matrix that is singular within
rounding can still pass: a caller that needs an accuracy checks the residual.

KLU also tests reused pivots with a probe solve. It rejects each backward error above 1e-6, and
an error above the larger of 1e-10 and 10 times the error that the present pivots had after an
earlier rejection, or for the matrix of the held order. It then selects new pivots. With kept
KLU pivots, the probe solve runs in each call that passes the pivot ratio test. With a held
order, it runs only when a pivot is more than 5e5 times smaller than another value of its row or
column.

Throws `DimensionMismatch` or `ArgumentError` for another size or pattern, and the present
factor stays. Throws `ArgumentError` for a `NaN` or `Inf` in `A`, and `SingularException`
when `A` is singular; `F` then has no factor. After a `SingularException` the next call
tests the held order again (`REUSED` or `REPLACED`), or selects new pivots (`FRESH`) when
there is no held order for the sequence.
"""
function factor! end

"""
    remember_order!(F, A; last_columns = Int[], pivot_rows = last_columns) -> F

Make an elimination order from `A` and hold it in `F`. It replaces the held order. The
columns in `last_columns` are eliminated last, in that order; the other columns come first.
A list with each column once is the exact order, and the caller owns it. `F` is not factored
after the call, and a new sequence starts.

`pivot_rows[k]` is the row to prefer as the pivot of `last_columns[k]`: a permutation of
`last_columns`. The default is the diagonal, also for the other columns. The values of `A` decide:
a preferred entry below 0.001 times the largest entry of its column loses to that entry.

Only a `Float64` KLU cache holds an order. The others only check the arguments. Throws
`ArgumentError` for an index out of range or a duplicate in `last_columns`, for `pivot_rows` that
are not a permutation of it, and
`SingularException` when a pivot of `A` is exactly zero, or when the reciprocal of a pivot is not
finite; the earlier held order then stays.
"""
function remember_order! end

"""
    start_sequence!(F; swapped_columns = (), fresh = false) -> F

Start the matrices of one solve on the held order. The results then depend only on this order,
the arguments and the matrices that follow. `F` is not factored after the call. On Accelerate, two
factorizations of one matrix can differ in the last bits, because the library uses several threads.

`swapped_columns` lists pairs of columns that swap their roles until the next sequence. A pair
whose columns differ in pattern stays in place; the pivot test judges the result.
`fresh = true` ignores the held order for this sequence, and takes no `swapped_columns`.
"""
function start_sequence! end

"""
    worker_cache(F) -> F2

A cache for a second task, with the pattern and the held order of `F`, and without a factor.
It does not take ownership of `F`, so tasks can call it while another task uses `F`.
"""
function worker_cache end

"""
    solve!(F, B) -> B

Solve `A * X = B` in place, with the factor of `A` in `F`. Throws `ErrorException` when `F`
has no factor. A matrix `B` needs unit stride down its columns and, with several columns, a
column stride of at least `size(B, 1)`; another stride throws `ArgumentError`.
"""
function solve! end

"""
    is_factored(F) -> Bool

`true` when `F` has a factor that `solve!` can use.
"""
function is_factored end

"""
    tsolve!(F, B; conjugate = false) -> B

Solve `transpose(A) * X = B` in place, or `A' * X = B` with `conjugate = true`. Only KLU has
this operation; the other backends throw an `ArgumentError`.
"""
function tsolve!(F::LinearSolverCache, B; conjugate::Bool = false)
    throw(ArgumentError("tsolve!: $(typeof(F)) has no transposed solve."))
end

"""
    condest!(F, A) -> Float64

The estimate of the 1-norm condition number of `A`, which must be the matrix of the last
`factor!`. The cost is about two solves. Only `Float64` KLU caches have this operation; the
other caches throw an `ArgumentError`.

After a factorization on a held order, the call analyzes and factors `A` in a temporary
cache, which it frees before it returns. That costs much more than two solves. It does not
change `F`.
"""
function condest!(F::LinearSolverCache, A)
    throw(ArgumentError("condest!: $(typeof(F)) has no condition estimate."))
end

"""
    solve_sparse!(F, B, out) -> out

Solve `A * X = B` for a sparse `B` into the dense `out`. A sparse QR cache can have more rows
than columns. Then `out` has the size `(size(F, 2), size(B, 2))`, and the result is the
least-squares solution. That method allocates the dense right side.
"""
function solve_sparse! end

function Base.size(F::LinearSolverCache, d::Integer)
    if d <= 2
        return size(F)[d]
    end
    return 1
end

function Base.deepcopy_internal(F::LinearSolverCache, ::IdDict)
    error(
        "deepcopy of a $(nameof(typeof(F))) is unsafe: the cache holds handles of a native " *
        "factorization that the copy would share with the original, which causes a double " *
        "free or a use after free. Share the owning matrix by reference, or build a new " *
        "cache.",
    )
end

# Set at exit, before Julia runs the remaining finalizers, so a finalizer never frees a
# handle that an unawaited task is still factoring or solving on; the OS reclaims it.
const _PROCESS_EXITING = Threads.Atomic{Bool}(false)

function _mark_process_exiting()
    _PROCESS_EXITING[] = true
    return nothing
end

function __init__()
    atexit(_mark_process_exiting)
    return nothing
end

# Each cache has a field `owner::Threads.Atomic{UInt}`: the task inside a method, 0 = none.
# Returns true when this call took ownership and must release it, false on re-entry by the
# owner.
function _acquire!(F::LinearSolverCache)
    me = UInt(pointer_from_objref(current_task()))
    previous = Threads.atomic_cas!(F.owner, UInt(0), me)
    iszero(previous) && return true
    previous == me && return false
    error("$(nameof(typeof(F))) used by two tasks at once; caches are not shareable.")
end

@inline function _with_owner(f, F::LinearSolverCache)
    taken = _acquire!(F)
    try
        return f()
    finally
        taken && (F.owner[] = UInt(0))
    end
end

# --- Argument checks of all caches ---

# `0 * v` is `NaN` for a `NaN` or an `Inf`. The sum has no branch, so it costs less than
# `all(isfinite, nzval)`.
function _check_finite(nzval::AbstractVector{T}) where {T}
    s = zero(T)
    @inbounds @simd for k in eachindex(nzval)
        s += 0 * nzval[k]
    end
    isfinite(s) || throw(ArgumentError("the matrix holds a NaN or an Inf."))
    return nothing
end

# `seen[c]` is true for the columns in `last_columns`.
function _check_last_columns(
    n::Int,
    last_columns::AbstractVector{<:Integer},
    name::AbstractString = "last_columns",
)
    seen = falses(n)
    for c in last_columns
        (1 <= c <= n && !seen[c]) || throw(
            ArgumentError(
                "$name: $c is a duplicate or outside 1:$n.",
            ),
        )
        seen[c] = true
    end
    return seen
end

function _check_pivot_rows(
    is_last::BitVector,
    last_columns::AbstractVector{<:Integer},
    pivot_rows::AbstractVector{<:Integer},
)
    pivot_rows === last_columns && return
    if length(pivot_rows) != length(last_columns) ||
       _check_last_columns(length(is_last), pivot_rows, "pivot_rows") != is_last
        throw(ArgumentError("pivot_rows must be a permutation of last_columns."))
    end
    return
end

# `seen` is scratch with one entry for each column.
function _check_sequence!(seen::Vector{Bool}, swapped_columns, fresh::Bool)
    fresh && !isempty(swapped_columns) &&
        throw(ArgumentError("start_sequence!: fresh = true takes no swapped_columns."))
    n = length(seen)
    fill!(seen, false)
    for (a, b) in swapped_columns
        (1 <= a <= n && 1 <= b <= n) || throw(
            ArgumentError("start_sequence!: the pair ($a, $b) is outside 1:$n."),
        )
        (a != b && !seen[a] && !seen[b]) || throw(
            ArgumentError("start_sequence!: a column of ($a, $b) is in two places."),
        )
        seen[a] = true
        seen[b] = true
    end
    return nothing
end

# --- Pattern checks ---

function _check_size(dims::Tuple{Int, Int}, A, op::AbstractString)
    size(A) == dims || throw(
        DimensionMismatch(
            "Cannot $op: cache is $(dims[1])×$(dims[2]) but A is $(size(A)).",
        ),
    )
    return nothing
end

_pattern_mismatch(op::AbstractString) =
    throw(ArgumentError("Cannot $op: matrix has different sparsity structure."))

# `zero_based[i] + 1 == one_based[i]` for every i, without writing either array. No early
# exit: the branch-free reduction vectorizes, and a mismatch is the rare (error) case.
function _offset_pattern_equal(
    zero_based::Vector{Ti},
    one_based::AbstractVector{<:Integer},
) where {Ti}
    ok = true
    @inbounds @simd for i in eachindex(zero_based, one_based)
        ok &= zero_based[i] + one(Ti) == one_based[i]
    end
    return ok
end

# `dims`, `colptr` and `rowval` are the size and the 0-based pattern of a cache.
function _check_pattern(
    dims::Tuple{Int, Int}, colptr::Vector, rowval::Vector, A::SparseArrays.SparseMatrixCSC,
    op::AbstractString,
)
    _check_size(dims, A, op)
    Acolptr = SparseArrays.getcolptr(A)
    Arowval = rowvals(A)
    (
        length(Acolptr) == length(colptr) &&
        length(Arowval) == length(rowval) &&
        length(SparseArrays.nonzeros(A)) == length(rowval) &&
        _offset_pattern_equal(colptr, Acolptr) &&
        _offset_pattern_equal(rowval, Arowval)
    ) || _pattern_mismatch(op)
    return nothing
end

# --- Backends that select their pivots in each factorization ---

# A backend without a static order. It has the fields `owner` and `column_seen`. The default
# `_in_library` also needs `_library_lock(F)`, and the default `_check_factor` needs the fields
# `probe_v` and `probe_x` (see `_probe_buffers`). It has the methods
# `_check_matrix(F, A, op)`, `_numeric_factor!(F, A)`, `_drop_factor!(F)`,
# `_drop_analysis!(F)`, `solve!`, `is_factored` and `worker_cache`.
# `_drop_analysis!` also drops what the backend kept from the values of an earlier matrix.
abstract type PivotingCache{T} <: LinearSolverCache end

function _library_lock end
function _check_matrix end
function _numeric_factor! end
function _drop_factor! end
function _drop_analysis! end

# One task for each cache, and one call in the library.
function _in_library(f, F::PivotingCache)
    return _with_owner(F) do
        return @lock _library_lock(F) f()
    end
end

"""Relative tolerance of the probe solve of a factorization."""
const SINGULAR_PROBE_RTOL = 1e-6

# The known vector `v` of the probe solve, and the buffer for `A v` and its solution.
_probe_buffers(::Type{T}, n::Int) where {T} = (T.((1:n) ./ n), Vector{T}(undef, n))

# Some libraries return finite values for a singular matrix. Solve `A x = A v` for a known `v`
# and compare. `weight(i)` is the weight of entry `i` of the error. `x` is a buffer.
function _probe_passes(
    F::LinearSolverCache,
    A::SparseArrays.SparseMatrixCSC,
    v::Vector,
    x::Vector,
    weight::W,
) where {W}
    mul!(x, A, v)
    solve!(F, x)
    all(isfinite, x) || return false
    err = sqrt(sum(i -> abs2(weight(i) * (x[i] - v[i])), eachindex(v)))
    scale = sqrt(sum(i -> abs2(weight(i) * v[i]), eachindex(v)))
    return err <= SINGULAR_PROBE_RTOL * scale
end

# A backend for which a failed probe is not an error overrides this.
function _check_factor(F::PivotingCache, A)
    passed = false
    try
        passed = _probe_passes(F, A, F.probe_v, F.probe_x, Returns(true))
    finally
        # Also when the probe solve throws: no factor stays.
        passed || _drop_analysis!(F)
    end
    passed || throw(LinearAlgebra.SingularException(0))
    return nothing
end

function factor!(
    F::PivotingCache{T},
    A::SparseArrays.SparseMatrixCSC{T},
)::Pivoting.Value where {T}
    return _in_library(F) do
        _check_matrix(F, A, "factor!")
        _drop_factor!(F)
        _check_finite(SparseArrays.nonzeros(A))
        _numeric_factor!(F, A)
        _check_factor(F, A)
        return Pivoting.FRESH
    end
end

function remember_order!(
    F::PivotingCache{T},
    A::SparseArrays.SparseMatrixCSC{T};
    last_columns::AbstractVector{<:Integer} = Int[],
    pivot_rows::AbstractVector{<:Integer} = last_columns,
) where {T}
    return _in_library(F) do
        _check_matrix(F, A, "remember_order!")
        _check_pivot_rows(
            _check_last_columns(size(A, 2), last_columns), last_columns, pivot_rows)
        _drop_analysis!(F)
        return F
    end
end

function start_sequence!(F::PivotingCache; swapped_columns = (), fresh::Bool = false)
    return _in_library(F) do
        _check_sequence!(F.column_seen, swapped_columns, fresh)
        _drop_analysis!(F)
        return F
    end
end

# All columns of `B` in one dense solve.
function solve_sparse!(
    F::PivotingCache,
    B::SparseArrays.SparseMatrixCSC,
    out::AbstractMatrix,
)
    size(out) == size(B) ||
        throw(DimensionMismatch("out has size $(size(out)); expected $(size(B))."))
    copyto!(out, B)
    return solve!(F, out)
end
