# The common rules of all linear solver caches. It is included before the backend wrappers, so
# that each backend adds methods to one function.

"""
Supertype of the cached sparse factorizations (`KLULinSolveCache`, `AAFactorCache`,
`PardisoLinSolveCache`). Build one with `LinearSolverCache(backend, A; single_block = false)`,
which does not factor. The sparsity pattern of `A` is then fixed. `single_block = true` makes
KLU factor `A` as one block, which `HalfSolves` needs; the other backends ignore it.

One object is for one task at a time: a second task gets an error.
"""
abstract type LinearSolverCache end

"""
    Pivoting

The pivots that `factor!` used, as `Pivoting.Value`:

  - `REUSED`: the current pivots passed the test.
  - `REPLACED`: the current pivots failed the test, and the call selected new pivots.
  - `FRESH`: there were no pivots to test, and the call selected them.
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

Only KLU reuses pivots. Accelerate and MKL Pardiso always return `FRESH`, and test the factor
with one solve.

Throws `DimensionMismatch` or `ArgumentError` for another size or pattern, and the present
factor stays. Throws `ArgumentError` for a `NaN` or `Inf` in `A`, and `SingularException`
when new pivots also fail; `F` then has no factor.
"""
function factor! end

"""
    remember_order!(F, A; last_columns = Int[]) -> F

Make an elimination order from `A` and hold it in `F`. It replaces the held order. The
columns in `last_columns` are eliminated last, in that order; the other columns come first.
`F` is not factored after the call, and a new sequence starts.

Only a `Float64` KLU cache holds an order. The others only check the arguments. Throws
`ArgumentError` for an index out of range or a duplicate in `last_columns`, and
`SingularException` when `A` is singular; the earlier held order then stays.
"""
function remember_order! end

"""
    start_sequence!(F; exchange = (), fresh = false) -> F

Start the matrices of one solve on the held order. The results then depend only on this order,
the arguments and the matrices that follow. `F` is not factored after the call.

`exchange` lists pairs of columns that exchange their roles until the next sequence. A pair
whose columns differ in pattern stays in place; the pivot test judges the result.
`fresh = true` ignores the held order for this sequence, and takes no `exchange`.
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
has no factor.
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

With a held order, the call factors `A` in a temporary cache, which it frees before it
returns, and does not change `F`.
"""
function condest!(F::LinearSolverCache, A)
    throw(ArgumentError("condest!: $(typeof(F)) has no condition estimate."))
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
function _check_last_columns(n::Int, last_columns::AbstractVector{<:Integer})
    seen = falses(n)
    for c in last_columns
        (1 <= c <= n && !seen[c]) || throw(
            ArgumentError(
                "last_columns: $c is a duplicate or outside 1:$n.",
            ),
        )
        seen[c] = true
    end
    return seen
end

# `seen` is scratch with one entry for each column.
function _check_sequence!(seen::Vector{Bool}, exchange, fresh::Bool)
    fresh && !isempty(exchange) &&
        throw(ArgumentError("start_sequence!: fresh = true takes no exchange."))
    n = length(seen)
    fill!(seen, false)
    for (a, b) in exchange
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

# --- Backends that select their pivots in each factorization ---

# A backend without a static order. It has the fields `owner` and `column_seen`, and the
# methods `_library_lock(F)`, `_check_matrix(F, A, op)`, `_numeric_factor!(F, A)`,
# `_drop_factor!(F)`, `_drop_analysis!(F)`, `solve!`, `is_factored` and `worker_cache`.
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

# Some libraries return finite values for a singular matrix. Solve `A x = A v` for a known `v`
# and compare.
function _probe_passes(F::LinearSolverCache, A::SparseArrays.SparseMatrixCSC{T}) where {T}
    n = size(A, 2)
    v = T.((1:n) ./ n)
    x = A * v
    solve!(F, x)
    all(isfinite, x) || return false
    err = sqrt(sum(i -> abs2(x[i] - v[i]), eachindex(v)))
    return err <= SINGULAR_PROBE_RTOL * LinearAlgebra.norm(v)
end

# A backend for which a failed probe is not an error overrides this.
function _check_factor(F::PivotingCache, A)
    passed = false
    try
        passed = _probe_passes(F, A)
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
) where {T}
    return _in_library(F) do
        _check_matrix(F, A, "remember_order!")
        _check_last_columns(size(A, 2), last_columns)
        _drop_analysis!(F)
        return F
    end
end

function start_sequence!(F::PivotingCache; exchange = (), fresh::Bool = false)
    return _in_library(F) do
        _check_sequence!(F.column_seen, exchange, fresh)
        _drop_analysis!(F)
        return F
    end
end
