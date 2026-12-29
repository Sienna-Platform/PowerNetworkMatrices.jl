# The common rules of all linear solver caches. It is included before the backend wrappers, so
# that each backend adds methods to one function.

"""
Supertype of the cached sparse factorizations (`KLULinSolveCache`, `AAFactorCache`,
`PardisoLinSolveCache`). One object is for one task at a time: a second task gets an error.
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

function factor! end
function remember_order! end
function start_sequence! end
function worker_cache end
function solve! end
function is_factored end

# Backends override these where the library has the operation.
function tsolve!(F::LinearSolverCache, B; conjugate::Bool = false)
    throw(ArgumentError("tsolve!: $(typeof(F)) has no transposed solve."))
end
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
