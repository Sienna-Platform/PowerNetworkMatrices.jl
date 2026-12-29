# The old factorization names. They stay until the callers use `LinearSolverCache`.

symbolic_factor!(c::AAFactorCache, A::SparseArrays.SparseMatrixCSC) =
    AccelerateWrapper.symbolic_factor!(c, A)
numeric_refactor!(c::AAFactorCache, A::SparseArrays.SparseMatrixCSC) =
    AccelerateWrapper.numeric_refactor!(c, A)
full_factor!(c::AAFactorCache, A::SparseArrays.SparseMatrixCSC) =
    AccelerateWrapper.full_factor!(c, A)

"""
    make_linear_solver_cache(backend::LinearSolverType, A; single_block = false)

Return an unfactored cache for `A` on `backend`: `KLULinSolveCache` for `KLUSolver`,
`AAFactorCache` for `AppleAccelerateLUSolver`, `PardisoLinSolveCache` for `MKLPardisoSolver`.
Only the KLU cache uses `single_block`. The other backends ignore it.
`single_block = true` makes KLU factor `A` as one block, which [`HalfSolves`](@ref) needs.
"""
function make_linear_solver_cache(
    backend::KLUSolver,
    A::SparseArrays.SparseMatrixCSC;
    single_block::Bool = false,
)
    return LinearSolverCache(backend, A; single_block = single_block)
end

function make_linear_solver_cache(
    ::AppleAccelerateLUSolver,
    A::SparseArrays.SparseMatrixCSC;
    single_block::Bool = false,
)
    return AAFactorCache(A)
end

function make_linear_solver_cache(
    ::MKLPardisoSolver,
    A::SparseArrays.SparseMatrixCSC;
    single_block::Bool = false,
)
    return PardisoLinSolveCache(A)
end

factorization_ok(::KLULinSolveCache, ::SparseArrays.SparseMatrixCSC) = true

factorization_ok(cache::LinearSolverCache, A::SparseArrays.SparseMatrixCSC) =
    _probe_passes(cache, A)
