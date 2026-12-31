import LinearAlgebra: norm, mul!

"""
    DEFAULT_REFINEMENT_MAX_ITER :: Int

Default iteration cap for `solve_w_refinement!`.
"""
const DEFAULT_REFINEMENT_MAX_ITER = 25

# The residual of a least-squares solution does not go to zero.
function _check_refinable(cache::LinearSolverCache)
    size(cache, 1) == size(cache, 2) || throw(
        ArgumentError(
            "solve_w_refinement: the matrix has size $(size(cache)), with more rows than " *
            "columns. Refinement needs a square matrix; call solve!(X, F, B) instead.",
        ),
    )
    return nothing
end

"""
    solve_w_refinement!(cache, A, X, B; tol=…, max_iters=…) -> X

Solve `A · X = B` in place using `cache` and apply iterative refinement
until `norm(B − A·X, 1) < norm(B, 1) * tol`, or until refinement stops
improving. `X` must be pre-allocated by the caller with the same shape as
`B`; it is overwritten with the refined solution.

This is the non-allocating variant. For a one-shot allocating variant that
returns a fresh `X`, see `solve_w_refinement`.

`cache` is a [`LinearSolverCache`](@ref) with a factor. It must have as many rows as
columns: a least-squares residual does not go to zero, so a tall cache throws an
`ArgumentError`. The function does not change the factor; it only calls `solve!` on a
residual buffer.

`max_iters` caps the refinement loop (default
`DEFAULT_REFINEMENT_MAX_ITER`). `A`, `X`, `B` and the cache's factor must share one element
type `Tv`; a mismatch raises an `ArgumentError`. The default `tol` is `sqrt(eps(real(Tv)))`,
which is conservative.

Useful when the matrix is ill-conditioned, where one back-solve carries a large error. The
cost of one refinement iteration is one sparse matrix-vector product and one `solve!`.
"""
function solve_w_refinement!(
    cache::LinearSolverCache,
    A::SparseArrays.SparseMatrixCSC{Tv},
    X::StridedVecOrMat{Tv},
    B::StridedVecOrMat{Tv};
    tol::Real = sqrt(eps(real(Tv))),
    max_iters::Int = DEFAULT_REFINEMENT_MAX_ITER,
) where {Tv}
    _check_refinable(cache)
    eltype(cache) == Tv || throw(
        ArgumentError(
            "solve_w_refinement!: cache factors $(eltype(cache)) values; " *
            "A, X and B hold $(Tv).",
        ),
    )
    is_factored(cache) || error(
        "solve_w_refinement!: cache must be factored. " *
        "Call `factor!(cache, A)` first.",
    )
    size(X) == size(B) ||
        throw(DimensionMismatch("X is $(size(X)); B is $(size(B))."))
    size(B, 1) == size(cache, 1) || throw(
        DimensionMismatch(
            "size(B, 1) = $(size(B, 1)); cache n = $(size(cache, 1)).",
        ),
    )

    fill!(X, zero(Tv))
    # `X = 0` ⇒ initial residual `r = B - A·0 = B`. Copy once; subsequent
    # iterations reuse `r` in place via `mul!(r, A, X); @. r = B - r`,
    # which avoids the temporary `A * X` allocation `B - A * X` would create
    # each refinement step.
    r = copy(B)
    bNorm = norm(B, 1)
    iters = 0
    while iters < max_iters && norm(r, 1) >= bNorm * tol
        prev_err = norm(r, 1)
        solve!(cache, r)
        X .+= r
        mul!(r, A, X)
        @. r = B - r
        iters += 1
        if norm(r, 1) > prev_err
            @debug "Iterative refinement diverging; returning best-so-far." iters
            return X
        end
    end
    @debug "Iterative refinement converged." iters
    return X
end

"""
    solve_w_refinement(cache, A, B; tol=…, max_iters=…) -> X

Allocating wrapper around `solve_w_refinement!`. Allocates `X` matching
`B`'s shape, then refines.
"""
function solve_w_refinement(
    cache::LinearSolverCache,
    A::SparseArrays.SparseMatrixCSC{Tv},
    B::StridedVecOrMat{Tv};
    tol::Real = sqrt(eps(real(Tv))),
    max_iters::Int = DEFAULT_REFINEMENT_MAX_ITER,
) where {Tv}
    _check_refinable(cache)
    X = similar(B)
    return solve_w_refinement!(
        cache, A, X, B;
        tol = tol, max_iters = max_iters,
    )
end
