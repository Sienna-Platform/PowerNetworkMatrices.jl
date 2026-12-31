function _check_solve_args(cache::KLULinSolveCache, B::StridedVecOrMat)
    is_factored(cache) || error("KLULinSolveCache: not factored yet.")
    n = _dim(cache)
    size(B, 1) == Int(n) || throw(DimensionMismatch(
        "size(B, 1) = $(size(B, 1)), cache n = $(Int(n))",
    ))
    stride(B, 1) == 1 || throw(ArgumentError(
        "B must have unit stride in the first dimension.",
    ))
    size(B, 2) <= 1 || stride(B, 2) >= n ||
        throw(
            ArgumentError(
                "B must have a column stride of at least size(B, 1) = $(Int(n)).",
            ),
        )
    return n
end

function solve!(
    cache::KLULinSolveCache{Tv, Ti},
    B::StridedVecOrMat{Tv},
) where {Tv, Ti}
    return _with_owner(cache) do
        _check_solve_args(cache, B)
        iszero(size(B, 2)) && return B
        return _dense_solve!(cache, B)
    end
end

# The solve without checks, on the KLU factors or on the static factor.
function _dense_solve!(
    cache::KLULinSolveCache{Tv, Ti},
    B::StridedVecOrMat{Tv},
) where {Tv, Ti}
    cache.numeric == C_NULL && return _each_column!(lean_solve!, cache, B)
    ok = GC.@preserve cache B _solve_call(
        Tv, Ti, cache.symbolic, cache.numeric, _leading_dim(cache, B), size(B, 2),
        pointer(B), cache.common,
    )
    ok == 0 && klu_throw(cache.common[], "klu_solve")
    return B
end

# One reversed column has a negative stride, which KLU does not accept.
_leading_dim(cache::KLULinSolveCache, B::StridedVecOrMat) =
    max(Int(_dim(cache)), stride(B, 2))

_each_column!(kernel!::K, cache::KLULinSolveCache, b::StridedVector) where {K} =
    kernel!(b, cache.active, cache.vals)

_each_column!(::typeof(lean_solve!), cache::KLULinSolveCache, B::StridedMatrix) =
    lean_solve!(B, cache.active, cache.vals)

function _each_column!(kernel!::K, cache::KLULinSolveCache, B::StridedMatrix) where {K}
    for j in axes(B, 2)
        kernel!(view(B, :, j), cache.active, cache.vals)
    end
    return B
end

function tsolve!(
    cache::KLULinSolveCache{Tv, Ti},
    B::StridedVecOrMat{Tv};
    conjugate::Bool = false,
) where {Tv, Ti}
    return _with_owner(cache) do
        n = _check_solve_args(cache, B)
        nrhs = size(B, 2)
        nrhs == 0 && return B
        cache.numeric == C_NULL && return _each_column!(lean_tsolve!, cache, B)
        ok = GC.@preserve cache B _tsolve_call(
            Tv, Ti, cache.symbolic, cache.numeric, _leading_dim(cache, B), nrhs,
            pointer(B),
            cache.common;
            conjugate = conjugate,
        )
        ok == 0 && klu_throw(cache.common[], "klu_tsolve")
        return B
    end
end

"""
    \\(cache::KLULinSolveCache, B) -> X

Allocating solve, mirroring `LinearAlgebra.Factorization`'s API.
"""
function Base.:\(
    cache::KLULinSolveCache{Tv, Ti},
    B::StridedVecOrMat{Tv},
) where {Tv, Ti}
    return solve!(cache, copy(B))
end
