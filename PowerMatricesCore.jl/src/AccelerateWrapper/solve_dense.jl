function solve!(cache::AAFactorCache{T}, B::StridedMatrix{T}) where {T}
    return _in_library(cache) do
        is_factored(cache) || error("AAFactorCache: not factored yet.")
        Base.require_one_based_indexing(B)
        n = cache.n
        size(B, 1) == n ||
            throw(DimensionMismatch("size(B, 1) = $(size(B, 1)), cache n = $(n)"))
        stride(B, 1) == 1 ||
            throw(ArgumentError("B must have unit stride in the first dimension."))
        nb = size(B, 2)
        iszero(nb) && return B
        (nb <= 1 || stride(B, 2) >= n) ||
            throw(
                ArgumentError(
                    "B must have stride(B, 2) >= size(B, 1); got $(stride(B, 2)) < $(n).",
                ),
            )
        # Workspace-aware overload — caller-supplied scratch avoids a per-call
        # malloc/free inside libSparse.
        ws = _ensure_solve_workspace!(cache, nb)
        GC.@preserve cache B _sparse_solve_matrix_ws!(cache.numeric, _dense_matrix(B), ws)
        return B
    end
end

function solve!(cache::AAFactorCache{T}, b::StridedVector{T}) where {T}
    return _in_library(cache) do
        is_factored(cache) || error("AAFactorCache: not factored yet.")
        Base.require_one_based_indexing(b)
        n = cache.n
        length(b) == n ||
            throw(DimensionMismatch("length(b) = $(length(b)), cache n = $(n)"))
        stride(b, 1) == 1 || throw(ArgumentError("b must have unit stride."))
        ws = _ensure_solve_workspace!(cache, 1)
        GC.@preserve cache b _sparse_solve_vector_ws!(cache.numeric, _dense_vector(b), ws)
        return b
    end
end

"""
    \\(cache::AAFactorCache, B) -> X

Allocating solve, mirroring `LinearAlgebra.Factorization`'s API.
"""
Base.:\(cache::AAFactorCache{T}, B::StridedVecOrMat{T}) where {T} = solve!(cache, copy(B))
