const SPARSE_RHS_DEFAULT_BLOCK = 64

"""
    solve_sparse!(cache, B, out; block=$(SPARSE_RHS_DEFAULT_BLOCK)) -> out

Solve `A · X = B` for a `SparseMatrixCSC` right-hand side, writing the result
into `out`. Empty columns of `B` are not solved — `out`'s corresponding
columns get zeros; every other column gets its solution, so `out` needs no
initial values. Non-empty columns within each chunk of `block`
consecutive RHS columns are packed into a dense scratch and solved
together. `out` may be any `AbstractMatrix{Tv}` with shape
`(cache.n, size(B,2))`, including a view into a larger matrix. For an
allocating variant, see `solve_sparse`.

The `block` chunk size bounds the working set so that processing an
`n × nrhs` sparse RHS requires only `O(n · block)` extra memory regardless of
`nrhs`. The cache reuses its packing buffer across calls; warm calls
allocate nothing in the solver.

Not thread-safe (mutates per-cache scratch). Callers should serialize
access through a per-cache lock if invoked from multiple threads.
"""
function solve_sparse!(
    cache::KLULinSolveCache{Tv, Ti},
    B::SparseMatrixCSC{Tb, <:Integer},
    out::AbstractMatrix{Tv};
    block::Int = SPARSE_RHS_DEFAULT_BLOCK,
) where {Tv, Ti, Tb <: Number}
    return _with_owner(cache) do
        is_factored(cache) || error("KLULinSolveCache: not factored yet.")
        block >= 1 || throw(ArgumentError("block must be >= 1; got $(block)"))
        n = _dim(cache)
        size(B, 1) == Int(n) || throw(DimensionMismatch(
            "size(B, 1) = $(size(B, 1)), cache n = $(Int(n))",
        ))
        size(out, 1) == Int(n) && size(out, 2) == size(B, 2) ||
            throw(
                DimensionMismatch(
                    "out has size $(size(out)); expected $((Int(n), size(B, 2))).",
                ),
            )

        Base.require_one_based_indexing(out)
        nb = size(B, 2)
        nb == 0 && return out
        # A new name: an assignment to `block` would box it in this closure.
        width = min(block, nb)

        Browval = rowvals(B)
        Bnzval = nonzeros(B)

        _ensure_scratch!(cache, width)
        scratch = cache.scratch
        col_map = cache.col_map

        j_start = 1
        @inbounds while j_start <= nb
            j_end = min(j_start + width - 1, nb)

            # Expand non-empty columns of `B[:, j_start:j_end]` into dense columns
            # of `scratch`, recording the original column index of each packed
            # column in `col_map`. A structurally empty column is not solved; its
            # column of `out` gets zeros. Every other column of `out` gets its solution.
            npack = 0
            for j in j_start:j_end
                rng = nzrange(B, j)
                if isempty(rng)
                    fill!(view(out, :, j), zero(Tv))
                    continue
                end
                npack += 1
                col_map[npack] = j
                fill!(view(scratch, :, npack), zero(Tv))
                for p in rng
                    scratch[Browval[p], npack] = Bnzval[p]
                end
            end

            if npack > 0
                _dense_solve!(cache, view(scratch, :, 1:npack))

                for k in 1:npack
                    copyto!(view(out, :, col_map[k]), view(scratch, :, k))
                end
            end

            j_start = j_end + 1
        end
        return out
    end
end

"""Allocating wrapper around `solve_sparse!`."""
function solve_sparse(
    cache::KLULinSolveCache{Tv, Ti},
    B::SparseMatrixCSC{<:Number, <:Integer};
    block::Int = SPARSE_RHS_DEFAULT_BLOCK,
) where {Tv, Ti}
    return solve_sparse!(
        cache, B, Matrix{Tv}(undef, Int(_dim(cache)), size(B, 2));
        block = block,
    )
end
