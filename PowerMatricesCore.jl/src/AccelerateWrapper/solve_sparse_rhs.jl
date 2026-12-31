const SPARSE_RHS_DEFAULT_BLOCK = 64

function _can_solve_in_place(out::StridedMatrix{T}, n::Int) where {T}
    return stride(out, 1) == 1 && (size(out, 2) <= 1 || stride(out, 2) >= n)
end

_can_solve_in_place(::AbstractMatrix, ::Int) = false

function _chunk_has_empty(B::SparseMatrixCSC, j_start::Int, j_end::Int)
    @inbounds for j in j_start:j_end
        isempty(nzrange(B, j)) && return true
    end
    return false
end

"""
    solve_sparse!(cache, B, out; block=$(SPARSE_RHS_DEFAULT_BLOCK)) -> out

Solve `A * X = B` for a `SparseMatrixCSC` right-hand side and write the result
into `out`. Empty columns of `B` receive zeros in `out` without a solve; every
other column receives its solution, so `out` needs no initial values.

Each chunk of at most `min(block, size(B, 2))` columns uses one libSparse call.
When `out` is a unit-stride `StridedMatrix` with valid column stride and a chunk
has no empty columns, the solve runs in place in `out` without allocating
`cache.scratch`. Warm calls allocate nothing in the solver.

Not thread-safe (mutates per-cache scratch and workspace).
"""
function solve_sparse!(
    cache::AAFactorCache{T},
    B::SparseMatrixCSC{<:Number, <:Integer},
    out::AbstractMatrix{T};
    block::Int = SPARSE_RHS_DEFAULT_BLOCK,
) where {T <: Union{Float64, ComplexF64}}
    return _in_library(cache) do
        is_factored(cache) || error("AAFactorCache: not factored yet.")
        Base.require_one_based_indexing(out)
        block >= 1 || throw(ArgumentError("block must be >= 1; got $(block)"))
        n = cache.n
        size(B, 1) == n || throw(DimensionMismatch(
            "size(B, 1) = $(size(B, 1)), cache n = $(n)",
        ))
        size(out, 1) == n && size(out, 2) == size(B, 2) || throw(
            DimensionMismatch(
                "out has size $(size(out)); expected $((n, size(B, 2))).",
            ),
        )

        nb = size(B, 2)
        iszero(nb) && return out

        eff_block = min(block, nb)
        Browval = rowvals(B)
        Bnzval = nonzeros(B)

        # Size the libSparse solve workspace once to the largest chunk of this call.
        ws = _ensure_solve_workspace!(cache, eff_block)
        direct = _can_solve_in_place(out, n)

        j_start = 1
        @inbounds while j_start <= nb
            j_end = min(j_start + eff_block - 1, nb)

            if direct && !_chunk_has_empty(B, j_start, j_end)
                V = view(out, :, j_start:j_end)
                fill!(V, zero(T))
                for j in j_start:j_end
                    for p in nzrange(B, j)
                        out[Browval[p], j] = T(Bnzval[p])
                    end
                end
                dm = _dense_matrix(V)
                GC.@preserve cache out _sparse_solve_matrix_ws!(cache.numeric, dm, ws)
            else
                _ensure_scratch!(cache, eff_block)
                scratch = cache.scratch
                col_map = cache.col_map

                # Skip structurally empty columns and fill them with zeros in `out`.
                npack = 0
                for j in j_start:j_end
                    rng = nzrange(B, j)
                    if isempty(rng)
                        fill!(view(out, :, j), zero(T))
                        continue
                    end
                    npack += 1
                    col_map[npack] = j
                    fill!(view(scratch, :, npack), zero(T))
                    for p in rng
                        scratch[Browval[p], npack] = T(Bnzval[p])
                    end
                end

                if npack > 0
                    dm = DenseMatrix_t{T}(
                        Cint(n),
                        Cint(npack),
                        Cint(size(scratch, 1)),
                        ATT_ORDINARY,
                        pointer(scratch),
                    )
                    GC.@preserve cache _sparse_solve_matrix_ws!(cache.numeric, dm, ws)

                    for k in 1:npack
                        copyto!(view(out, :, col_map[k]), view(scratch, :, k))
                    end
                end
            end

            j_start = j_end + 1
        end
        return out
    end
end

"""Allocating wrapper around `solve_sparse!`."""
function solve_sparse(
    cache::AAFactorCache{T},
    B::SparseMatrixCSC{<:Number, <:Integer};
    block::Int = SPARSE_RHS_DEFAULT_BLOCK,
) where {T <: Union{Float64, ComplexF64}}
    return solve_sparse!(
        cache,
        B,
        Matrix{T}(undef, cache.n, size(B, 2));
        block = block,
    )
end
