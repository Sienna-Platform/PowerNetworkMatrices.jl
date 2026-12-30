# The test of reused pivots. The pivot ratio cannot show each bad pivot: the scales of the rows and
# columns can hide it. A probe solve measures the backward error of each row instead. This error
# does not depend on the condition number or on the size of the matrix.

# Reused pivots pass with a backward error up to `REUSE_BACKWARD_RTOL`, or up to `REUSE_ERROR_GROWTH`
# times the error for the matrix that selected them: small rows beside large rows can have a large
# relative error with each choice of pivots. `REUSE_BACKWARD_MAX` limits this second rule.
const REUSE_BACKWARD_RTOL = 1e-10
const REUSE_ERROR_GROWTH = 10.0
const REUSE_BACKWARD_MAX = 1e-6

struct ProbeBuffers{Tv}
    v::Vector{Tv}
    x::Vector{Tv}
    # The rows of `|A| |v|`.
    size::Vector{Float64}
    # The scales of the rows or columns.
    scale::Vector{Float64}
end

ProbeBuffers{Tv}(n::Int) where {Tv} = ProbeBuffers{Tv}(
    Vector{Tv}(undef, n), Vector{Tv}(undef, n), Vector{Float64}(undef, n),
    Vector{Float64}(undef, n),
)

# `false` for a `NaN` in `error`.
_errors_pass(error::Float64, reference::Float64) =
    error <= clamp(REUSE_ERROR_GROWTH * reference, REUSE_BACKWARD_RTOL, REUSE_BACKWARD_MAX)
_errors_pass(errors::NTuple{2, Float64}, references::NTuple{2, Float64}) =
    _errors_pass(errors[1], references[1]) && _errors_pass(errors[2], references[2])

# Sets `weight[i]` to the reciprocal of the largest value of row `i`.
function _row_weights!(weight::Vector{Float64}, A::SparseMatrixCSC)
    rows = rowvals(A)
    nzval = nonzeros(A)
    fill!(weight, 0.0)
    @inbounds for k in eachindex(nzval)
        weight[rows[k]] = max(weight[rows[k]], abs(nzval[k]))
    end
    weight .= 1.0 ./ weight
    return weight
end

"""
    backward_error!(solve!, buffers, A, weight) -> Float64

Solve `A x = A v` with `solve!` for a known `v`, and return the largest ratio of a row of
`|A (x - v)|` and the same row of `|A| |v|`. `Inf` when a result is not finite. The entries of `v`
undo the scales of the columns of `A`, with row `i` multiplied by `weight(i)`. Allocation-free.
"""
function backward_error!(
    solve!::S, buffers::ProbeBuffers, A::SparseMatrixCSC, weight::W,
) where {S, W}
    (; v, x, size) = buffers
    rows = rowvals(A)
    nzval = nonzeros(A)
    fill!(size, 0.0)
    fill!(x, 0)
    @inbounds for j in eachindex(v)
        largest = 0.0
        for k in nzrange(A, j)
            largest = max(largest, abs(nzval[k]) * weight(rows[k]))
        end
        # Values of different size and sign, so that the terms of a row do not cancel.
        v_j = ifelse(isodd(j), 1.0, -0.7) / largest
        v[j] = v_j
        for k in nzrange(A, j)
            term = nzval[k] * v_j
            x[rows[k]] += term
            size[rows[k]] += abs(term)
        end
    end
    solve!(x)
    v .= x .- v
    LinearAlgebra.mul!(x, A, v)
    error = 0.0
    @inbounds for i in eachindex(x)
        ratio = abs(x[i]) / size[i]
        isfinite(ratio) || return Inf
        error = max(error, ratio)
    end
    return error
end
