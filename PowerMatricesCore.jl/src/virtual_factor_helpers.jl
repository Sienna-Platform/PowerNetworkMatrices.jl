# --- Factorization creation (solver dispatch) ---

function _create_factorization(
    backend::LinearSolverType,
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    F = LinearSolverCache(backend, ABA)
    factor!(F, ABA)
    return F
end

# A KLU cache holds the pivot order of its first factorization, so each solve runs on the
# static factor, which skips the zero entries of a BA column. An `ABA` with a zero pivot has
# no order, and `factor!` reports it. `_check_factor_solves` rejects an `ABA` that is
# singular within rounding.
function _create_factorization(
    backend::KLUSolver,
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    F = LinearSolverCache(backend, ABA)
    _order_and_factor_or_skip!(F, ABA)
    _check_grounded_blocks(ABA)
    _check_factor_solves(F, ABA)
    return F
end

# A column of `ABA` sums to the susceptance from its bus to the reference bus. A connected
# block where every sum is zero within rounding has its indicator as a null vector. Rounding
# noise in the smallest pivot can hide this from a solve. The pattern of `ABA` is symmetric,
# so a walk from the columns with a nonzero sum reaches every other bus of a regular matrix.
function _check_grounded_blocks(ABA::SparseArrays.SparseMatrixCSC{Float64, Int})
    n = size(ABA, 1)
    rows = SparseArrays.rowvals(ABA)
    values = SparseArrays.nonzeros(ABA)
    reached = falses(n)
    pending = Int[]
    for j in 1:n
        column = SparseArrays.nzrange(ABA, j)
        total = 0.0
        magnitude = 0.0
        for p in column
            total += values[p]
            magnitude += abs(values[p])
        end
        if abs(total) > length(column) * eps() * magnitude
            reached[j] = true
            push!(pending, j)
        end
    end
    while !isempty(pending)
        for p in SparseArrays.nzrange(ABA, pop!(pending))
            i = rows[p]
            if !reached[i] && !iszero(values[p])
                reached[i] = true
                push!(pending, i)
            end
        end
    end
    all(reached) || throw(LinearAlgebra.SingularException(0))
    return nothing
end

# Limits of `_check_factor_solves`. A valid `ABA` with a condition number up to 1e13 passes.
# `FACTOR_CHECK_FORWARD` limits the relative error of a solve with a known solution. The
# factors of a singular matrix, whose smallest pivot is rounding noise, give a larger error.
# `FACTOR_CHECK_GROWTH` limits `|ABA| |x| / |b|` for a right side `b` with mixed signs.
# A matrix that is singular to working precision gives a larger value, also when its
# factors reproduce it exactly and the forward error is small.
const FACTOR_CHECK_FORWARD = 3e-3
const FACTOR_CHECK_GROWTH = 3e14

# One solve of three right sides. `ones` is not one of them: it can be in the range of a
# singular `ABA` that has arcs with a negative susceptance. Its solve then shows no error.
function _check_factor_solves(
    F::LinearSolverCache,
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    n = size(ABA, 1)
    B = Matrix{Float64}(undef, n, 3)
    known = Matrix{Float64}(undef, n, 2)
    for j in 1:n
        known[j, 1] = j / n
        known[j, 2] = ifelse(isodd(j), 1.0, -0.7) * (1 + mod(j, 7) / 7)
        B[j, 3] = ifelse(isodd(j), -0.7, 1.0) * (1 + mod(j, 5) / 5)
    end
    mul!(view(B, :, 1:2), ABA, known)
    # The growth of the scaled matrix: one large column does not hide the scale of the others. The
    # largest entry of a column is the scale, because a negative susceptance can cancel a diagonal.
    scale = [
        sqrt(
            maximum(abs, view(SparseArrays.nonzeros(ABA), SparseArrays.nzrange(ABA, j));
                init = 0.0),
        ) for j in 1:n
    ]
    replace!(scale, 0.0 => 1.0)
    size_b = LinearAlgebra.norm(view(B, :, 3), Inf)
    view(B, :, 3) .*= scale
    solve!(F, B)
    view(B, :, 3) .*= scale
    forward = max(
        _relative_difference(view(B, :, 1), view(known, :, 1)),
        _relative_difference(view(B, :, 2), view(known, :, 2)),
    )
    growth =
        _scaled_row_norm(ABA, scale) *
        LinearAlgebra.norm(view(B, :, 3), Inf) / size_b
    (forward <= FACTOR_CHECK_FORWARD && growth <= FACTOR_CHECK_GROWTH) ||
        throw(LinearAlgebra.SingularException(0))
    return nothing
end

# Largest absolute row sum of `ABA[i, j] / (scale[i] * scale[j])`.
function _scaled_row_norm(
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int}, scale::Vector{Float64},
)
    sums = zeros(size(ABA, 1))
    rows = SparseArrays.rowvals(ABA)
    values = SparseArrays.nonzeros(ABA)
    for j in axes(ABA, 2), p in SparseArrays.nzrange(ABA, j)
        sums[rows[p]] += abs(values[p]) / (scale[rows[p]] * scale[j])
    end
    return maximum(sums)
end

# A `NaN` fails the comparison with a limit. The infinity norm does not dilute an error on a
# few buses of a large network.
function _relative_difference(x, v)
    return LinearAlgebra.norm(x - v, Inf) / LinearAlgebra.norm(v, Inf)
end

function _order_and_factor_or_skip!(
    F::KLULinSolveCache{Float64, Int},
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    try
        KLUWrapper.remember_order_and_factor!(F, ABA)
    catch e
        # With a held order, `factor!` already rejected the matrix.
        (_is_singular_error(e) && iszero(F.active.n)) || rethrow()
        factor!(F, ABA)
    end
    return F
end

function _create_factorization(
    solver::Union{DenseSolver, SparseQRSolver},
    ::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    return error(
        "Only the KLU, AppleAccelerateLU, and MKLPardiso solvers are supported for this " *
        "factorization; got $(typeof(solver)).",
    )
end

# --- In-place solves ---

function _solve_factorization(K::LinearSolverCache, b::VecOrMat{Float64})
    solve!(K, b)
    return b
end

# --- Per-arc susceptance extraction ---

# BA columns always have the structure [+b, -b] (from-bus and to-bus entries), so the first
# nonzero's magnitude is the arc's susceptance.
function _ba_column_susceptance(
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    nzv::Vector{Float64},
    j::Int,
)::Float64
    rng = nzrange(BA, j)
    isempty(rng) && return 0.0
    return abs(nzv[first(rng)])
end

"""
Extract the effective susceptance for each arc from the BA matrix: the absolute value of
the first nonzero in BA column j.
"""
function _extract_arc_susceptances(
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
)::Vector{Float64}
    n_arcs = size(BA, 2)
    nzv = SparseArrays.nonzeros(BA)
    return Float64[_ba_column_susceptance(BA, nzv, j) for j in 1:n_arcs]
end

# --- BA-column scatter + solve ---

"""
    _solve_ba_column!(K, work_ba_col, BA, bus_to_valid_idx, col)

Scatter BA[:, col]'s non-zeros into work_ba_col and solve. Capture the return: only KLU
solves in place.
"""
function _solve_ba_column!(
    K,
    work_ba_col::Vector{Float64},
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    bus_to_valid_idx::Vector{Int},
    col::Int,
)
    fill!(work_ba_col, 0.0)
    ba_rv = SparseArrays.rowvals(BA)
    ba_nz = SparseArrays.nonzeros(BA)
    @inbounds for k in SparseArrays.nzrange(BA, col)
        valid_i = bus_to_valid_idx[ba_rv[k]]
        valid_i > 0 || continue
        work_ba_col[valid_i] = ba_nz[k]
    end
    return _solve_factorization(K, work_ba_col)
end

# --- PTDF·A diagonal ---

"""
    _get_PTDF_A_diag(K, BA, A, valid_ix) -> Vector{Float64}

Compute `diag(PTDF · A)`. Each row of `A` has exactly two nonzeros (+1 at the
from-bus, -1 at the to-bus). With a one-block KLU cache the diagonal comes from half
solves; other caches solve dense blocks of BA columns.
"""
function _get_PTDF_A_diag(
    K,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
)
    if supports_half_solves(K)
        return _ptdf_a_diag_half(K, BA, A, valid_ix)
    end
    return _ptdf_a_diag_full(K, BA, A, valid_ix)
end

# A KLU cache with several blocks (a network of islands) cannot do half solves. A second
# factorization of the same ABA matrix as one block costs less than the solves it saves.
# The result is a plain vector, so the second cache is freed at once.
function _ptdf_a_diag_full(
    K::KLULinSolveCache{Float64},
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
)
    is_factored(K) || error("_get_PTDF_A_diag: the cache is not factored.")
    ABA = (BA * A)[valid_ix, valid_ix]
    K1 = LinearSolverCache(KLUSolver(), ABA; single_block = true)
    try
        factor!(K1, ABA)
        return _ptdf_a_diag_half(K1, BA, A, valid_ix)
    finally
        finalize(K1)
    end
end

function _ptdf_a_diag_full(
    K::LinearSolverCache,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
)
    return _ptdf_a_diag_blocks(K, BA, A, valid_ix)
end

# Row `e` is `a_e' * inv(ABA) * ba_e`: a half solve with two sparse vectors. A column that
# has no entry gives 0, as the ref-bus and the empty-column cases did. Both matrices hold
# their columns in the order of `half_solve_order`, which the pattern of `Bv` decides.
function _ptdf_a_diag_half(
    K,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
)
    n_branches = size(BA, 2)
    Bv = BA[valid_ix, :]
    h = HalfSolves(K)
    order = half_solve_order(h, Bv)
    Ao = SparseArrays.SparseMatrixCSC{Float64, Int}(transpose(A[order, valid_ix]))
    Bo = Bv[:, order]
    diag_ = zeros(n_branches)
    for cols in half_solve_blocks(n_branches)
        l = left_solve!(h, Ao, cols)
        r = right_solve!(h, Bo, cols)
        for j in cols
            @inbounds diag_[order[j]] = LinearAlgebra.dot(l, j, r, j)
        end
    end
    return diag_
end

function _ptdf_a_diag_blocks(
    K,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
)
    n_branches = size(BA, 2)
    diag_ = zeros(n_branches)
    Bv = BA[valid_ix, :]
    At = SparseArrays.sparse(transpose(A[:, valid_ix]))
    b_rows = SparseArrays.rowvals(Bv)
    b_values = SparseArrays.nonzeros(Bv)
    a_rows = SparseArrays.rowvals(At)
    a_values = SparseArrays.nonzeros(At)
    buffer = Matrix{Float64}(
        undef, length(valid_ix), min(PTDF_A_DIAG_BLOCK_WIDTH, n_branches))
    for cols in Iterators.partition(1:n_branches, PTDF_A_DIAG_BLOCK_WIDTH)
        X = view(buffer, :, 1:length(cols))
        fill!(X, 0.0)
        for (c, e) in enumerate(cols), k in SparseArrays.nzrange(Bv, e)
            X[b_rows[k], c] = b_values[k]
        end
        solve!(K, X)
        for (c, e) in enumerate(cols), k in SparseArrays.nzrange(At, e)
            diag_[e] += a_values[k] * X[a_rows[k], c]
        end
    end
    return diag_
end
