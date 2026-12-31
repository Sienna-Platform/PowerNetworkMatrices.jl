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
    _check_factor_solves(F, ABA)
    return F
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
    right_side = copy(view(B, :, 3))
    solve!(F, B)
    forward = max(
        _relative_difference(view(B, :, 1), view(known, :, 1)),
        _relative_difference(view(B, :, 2), view(known, :, 2)),
    )
    growth =
        LinearAlgebra.opnorm(ABA, Inf) * LinearAlgebra.norm(view(B, :, 3), Inf) /
        LinearAlgebra.norm(right_side, Inf)
    (forward <= FACTOR_CHECK_FORWARD && growth <= FACTOR_CHECK_GROWTH) ||
        throw(LinearAlgebra.SingularException(0))
    return nothing
end

# A `NaN` fails the comparison with a limit.
function _relative_difference(x, v)
    return LinearAlgebra.norm(x - v) / LinearAlgebra.norm(v)
end

function _order_and_factor_or_skip!(
    F::KLULinSolveCache{Float64, Int},
    ABA::SparseArrays.SparseMatrixCSC{Float64, Int},
)
    try
        KLUWrapper.remember_order_and_factor!(F, ABA)
    catch e
        _is_singular_error(e) || rethrow()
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
    _get_PTDF_A_diag(K, BA, A, valid_ix, bus_to_valid_idx) -> Vector{Float64}

Compute `diag(PTDF · A)`. Each row of `A` has exactly two nonzeros (+1 at the
from-bus, -1 at the to-bus). With a one-block KLU cache the diagonal comes from half
solves; other caches solve dense blocks of BA columns.
"""
function _get_PTDF_A_diag(
    K,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
    bus_to_valid_idx::Vector{Int},
)
    n_branches = size(BA, 2)
    n_valid = length(valid_ix)

    # Per-arc (from_valid, to_valid) via one transpose of A; 0 = ref bus.
    A_T = SparseArrays.sparse(transpose(A))
    arc_from_valid = Vector{Int}(undef, n_branches)
    arc_to_valid = Vector{Int}(undef, n_branches)
    at_rv = SparseArrays.rowvals(A_T)
    at_nz = SparseArrays.nonzeros(A_T)
    for i in 1:n_branches
        f_valid = 0
        t_valid = 0
        @inbounds for k in SparseArrays.nzrange(A_T, i)
            bus_ix = at_rv[k]
            v = at_nz[k]
            valid_i = bus_to_valid_idx[bus_ix]
            if v > 0
                f_valid = valid_i
            elseif v < 0
                t_valid = valid_i
            end
        end
        arc_from_valid[i] = f_valid
        arc_to_valid[i] = t_valid
    end

    if supports_half_solves(K)
        return _ptdf_a_diag_half(
            K, BA, arc_from_valid, arc_to_valid, bus_to_valid_idx, n_valid,
        )
    end
    if _refactors_single_block(K)
        return _ptdf_a_diag_single_block(
            BA, A, valid_ix, arc_from_valid, arc_to_valid, bus_to_valid_idx,
        )
    end
    return _ptdf_a_diag_blocks(
        K, BA, arc_from_valid, arc_to_valid, bus_to_valid_idx, n_valid,
    )
end

# A KLU cache with several blocks (a network of islands) cannot do half solves. A second
# factorization of the same ABA matrix as one block costs less than the solves it saves.
_refactors_single_block(::LinearSolverCache) = false
_refactors_single_block(::KLULinSolveCache{Float64}) = true

# The result is a plain vector, so the second cache is freed at once.
function _ptdf_a_diag_single_block(
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    valid_ix::Vector{Int},
    arc_from_valid::Vector{Int},
    arc_to_valid::Vector{Int},
    bus_to_valid_idx::Vector{Int},
)
    ABA = (BA * A)[valid_ix, valid_ix]
    K1 = LinearSolverCache(KLUSolver(), ABA; single_block = true)
    try
        factor!(K1, ABA)
        return _ptdf_a_diag_half(
            K1, BA, arc_from_valid, arc_to_valid, bus_to_valid_idx, length(valid_ix),
        )
    finally
        finalize(K1)
    end
end

# The columns `cols` of `BA` without the reference-bus rows, the rows renumbered by
# `bus_to_valid_idx`. That map increases with the bus, so the rows stay sorted.
function _valid_bus_columns(
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    bus_to_valid_idx::Vector{Int},
    n_valid::Int,
    cols::AbstractVector{Int},
)
    ba_rv = SparseArrays.rowvals(BA)
    ba_nz = SparseArrays.nonzeros(BA)
    colptr = Vector{Int}(undef, length(cols) + 1)
    colptr[1] = 1
    rows = Int[]
    vals = Float64[]
    sizehint!(rows, length(ba_nz))
    sizehint!(vals, length(ba_nz))
    for (j, e) in enumerate(cols)
        for k in SparseArrays.nzrange(BA, e)
            valid_i = bus_to_valid_idx[ba_rv[k]]
            valid_i > 0 || continue
            push!(rows, valid_i)
            push!(vals, ba_nz[k])
        end
        colptr[j + 1] = length(rows) + 1
    end
    return SparseArrays.SparseMatrixCSC(n_valid, length(cols), colptr, rows, vals)
end

# Row `e` is `a_e' * inv(ABA) * ba_e`: a half solve with two sparse vectors. A column that
# has no entry gives 0, as the ref-bus and the empty-column cases did. Both matrices hold
# their columns in the order of `half_solve_order`, which the pattern of `Bv` decides.
function _ptdf_a_diag_half(
    K,
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    arc_from_valid::Vector{Int},
    arc_to_valid::Vector{Int},
    bus_to_valid_idx::Vector{Int},
    n_valid::Int,
)
    n_branches = size(BA, 2)
    Bv = _valid_bus_columns(BA, bus_to_valid_idx, n_valid, 1:n_branches)
    h = HalfSolves(K)
    order = half_solve_order(h, Bv)
    a_I, a_J, a_V = Int[], Int[], Float64[]
    for (j, e) in enumerate(order)
        if arc_from_valid[e] > 0
            push!(a_I, arc_from_valid[e])
            push!(a_J, j)
            push!(a_V, 1.0)
        end
        if arc_to_valid[e] > 0
            push!(a_I, arc_to_valid[e])
            push!(a_J, j)
            push!(a_V, -1.0)
        end
    end
    Ao = SparseArrays.sparse(a_I, a_J, a_V, n_valid, n_branches)
    Bo = _valid_bus_columns(BA, bus_to_valid_idx, n_valid, order)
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
    arc_from_valid::Vector{Int},
    arc_to_valid::Vector{Int},
    bus_to_valid_idx::Vector{Int},
    n_valid::Int,
)
    n_branches = size(BA, 2)
    diag_ = zeros(n_branches)
    ba_rv = SparseArrays.rowvals(BA)
    ba_nz = SparseArrays.nonzeros(BA)
    full = zeros(n_valid, min(PTDF_A_DIAG_BLOCK_WIDTH, n_branches))
    for cols in Iterators.partition(1:n_branches, PTDF_A_DIAG_BLOCK_WIDTH)
        X = if length(cols) == size(full, 2)
            fill!(full, 0.0)
        else
            zeros(n_valid, length(cols))
        end
        @inbounds for (c, e) in enumerate(cols), k in SparseArrays.nzrange(BA, e)
            valid_i = bus_to_valid_idx[ba_rv[k]]
            valid_i > 0 || continue
            X[valid_i, c] = ba_nz[k]
        end
        _solve_factorization(K, X)
        @inbounds for (c, e) in enumerate(cols)
            # H[e,e] = ptdf[from] - ptdf[to]; ref-bus entries are 0.
            f = arc_from_valid[e]
            t = arc_to_valid[e]
            v_f = 0.0
            if f > 0
                v_f = X[f, c]
            end
            v_t = 0.0
            if t > 0
                v_t = X[t, c]
            end
            diag_[e] = v_f - v_t
        end
    end
    return diag_
end
