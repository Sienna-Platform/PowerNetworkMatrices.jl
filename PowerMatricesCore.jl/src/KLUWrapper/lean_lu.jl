# Static-pivot sparse LU refactorization on a pivot order frozen from one KLU factor.
#
# `klu_refactor` re-runs the left-looking Gilbert-Peierls column algorithm on a fixed pivot
# order. It pays for KLU's generality on every call: packed storage that interleaves indices
# and values, a row scaling and a permutation of A, and the BTF block loop.
# The lean kernel runs the same algorithm on flat Int32 CSC storage with a precomputed
# A -> LU scatter.
# A matrix with two unknowns for each node orders the two columns of a node next to each
# other, and they have the same L pattern. The kernel factors such columns two at a time.
# It applies each pair of earlier columns in one pass: each L value and row index is read
# once for up to four updates. It applies two nested pairs in one pass too, also in the
# solves. Two U pairs in a row form a block. The sources that both pairs share are applied to
# the four columns in one pass, so each L value is read once for up to eight updates.
# L and U are stored apart, with the values of a pair interleaved. The refactor and each
# solve pass then read only the values that they use.
# KLU still does everything that needs pivoting: the analysis, the one factor that defines
# the plan, and every fallback when a lean refactor is rejected.
# The plan holds no C handles and is never written after it is built. One plan can be shared
# by any number of tasks, each owning its own `LeanLUValues`.

const LEAN_REJECT_RATIO = 1e-3

"""
Frozen pivot order and L/U pattern of a single-block KLU factorization of `A`, with
`LU = A[p, q]`. All indices are 1-based.

L and U hold the off-diagonal entries, by column, with ascending rows. Two columns `k`, `k + 1`
can form a pair (`lkind` and `ukind`: 0 single, 1 first of a pair, 2 second of a pair):
- L pair: L(:, k) has the rows of L(:, k + 1) plus row `k + 1`. The rows of L(:, k + 1) are
  at `lptr[k]:lptr[k + 1]-1` of `lrow`. The values start at `lvp[k]`: L(k + 1, k), then
  L(r, k), L(r, k + 1) for each row `r`.
- U pair: U(:, k + 1) has the rows of U(:, k) plus row `k`. The rows of U(:, k) are at
  `uptr[k]:uptr[k + 1]-1` of `urow`. The values start at `uvp[k]`: U(k, k + 1), then
  U(r, k + 1), U(r, k) for each row `r`.

A single column has its rows at `ptr[k]` and its values at `vp[k]`.
"""
struct LeanLUPlan
    n::Int32
    # min|pivot| / max|pivot| of the unscaled factorization of the build matrix, in the
    # units `lean_refactor!` returns.
    rcond0::Float64
    # `_static_errors!` of the build matrix.
    errors0::NTuple{2, Float64}
    p::Vector{Int32}
    q::Vector{Int32}
    # The inverse of `q`: `qinv[q[k]] == k`.
    qinv::Vector{Int32}
    lkind::Vector{UInt8}
    lptr::Vector{Int32}
    lvp::Vector{Int32}
    lrow::Vector{Int32}
    # True at the L pair `j` when `j + 2` is an L pair and L(:, j + 1) has the rows of
    # L(:, j + 3) plus rows `j + 2` and `j + 3`.
    lquad::Vector{Bool}
    ukind::Vector{UInt8}
    uptr::Vector{Int32}
    uvp::Vector{Int32}
    urow::Vector{Int32}
    # True at the U pair `j` when `j + 2` is a U pair and U(:, j + 2) has the rows of
    # U(:, j) plus rows `j` and `j + 1`.
    uquad::Vector{Bool}
    # The U pairs `k` and `k + 2` form a block when `block_tail[k]` is not zero. Then it is
    # the index in `urow` of the first row of U(:, k + 2) that is `k` or more.
    # `block_row[block_ptr[k]:block_ptr[k + 1] - 1]` are the rows of U(:, k) and U(:, k + 2)
    # that are less than `k`, ascending. `block_flag` gives each row the flag 1 for U(:, k),
    # 2 for U(:, k + 2), or 3 for both.
    block_tail::Vector{Int32}
    block_ptr::Vector{Int32}
    block_row::Vector{Int32}
    block_flag::Vector{UInt8}
    # Pivot row of each stored entry of A, in A's storage order.
    a_row::Vector{Int32}
    a_colptr::Vector{Int32}
    a_rowval::Vector{Int32}
end

# The same plan with the column order `q`, whose inverse is `qinv`.
_with_column_order(plan::LeanLUPlan, q::Vector{Int32}, qinv::Vector{Int32}) = LeanLUPlan(
    plan.n, plan.rcond0, plan.errors0, plan.p, q, qinv, plan.lkind, plan.lptr, plan.lvp,
    plan.lrow,
    plan.lquad,
    plan.ukind, plan.uptr, plan.uvp, plan.urow, plan.uquad, plan.block_tail,
    plan.block_ptr,
    plan.block_row, plan.block_flag, plan.a_row, plan.a_colptr, plan.a_rowval,
)

LeanLUPlan() = LeanLUPlan(
    Int32(0), 0.0, (0.0, 0.0), Int32[], Int32[], Int32[],
    UInt8[], Int32[1], Int32[1], Int32[], Bool[],
    UInt8[], Int32[1], Int32[1], Int32[], Bool[],
    Int32[], Int32[1], Int32[], UInt8[],
    Int32[], Int32[1], Int32[],
)

"""
Per-task numeric state for a `LeanLUPlan`: the off-diagonal values of L (unit diagonal not
stored) and U, the pivots and their reciprocals, a work vector that interleaves the four
columns of a block, and a length-`n` scratch vector. The work vector is empty until the
first `lean_refactor!`. Then it grows once to length `4n`, and it is all-zero between calls.
`block` is empty until the first solve of a matrix with several columns. Then it grows once
to `LEAN_BLOCK_WIDTH * n`.
"""
struct LeanLUValues
    l::Vector{Float64}
    u::Vector{Float64}
    d::Vector{Float64}
    inv_d::Vector{Float64}
    work::Vector{Float64}
    y::Vector{Float64}
    block::Vector{Float64}
end

function LeanLUValues(plan::LeanLUPlan)
    n = Int(plan.n)
    return LeanLUValues(
        zeros(plan.lvp[end] - 1), zeros(plan.uvp[end] - 1), zeros(n), zeros(n),
        Float64[], zeros(n), Float64[],
    )
end

function _check_values(vals::LeanLUValues, plan::LeanLUPlan)
    (
        length(vals.d) == plan.n && length(vals.l) == plan.lvp[end] - 1 &&
        length(vals.u) == plan.uvp[end] - 1
    ) || throw(DimensionMismatch("LeanLUValues was not built for this plan."))
    return
end

function _int32_or_error(x::Integer, what::AbstractString)
    x <= typemax(Int32) || throw(OverflowError("lean LU: $what = $x exceeds Int32."))
    return Int32(x)
end

function amd_order(A::SparseMatrixCSC)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    n32 = _int32_or_error(n, "n")
    _int32_or_error(SparseArrays.nnz(A), "nnz(A)")
    ap = Vector{Int32}(getcolptr(A)) .- Int32(1)
    ai = Vector{Int32}(rowvals(A)) .- Int32(1)
    order = Vector{Int32}(undef, n)
    status = GC.@preserve ap ai order _amd_order(
        n32, pointer(ap), pointer(ai), pointer(order))
    status in (AMD_OK, AMD_OK_BUT_JUMBLED) ||
        error("AMD failed with status $status.")
    return Vector{Int}(order) .+ 1
end

"""
    _build_lean_plan(A::SparseMatrixCSC{Float64}, last_columns = Int[]) -> LeanLUPlan

Factor `A` once with KLU (BTF off, partial pivoting that prefers the diagonal), freeze the
resulting pivot order and L/U pattern, and free the KLU handles. Throws
`SingularException` if `A` is singular.

The columns in `last_columns` are eliminated last, in that order. The others come first, in
the order of [`amd_order`](@ref). The order decides the fill, and the columns that form
pairs. A column whose diagonal is zero for some values must come after the columns that
fill its diagonal. The row of such a column must be zero off its diagonal in `A`. If not,
KLU can use the row as the pivot of another column, and the plan then rejects other values.
"""
function _build_lean_plan(
    A::SparseMatrixCSC{Float64, <:Integer},
    last_columns::AbstractVector{<:Integer} = Int[],
)
    return first(_build_lean_plan_and_values(A, last_columns))
end

# The plan and the values of the static factor of `A`. The build computes them to test the plan.
function _build_lean_plan_and_values(
    A::SparseMatrixCSC{Float64, <:Integer},
    last_columns::AbstractVector{<:Integer} = Int[],
)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    is_last = _check_last_columns(n, last_columns)
    n32 = _int32_or_error(n, "n")
    _int32_or_error(SparseArrays.nnz(A), "nnz(A)")
    # A complete list is the whole order: skip the AMD order that it would replace.
    order = Int32[]
    if length(last_columns) < n
        append!(order, (c for c in amd_order(A) if !is_last[c]))
    end
    append!(order, last_columns)
    a_colptr = Vector{Int32}(getcolptr(A))
    a_rowval = Vector{Int32}(rowvals(A))
    ap = a_colptr .- Int32(1)
    ai = a_rowval .- Int32(1)
    ax = Vector{Float64}(nonzeros(A))

    common = Ref(KluCommon())
    klu_defaults!(common)
    common[].btf = Cint(0)
    pq = Vector{Int32}(order) .- Int32(1)
    sym = GC.@preserve ap ai pq klu_analyze_given(
        n32, pointer(ap), pointer(ai), pointer(pq), pointer(pq), common)
    sym == C_NULL && klu_throw(common[], "klu_analyze_given (lean plan)")
    num = NumericPtr32(C_NULL)
    try
        num = GC.@preserve ap ai ax klu_factor(
            pointer(ap), pointer(ai), pointer(ax), sym, common,
        )
        num == C_NULL && klu_throw(common[], "klu_factor (lean plan)")
        shead = unsafe_load(Ptr{KluSymbolicHead{Cint}}(sym))
        nhead = unsafe_load(Ptr{KluNumericHead{Cint}}(num))
        (shead.n == n32 && nhead.n == n32) ||
            error("lean LU: klu_symbolic/klu_numeric layout mismatch with klu.h.")
        (shead.nblocks == 1 && iszero(shead.nzoff)) || error(
            "lean LU: expected one block with btf = 0, got nblocks = $(shead.nblocks).",
        )
        lp = Vector{Cint}(undef, n + 1)
        li = Vector{Cint}(undef, nhead.lnz)
        lx = Vector{Float64}(undef, nhead.lnz)
        up = Vector{Cint}(undef, n + 1)
        ui = Vector{Cint}(undef, nhead.unz)
        ux = Vector{Float64}(undef, nhead.unz)
        p = Vector{Cint}(undef, n)
        q = Vector{Cint}(undef, n)
        ok = GC.@preserve lp li lx up ui ux p q klu_extract(
            num, sym,
            pointer(lp), pointer(li), pointer(lx),
            pointer(up), pointer(ui), pointer(ux),
            Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
            pointer(p), pointer(q), Ptr{Cdouble}(C_NULL), Ptr{Cint}(C_NULL),
            common,
        )
        ok == 1 || klu_throw(common[], "klu_extract (lean plan)")
        return _lean_plan_from_factors(
            n32, lp, li, lx, up, ui, ux, p, q, a_colptr, a_rowval, ax,
        )
    finally
        if num != C_NULL
            klu_free_numeric!(Ref(num), common)
        end
        klu_free_symbolic!(Ref(sym), common)
    end
end

# lp/li/lx/up/ui/ux/p/q are klu_extract's 0-based outputs.
function _lean_plan_from_factors(
    n::Int32, lp, li, lx, up, ui, ux, p, q, a_colptr, a_rowval, ax,
)
    L, _ = _sorted_factor(Int(n), lp, li, lx)
    U, _ = _sorted_factor(Int(n), up, ui, ux)
    for k in 1:n
        lr = view(rowvals(L), nzrange(L, k))
        ur = view(rowvals(U), nzrange(U, k))
        (!isempty(lr) && !isempty(ur) && first(lr) == k && last(ur) == k) ||
            error("lean LU: diagonal missing from L or U column $k.")
    end

    pinv = Vector{Int32}(undef, n)
    for k in 1:n
        pinv[p[k] + 1] = k
    end
    a_row = Vector{Int32}(undef, length(a_rowval))
    for e in eachindex(a_rowval)
        a_row[e] = pinv[a_rowval[e]]
    end
    inpat = falses(n)
    for k in 1:n
        inpat[view(rowvals(L), nzrange(L, k))] .= true
        inpat[view(rowvals(U), nzrange(U, k))] .= true
        c = q[k] + 1
        for e in a_colptr[c]:(a_colptr[c + 1] - 1)
            inpat[a_row[e]] || error("lean LU: entry of A outside the L/U pattern.")
        end
        inpat[view(rowvals(L), nzrange(L, k))] .= false
        inpat[view(rowvals(U), nzrange(U, k))] .= false
    end

    lrows(k) = view(rowvals(L), nzrange(L, k)[2:end])
    urows(k) = view(rowvals(U), nzrange(U, k)[1:(end - 1)])
    lkind, lptr, lvp, lrow = _paired_columns(n, lrows, _is_l_pair, SparseArrays.nnz(L) - n)
    ukind, uptr, uvp, urow = _paired_columns(n, urows, _is_u_pair, SparseArrays.nnz(U) - n)
    lquad = _nested_pairs(n, lkind, lptr, lrow)
    uquad = _nested_u_pairs(n, ukind, uptr, urow)
    block_tail, block_ptr, block_row, block_flag = _u_blocks(n, ukind, uptr, urow)
    q1 = Vector{Int32}(q) .+ Int32(1)
    make_plan(rcond0, errors0) = LeanLUPlan(
        n, rcond0, errors0, Vector{Int32}(p) .+ Int32(1), q1,
        Vector{Int32}(invperm(q1)),
        lkind, lptr, lvp, lrow, lquad, ukind, uptr, uvp, urow, uquad, block_tail,
        block_ptr, block_row, block_flag, a_row, a_colptr, a_rowval,
    )
    draft = make_plan(0.0, (0.0, 0.0))
    vals = LeanLUValues(draft)
    rcond0, _ = lean_refactor!(vals, draft, ax)
    iszero(rcond0) && throw(LinearAlgebra.SingularException(0))
    A = SparseMatrixCSC(Int(n), Int(n), a_colptr, a_rowval, ax)
    plan = make_plan(rcond0, _static_errors!(ProbeBuffers{Float64}(Int(n)), vals, draft, A))
    return plan, vals
end

# The backward errors of a static factorization of `A`: for the scales of the columns, and for the
# scales of the columns after a division of each row by its largest value. A static factorization
# does not scale the rows, so wide row scales need the second one.
function _static_errors!(
    buffers::ProbeBuffers, vals::LeanLUValues, plan::LeanLUPlan, A::SparseMatrixCSC,
)
    solve(x) = lean_solve!(x, plan, vals)
    by_column = backward_error!(solve, buffers, A, Returns(1.0))
    weight = _row_weights!(buffers.scale, A)
    by_row = backward_error!(solve, buffers, A, Base.Fix1(getindex, weight))
    return (by_column, by_row)
end

# A pivot is bad only when it is much smaller than its column (a large value of L) or than its row
# (a large value of U against the pivot of its row). No scaling of the rows and columns can hide
# both. The pivots of a power flow Jacobian with 20000 unknowns reach 5e3, and those of the Eastern
# Interconnection (156960 unknowns) reach 2.2e5: with a limit of 1e5, each call ran two probe
# solves. In tests with 2966 bad factorizations, limits up to 2e6 let none pass and 5e6 let six
# pass.
const PIVOT_DOMINANCE_LIMIT = 5e5

# `a` and `b` are the sorted rows of columns `k` and `k + 1`.
function _is_l_pair(a, b, k)
    return length(a) == length(b) + 1 && a[1] == k + 1 && view(a, 2:length(a)) == b
end
function _is_u_pair(a, b, k)
    return length(b) == length(a) + 1 && b[end] == k && view(b, 1:length(a)) == a
end

# Kinds, row pointers, value pointers and rows of one factor with `max_rows` off-diagonal
# entries. Pairs are taken greedily from the left; the shorter column of a pair holds the rows
# that both columns have.
function _paired_columns(n::Int32, rows::R, is_pair::P, max_rows::Integer) where {R, P}
    kind = zeros(UInt8, n)
    ptr = Vector{Int32}(undef, n + 1)
    vp = Vector{Int32}(undef, n + 1)
    stored = sizehint!(Int32[], max_rows)
    nv = 0
    k = 1
    while k <= n
        ptr[k] = length(stored) + 1
        vp[k] = nv + 1
        if k < n && is_pair(rows(k), rows(k + 1), k)
            kind[k] = 0x01
            kind[k + 1] = 0x02
            n_shared = min(length(rows(k)), length(rows(k + 1)))
            if length(rows(k)) == n_shared
                append!(stored, rows(k))
            else
                append!(stored, rows(k + 1))
            end
            nv += 1 + 2 * n_shared
            ptr[k + 1] = length(stored) + 1
            vp[k + 1] = nv + 1
            k += 2
        else
            append!(stored, rows(k))
            nv += length(rows(k))
            k += 1
        end
    end
    ptr[n + 1] = length(stored) + 1
    vp[n + 1] = nv + 1
    return kind, ptr, vp, stored
end

function _nested_pairs(n::Int32, lkind, lptr, lrow)
    lquad = zeros(Bool, n)
    for j in 1:(n - 3)
        (lkind[j] == 0x01 && lkind[j + 2] == 0x01) || continue
        a = view(lrow, lptr[j]:(lptr[j + 1] - 1))
        b = view(lrow, lptr[j + 2]:(lptr[j + 3] - 1))
        lquad[j] =
            length(a) == length(b) + 2 && a[1] == j + 2 && a[2] == j + 3 &&
            view(a, 3:length(a)) == b
    end
    return lquad
end

function _nested_u_pairs(n::Int32, ukind, uptr, urow)
    uquad = zeros(Bool, n)
    for j in 1:(n - 3)
        (ukind[j] == 0x01 && ukind[j + 2] == 0x01) || continue
        a = view(urow, uptr[j]:(uptr[j + 1] - 1))
        b = view(urow, uptr[j + 2]:(uptr[j + 3] - 1))
        uquad[j] =
            length(b) == length(a) + 2 && b[end - 1] == j && b[end] == j + 1 &&
            view(b, 1:length(a)) == a
    end
    return uquad
end

# The blocks of two U pairs, from the left. See `LeanLUPlan`.
function _u_blocks(n::Int32, ukind, uptr, urow)
    block_tail = zeros(Int32, n)
    block_ptr = ones(Int32, n + 1)
    # The hint can be too large. The copies at the end release the unused capacity.
    block_row = sizehint!(Int32[], length(urow))
    block_flag = sizehint!(UInt8[], length(urow))
    k = 1
    while k <= n
        if k + 3 <= n && ukind[k] == 0x01 && ukind[k + 2] == 0x01
            ia = Int(uptr[k])
            ea = Int(uptr[k + 1])
            ib = Int(uptr[k + 2])
            eb = Int(uptr[k + 3])
            # Merge the two ascending lists. The rows of the second pair from `k` on are its
            # tail.
            while ia < ea || (ib < eb && urow[ib] < k)
                ra = typemax(Int32)
                if ia < ea
                    ra = urow[ia]
                end
                rb = typemax(Int32)
                if ib < eb && urow[ib] < k
                    rb = urow[ib]
                end
                r = min(ra, rb)
                from_a = ra == r
                from_b = rb == r
                push!(block_row, r)
                push!(block_flag, UInt8(from_a) | (UInt8(from_b) << 1))
                ia += Int(from_a)
                ib += Int(from_b)
            end
            block_tail[k] = ib
            block_ptr[k + 1] = length(block_row) + 1
            for j in (k + 1):(k + 3)
                block_ptr[j + 1] = block_ptr[j]
            end
            k += 4
        else
            block_ptr[k + 1] = block_ptr[k]
            k += 1
        end
    end
    return block_tail, block_ptr, copy(block_row), copy(block_flag)
end

"""
    lean_refactor!(vals::LeanLUValues, plan::LeanLUPlan, nzval) -> (ratio, dominant)

Numeric LU of the matrix with `plan`'s pattern and values `nzval` (in the matrix's CSC
storage order) on the plan's frozen pivot order, into `vals`. `ratio` is
min|pivot| / max|pivot|, or `0.0` when any pivot is zero, non-finite, or has a non-finite
reciprocal; in that case
`vals` must not be used for a solve. `dominant` is true when every |L| is at most
`PIVOT_DOMINANCE_LIMIT` and every |U| is at most `PIVOT_DOMINANCE_LIMIT` times the
pivot of its row, and false when `ratio` is `0.0`. The first call grows the work vector of
`vals`. Later calls allocate nothing.
"""
function lean_refactor!(
    vals::LeanLUValues,
    plan::LeanLUPlan,
    nzval::AbstractVector{Float64},
)
    length(nzval) == length(plan.a_row) || throw(
        DimensionMismatch(
            "nzval has $(length(nzval)) entries, plan $(length(plan.a_row)).",
        ),
    )
    _check_values(vals, plan)
    ukind = plan.ukind
    n = Int(plan.n)
    if length(vals.work) < 4n
        resize!(vals.work, 4n)
        fill!(vals.work, 0.0)
    end
    pmin = Inf
    pmax = 0.0
    bad = false
    good = true
    k = 1
    @inbounds while k <= n
        if ukind[k] == 0x00
            good, bad, pmin, pmax = _factor_column!(
                vals, plan, nzval, k, good, bad, pmin, pmax,
            )
            k += 1
        elseif iszero(plan.block_tail[k])
            good, bad, pmin, pmax = _factor_pair!(
                vals, plan, nzval, k, good, bad, pmin, pmax,
            )
            k += 2
        else
            good, bad, pmin, pmax = _factor_block!(
                vals, plan, nzval, k, good, bad, pmin, pmax,
            )
            k += 4
        end
    end
    # The reciprocal of the smallest pivot is the largest one. A subnormal pivot overflows.
    if bad || !isfinite(1.0 / pmin)
        return 0.0, false
    end
    return pmin / pmax, good
end

# Folds the pivot size `a` into the non-finite flag and the min/max pivot sizes.
@inline _pivot_stats(a, bad, pmin, pmax) =
    (bad | !(a > 0.0 && a < Inf), ifelse(a < pmin, a, pmin), ifelse(a > pmax, a, pmax))

# The work vector `x` holds four columns for each row `r`, in `x[4r - 3:4r]`. A column is a
# lane `c` from 0 to 3. The first pair of a block uses the lanes 0 and 1, and the second pair
# uses the lanes 2 and 3. A pair or a single column outside a block uses the lanes 0 and 1.
@inline _slot(r::Integer, c::Integer) = 4 * Int(r) - 3 + Int(c)

# One column that has no pair.
@inline function _factor_column!(
    vals::LeanLUValues, plan::LeanLUPlan, nzval, k::Int, good, bad, pmin, pmax,
)
    x = vals.work
    l = vals.l
    u = vals.u
    urow = plan.urow
    rows = Int(plan.uptr[k]):(Int(plan.uptr[k + 1]) - 1)
    v = Int(plan.uvp[k])
    @inbounds begin
        _scatter_column!(x, plan, nzval, k, 0)
        _apply_columns!(Val(1), x, plan, l, rows, 0)
        for t in rows
            i = _slot(urow[t], 0)
            good &= abs(x[i]) <= PIVOT_DOMINANCE_LIMIT * abs(vals.d[urow[t]])
            u[v] = x[i]
            x[i] = 0.0
            v += 1
        end
        piv, inv = _finish_pivot!(vals, x, k, 0)
        good &= _finish_column!(l, x, plan, k, inv, 0)
        bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
    end
    return good, bad, pmin, pmax
end

# One pair of columns `k`, `k + 1` that is not in a block.
@inline function _factor_pair!(
    vals::LeanLUValues, plan::LeanLUPlan, nzval, k::Int, good, bad, pmin, pmax,
)
    x = vals.work
    rows = Int(plan.uptr[k]):(Int(plan.uptr[k + 1]) - 1)
    _scatter_column!(x, plan, nzval, k, 0)
    _scatter_column!(x, plan, nzval, k + 1, 1)
    _apply_columns!(Val(2), x, plan, vals.l, rows, 0)
    return _complete_pair!(vals, plan, x, k, rows, 0, good, bad, pmin, pmax)
end

# Two pairs in one pass: the pairs `k`, `k + 1` and `k + 2`, `k + 3`. The sources before `k`
# are applied to both pairs at once, so each value of L is read once for up to eight
# updates. The pair `k + 2` takes the columns `k` and `k + 1` as sources when the first pair
# is complete.
@inline function _factor_block!(
    vals::LeanLUValues, plan::LeanLUPlan, nzval, k::Int, good, bad, pmin, pmax,
)
    x = vals.work
    _scatter_column!(x, plan, nzval, k, 0)
    _scatter_column!(x, plan, nzval, k + 1, 1)
    _scatter_column!(x, plan, nzval, k + 2, 2)
    _scatter_column!(x, plan, nzval, k + 3, 3)
    _apply_block!(x, plan, vals.l, Int(plan.block_ptr[k]), Int(plan.block_ptr[k + 1]) - 1)
    rows = Int(plan.uptr[k]):(Int(plan.uptr[k + 1]) - 1)
    good, bad, pmin, pmax = _complete_pair!(
        vals, plan, x, k, rows, 0, good, bad, pmin, pmax,
    )
    rows = Int(plan.uptr[k + 2]):(Int(plan.uptr[k + 3]) - 1)
    _apply_columns!(Val(2), x, plan, vals.l, Int(plan.block_tail[k]):last(rows), 2)
    return _complete_pair!(vals, plan, x, k + 2, rows, 2, good, bad, pmin, pmax)
end

# Finishes the pair `k`, `k + 1` in the lanes `o`, `o + 1`: moves U and the pivots out of
# `x`, and
# L when the pair is an L pair or two single columns.
@inline function _complete_pair!(
    vals::LeanLUValues, plan::LeanLUPlan, x, k::Int, rows::UnitRange{Int}, o::Int,
    good, bad, pmin, pmax,
)
    l = vals.l
    u = vals.u
    urow = plan.urow
    @inbounds begin
        v = Int(plan.uvp[k])
        uk = x[_slot(k, o + 1)]
        x[_slot(k, o + 1)] = 0.0
        u[v] = uk
        v += 1
        for t in rows
            i = _slot(urow[t], o + 1)
            limit = PIVOT_DOMINANCE_LIMIT * abs(vals.d[urow[t]])
            good &= (abs(x[i]) <= limit) & (abs(x[i - 1]) <= limit)
            u[v] = x[i]
            u[v + 1] = x[i - 1]
            x[i] = 0.0
            x[i - 1] = 0.0
            v += 2
        end
        piv, inv = _finish_pivot!(vals, x, k, o)
        good &= abs(uk) <= PIVOT_DOMINANCE_LIMIT * abs(piv)
        bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
        if plan.lkind[k] == 0x01
            piv, inv, pair_good = _finish_pair!(vals, x, plan, k, uk, inv, o)
            good &= pair_good
        else
            good &= _finish_column!(l, x, plan, k, inv, o)
            lo, hi, w, stride = _l_column(plan, k)
            for t in lo:hi
                i = _slot(plan.lrow[t], o + 1)
                x[i] = muladd(-uk, l[w], x[i])
                w += stride
            end
            piv, inv = _finish_pivot!(vals, x, k + 1, o + 1)
            good &= _finish_column!(l, x, plan, k + 1, inv, o + 1)
        end
        bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
    end
    return good, bad, pmin, pmax
end

@inline function _scatter_column!(x, plan::LeanLUPlan, nzval, k::Int, c::Int)
    @inbounds begin
        j = Int(plan.q[k])
        for e in Int(plan.a_colptr[j]):(Int(plan.a_colptr[j + 1]) - 1)
            x[_slot(plan.a_row[e], c)] += nzval[e]
        end
    end
    return
end

# Row slots, first value slot and value stride of L(:, k), without row `k + 1` when `k` is the
# first column of a pair.
@inline function _l_column(plan::LeanLUPlan, k::Int)
    @inbounds begin
        kind = plan.lkind[k]
        if kind == 0x02
            j = k - 1
            return Int(plan.lptr[j]), Int(plan.lptr[k]) - 1, Int(plan.lvp[j]) + 2, 2
        elseif kind == 0x01
            return Int(plan.lptr[k]), Int(plan.lptr[k + 1]) - 1, Int(plan.lvp[k]) + 1, 2
        end
        return Int(plan.lptr[k]), Int(plan.lptr[k + 1]) - 1, Int(plan.lvp[k]), 1
    end
end

# Moves the pivot of column `k` from lane `c` of `x` into `vals`, with its reciprocal, and
# returns both.
@inline function _finish_pivot!(vals::LeanLUValues, x, k::Int, c::Int)
    @inbounds begin
        piv = x[_slot(k, c)]
        inv = 1.0 / piv
        x[_slot(k, c)] = 0.0
        vals.d[k] = piv
        vals.inv_d[k] = inv
    end
    return piv, inv
end

# Moves L(:, k) from lane `c` of `x` into `l`, scaled by `inv`, and zeroes it there. Returns
# true when every |L| is at most `PIVOT_DOMINANCE_LIMIT`. The largest |x| times |inv| is the
# largest |x * inv|, because rounding keeps the order.
@inline function _finish_column!(l, x, plan::LeanLUPlan, k::Int, inv, c::Int)
    lrow = plan.lrow
    top = 0.0
    @inbounds begin
        if plan.lkind[k] == 0x01
            i = _slot(k + 1, c)
            top = abs(x[i])
            l[plan.lvp[k]] = x[i] * inv
            x[i] = 0.0
        end
        lo, hi, v, stride = _l_column(plan, k)
        for t in lo:hi
            i = _slot(lrow[t], c)
            top = max(top, abs(x[i]))
            l[v] = x[i] * inv
            x[i] = 0.0
            v += stride
        end
    end
    return top * abs(inv) <= PIVOT_DOMINANCE_LIMIT
end

# Finishes the L pair `k`, `k + 1` in the lanes `o`, `o + 1` in one pass, with
# `uk` = U(k, k + 1) and `inv0` = 1 / U(k, k). Returns the pivot of column `k + 1`, its
# reciprocal, and true when
# every |L| is at most `PIVOT_DOMINANCE_LIMIT`.
@inline function _finish_pair!(
    vals::LeanLUValues, x, plan::LeanLUPlan, k::Int, uk, inv0, o::Int,
)
    l = vals.l
    lrow = plan.lrow
    @inbounds begin
        v = Int(plan.lvp[k])
        i0 = _slot(k + 1, o)
        top0 = abs(x[i0])
        l10 = x[i0] * inv0
        x[i0] = 0.0
        l[v] = l10
        v += 1
        x[i0 + 1] = muladd(-uk, l10, x[i0 + 1])
        piv, inv1 = _finish_pivot!(vals, x, k + 1, o + 1)
        top1 = 0.0
        for t in Int(plan.lptr[k]):(Int(plan.lptr[k + 1]) - 1)
            i = _slot(lrow[t], o + 1)
            l0 = x[i - 1] * inv0
            top0 = max(top0, abs(x[i - 1]))
            r = muladd(-uk, l0, x[i])
            top1 = max(top1, abs(r))
            l[v] = l0
            l[v + 1] = r * inv1
            x[i - 1] = 0.0
            x[i] = 0.0
            v += 2
        end
    end
    good =
        (top0 * abs(inv0) <= PIVOT_DOMINANCE_LIMIT) &
        (top1 * abs(inv1) <= PIVOT_DOMINANCE_LIMIT)
    return piv, inv1, good
end

# The W target columns from the lane `o` minus the finished columns `urow[rows]` times
# their U entries.
@inline function _apply_columns!(
    ::Val{W}, x, plan::LeanLUPlan, l, rows::UnitRange{Int}, o::Int,
) where {W}
    urow = plan.urow
    t = first(rows)
    te = last(rows)
    @inbounds while t <= te
        t = _apply_group!(Val(W), x, plan, l, urow, nothing, 0x00, t, te, o)
    end
    return
end

@inline _same(::Nothing, t::Int, f::UInt8) = true
@inline _same(flags::Vector{UInt8}, t::Int, f::UInt8) = @inbounds flags[t] == f

# Applies the group of source columns at `src[t]` (a quad, a pair or a column) to the target
# columns. `W` is 1 or 2 for the lanes `o` to `o + W - 1`, or 4 for the four lanes of a
# block.
# Returns the index after the group.
# When `flags` is given, the group has only entries with the flag `f` in `flags`.
@inline function _apply_group!(
    ::Val{W}, x, plan::LeanLUPlan, l, src, flags, f::UInt8, t::Int, te::Int, o::Int,
) where {W}
    lkind = plan.lkind
    lptr = plan.lptr
    lvp = plan.lvp
    lrow = plan.lrow
    @inbounds begin
        j = Int(src[t])
        s0 = _targets(Val(W), x, j, o)
        if lkind[j] == 0x01 && t < te && src[t + 1] == j + 1 && _same(flags, t + 1, f)
            v = Int(lvp[j])
            s1 = _eliminate!(Val(W), x, j + 1, o, ((s0..., l[v]),))
            if _is_quad(plan, flags, f, src, t, te, j)
                w = Int(lvp[j + 2])
                s2 = _eliminate!(
                    Val(W), x, j + 2, o, ((s0..., l[v + 1]), (s1..., l[v + 2])),
                )
                s3 = _eliminate!(
                    Val(W), x, j + 3, o,
                    ((s0..., l[v + 3]), (s1..., l[v + 4]), (s2..., l[w])),
                )
                _quad_update!(
                    Val(W), x, lrow, l, (s0, s1, s2, s3), o,
                    Int(lptr[j + 2]), Int(lptr[j + 3]) - 1, v + 5, w + 1,
                )
                return t + 4
            end
            _pair_update!(
                Val(W), x, lrow, l, s0, s1, o, Int(lptr[j]), Int(lptr[j + 1]) - 1, v + 1,
            )
            return t + 2
        end
        if lkind[j] == 0x01
            _eliminate!(Val(W), x, j + 1, o, ((s0..., l[lvp[j]]),))
        end
        _single_update!(Val(W), x, lrow, l, s0, o, _l_column(plan, j)...)
        return t + 1
    end
end

# True when the pair at `src[t]` starts two nested L pairs that are all in the group.
@inline function _is_quad(plan::LeanLUPlan, flags, f::UInt8, src, t::Int, te::Int, j::Int)
    @inbounds return plan.lquad[j] && t + 2 < te && src[t + 3] == j + 3 &&
                     _same(flags, t + 2, f) && _same(flags, t + 3, f)
end

# The sources before the first pair of a block, for both pairs. `block_row` holds the union of
# their rows in ascending order, with the flag 1 for the first pair, 2 for the second pair, or
# 3 for both.
@inline function _apply_block!(x, plan::LeanLUPlan, l, t::Int, te::Int)
    block_row = plan.block_row
    block_flag = plan.block_flag
    @inbounds while t <= te
        f = block_flag[t]
        if f == 0x01
            t = _apply_group!(Val(2), x, plan, l, block_row, block_flag, f, t, te, 0)
        elseif f == 0x02
            t = _apply_group!(Val(2), x, plan, l, block_row, block_flag, f, t, te, 2)
        else
            t = _apply_group!(Val(4), x, plan, l, block_row, block_flag, f, t, te, 0)
        end
    end
    return
end

@inline function _targets(::Val{W}, x, r::Int, o::Int) where {W}
    i = _slot(r, o)
    @inbounds a = x[i]
    if W == 2
        @inbounds return a, x[i + 1]
    end
    return a, 0.0
end

# The four lanes of row `r`.
@inline function _targets(::Val{4}, x, r::Int, o::Int)
    i = _slot(r, o)
    @inbounds return x[i], x[i + 1], x[i + 2], x[i + 3]
end

# Row `r` of the W target columns from the lane `o` minus the sum of `(a, b) * l` over
# `terms`, stored and returned.
@inline function _eliminate!(::Val{W}, x, r::Int, o::Int, terms::Tuple) where {W}
    a, b = _targets(Val(W), x, r, o)
    for (a0, b0, l0) in terms
        a = muladd(-a0, l0, a)
        b = muladd(-b0, l0, b)
    end
    i = _slot(r, o)
    @inbounds x[i] = a
    if W == 2
        @inbounds x[i + 1] = b
    end
    return a, b
end

# The same for the four lanes: `terms` hold `(a, b, c, d) * l`.
@inline function _eliminate!(::Val{4}, x, r::Int, o::Int, terms::Tuple)
    a, b, c, d = _targets(Val(4), x, r, o)
    for (a0, b0, c0, d0, l0) in terms
        a = muladd(-a0, l0, a)
        b = muladd(-b0, l0, b)
        c = muladd(-c0, l0, c)
        d = muladd(-d0, l0, d)
    end
    i = _slot(r, o)
    @inbounds begin
        x[i] = a
        x[i + 1] = b
        x[i + 2] = c
        x[i + 3] = d
    end
    return a, b, c, d
end

# The W target columns minus one column of L.
@inline function _single_update!(
    ::Val{W}, x, lrow, l, a0, b0, o::Int, lo::Int, hi::Int, v::Int, stride::Int,
) where {W}
    (iszero(a0) && iszero(b0)) && return
    @inbounds for t in lo:hi
        i = _slot(lrow[t], o)
        l0 = l[v]
        x[i] = muladd(-a0, l0, x[i])
        if W == 2
            x[i + 1] = muladd(-b0, l0, x[i + 1])
        end
        v += stride
    end
    return
end

# The W target columns minus one pair of L.
@inline function _pair_update!(
    ::Val{W}, x, lrow, l, a0, b0, a1, b1, o::Int, lo::Int, hi::Int, v::Int,
) where {W}
    @inbounds for t in lo:hi
        i = _slot(lrow[t], o)
        l0 = l[v]
        l1 = l[v + 1]
        x[i] = muladd(-a1, l1, muladd(-a0, l0, x[i]))
        if W == 2
            x[i + 1] = muladd(-b1, l1, muladd(-b0, l0, x[i + 1]))
        end
        v += 2
    end
    return
end

# The W target columns minus two nested pairs of L, with values from slots `v` and `w`.
@inline function _quad_update!(
    ::Val{W}, x, lrow, l, a::NTuple{4, Float64}, b::NTuple{4, Float64}, o::Int,
    lo::Int, hi::Int, v::Int, w::Int,
) where {W}
    @inbounds for t in lo:hi
        i = _slot(lrow[t], o)
        l0 = l[v]
        l1 = l[v + 1]
        l2 = l[w]
        l3 = l[w + 1]
        x[i] = muladd(
            -a[4], l3, muladd(-a[3], l2, muladd(-a[2], l1, muladd(-a[1], l0, x[i]))))
        if W == 2
            x[i + 1] = muladd(
                -b[4], l3,
                muladd(-b[3], l2, muladd(-b[2], l1, muladd(-b[1], l0, x[i + 1]))),
            )
        end
        v += 2
        w += 2
    end
    return
end

# The update kernels take the target values of each source column as a tuple: two lanes for
# `W` of 1 or 2, and four lanes for a block.
@inline function _single_update!(
    ::Val{W}, x, lrow, l, s::Tuple{Float64, Float64}, o::Int,
    lo::Int, hi::Int, v::Int, stride::Int,
) where {W}
    return _single_update!(Val(W), x, lrow, l, s[1], s[2], o, lo, hi, v, stride)
end

@inline function _single_update!(
    ::Val{4}, x, lrow, l, s::NTuple{4, Float64}, o::Int,
    lo::Int, hi::Int, v::Int, stride::Int,
)
    return _joint_single_update!(x, lrow, l, s, lo, hi, v, stride)
end

@inline function _pair_update!(
    ::Val{W}, x, lrow, l, s0::Tuple{Float64, Float64}, s1::Tuple{Float64, Float64},
    o::Int, lo::Int, hi::Int, v::Int,
) where {W}
    return _pair_update!(Val(W), x, lrow, l, s0[1], s0[2], s1[1], s1[2], o, lo, hi, v)
end

@inline function _pair_update!(
    ::Val{4}, x, lrow, l, s0::NTuple{4, Float64}, s1::NTuple{4, Float64},
    o::Int, lo::Int, hi::Int, v::Int,
)
    return _joint_pair_update!(x, lrow, l, s0, s1, lo, hi, v)
end

@inline function _quad_update!(
    ::Val{W}, x, lrow, l, s::NTuple{4, Tuple{Float64, Float64}}, o::Int,
    lo::Int, hi::Int, v::Int, w::Int,
) where {W}
    return _quad_update!(
        Val(W), x, lrow, l, map(first, s), map(t -> t[2], s), o, lo, hi, v, w,
    )
end

@inline function _quad_update!(
    ::Val{4}, x, lrow, l, s::NTuple{4, NTuple{4, Float64}}, o::Int,
    lo::Int, hi::Int, v::Int, w::Int,
)
    return _joint_quad_update!(
        x, lrow, l, map(t -> t[1], s), map(t -> t[2], s), map(t -> t[3], s),
        map(t -> t[4], s), lo, hi, v, w,
    )
end

# The four columns of a block minus one column of L.
@inline function _joint_single_update!(
    x, lrow, l, a::NTuple{4, Float64}, lo::Int, hi::Int, v::Int, stride::Int,
)
    @inbounds for t in lo:hi
        i = _slot(lrow[t], 0)
        l0 = l[v]
        x[i] = muladd(-a[1], l0, x[i])
        x[i + 1] = muladd(-a[2], l0, x[i + 1])
        x[i + 2] = muladd(-a[3], l0, x[i + 2])
        x[i + 3] = muladd(-a[4], l0, x[i + 3])
        v += stride
    end
    return
end

# The four columns of a block minus one pair of L.
@inline function _joint_pair_update!(
    x, lrow, l, a::NTuple{4, Float64}, b::NTuple{4, Float64}, lo::Int, hi::Int, v::Int,
)
    @inbounds for t in lo:hi
        i = _slot(lrow[t], 0)
        l0 = l[v]
        l1 = l[v + 1]
        x[i] = muladd(-b[1], l1, muladd(-a[1], l0, x[i]))
        x[i + 1] = muladd(-b[2], l1, muladd(-a[2], l0, x[i + 1]))
        x[i + 2] = muladd(-b[3], l1, muladd(-a[3], l0, x[i + 2]))
        x[i + 3] = muladd(-b[4], l1, muladd(-a[4], l0, x[i + 3]))
        v += 2
    end
    return
end

# The four columns of a block minus two nested pairs of L, with values from slots `v` and
# `w`. `a`, `b`, `c`, `d` hold the four sources for the four columns.
@inline function _joint_quad_update!(
    x, lrow, l, a::NTuple{4, Float64}, b::NTuple{4, Float64}, c::NTuple{4, Float64},
    d::NTuple{4, Float64}, lo::Int, hi::Int, v::Int, w::Int,
)
    @inbounds for t in lo:hi
        i = _slot(lrow[t], 0)
        l0 = l[v]
        l1 = l[v + 1]
        l2 = l[w]
        l3 = l[w + 1]
        x[i] = muladd(
            -a[4], l3, muladd(-a[3], l2, muladd(-a[2], l1, muladd(-a[1], l0, x[i]))))
        x[i + 1] = muladd(
            -b[4], l3, muladd(-b[3], l2, muladd(-b[2], l1, muladd(-b[1], l0, x[i + 1]))))
        x[i + 2] = muladd(
            -c[4], l3, muladd(-c[3], l2, muladd(-c[2], l1, muladd(-c[1], l0, x[i + 2]))))
        x[i + 3] = muladd(
            -d[4], l3, muladd(-d[3], l2, muladd(-d[2], l1, muladd(-d[1], l0, x[i + 3]))))
        v += 2
        w += 2
    end
    return
end

"""
    lean_solve!(b, plan::LeanLUPlan, vals::LeanLUValues) -> b

Solve `A x = b` in place with the factors of the last accepted `lean_refactor!`.
Allocation-free.
"""
function lean_solve!(b::AbstractVector{Float64}, plan::LeanLUPlan, vals::LeanLUValues)
    n = Int(plan.n)
    length(b) == n || throw(DimensionMismatch("length(b) = $(length(b)), n = $n"))
    _check_values(vals, plan)
    y = vals.y
    p = plan.p
    @inbounds for k in 1:n
        y[k] = b[p[k]]
    end
    _lean_forward!(y, plan, vals.l)
    _lean_backward!(b, y, plan, vals.u, vals.inv_d)
    return b
end

"""
    lean_tsolve!(b, plan::LeanLUPlan, vals::LeanLUValues) -> b

Solve `Aᵀ x = b` in place with the factors of the last accepted `lean_refactor!`: first
with `Uᵀ`, then with `Lᵀ`. Allocation-free.
"""
function lean_tsolve!(b::AbstractVector{Float64}, plan::LeanLUPlan, vals::LeanLUValues)
    n = Int(plan.n)
    length(b) == n || throw(DimensionMismatch("length(b) = $(length(b)), n = $n"))
    _check_values(vals, plan)
    y = vals.y
    p = plan.p
    q = plan.q
    @inbounds for k in 1:n
        y[k] = b[q[k]]
    end
    _lean_forward_transposed!(y, plan, vals.u, vals.inv_d)
    _lean_backward_transposed!(y, plan, vals.l)
    @inbounds for k in 1:n
        b[p[k]] = y[k]
    end
    return b
end

function _lean_forward_transposed!(
    y::Vector{Float64}, plan::LeanLUPlan, u::Vector{Float64}, inv_d::Vector{Float64},
)
    kind = plan.ukind
    ptr = plan.uptr
    vp = plan.uvp
    row = plan.urow
    n = Int(plan.n)
    k = 1
    @inbounds while k <= n
        rows = Int(ptr[k]):(Int(ptr[k + 1]) - 1)
        v = Int(vp[k])
        if kind[k] == 0x01
            uk = u[v]
            v += 1
            s0 = 0.0
            s1 = 0.0
            for t in rows
                z = y[row[t]]
                s1 = muladd(u[v], z, s1)
                s0 = muladd(u[v + 1], z, s0)
                v += 2
            end
            y0 = (y[k] - s0) * inv_d[k]
            y[k] = y0
            y[k + 1] = (y[k + 1] - muladd(uk, y0, s1)) * inv_d[k + 1]
            k += 2
        else
            s = 0.0
            for t in rows
                s = muladd(u[v], y[row[t]], s)
                v += 1
            end
            y[k] = (y[k] - s) * inv_d[k]
            k += 1
        end
    end
    return
end

function _lean_backward_transposed!(
    y::Vector{Float64}, plan::LeanLUPlan, l::Vector{Float64},
)
    kind = plan.lkind
    ptr = plan.lptr
    vp = plan.lvp
    row = plan.lrow
    k = Int(plan.n)
    @inbounds while k >= 1
        if kind[k] == 0x02
            j = k - 1
            v = Int(vp[j])
            lk = l[v]
            v += 1
            s0 = 0.0
            s1 = 0.0
            for t in Int(ptr[j]):(Int(ptr[k]) - 1)
                w = y[row[t]]
                s0 = muladd(l[v], w, s0)
                s1 = muladd(l[v + 1], w, s1)
                v += 2
            end
            y1 = y[k] - s1
            y[k] = y1
            y[j] -= muladd(lk, y1, s0)
            k -= 2
        else
            v = Int(vp[k])
            s = 0.0
            for t in Int(ptr[k]):(Int(ptr[k + 1]) - 1)
                s = muladd(l[v], y[row[t]], s)
                v += 1
            end
            y[k] -= s
            k -= 1
        end
    end
    return
end

function _lean_forward!(y::Vector{Float64}, plan::LeanLUPlan, l::Vector{Float64})
    kind = plan.lkind
    ptr = plan.lptr
    vp = plan.lvp
    row = plan.lrow
    lquad = plan.lquad
    n = Int(plan.n)
    k = 1
    @inbounds while k <= n
        rows = Int(ptr[k]):(Int(ptr[k + 1]) - 1)
        v = Int(vp[k])
        y0 = y[k]
        if kind[k] == 0x01
            y1 = muladd(-l[v], y0, y[k + 1])
            y[k + 1] = y1
            if lquad[k]
                w = Int(vp[k + 2])
                y2 = muladd(-l[v + 2], y1, muladd(-l[v + 1], y0, y[k + 2]))
                y[k + 2] = y2
                y3 = muladd(
                    -l[w], y2, muladd(-l[v + 4], y1, muladd(-l[v + 3], y0, y[k + 3])),
                )
                y[k + 3] = y3
                if !(iszero(y0) && iszero(y1) && iszero(y2) && iszero(y3))
                    _subtract_quad!(
                        y, row, l, (y0, y1, y2, y3), Int(ptr[k + 2]):(Int(ptr[k + 3]) - 1),
                        v + 5, w + 1,
                    )
                end
                k += 4
            else
                if !(iszero(y0) && iszero(y1))
                    _subtract_pair!(y, row, l, y0, y1, rows, v + 1)
                end
                k += 2
            end
        else
            iszero(y0) || _subtract_column!(y, row, l, y0, rows, v)
            k += 1
        end
    end
    return
end

# Solves `U x = y` in place and stores each unknown `x[k]` in `b[q[k]]` when it is final.
function _lean_backward!(
    b::AbstractVector{Float64}, y::Vector{Float64}, plan::LeanLUPlan, u::Vector{Float64},
    inv_d::Vector{Float64},
)
    q = plan.q
    kind = plan.ukind
    ptr = plan.uptr
    vp = plan.uvp
    row = plan.urow
    uquad = plan.uquad
    k = Int(plan.n)
    @inbounds while k >= 1
        y1 = y[k] * inv_d[k]
        b[q[k]] = y1
        if kind[k] == 0x02 && k > 3 && uquad[k - 3]
            # The pair `k - 1`, `k` has the rows of the pair `k - 3`, `k - 2` plus those.
            i = k - 3
            v = Int(vp[k - 1])
            y2 = muladd(-u[v], y1, y[k - 1]) * inv_d[k - 1]
            b[q[k - 1]] = y2
            lo = Int(ptr[i])
            hi = Int(ptr[i + 1]) - 1
            o = v + 1 + 2 * (hi - lo + 1)
            w = Int(vp[i])
            x1 = muladd(-u[o + 3], y2, muladd(-u[o + 2], y1, y[i + 1])) * inv_d[i + 1]
            x0 =
                muladd(
                    -u[w], x1, muladd(-u[o + 1], y2, muladd(-u[o], y1, y[i])),
                ) * inv_d[i]
            b[q[i + 1]] = x1
            b[q[i]] = x0
            if !(iszero(y1) && iszero(y2) && iszero(x1) && iszero(x0))
                _subtract_quad!(y, row, u, (y1, y2, x1, x0), lo:hi, v + 1, w + 1)
            end
            k -= 4
        elseif kind[k] == 0x02
            j = k - 1
            v = Int(vp[j])
            y0 = muladd(-u[v], y1, y[j]) * inv_d[j]
            b[q[j]] = y0
            if !(iszero(y1) && iszero(y0))
                _subtract_pair!(y, row, u, y1, y0, Int(ptr[j]):(Int(ptr[k]) - 1), v + 1)
            end
            k -= 2
        else
            if !iszero(y1)
                rows = Int(ptr[k]):(Int(ptr[k + 1]) - 1)
                _subtract_column!(y, row, u, y1, rows, Int(vp[k]))
            end
            k -= 1
        end
    end
    return
end

@inline function _subtract_column!(y, row, val, a, rows::UnitRange{Int}, v::Int)
    @inbounds for t in rows
        y[row[t]] = muladd(-val[v], a, y[row[t]])
        v += 1
    end
    return
end

@inline function _subtract_pair!(y, row, val, a, b, rows::UnitRange{Int}, v::Int)
    @inbounds for t in rows
        r = row[t]
        y[r] = muladd(-val[v + 1], b, muladd(-val[v], a, y[r]))
        v += 2
    end
    return
end

# `y` minus two nested pairs of L or U, with values from slots `v` and `w`.
@inline function _subtract_quad!(
    y, row, val, a::NTuple{4, Float64}, rows::UnitRange{Int}, v::Int, w::Int,
)
    @inbounds for t in rows
        r = row[t]
        y[r] = muladd(
            -a[4], val[w + 1],
            muladd(-a[3], val[w], muladd(-a[2], val[v + 1], muladd(-a[1], val[v], y[r]))),
        )
        v += 2
        w += 2
    end
    return
end

# Solves of a block of columns. `Y` interleaves the columns by row: `Y[W * (k - 1) + c]` is
# the value of unknown `k` in column `c` of the block, so one value of L or U updates the
# `W` columns in one vector operation.
const LEAN_BLOCK_WIDTH = 8
const LEAN_HALF_BLOCK_WIDTH = 4

@inline _load(Y::Vector{Float64}, k::Int, ::Val{W}) where {W} =
    ntuple(c -> (@inbounds Y[W * (k - 1) + c]), Val(W))

@inline function _store!(Y::Vector{Float64}, k::Int, a::NTuple{W, Float64}) where {W}
    @inbounds for c in 1:W
        Y[W * (k - 1) + c] = a[c]
    end
    return
end

@inline _all_zero(a::NTuple{W, Float64}) where {W} = all(iszero, a)

@inline _eliminate(v, a::NTuple{W, Float64}, y::NTuple{W, Float64}) where {W} =
    ntuple(c -> muladd(v, a[c], y[c]), Val(W))

@inline _scale(a::NTuple{W, Float64}, s) where {W} = ntuple(c -> a[c] * s, Val(W))

@inline function _unpack!(B, r::Int, j::Int, a::NTuple{W, Float64}) where {W}
    @inbounds for c in 1:W
        B[r, j + c - 1] = a[c]
    end
    return
end

@inline function _block_subtract_column!(
    Y, row, val, a::NTuple{W, Float64}, rows::UnitRange{Int}, v::Int,
) where {W}
    @inbounds for t in rows
        o = W * (Int(row[t]) - 1)
        s = -val[v]
        for c in 1:W
            Y[o + c] = muladd(s, a[c], Y[o + c])
        end
        v += 1
    end
    return
end

@inline function _block_subtract_pair!(
    Y, row, val, a::NTuple{W, Float64}, b::NTuple{W, Float64}, rows::UnitRange{Int}, v::Int,
) where {W}
    @inbounds for t in rows
        o = W * (Int(row[t]) - 1)
        s = -val[v]
        z = -val[v + 1]
        for c in 1:W
            Y[o + c] = muladd(z, b[c], muladd(s, a[c], Y[o + c]))
        end
        v += 2
    end
    return
end

function _lean_forward_block!(
    ::Val{W}, Y::Vector{Float64}, plan::LeanLUPlan, l::Vector{Float64},
) where {W}
    V = Val(W)
    kind = plan.lkind
    ptr = plan.lptr
    vp = plan.lvp
    row = plan.lrow
    n = Int(plan.n)
    k = 1
    @inbounds while k <= n
        rows = Int(ptr[k]):(Int(ptr[k + 1]) - 1)
        v = Int(vp[k])
        a0 = _load(Y, k, V)
        if kind[k] == 0x01
            a1 = _eliminate(-l[v], a0, _load(Y, k + 1, V))
            _store!(Y, k + 1, a1)
            if !(_all_zero(a0) && _all_zero(a1))
                _block_subtract_pair!(Y, row, l, a0, a1, rows, v + 1)
            end
            k += 2
        else
            _all_zero(a0) || _block_subtract_column!(Y, row, l, a0, rows, v)
            k += 1
        end
    end
    return
end

# Solves `U X = Y` in place and stores each unknown row in `B[q[k], j:j + W - 1]`.
function _lean_backward_block!(
    ::Val{W}, B, j::Int, Y::Vector{Float64}, plan::LeanLUPlan, u::Vector{Float64},
    inv_d::Vector{Float64},
) where {W}
    V = Val(W)
    q = plan.q
    kind = plan.ukind
    ptr = plan.uptr
    vp = plan.uvp
    row = plan.urow
    k = Int(plan.n)
    @inbounds while k >= 1
        a1 = _scale(_load(Y, k, V), inv_d[k])
        _unpack!(B, Int(q[k]), j, a1)
        if kind[k] == 0x02
            i = k - 1
            v = Int(vp[i])
            a0 = _scale(_eliminate(-u[v], a1, _load(Y, i, V)), inv_d[i])
            _unpack!(B, Int(q[i]), j, a0)
            if !(_all_zero(a1) && _all_zero(a0))
                rows = Int(ptr[i]):(Int(ptr[k]) - 1)
                _block_subtract_pair!(Y, row, u, a1, a0, rows, v + 1)
            end
            k -= 2
        else
            if !_all_zero(a1)
                _block_subtract_column!(
                    Y, row, u, a1, Int(ptr[k]):(Int(ptr[k + 1]) - 1), Int(vp[k]),
                )
            end
            k -= 1
        end
    end
    return
end

# Packs the columns `j:j + W - 1` of `B` as `Y[:, p]`, solves them, and unpacks them.
function _lean_solve_block!(
    ::Val{W}, B::AbstractMatrix{Float64}, j::Int, plan::LeanLUPlan, vals::LeanLUValues,
) where {W}
    Y = vals.block
    p = plan.p
    @inbounds for k in 1:Int(plan.n)
        r = p[k]
        for c in 1:W
            Y[W * (k - 1) + c] = B[r, j + c - 1]
        end
    end
    _lean_forward_block!(Val(W), Y, plan, vals.l)
    _lean_backward_block!(Val(W), B, j, Y, plan, vals.u, vals.inv_d)
    return
end

"""
    lean_solve!(B::AbstractMatrix, plan::LeanLUPlan, vals::LeanLUValues) -> B

Solve `A X = B` in place for each column of `B`. Blocks of `LEAN_BLOCK_WIDTH` columns share
each pass over the factors. Then one block of `LEAN_HALF_BLOCK_WIDTH` columns, then single
columns. The first call allocates the scratch of `vals`; later calls allocate nothing.
"""
function lean_solve!(B::AbstractMatrix{Float64}, plan::LeanLUPlan, vals::LeanLUValues)
    n = Int(plan.n)
    size(B, 1) == n || throw(DimensionMismatch("size(B, 1) = $(size(B, 1)), n = $n"))
    _check_values(vals, plan)
    m = size(B, 2)
    j = 1
    if m >= LEAN_HALF_BLOCK_WIDTH
        wanted = LEAN_BLOCK_WIDTH * n
        length(vals.block) < wanted && resize!(vals.block, wanted)
        while j + LEAN_BLOCK_WIDTH - 1 <= m
            _lean_solve_block!(Val(LEAN_BLOCK_WIDTH), B, j, plan, vals)
            j += LEAN_BLOCK_WIDTH
        end
        if j + LEAN_HALF_BLOCK_WIDTH - 1 <= m
            _lean_solve_block!(Val(LEAN_HALF_BLOCK_WIDTH), B, j, plan, vals)
            j += LEAN_HALF_BLOCK_WIDTH
        end
    end
    while j <= m
        lean_solve!(view(B, :, j), plan, vals)
        j += 1
    end
    return B
end

# Placeholders for caches without a static order; never written.
const _NO_LEAN_PLAN = LeanLUPlan()
const _NO_LEAN_VALUES = LeanLUValues(_NO_LEAN_PLAN)
