# Static-pivot sparse LU refactorization on a pivot order frozen from one KLU factor.
#
# `klu_refactor` re-runs the left-looking Gilbert-Peierls column algorithm on a fixed
# pivot order but pays for KLU's generality on every call: packed storage interleaving
# indices and values, per-call row scaling and permutation of A, and the BTF block loop.
# The lean kernel runs the same algorithm on flat Int32 CSC storage with a precomputed
# A -> LU scatter. A matrix with two unknowns for each node orders the two columns of a node
# next to each other with the same L pattern, so the kernel factors such columns two at a time
# and applies each pair of earlier columns in one pass: each L value and row index is read once
# for up to four updates. Two nested pairs are applied in one pass too. L and U are stored
# apart, with the values of a pair interleaved, so the refactor and each solve pass read only
# the values that they use. KLU still does everything that needs pivoting: the analysis, the
# one factor that defines the plan, and every fallback when a lean refactor is rejected.
# The plan holds no C handles and is never written after it is built, so one plan can be
# shared by any number of tasks, each owning its own `LeanLUValues`.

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
    # Pivot row of each stored entry of A, in A's storage order.
    a_row::Vector{Int32}
    a_colptr::Vector{Int32}
    a_rowval::Vector{Int32}
end

# The same plan with the column order `q`.
_with_column_order(plan::LeanLUPlan, q::Vector{Int32}) = LeanLUPlan(
    plan.n, plan.rcond0, plan.errors0, plan.p, q, plan.lkind, plan.lptr, plan.lvp,
    plan.lrow,
    plan.lquad,
    plan.ukind, plan.uptr, plan.uvp, plan.urow, plan.a_row, plan.a_colptr, plan.a_rowval,
)

LeanLUPlan() = LeanLUPlan(
    Int32(0), 0.0, (0.0, 0.0), Int32[], Int32[], UInt8[], Int32[1], Int32[1], Int32[],
    Bool[],
    UInt8[],
    Int32[1], Int32[1], Int32[], Int32[], Int32[1], Int32[],
)

"""
Per-task numeric state for a `LeanLUPlan`: the off-diagonal values of L (unit diagonal not
stored) and U, the pivots, a length-`2n` work vector that interleaves the
two columns of a pair, and a length-`n` scratch vector. The work vector is all-zero between
calls.
"""
struct LeanLUValues
    l::Vector{Float64}
    u::Vector{Float64}
    d::Vector{Float64}
    work::Vector{Float64}
    y::Vector{Float64}
end

function LeanLUValues(plan::LeanLUPlan)
    n = Int(plan.n)
    return LeanLUValues(
        zeros(plan.lvp[end] - 1), zeros(plan.uvp[end] - 1), zeros(n),
        zeros(2n), zeros(n),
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

"""
    _amd_column_order(A::SparseMatrixCSC) -> Vector{Int32}

The fill-reducing AMD order of the pattern of `A + A'`: the order that KLU uses with BTF off.
"""
function _amd_column_order(A::SparseMatrixCSC)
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
    return order .+ Int32(1)
end

"""
    _build_lean_plan(A::SparseMatrixCSC{Float64}, last_columns = Int[]) -> LeanLUPlan

Factor `A` once with KLU (BTF off, partial pivoting that prefers the diagonal), freeze the
resulting pivot order and L/U pattern, and free the KLU handles. Throws
`SingularException` if `A` is singular.

The columns in `last_columns` are eliminated last, in that order. The others come first, in
the order of [`_amd_column_order`](@ref). The order decides the fill, and the columns that form
pairs. A column whose diagonal is zero for some values must come after the columns that
fill its diagonal. The row of such a column must be zero off its diagonal in `A`. If not,
KLU can use the row as the pivot of another column, and the plan then rejects other values.
"""
function _build_lean_plan(
    A::SparseMatrixCSC{Float64, <:Integer},
    last_columns::AbstractVector{<:Integer} = Int[],
)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    is_last = _check_last_columns(n, last_columns)
    order = filter!(c -> !is_last[c], _amd_column_order(A))
    append!(order, last_columns)
    n32 = _int32_or_error(n, "n")
    _int32_or_error(SparseArrays.nnz(A), "nnz(A)")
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
    make_plan(rcond0, errors0) = LeanLUPlan(
        n, rcond0, errors0, Vector{Int32}(p) .+ Int32(1), Vector{Int32}(q) .+ Int32(1),
        lkind, lptr, lvp, lrow, lquad, ukind, uptr, uvp, urow, a_row, a_colptr, a_rowval,
    )
    draft = make_plan(0.0, (0.0, 0.0))
    vals = LeanLUValues(draft)
    rcond0 = lean_refactor!(vals, draft, ax)
    iszero(rcond0) && throw(LinearAlgebra.SingularException(0))
    A = SparseMatrixCSC(Int(n), Int(n), a_colptr, a_rowval, ax)
    return make_plan(rcond0, _static_errors!(ProbeBuffers{Float64}(Int(n)), vals, draft, A))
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
# both. The pivots of a power flow Jacobian with 20000 unknowns reach 5e3. In tests, a limit of 1e5
# or less let none of 1187 bad factorizations pass, and a limit of 1e6 let one pass.
const PIVOT_DOMINANCE_LIMIT = 1e5

# True when a static factorization needs no probe solve.
function _pivots_dominate(vals::LeanLUValues, plan::LeanLUPlan)
    good = true
    l = vals.l
    @inbounds @simd for t in eachindex(l)
        good &= abs(l[t]) <= PIVOT_DOMINANCE_LIMIT
    end
    good || return false
    u = vals.u
    d = vals.d
    urow = plan.urow
    k = 1
    @inbounds while k <= plan.n
        v = Int(plan.uvp[k])
        rows = Int(plan.uptr[k]):(Int(plan.uptr[k + 1]) - 1)
        if plan.ukind[k] == 0x00
            for t in rows
                good &= abs(u[v]) <= PIVOT_DOMINANCE_LIMIT * abs(d[urow[t]])
                v += 1
            end
            k += 1
        else
            # A pair stores U(k, k + 1), then U(r, k + 1), U(r, k) for each row `r`.
            good &= abs(u[v]) <= PIVOT_DOMINANCE_LIMIT * abs(d[k])
            v += 1
            for t in rows
                limit = PIVOT_DOMINANCE_LIMIT * abs(d[urow[t]])
                good &= (abs(u[v]) <= limit) & (abs(u[v + 1]) <= limit)
                v += 2
            end
            k += 2
        end
    end
    return good
end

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

"""
    lean_refactor!(vals::LeanLUValues, plan::LeanLUPlan, nzval) -> Float64

Numeric LU of the matrix with `plan`'s pattern and values `nzval` (in the matrix's CSC
storage order) on the plan's frozen pivot order, into `vals`. Returns
min|pivot| / max|pivot|, or `0.0` when any pivot is zero or non-finite; in that case
`vals` must not be used for a solve. Allocation-free.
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
    # x[2r - 1] holds row r of column k, x[2r] row r of column k + 1.
    x = vals.work
    l = vals.l
    u = vals.u
    ukind = plan.ukind
    uptr = plan.uptr
    uvp = plan.uvp
    urow = plan.urow
    n = Int(plan.n)
    pmin = Inf
    pmax = 0.0
    bad = false
    k = 1
    @inbounds while k <= n
        rows = Int(uptr[k]):(Int(uptr[k + 1]) - 1)
        v = Int(uvp[k])
        _scatter_column!(x, plan, nzval, k, 1)
        if ukind[k] == 0x00
            _apply_columns!(Val(1), x, plan, l, rows)
            for t in rows
                i = 2 * Int(urow[t]) - 1
                u[v] = x[i]
                x[i] = 0.0
                v += 1
            end
            piv = _finish_pivot!(vals, x, k, 1)
            _finish_column!(l, x, plan, k, 1.0 / piv, 1)
            bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
            k += 1
            continue
        end
        # Column k + 1 has the dependencies of column k, then depends on column k itself.
        _scatter_column!(x, plan, nzval, k + 1, 0)
        _apply_columns!(Val(2), x, plan, l, rows)
        uk = x[2k]
        x[2k] = 0.0
        u[v] = uk
        v += 1
        for t in rows
            i = 2 * Int(urow[t])
            u[v] = x[i]
            u[v + 1] = x[i - 1]
            x[i] = 0.0
            x[i - 1] = 0.0
            v += 2
        end
        piv = _finish_pivot!(vals, x, k, 1)
        bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
        if plan.lkind[k] == 0x01
            piv = _finish_pair!(vals, x, plan, k, uk, 1.0 / piv)
        else
            _finish_column!(l, x, plan, k, 1.0 / piv, 1)
            lo, hi, w, stride = _l_column(plan, k)
            for t in lo:hi
                i = 2 * Int(plan.lrow[t])
                x[i] = muladd(-uk, l[w], x[i])
                w += stride
            end
            piv = _finish_pivot!(vals, x, k + 1, 0)
            _finish_column!(l, x, plan, k + 1, 1.0 / piv, 0)
        end
        bad, pmin, pmax = _pivot_stats(abs(piv), bad, pmin, pmax)
        k += 2
    end
    if bad
        return 0.0
    end
    return pmin / pmax
end

# Folds the pivot size `a` into the non-finite flag and the min/max pivot sizes.
@inline _pivot_stats(a, bad, pmin, pmax) =
    (bad | !(a > 0.0 && a < Inf), ifelse(a < pmin, a, pmin), ifelse(a > pmax, a, pmax))

@inline function _scatter_column!(x, plan::LeanLUPlan, nzval, k::Int, odd::Int)
    @inbounds begin
        c = Int(plan.q[k])
        for e in Int(plan.a_colptr[c]):(Int(plan.a_colptr[c + 1]) - 1)
            x[2 * plan.a_row[e] - odd] += nzval[e]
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

# Moves the pivot of column `k` from `x[2k - odd]` into `vals` and returns it.
@inline function _finish_pivot!(vals::LeanLUValues, x, k::Int, odd::Int)
    @inbounds begin
        piv = x[2k - odd]
        x[2k - odd] = 0.0
        vals.d[k] = piv
    end
    return piv
end

# Moves L(:, k) from `x[2r - odd]` into `l`, scaled by `inv`, and zeroes it there.
@inline function _finish_column!(l, x, plan::LeanLUPlan, k::Int, inv, odd::Int)
    lrow = plan.lrow
    @inbounds begin
        if plan.lkind[k] == 0x01
            i = 2 * (k + 1) - odd
            l[plan.lvp[k]] = x[i] * inv
            x[i] = 0.0
        end
        lo, hi, v, stride = _l_column(plan, k)
        for t in lo:hi
            i = 2 * Int(lrow[t]) - odd
            l[v] = x[i] * inv
            x[i] = 0.0
            v += stride
        end
    end
    return
end

# Finishes the L pair `k`, `k + 1` in one pass, with `uk` = U(k, k + 1) and
# `inv0` = 1 / U(k, k). Returns the pivot of column `k + 1`.
@inline function _finish_pair!(vals::LeanLUValues, x, plan::LeanLUPlan, k::Int, uk, inv0)
    l = vals.l
    lrow = plan.lrow
    @inbounds begin
        v = Int(plan.lvp[k])
        l10 = x[2k + 1] * inv0
        x[2k + 1] = 0.0
        l[v] = l10
        v += 1
        x[2k + 2] = muladd(-uk, l10, x[2k + 2])
        piv = _finish_pivot!(vals, x, k + 1, 0)
        inv1 = 1.0 / piv
        for t in Int(plan.lptr[k]):(Int(plan.lptr[k + 1]) - 1)
            i = 2 * Int(lrow[t])
            l0 = x[i - 1] * inv0
            l[v] = l0
            l[v + 1] = muladd(-uk, l0, x[i]) * inv1
            x[i - 1] = 0.0
            x[i] = 0.0
            v += 2
        end
    end
    return piv
end

# The W target columns minus the finished columns `urow[rows]` times their U entries.
@inline function _apply_columns!(
    ::Val{W}, x, plan::LeanLUPlan, l, rows::UnitRange{Int},
) where {W}
    lkind = plan.lkind
    lptr = plan.lptr
    lvp = plan.lvp
    lrow = plan.lrow
    lquad = plan.lquad
    urow = plan.urow
    t = first(rows)
    te = last(rows)
    @inbounds while t <= te
        j = Int(urow[t])
        a0, b0 = _targets(Val(W), x, j)
        if lkind[j] == 0x01 && t < te && urow[t + 1] == j + 1
            v = Int(lvp[j])
            a1, b1 = _eliminate!(Val(W), x, j + 1, ((a0, b0, l[v]),))
            if lquad[j] && t + 2 < te && urow[t + 3] == j + 3
                w = Int(lvp[j + 2])
                a2, b2 = _eliminate!(
                    Val(W), x, j + 2, ((a0, b0, l[v + 1]), (a1, b1, l[v + 2])),
                )
                a3, b3 = _eliminate!(
                    Val(W), x, j + 3,
                    ((a0, b0, l[v + 3]), (a1, b1, l[v + 4]), (a2, b2, l[w])),
                )
                _quad_update!(
                    Val(W), x, lrow, l, (a0, a1, a2, a3), (b0, b1, b2, b3),
                    Int(lptr[j + 2]), Int(lptr[j + 3]) - 1, v + 5, w + 1,
                )
                t += 4
            else
                _pair_update!(
                    Val(W), x, lrow, l, a0, b0, a1, b1,
                    Int(lptr[j]), Int(lptr[j + 1]) - 1, v + 1,
                )
                t += 2
            end
        else
            if lkind[j] == 0x01
                _eliminate!(Val(W), x, j + 1, ((a0, b0, l[lvp[j]]),))
            end
            _single_update!(Val(W), x, lrow, l, a0, b0, _l_column(plan, j)...)
            t += 1
        end
    end
    return
end

@inline function _targets(::Val{W}, x, r::Int) where {W}
    @inbounds a = x[2r - 1]
    if W == 2
        @inbounds return a, x[2r]
    end
    return a, 0.0
end

# Row `r` of the W target columns minus the sum of `(a, b) * l` over `terms`, stored and returned.
@inline function _eliminate!(::Val{W}, x, r::Int, terms::Tuple) where {W}
    a, b = _targets(Val(W), x, r)
    for (a0, b0, l0) in terms
        a = muladd(-a0, l0, a)
        b = muladd(-b0, l0, b)
    end
    @inbounds x[2r - 1] = a
    if W == 2
        @inbounds x[2r] = b
    end
    return a, b
end

# The W target columns minus one column of L.
@inline function _single_update!(
    ::Val{W}, x, lrow, l, a0, b0, lo::Int, hi::Int, v::Int, stride::Int,
) where {W}
    (iszero(a0) && iszero(b0)) && return
    @inbounds for t in lo:hi
        i = 2 * Int(lrow[t])
        l0 = l[v]
        x[i - 1] = muladd(-a0, l0, x[i - 1])
        if W == 2
            x[i] = muladd(-b0, l0, x[i])
        end
        v += stride
    end
    return
end

# The W target columns minus one pair of L.
@inline function _pair_update!(
    ::Val{W}, x, lrow, l, a0, b0, a1, b1, lo::Int, hi::Int, v::Int,
) where {W}
    @inbounds for t in lo:hi
        i = 2 * Int(lrow[t])
        l0 = l[v]
        l1 = l[v + 1]
        x[i - 1] = muladd(-a1, l1, muladd(-a0, l0, x[i - 1]))
        if W == 2
            x[i] = muladd(-b1, l1, muladd(-b0, l0, x[i]))
        end
        v += 2
    end
    return
end

# The W target columns minus two nested pairs of L, with values from slots `v` and `w`.
@inline function _quad_update!(
    ::Val{W}, x, lrow, l, a::NTuple{4, Float64}, b::NTuple{4, Float64},
    lo::Int, hi::Int, v::Int, w::Int,
) where {W}
    @inbounds for t in lo:hi
        i = 2 * Int(lrow[t])
        l0 = l[v]
        l1 = l[v + 1]
        l2 = l[w]
        l3 = l[w + 1]
        x[i - 1] = muladd(
            -a[4], l3, muladd(-a[3], l2, muladd(-a[2], l1, muladd(-a[1], l0, x[i - 1]))))
        if W == 2
            x[i] = muladd(
                -b[4], l3, muladd(-b[3], l2, muladd(-b[2], l1, muladd(-b[1], l0, x[i]))))
        end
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
    q = plan.q
    @inbounds for k in 1:n
        y[k] = b[p[k]]
    end
    _lean_forward!(y, plan, vals.l)
    _lean_backward!(y, plan, vals.u, vals.d)
    @inbounds for k in 1:n
        b[q[k]] = y[k]
    end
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
    _lean_forward_transposed!(y, plan, vals.u, vals.d)
    _lean_backward_transposed!(y, plan, vals.l)
    @inbounds for k in 1:n
        b[p[k]] = y[k]
    end
    return b
end

function _lean_forward_transposed!(
    y::Vector{Float64}, plan::LeanLUPlan, u::Vector{Float64}, d::Vector{Float64},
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
            y0 = (y[k] - s0) / d[k]
            y[k] = y0
            y[k + 1] = (y[k + 1] - muladd(uk, y0, s1)) / d[k + 1]
            k += 2
        else
            s = 0.0
            for t in rows
                s = muladd(u[v], y[row[t]], s)
                v += 1
            end
            y[k] = (y[k] - s) / d[k]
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
    n = Int(plan.n)
    k = 1
    @inbounds while k <= n
        rows = Int(ptr[k]):(Int(ptr[k + 1]) - 1)
        v = Int(vp[k])
        y0 = y[k]
        if kind[k] == 0x01
            y1 = muladd(-l[v], y0, y[k + 1])
            y[k + 1] = y1
            _subtract_pair!(y, row, l, y0, y1, rows, v + 1)
            k += 2
        else
            _subtract_column!(y, row, l, y0, rows, v)
            k += 1
        end
    end
    return
end

function _lean_backward!(
    y::Vector{Float64}, plan::LeanLUPlan, u::Vector{Float64}, d::Vector{Float64},
)
    kind = plan.ukind
    ptr = plan.uptr
    vp = plan.uvp
    row = plan.urow
    k = Int(plan.n)
    @inbounds while k >= 1
        y1 = y[k] / d[k]
        y[k] = y1
        if kind[k] == 0x02
            j = k - 1
            v = Int(vp[j])
            y0 = muladd(-u[v], y1, y[j]) / d[j]
            y[j] = y0
            _subtract_pair!(y, row, u, y1, y0, Int(ptr[j]):(Int(ptr[k]) - 1), v + 1)
            k -= 2
        else
            _subtract_column!(y, row, u, y1, Int(ptr[k]):(Int(ptr[k + 1]) - 1), Int(vp[k]))
            k -= 1
        end
    end
    return
end

@inline function _subtract_column!(y, row, val, a, rows::UnitRange{Int}, v::Int)
    iszero(a) && return
    @inbounds for t in rows
        y[row[t]] = muladd(-val[v], a, y[row[t]])
        v += 1
    end
    return
end

@inline function _subtract_pair!(y, row, val, a, b, rows::UnitRange{Int}, v::Int)
    (iszero(a) && iszero(b)) && return
    @inbounds for t in rows
        r = row[t]
        y[r] = muladd(-val[v + 1], b, muladd(-val[v], a, y[r]))
        v += 2
    end
    return
end

# Placeholders for caches without a static order; never written.
const _NO_LEAN_PLAN = LeanLUPlan()
const _NO_LEAN_VALUES = LeanLUValues(_NO_LEAN_PLAN)
