"""
    SparseLUFactors

The factors of one KLU factorization of a square sparse matrix `A`, from
[`extract_lu_factors`](@ref). They satisfy the identity

    L * U == Diagonal(Rs) \\ A[p, q]

with 1-based row and column permutations `p` and `q`, positive row scale
factors `Rs` in pivot order, and sorted row indices in every column of `L` and
`U`.
"""
struct SparseLUFactors
    L::SparseMatrixCSC{Float64, Int}
    U::SparseMatrixCSC{Float64, Int}
    p::Vector{Int}
    q::Vector{Int}
    Rs::Vector{Float64}
end

@inline function _buf_ptr(x::Ptr{Ti})::Ptr{Ti} where {Ti}
    return x
end

@inline function _buf_ptr(x::Vector{Ti})::Ptr{Ti} where {Ti}
    return pointer(x)
end

@inline function _extract_call(
    ::Type{Int32},
    sym::Ptr{Cvoid},
    num::Ptr{Cvoid},
    lp::Vector{Int32},
    li::Vector{Int32},
    lx::Vector{Float64},
    up::Vector{Int32},
    ui::Vector{Int32},
    ux::Vector{Float64},
    p::Union{Ptr{Int32}, Vector{Int32}},
    q::Union{Ptr{Int32}, Vector{Int32}},
    rs::Vector{Float64},
    common::Ref{KluCommon},
)
    return GC.@preserve lp li lx up ui ux p q rs klu_extract(
        reinterpret(NumericPtr32, num),
        reinterpret(SymbolicPtr32, sym),
        pointer(lp),
        pointer(li),
        pointer(lx),
        pointer(up),
        pointer(ui),
        pointer(ux),
        Ptr{Cint}(C_NULL),
        Ptr{Cint}(C_NULL),
        Ptr{Cdouble}(C_NULL),
        _buf_ptr(p),
        _buf_ptr(q),
        pointer(rs),
        Ptr{Cint}(C_NULL),
        common,
    )
end

@inline function _extract_call(
    ::Type{Int64},
    sym::Ptr{Cvoid},
    num::Ptr{Cvoid},
    lp::Vector{Int64},
    li::Vector{Int64},
    lx::Vector{Float64},
    up::Vector{Int64},
    ui::Vector{Int64},
    ux::Vector{Float64},
    p::Union{Ptr{Int64}, Vector{Int64}},
    q::Union{Ptr{Int64}, Vector{Int64}},
    rs::Vector{Float64},
    common::Ref{KluLCommon},
)
    return GC.@preserve lp li lx up ui ux p q rs klu_l_extract(
        reinterpret(NumericPtr, num),
        reinterpret(SymbolicPtr, sym),
        pointer(lp),
        pointer(li),
        pointer(lx),
        pointer(up),
        pointer(ui),
        pointer(ux),
        Ptr{Int64}(C_NULL),
        Ptr{Int64}(C_NULL),
        Ptr{Cdouble}(C_NULL),
        _buf_ptr(p),
        _buf_ptr(q),
        pointer(rs),
        Ptr{Int64}(C_NULL),
        common,
    )
end

# Extract L, U, and optionally p, q, Rs from `num` into caller-owned buffers.
# Passes NULL for BTF blocks F, R, and Offp because `btf = 0` keeps one block.
function _klu_extract!(
    common::Union{Ref{KluCommon}, Ref{KluLCommon}},
    num::Ptr{Cvoid},
    sym::Ptr{Cvoid},
    lp::Vector{Ti},
    li::Vector{Ti},
    lx::Vector{Float64},
    up::Vector{Ti},
    ui::Vector{Ti},
    ux::Vector{Float64},
    p::Union{Ptr{Ti}, Vector{Ti}},
    q::Union{Ptr{Ti}, Vector{Ti}},
    rs::Vector{Float64},
)::Nothing where {Ti <: Union{Int32, Int64}}
    ok = _extract_call(Ti, sym, num, lp, li, lx, up, ui, ux, p, q, rs, common)
    isone(ok) || klu_throw(common[], "klu_extract")
    return nothing
end

# Write raw extract values into sorted `M.nzval` using `perm` (sorted -> raw).
function _write_sorted_values!(
    M::SparseMatrixCSC{Float64, Int},
    raw::Vector{Float64},
    perm::Vector{Int},
)::Nothing
    nzval = M.nzval
    length(nzval) == length(perm) || throw(
        DimensionMismatch(
            "_write_sorted_values!: matrix has $(length(nzval)) nonzeros, expected $(length(perm)).",
        ),
    )
    length(raw) == length(perm) || throw(
        DimensionMismatch(
            "_write_sorted_values!: raw buffer has length $(length(raw)), expected $(length(perm)).",
        ),
    )
    @inbounds for k in eachindex(nzval)
        nzval[k] = raw[perm[k]]
    end
    return nothing
end

# Return the first index `k` with `rowidx[k] > rowidx[k + 1]` inside a 0-based
# CSC column, or `0` when every column is already sorted.
function _first_inversion(
    colptr::Vector{Ti},
    rowidx::Vector{Ti},
)::Int where {Ti <: Union{Int32, Int64}}
    ncols = length(colptr) - 1
    for j in 1:ncols
        first_k = Int(colptr[j]) + 1
        last_k = Int(colptr[j + 1]) - 1
        for k in first_k:last_k
            if rowidx[k] > rowidx[k + 1]
                return k
            end
        end
    end
    return 0
end

# Sort one 0-based raw KLU CSC pattern by column via double transpose of entry
# positions `1:nnz`. Its `nzval` maps each sorted position to its raw index.
function _sorted_index_matrix(
    n::Int,
    colptr::Vector{Ti},
    rowidx::Vector{Ti},
)::SparseMatrixCSC{Int, Int} where {Ti <: Union{Int32, Int64}}
    idx = SparseMatrixCSC(
        n,
        n,
        Int.(colptr) .+ 1,
        Int.(rowidx) .+ 1,
        collect(1:length(rowidx)),
    )
    return copy(transpose(copy(transpose(idx))))
end

# Return the sorted -> raw entry permutation for one 0-based KLU CSC pattern.
function _sort_perm(
    n::Int,
    colptr::Vector{Ti},
    rowidx::Vector{Ti},
)::Vector{Int} where {Ti <: Union{Int32, Int64}}
    return _sorted_index_matrix(n, colptr, rowidx).nzval
end

# Sort one raw KLU factor by column and copy `vals` using the resulting `perm`.
# Already sorted columns skip the transposes and get the identity `perm`.
function _sorted_factor(
    n::Int,
    colptr::Vector{Ti},
    rowidx::Vector{Ti},
    vals::Vector{Float64},
)::Tuple{SparseMatrixCSC{Float64, Int}, Vector{Int}} where {Ti <: Union{Int32, Int64}}
    if iszero(_first_inversion(colptr, rowidx))
        M = SparseMatrixCSC(n, n, Int.(colptr) .+ 1, Int.(rowidx) .+ 1, copy(vals))
        return M, collect(1:length(vals))
    end
    sorted_idx = _sorted_index_matrix(n, colptr, rowidx)
    perm = sorted_idx.nzval
    M = SparseMatrixCSC(
        n,
        n,
        sorted_idx.colptr,
        sorted_idx.rowval,
        Vector{Float64}(undef, length(perm)),
    )
    _write_sorted_values!(M, vals, perm)
    return M, perm
end

function _validate_extract_input(
    A::SparseMatrixCSC{Float64, Ti},
)::Nothing where {Ti <: Union{Int32, Int64}}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    iszero(size(A, 1)) && throw(
        ArgumentError("extract_lu_factors: matrix must be non-empty; got (0, 0)."),
    )
    return nothing
end

@inline function _sort_call(c::KLULinSolveCache{Float64, Int32})::Cint
    return GC.@preserve c klu_sort(
        reinterpret(SymbolicPtr32, c.symbolic),
        reinterpret(NumericPtr32, c.numeric),
        _common(c),
    )
end

@inline function _sort_call(c::KLULinSolveCache{Float64, Int64})::Cint
    return GC.@preserve c klu_l_sort(
        reinterpret(SymbolicPtr, c.symbolic),
        reinterpret(NumericPtr, c.numeric),
        _common(c),
    )
end

# The cache is discarded after one extraction, so it keeps no value snapshot and does
# not check the pattern. klu_sort sorts the factors in C, so no Julia-side sort runs.
function _extract_lu_factors_once(
    A::SparseMatrixCSC{Float64, Ti},
)::SparseLUFactors where {Ti <: Union{Int32, Int64}}
    c = KLULinSolveCache(A; btf = false, snapshot_values = false, check_pattern = false)
    try
        full_factor!(c, A)
        isone(_sort_call(c)) || klu_throw(_common(c)[], "klu_sort")
        return extract_lu_factors!(LUFactorExtractor{Ti}(), c)
    finally
        Base.finalize(c)
    end
end

"""
    extract_lu_factors(A::SparseMatrixCSC{Float64, Int32}) -> SparseLUFactors
    extract_lu_factors(A::SparseMatrixCSC{Float64, Int64}) -> SparseLUFactors

Factor `A` once with KLU (`btf = 0`, default AMD ordering, row scaling, partial
pivoting) and return its factors as a [`SparseLUFactors`](@ref) satisfying

    L * U == Diagonal(Rs) \\ A[p, q]

with 1-based indices and sorted row indices in every column of `L` and `U`.
Downcasts an `Int64` matrix to `Int32` when both its dimension and number of
stored entries are strictly below `typemax(Int32)`. For repeated extraction from
one cache, reuse a [`LUFactorExtractor`](@ref) with [`extract_lu_factors!`](@ref).

Throws `DimensionMismatch` for a non-square `A`, `ArgumentError` for an empty
`0 × 0` `A`, and `LinearAlgebra.SingularException` for a singular `A`.
"""
function extract_lu_factors(A::SparseMatrixCSC{Float64, Int32})::SparseLUFactors
    _validate_extract_input(A)
    return _extract_lu_factors_once(A)
end

function extract_lu_factors(A::SparseMatrixCSC{Float64, Int64})::SparseLUFactors
    _validate_extract_input(A)
    if size(A, 1) < typemax(Int32) && SparseArrays.nnz(A) < typemax(Int32)
        # Shares the values of `A`: KLU only reads them.
        A32 = SparseMatrixCSC{Float64, Int32}(
            size(A, 1),
            size(A, 2),
            Int32.(SparseArrays.getcolptr(A)),
            Int32.(rowvals(A)),
            nonzeros(A),
        )
        return _extract_lu_factors_once(A32)
    end
    return _extract_lu_factors_once(A)
end

"""
    LUFactorExtractor{Ti}

Reusable extraction buffers for one KLU or lean factorization with `Ti` index
width. Holds no `libklu` pointers. `cache_ref` and `epoch` identify the KLU
factorization that `factors` matches. `lean_plan` is the lean plan that `factors`
matches, or the empty plan when `factors` comes from KLU. When that identity
changes, [`extract_lu_factors!`](@ref) rebuilds the buffers and replaces
`ex.factors`; when it matches, `extract_lu_factors!` mutates `ex.factors` in place.

Not thread-safe; do not share one extractor across tasks.
"""
mutable struct LUFactorExtractor{Ti <: Union{Int32, Int64}}
    cache_ref::WeakRef
    epoch::Int
    lean_plan::LeanLUPlan
    lp::Vector{Ti}
    li::Vector{Ti}
    up::Vector{Ti}
    ui::Vector{Ti}
    lx::Vector{Float64}
    ux::Vector{Float64}
    permL::Vector{Int}
    permU::Vector{Int}
    invL::Int
    invU::Int
    factors::SparseLUFactors
end

"""
    LUFactorExtractor{Ti}() -> LUFactorExtractor{Ti}

Create an empty extractor with `0 × 0` `factors`; the first
[`extract_lu_factors!`](@ref) call allocates and fills the buffers.
"""
function LUFactorExtractor{Ti}() where {Ti <: Union{Int32, Int64}}
    return LUFactorExtractor{Ti}(
        WeakRef(),
        -1,
        _NO_LEAN_PLAN,
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Float64}(),
        Vector{Float64}(),
        Int[],
        Int[],
        0,
        0,
        SparseLUFactors(
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            Int[],
            Int[],
            Float64[],
        ),
    )
end

@noinline function _throw_buffer_mismatch(
    name::String,
    actual::Int,
    expected::Int,
)::Union{}
    throw(
        DimensionMismatch(
            "extract_lu_factors!: $name has length $actual; expected $expected.",
        ),
    )
end

@inline function _check_buffer_len(
    name::String,
    actual::Int,
    expected::Int,
)::Nothing
    actual == expected || _throw_buffer_mismatch(name, actual, expected)
    return nothing
end

function _check_warm_buffers(
    ex::LUFactorExtractor,
    n::Int,
    lnz::Int,
    unz::Int,
)::Nothing
    _check_buffer_len("ex.lp", length(ex.lp), n + 1)
    _check_buffer_len("ex.up", length(ex.up), n + 1)
    _check_buffer_len("ex.li", length(ex.li), lnz)
    _check_buffer_len("ex.lx", length(ex.lx), lnz)
    _check_buffer_len("ex.permL", length(ex.permL), lnz)
    _check_buffer_len("ex.factors.L.nzval", length(nonzeros(ex.factors.L)), lnz)
    _check_buffer_len("ex.ui", length(ex.ui), unz)
    _check_buffer_len("ex.ux", length(ex.ux), unz)
    _check_buffer_len("ex.permU", length(ex.permU), unz)
    _check_buffer_len("ex.factors.U.nzval", length(nonzeros(ex.factors.U)), unz)
    _check_buffer_len("ex.factors.Rs", length(ex.factors.Rs), n)
    return nothing
end

# U(:, k) gets the pivot last, L(:, k) the unit diagonal first. The lean values of a pair of
# columns are interleaved (see `LeanLUPlan`).
function _fill_lean_values!(
    f::SparseLUFactors,
    plan::LeanLUPlan,
    vals::LeanLUValues,
)::Nothing
    Lx = nonzeros(f.L)
    Ux = nonzeros(f.U)
    lcp = SparseArrays.getcolptr(f.L)
    ucp = SparseArrays.getcolptr(f.U)
    l = vals.l
    u = vals.u
    n = Int(plan.n)
    @inbounds for k in 1:n
        s = lcp[k]
        Lx[s] = 1.0
        if plan.lkind[k] == 0x01
            s += 1
            Lx[s] = l[plan.lvp[k]]
        end
        lo, hi, v, stride = _l_column(plan, k)
        for i in 1:(hi - lo + 1)
            Lx[s + i] = l[v + (i - 1) * stride]
        end
    end
    k = 1
    @inbounds while k <= n
        s = ucp[k]
        v = Int(plan.uvp[k])
        m = Int(plan.uptr[k + 1]) - Int(plan.uptr[k])
        Ux[s + m] = vals.d[k]
        if plan.ukind[k] == 0x01
            s1 = ucp[k + 1]
            for i in 1:m
                Ux[s1 + i - 1] = u[v + 2i - 1]
                Ux[s + i - 1] = u[v + 2i]
            end
            Ux[s1 + m] = u[v]
            Ux[s1 + m + 1] = vals.d[k + 1]
            k += 2
        else
            copyto!(Ux, s, u, v, m)
            k += 1
        end
    end
    return nothing
end

function _lean_factors(plan::LeanLUPlan, vals::LeanLUValues)::SparseLUFactors
    n = Int(plan.n)
    ucp = ones(Int, n + 1)
    lcp = ones(Int, n + 1)
    urow = sizehint!(Int[], length(vals.u) + n)
    lrow = sizehint!(Int[], length(vals.l) + n)
    for k in 1:n
        push!(lrow, k)
        if plan.lkind[k] == 0x01
            push!(lrow, k + 1)
        end
        lo, hi = _l_column(plan, k)
        append!(lrow, view(plan.lrow, lo:hi))
        lcp[k + 1] = length(lrow) + 1
        j = k - (plan.ukind[k] == 0x02)
        append!(urow, view(plan.urow, plan.uptr[j]:(plan.uptr[j + 1] - 1)))
        if j < k
            push!(urow, j)
        end
        push!(urow, k)
        ucp[k + 1] = length(urow) + 1
    end
    L = SparseMatrixCSC(n, n, lcp, lrow, Vector{Float64}(undef, length(lrow)))
    U = SparseMatrixCSC(n, n, ucp, urow, Vector{Float64}(undef, length(urow)))
    f = SparseLUFactors(L, U, Int.(plan.p), Int.(plan.q), ones(n))
    _fill_lean_values!(f, plan, vals)
    return f
end

function _extract_lean!(
    ex::LUFactorExtractor,
    cache::KLULinSolveCache{Float64},
)::SparseLUFactors
    plan = cache.lean_plan
    vals = cache.lean_vals
    if ex.cache_ref.value === cache && ex.lean_plan === plan
        n = Int(plan.n)
        _check_buffer_len(
            "ex.factors L and U nonzeros",
            length(nonzeros(ex.factors.L)) + length(nonzeros(ex.factors.U)),
            length(vals.l) + length(vals.u) + 2n,
        )
        _check_buffer_len("ex.factors.Rs", length(ex.factors.Rs), n)
        _fill_lean_values!(ex.factors, plan, vals)
        return ex.factors
    end
    factors = _lean_factors(plan, vals)
    # Empty Rs makes a SelectedRowsSolve on the replaced factors throw.
    empty!(ex.factors.Rs)
    ex.factors = factors
    ex.cache_ref = WeakRef(cache)
    ex.epoch = factor_epoch(cache)
    ex.lean_plan = plan
    return ex.factors
end

"""
    extract_lu_factors!(
        ex::LUFactorExtractor{Ti},
        cache::KLULinSolveCache{Float64, Ti},
    ) -> SparseLUFactors

Extract the current factorization of `cache` into `ex.factors` and return
`ex.factors`. The source is the lean LU when `lean_active(cache)` is true. The
source is the KLU numeric factorization otherwise. A lean source needs no new
factorization: the factors come from the lean plan and the current lean values.
The lean LU is unscaled, so `Rs` is all ones. A lean source ignores `btf`. After a
lean reject, a `btf = true` cache with several blocks has a KLU source, and the
next extraction throws `ArgumentError`.

A warm hit mutates `ex.factors.L`, `ex.factors.U`, and `ex.factors.Rs` in place
with zero allocations. A warm hit needs an unchanged factor pattern and
permutations:
- KLU source: the same `cache`, the same `factor_epoch`, and the previous
  extraction also used KLU.
- Lean source: the same `cache` and the same `cache.lean_plan` object. A
  [`set_lean_plan!`](@ref) or [`swap_lean_columns!`](@ref) call installs a new
  plan, so the next extraction is cold. A lean reject, `pause_lean!`, or
  `drop_numeric!` call leaves no factorization until the next
  `numeric_refactor!`.

Any other call is a cold miss: it allocates new buffers and replaces
`ex.factors`. A cold miss empties `Rs` of the replaced factors, so a
[`SelectedRowsSolve`](@ref) built on them throws. Not thread-safe; use one
extractor per task.

A KLU source requires `btf = false` on `cache` (a single diagonal block). Throws
`ArgumentError` if `cache` has no numeric factorization or a KLU source uses
multiple BTF blocks, and `DimensionMismatch` if warm extractor buffers do not
match the factorization sizes.
"""
function extract_lu_factors!(
    ex::LUFactorExtractor{Ti},
    cache::KLULinSolveCache{Float64, Ti},
)::SparseLUFactors where {Ti}
    return _with_owner(cache) do
        cache.lean_active && return _extract_lean!(ex, cache)
        (cache.symbolic == C_NULL || cache.numeric == C_NULL) && throw(
            ArgumentError(
                "extract_lu_factors!: the cache has no numeric factorization; call full_factor! first.",
            ),
        )
        common = _common(cache)
        n = size(cache, 1)
        shead, nhead = GC.@preserve cache (
            unsafe_load(Ptr{KluSymbolicHead{Ti}}(cache.symbolic)),
            unsafe_load(Ptr{KluNumericHead{Ti}}(cache.numeric)),
        )
        (shead.n == n && nhead.n == n) || error(
            "LU factor extract: klu_symbolic/klu_numeric layout mismatch with klu.h.",
        )
        (isone(shead.nblocks) && iszero(shead.nzoff)) || throw(
            ArgumentError(
                "extract_lu_factors!: the factorization has $(shead.nblocks) blocks; build the cache with btf = false.",
            ),
        )
        lnz = Int(nhead.lnz)
        unz = Int(nhead.unz)
        if ex.cache_ref.value === cache && ex.epoch == factor_epoch(cache) &&
           ex.lean_plan === _NO_LEAN_PLAN
            _check_warm_buffers(ex, n, lnz, unz)
            GC.@preserve cache _klu_extract!(
                common,
                cache.numeric,
                cache.symbolic,
                ex.lp,
                ex.li,
                ex.lx,
                ex.up,
                ex.ui,
                ex.ux,
                Ptr{Ti}(C_NULL),
                Ptr{Ti}(C_NULL),
                ex.factors.Rs,
            )
            # An in-place klu_sort/klu_l_sort flips every stored inversion witness.
            if !iszero(ex.invL) && !(ex.li[ex.invL] > ex.li[ex.invL + 1])
                ex.permL = _sort_perm(n, ex.lp, ex.li)
                ex.invL = _first_inversion(ex.lp, ex.li)
            end
            if !iszero(ex.invU) && !(ex.ui[ex.invU] > ex.ui[ex.invU + 1])
                ex.permU = _sort_perm(n, ex.up, ex.ui)
                ex.invU = _first_inversion(ex.up, ex.ui)
            end
            _write_sorted_values!(ex.factors.L, ex.lx, ex.permL)
            _write_sorted_values!(ex.factors.U, ex.ux, ex.permU)
            return ex.factors
        end
        lp = Vector{Ti}(undef, n + 1)
        li = Vector{Ti}(undef, lnz)
        lx = Vector{Float64}(undef, lnz)
        up = Vector{Ti}(undef, n + 1)
        ui = Vector{Ti}(undef, unz)
        ux = Vector{Float64}(undef, unz)
        p = Vector{Ti}(undef, n)
        q = Vector{Ti}(undef, n)
        rs = Vector{Float64}(undef, n)
        GC.@preserve cache _klu_extract!(
            common,
            cache.numeric,
            cache.symbolic,
            lp,
            li,
            lx,
            up,
            ui,
            ux,
            p,
            q,
            rs,
        )
        L, permL = _sorted_factor(n, lp, li, lx)
        U, permU = _sorted_factor(n, up, ui, ux)
        factors = SparseLUFactors(L, U, Int.(p) .+ 1, Int.(q) .+ 1, rs)
        ex.lp = lp
        ex.li = li
        ex.lx = lx
        ex.up = up
        ex.ui = ui
        ex.ux = ux
        ex.permL = permL
        ex.permU = permU
        ex.invL = _first_inversion(lp, li)
        ex.invU = _first_inversion(up, ui)
        # Empty Rs makes a SelectedRowsSolve on the replaced factors throw.
        empty!(ex.factors.Rs)
        ex.factors = factors
        ex.cache_ref = WeakRef(cache)
        ex.epoch = factor_epoch(cache)
        ex.lean_plan = _NO_LEAN_PLAN
        return ex.factors
    end
end
