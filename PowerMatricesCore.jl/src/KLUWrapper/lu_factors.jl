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

# Sort one raw KLU factor by column via double transpose of index positions
# `1:nnz`, then copy `vals` into the sorted matrix using the resulting `perm`.
function _sorted_factor(
    n::Int,
    colptr::Vector{Ti},
    rowidx::Vector{Ti},
    vals::Vector{Float64},
)::Tuple{SparseMatrixCSC{Float64, Int}, Vector{Int}} where {Ti <: Union{Int32, Int64}}
    idx = SparseMatrixCSC(
        n,
        n,
        Int.(colptr) .+ 1,
        Int.(rowidx) .+ 1,
        collect(1:length(rowidx)),
    )
    sorted_idx = copy(transpose(copy(transpose(idx))))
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

function _extract_lu_factors_once(
    A::SparseMatrixCSC{Float64, Ti},
)::SparseLUFactors where {Ti <: Union{Int32, Int64}}
    c = KLULinSolveCache(A; btf = false)
    try
        full_factor!(c, A)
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

Throws `DimensionMismatch` for a non-square `A` and
`LinearAlgebra.SingularException` for a singular `A`.
"""
function extract_lu_factors(A::SparseMatrixCSC{Float64, Int32})::SparseLUFactors
    return _extract_lu_factors_once(A)
end

function extract_lu_factors(A::SparseMatrixCSC{Float64, Int64})::SparseLUFactors
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    if size(A, 1) < typemax(Int32) && SparseArrays.nnz(A) < typemax(Int32)
        return _extract_lu_factors_once(SparseMatrixCSC{Float64, Int32}(A))
    end
    return _extract_lu_factors_once(A)
end

"""
    LUFactorExtractor{Ti}

Reusable extraction buffers for one KLU factorization with `Ti` index width.
Holds no `libklu` pointers; `cache_ref` and `epoch` identify the cached
factorization that `factors` matches. When that identity changes,
[`extract_lu_factors!`](@ref) rebuilds the buffers and replaces `ex.factors`;
when it matches, `extract_lu_factors!` mutates `ex.factors` in place.

Not thread-safe; do not share one extractor across tasks.
"""
mutable struct LUFactorExtractor{Ti <: Union{Int32, Int64}}
    cache_ref::WeakRef
    epoch::Int
    lp::Vector{Ti}
    li::Vector{Ti}
    up::Vector{Ti}
    ui::Vector{Ti}
    lx::Vector{Float64}
    ux::Vector{Float64}
    permL::Vector{Int}
    permU::Vector{Int}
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
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Ti}(),
        Vector{Float64}(),
        Vector{Float64}(),
        Int[],
        Int[],
        SparseLUFactors(
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            Int[],
            Int[],
            Float64[],
        ),
    )
end

"""
    extract_lu_factors!(
        ex::LUFactorExtractor{Ti},
        cache::KLULinSolveCache{Float64, Ti},
    ) -> SparseLUFactors

Extract the factors of the current KLU numeric factorization in `cache` into
`ex.factors` and return `ex.factors`. On a warm hit (`ex.cache_ref` and
`ex.epoch` match `cache`), mutates `ex.factors.L`, `ex.factors.U`, and
`ex.factors.Rs` in place with zero allocations; on a cold miss, allocates new
buffers and replaces `ex.factors`. Not thread-safe.

Requires `btf = false` on `cache` (a single diagonal block). Throws
`ArgumentError` if `cache` has no numeric factorization or uses multiple BTF
blocks, and `ErrorException` if the current factorization is a lean LU.
"""
function extract_lu_factors!(
    ex::LUFactorExtractor{Ti},
    cache::KLULinSolveCache{Float64, Ti},
)::SparseLUFactors where {Ti}
    return _with_owner(cache) do
        _require_klu_numeric(cache, "extract_lu_factors!")
        (cache.symbolic == C_NULL || cache.numeric == C_NULL) && throw(
            ArgumentError(
                "extract_lu_factors!: the cache has no numeric factorization; call full_factor! first.",
            ),
        )
        common = _common(cache)
        if ex.cache_ref.value === cache && ex.epoch == factor_epoch(cache)
            _klu_extract!(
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
            _write_sorted_values!(ex.factors.L, ex.lx, ex.permL)
            _write_sorted_values!(ex.factors.U, ex.ux, ex.permU)
            return ex.factors
        end
        n = size(cache, 1)
        shead = unsafe_load(Ptr{KluSymbolicHead{Ti}}(cache.symbolic))
        nhead = unsafe_load(Ptr{KluNumericHead{Ti}}(cache.numeric))
        (shead.n == n && nhead.n == n) || error(
            "LU factor extract: klu_symbolic/klu_numeric layout mismatch with klu.h.",
        )
        (isone(shead.nblocks) && iszero(shead.nzoff)) || throw(
            ArgumentError(
                "extract_lu_factors!: the factorization has $(shead.nblocks) blocks; build the cache with btf = false.",
            ),
        )
        lp = Vector{Ti}(undef, n + 1)
        li = Vector{Ti}(undef, nhead.lnz)
        lx = Vector{Float64}(undef, nhead.lnz)
        up = Vector{Ti}(undef, n + 1)
        ui = Vector{Ti}(undef, nhead.unz)
        ux = Vector{Float64}(undef, nhead.unz)
        p = Vector{Ti}(undef, n)
        q = Vector{Ti}(undef, n)
        rs = Vector{Float64}(undef, n)
        _klu_extract!(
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
        ex.factors = factors
        ex.cache_ref = WeakRef(cache)
        ex.epoch = factor_epoch(cache)
        return ex.factors
    end
end
