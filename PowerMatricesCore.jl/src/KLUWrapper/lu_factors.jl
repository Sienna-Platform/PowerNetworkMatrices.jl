"""
    SparseLUFactors

The factors of one KLU factorization of a square sparse matrix `A`, from
[`extract_lu_factors`](@ref). They satisfy the identity

    L * U == Diagonal(Rs) \\ A[p, q]

with `p` and `q` the 1-based row and column permutations, `Rs` the positive row
scale factors in pivot order, and the row indices of every column of `L` and `U`
sorted.
"""
struct SparseLUFactors
    L::SparseMatrixCSC{Float64, Int}
    U::SparseMatrixCSC{Float64, Int}
    p::Vector{Int}
    q::Vector{Int}
    Rs::Vector{Float64}
end

# One `klu_extract` of `num` into the given buffers. `F`, `R` and `Offp` are not
# requested; with `btf = 0` they are empty.
function _klu_extract!(
    common,
    num,
    sym,
    lp::Vector{Ti}, li::Vector{Ti}, lx::Vector{Float64},
    up::Vector{Ti}, ui::Vector{Ti}, ux::Vector{Float64},
    p::Vector{Ti}, q::Vector{Ti}, rs::Vector{Float64},
)::Nothing where {Ti}
    ok = _extract_call(Ti, sym, num, lp, li, lx, up, ui, ux, p, q, rs, common)
    ok == 1 || klu_throw(common[], "klu_extract")
    return nothing
end

# Layout check, buffer allocation, and one `klu_extract` of the current numeric
# factorization. Returns the raw buffers: L colptr, L row indices, L values,
# U colptr, U row indices, U values, row permutation p, column permutation q,
# row scale factors rs.
function _lu_extract_raw(
    common, num, sym, n::Int, ::Type{Ti},
) where {Ti}
    shead = unsafe_load(Ptr{KluSymbolicHead{Ti}}(sym))
    nhead = unsafe_load(Ptr{KluNumericHead{Ti}}(num))
    (shead.n == n && nhead.n == n) || error(
        "LU factor extract: klu_symbolic/klu_numeric layout mismatch with klu.h.",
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
    _klu_extract!(common, num, sym, lp, li, lx, up, ui, ux, p, q, rs)
    return lp, li, lx, up, ui, ux, p, q, rs
end

# Sort one raw factor once: sort a copy whose values are `1.0:nnz`, read the sort
# permutation from the sorted values, then put the real values in place.
# `perm[k]` is the raw index of the entry at sorted position `k`.
function _sorted_factor(
    n::Int, colptr::Vector{Ti}, rowidx::Vector{Ti}, vals::Vector{Float64},
) where {Ti}
    M = _sorted_lu_matrix(n, colptr, rowidx, collect(1.0:length(rowidx)))
    perm = round.(Int, M.nzval)
    _write_sorted_values!(M, vals, perm)
    return M, perm
end

# Write the values of a raw extract buffer into the sorted `nzval` of an
# existing factor matrix: sorted position `k` takes raw position `perm[k]`.
function _write_sorted_values!(
    M::SparseMatrixCSC{Float64, Int},
    raw::Vector{Float64},
    perm::Vector{Int},
)
    nzval = M.nzval
    for k in eachindex(nzval)
        nzval[k] = raw[perm[k]]
    end
    return nothing
end

"""
    extract_lu_factors(A::SparseMatrixCSC{Float64, Int32}) -> SparseLUFactors
    extract_lu_factors(A::SparseMatrixCSC{Float64, Int64}) -> SparseLUFactors

Factor `A` once with KLU (BTF off, default AMD ordering, row scaling, partial
pivoting) and return its factors as a [`SparseLUFactors`](@ref). KLU runs with
`btf = 0`, so the factorization is one block and the identity is

    L * U == Diagonal(Rs) \\ A[p, q]

with all indices 1-based. `klu_extract` returns the row indices of `L` and `U`
unsorted inside each column; this function sorts them before it returns the
matrices. To extract the factors of one cache repeatedly, keep a
[`LUFactorExtractor`](@ref) and call `extract_lu_factors!` on it. An Int64
matrix whose size and number of stored entries fit in Int32 is factored with
32-bit indices, which is faster. Errors: `DimensionMismatch` for a non-square
`A`; `LinearAlgebra.SingularException` for a singular `A`.
"""
function extract_lu_factors(A::SparseMatrixCSC{Float64, Int32})::SparseLUFactors
    c = KLULinSolveCache(A; btf = false)
    full_factor!(c, A)
    return extract_lu_factors!(LUFactorExtractor{Int32}(), c)
end

function extract_lu_factors(A::SparseMatrixCSC{Float64, Int64})::SparseLUFactors
    if size(A, 1) <= typemax(Int32) && SparseArrays.nnz(A) <= typemax(Int32)
        return extract_lu_factors(SparseMatrixCSC{Float64, Int32}(A))
    end
    c = KLULinSolveCache(A; btf = false)
    full_factor!(c, A)
    return extract_lu_factors!(LUFactorExtractor{Int64}(), c)
end

# klu_extract fills each column's row indices in pivot order, not sorted; the
# transpose-copy round trip sorts every column.
function _sorted_lu_matrix(
    n::Int, colptr::Vector{Ti}, rowidx::Vector{Ti}, vals::Vector{Float64},
) where {Ti}
    M = SparseMatrixCSC(n, n, colptr .+ 1, rowidx .+ 1, vals)
    return copy(transpose(copy(transpose(M))))
end

"""
    LUFactorExtractor{Ti}

A reusable buffer set for the factors of one KLU factorization, with `Ti` index
width. It holds no libklu pointers. `extract_lu_factors!` fills the buffers
from a `KLULinSolveCache`; `cache_ref` and `epoch` identify the factorization
the buffers describe. When that identity changes, the next extract rebuilds the
buffers; when it matches, the extract refreshes the values in place.
"""
mutable struct LUFactorExtractor{Ti <: Union{Int32, Int64}}
    cache_ref::WeakRef
    epoch::Int
    lp::Vector{Ti}
    li::Vector{Ti}
    up::Vector{Ti}
    ui::Vector{Ti}
    p::Vector{Ti}
    q::Vector{Ti}
    lx::Vector{Float64}
    ux::Vector{Float64}
    rs::Vector{Float64}
    permL::Vector{Int}
    permU::Vector{Int}
    factors::SparseLUFactors
end

"""
    LUFactorExtractor{Ti}() -> LUFactorExtractor{Ti}

An extractor with empty buffers and `factors` of size 0x0. The first
`extract_lu_factors!` call fills it.
"""
function LUFactorExtractor{Ti}() where {Ti <: Union{Int32, Int64}}
    return LUFactorExtractor{Ti}(
        WeakRef(), -1,
        Vector{Ti}(), Vector{Ti}(), Vector{Ti}(), Vector{Ti}(),
        Vector{Ti}(), Vector{Ti}(), Vector{Float64}(), Vector{Float64}(),
        Vector{Float64}(), Int[], Int[],
        SparseLUFactors(
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
            Int[], Int[], Float64[],
        ),
    )
end

"""
    extract_lu_factors!(ex::LUFactorExtractor{Ti}, cache::KLULinSolveCache{Float64, Ti}) -> SparseLUFactors

Return the factors of the cache's current numeric factorization, in
`ex.factors`. The cache must use `btf = false`, so the factorization is one
block. Errors: `ArgumentError` when the cache has no numeric factorization or
the factorization has more than one block; `ErrorException` when the current
factorization is a lean LU.
"""
function extract_lu_factors!(
    ex::LUFactorExtractor{Ti},
    cache::KLULinSolveCache{Float64, Ti},
)::SparseLUFactors where {Ti}
    return _with_owner(cache) do
        _require_klu_numeric(cache, "extract_lu_factors!")
        cache.numeric == C_NULL && throw(
            ArgumentError(
                "extract_lu_factors!: the cache has no numeric factorization; call full_factor! first.",
            ),
        )
        if ex.cache_ref.value === cache && ex.epoch == factor_epoch(cache)
            _klu_extract!(
                cache.common, cache.numeric, cache.symbolic,
                ex.lp, ex.li, ex.lx, ex.up, ex.ui, ex.ux, ex.p, ex.q, ex.rs,
            )
            _write_sorted_values!(ex.factors.L, ex.lx, ex.permL)
            _write_sorted_values!(ex.factors.U, ex.ux, ex.permU)
            copyto!(ex.factors.Rs, ex.rs)
            return ex.factors
        end
        shead = unsafe_load(Ptr{KluSymbolicHead{Ti}}(cache.symbolic))
        (shead.nblocks == 1 && iszero(shead.nzoff)) || throw(
            ArgumentError(
                "extract_lu_factors!: the factorization has $(shead.nblocks) blocks; build the cache with btf = false.",
            ),
        )
        n = size(cache, 1)
        lp, li, lx, up, ui, ux, p, q, rs =
            _lu_extract_raw(cache.common, cache.numeric, cache.symbolic, n, Ti)
        L, permL = _sorted_factor(n, lp, li, lx)
        U, permU = _sorted_factor(n, up, ui, ux)
        factors = SparseLUFactors(L, U, Int.(p) .+ 1, Int.(q) .+ 1, copy(rs))
        ex.lp, ex.li, ex.lx = lp, li, lx
        ex.up, ex.ui, ex.ux = up, ui, ux
        ex.p, ex.q, ex.rs = p, q, rs
        ex.permL, ex.permU = permL, permU
        ex.factors = factors
        ex.cache_ref = WeakRef(cache)
        ex.epoch = factor_epoch(cache)
        return ex.factors
    end
end

function _extract_call(::Type{Int32}, sym, num, lp, li, lx, up, ui, ux, p, q, rs, common)
    return GC.@preserve lp li lx up ui ux p q rs klu_extract(
        reinterpret(NumericPtr32, num),
        reinterpret(SymbolicPtr32, sym),
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Cint}(C_NULL),
        common,
    )
end

function _extract_call(::Type{Int64}, sym, num, lp, li, lx, up, ui, ux, p, q, rs, common)
    return GC.@preserve lp li lx up ui ux p q rs klu_l_extract(
        reinterpret(NumericPtr, num),
        reinterpret(SymbolicPtr, sym),
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Int64}(C_NULL), Ptr{Int64}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Int64}(C_NULL),
        common,
    )
end
