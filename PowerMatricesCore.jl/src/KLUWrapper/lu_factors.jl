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

"""
    LUFactorsCache

A reusable KLU factorization of one sparse-matrix pattern: one symbolic handle
and one numeric handle, with `btf = 0` so the factorization is one block. A
finalizer frees the handles. `refactor_lu_factors!` re-factors a matrix with the
same pattern on the old pivot order; when the bad-pivot rule rejects the result,
a full `klu_factor` runs on the kept symbolic handle and the epoch advances.
"""
mutable struct LUFactorsCache
    n::Int
    common::Base.RefValue{KluCommon}
    sym::SymbolicPtr32
    num::NumericPtr32
    epoch::Int
    rcond0::Float64
    ap::Vector{Int32}
    ai::Vector{Int32}
    ax::Vector{Float64}
    lp::Vector{Cint}
    li::Vector{Cint}
    lx::Vector{Float64}
    up::Vector{Cint}
    ui::Vector{Cint}
    ux::Vector{Float64}
    p::Vector{Cint}
    q::Vector{Cint}
    rs::Vector{Float64}
    permL::Vector{Int}
    permU::Vector{Int}
    factors::SparseLUFactors
end

# Shared input stage: validate `A`, copy its pattern and values into 0-based
# Int32 buffers, and run the KLU symbolic analysis with `btf = 0`.
function _lu_factor_input(A::SparseMatrixCSC{Float64, <:Integer}, op::AbstractString)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    n32 = _int32_or_error(n, "n")
    _int32_or_error(SparseArrays.nnz(A), "nnz(A)")
    ap = Vector{Int32}(getcolptr(A)) .- Int32(1)
    ai = Vector{Int32}(rowvals(A)) .- Int32(1)
    ax = Vector{Float64}(nonzeros(A))
    common = Ref(KluCommon())
    klu_defaults!(common)
    common[].btf = Cint(0)
    sym = GC.@preserve ap ai klu_analyze(n32, pointer(ap), pointer(ai), common)
    sym == C_NULL && klu_throw(common[], "klu_analyze ($op)")
    return n, n32, ap, ai, ax, common, sym
end

# One `klu_extract` of `num` into the given buffers. `F`, `R` and `Offp` are not
# requested; with `btf = 0` they are empty.
function _klu_extract!(
    common::Ref{KluCommon},
    num::NumericPtr32,
    sym::SymbolicPtr32,
    lp::Vector{Cint}, li::Vector{Cint}, lx::Vector{Float64},
    up::Vector{Cint}, ui::Vector{Cint}, ux::Vector{Float64},
    p::Vector{Cint}, q::Vector{Cint}, rs::Vector{Float64},
)::Nothing
    ok = GC.@preserve lp li lx up ui ux p q rs klu_extract(
        num, sym,
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Cint}(C_NULL),
        common,
    )
    ok == 1 || klu_throw(common[], "klu_extract")
    return nothing
end

# Layout check, buffer allocation, and one `klu_extract` of the current numeric
# factorization. Returns the raw buffers: L colptr, L row indices, L values,
# U colptr, U row indices, U values, row permutation p, column permutation q,
# row scale factors rs.
function _lu_extract_raw(
    common::Ref{KluCommon},
    num::NumericPtr32,
    sym::SymbolicPtr32,
    n::Int,
)
    shead = unsafe_load(Ptr{KluSymbolicHead{Cint}}(sym))
    nhead = unsafe_load(Ptr{KluNumericHead{Cint}}(num))
    (shead.n == n && nhead.n == n) || error(
        "LU factor extract: klu_symbolic/klu_numeric layout mismatch with klu.h.",
    )
    (shead.nblocks == 1 && iszero(shead.nzoff)) || error(
        "LU factor extract: expected one block with btf = 0, got nblocks = $(shead.nblocks).",
    )
    lp = Vector{Cint}(undef, n + 1)
    li = Vector{Cint}(undef, nhead.lnz)
    lx = Vector{Float64}(undef, nhead.lnz)
    up = Vector{Cint}(undef, n + 1)
    ui = Vector{Cint}(undef, nhead.unz)
    ux = Vector{Float64}(undef, nhead.unz)
    p = Vector{Cint}(undef, n)
    q = Vector{Cint}(undef, n)
    rs = Vector{Float64}(undef, n)
    _klu_extract!(common, num, sym, lp, li, lx, up, ui, ux, p, q, rs)
    return lp, li, lx, up, ui, ux, p, q, rs
end

# Sort one raw factor once: sort a copy whose values are `1.0:nnz`, read the sort
# permutation from the sorted values, then put the real values in place.
# `perm[k]` is the raw index of the entry at sorted position `k`.
function _sorted_factor(
    n::Int, colptr::Vector{Cint}, rowidx::Vector{Cint}, vals::Vector{Float64},
)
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

# Install the new numeric factorization `num` in `c`: build the raw buffers, the
# sorted factors and the sort permutations first, then swap them in with `num`
# and free the old handle. If a build step throws, `num` is freed and `c` keeps
# its old handle and buffers, which still match each other.
function _install_factorization!(c::LUFactorsCache, num::NumericPtr32)::SparseLUFactors
    n = c.n
    local lp, li, lx, up, ui, ux, p, q, rs, L, permL, U, permU
    try
        lp, li, lx, up, ui, ux, p, q, rs = _lu_extract_raw(c.common, num, c.sym, n)
        L, permL = _sorted_factor(n, lp, li, lx)
        U, permU = _sorted_factor(n, up, ui, ux)
        klu_rcond(c.sym, num, c.common)
    catch
        klu_free_numeric!(Ref(num), c.common)
        rethrow()
    end
    old = c.num
    c.num = num
    c.lp, c.li, c.lx = lp, li, lx
    c.up, c.ui, c.ux = up, ui, ux
    c.p, c.q, c.rs = p, q, rs
    c.permL, c.permU = permL, permU
    c.rcond0 = c.common[].rcond
    c.factors = SparseLUFactors(L, U, p .+ 1, q .+ 1, copy(rs))
    if old != C_NULL
        klu_free_numeric!(Ref(old), c.common)
    end
    return c.factors
end

# Mirrors `_finalize_klu_handles!` for `KLULinSolveCache`. Idempotent: a second
# call hits the C_NULL guards.
function _finalize_lu_factors_cache!(c::LUFactorsCache)
    _PROCESS_EXITING[] && return nothing
    if c.num != C_NULL
        num_ref = Ref(c.num)
        klu_free_numeric!(num_ref, c.common)
        c.num = num_ref[]
    end
    if c.sym != C_NULL
        sym_ref = Ref(c.sym)
        klu_free_symbolic!(sym_ref, c.common)
        c.sym = sym_ref[]
    end
    return nothing
end

# `deepcopy` is unsafe: it would bit-copy the raw libklu `sym`/`num` pointers,
# aliasing one factorization across two finalizer-owning caches (a
# double-free/use-after-free). Throw so the caller shares the cache by reference
# instead; the backtrace names the offending site.
function Base.deepcopy_internal(::LUFactorsCache, ::IdDict)
    error(
        "deepcopy of an LUFactorsCache is unsafe and was attempted: the cache holds " *
        "raw libklu Symbolic/Numeric pointers that deepcopy would alias by value, " *
        "causing a double-free / use-after-free of the factorization (KLU_INVALID or " *
        "SIGSEGV). Share the cache by reference instead of deepcopying it. The " *
        "backtrace identifies the offending call site.",
    )
end

"""
    extract_lu_factors(A::SparseMatrixCSC{Float64, <:Integer}) -> SparseLUFactors

Factor `A` once with KLU (BTF off, default AMD ordering, row scaling, partial
pivoting) and return its factors as a [`SparseLUFactors`](@ref). KLU runs with
`btf = 0`, so the factorization is one block and the identity is

    L * U == Diagonal(Rs) \\ A[p, q]

with all indices 1-based. `klu_extract` returns the row indices of `L` and `U`
unsorted inside each column; this function sorts them before it returns the
matrices. Errors: `DimensionMismatch` for a non-square `A`;
`LinearAlgebra.SingularException` for a singular `A`.
"""
function extract_lu_factors(A::SparseMatrixCSC{Float64, <:Integer})::SparseLUFactors
    c = LUFactorsCache(A)
    f = lu_factors(c)
    finalize(c)
    return f
end

"""
    LUFactorsCache(A::SparseMatrixCSC{Float64, <:Integer}) -> LUFactorsCache

Analyze and factor `A` once (BTF off) and cache the factorization: the symbolic
handle, the numeric handle, the 0-based pattern of `A`, the raw extract buffers,
the sort permutations, and the factors. The epoch starts at 1. Errors:
`DimensionMismatch` for a non-square `A`; `LinearAlgebra.SingularException` for
a singular `A`.
"""
function LUFactorsCache(A::SparseMatrixCSC{Float64, <:Integer})
    n, _, ap, ai, ax, common, sym = _lu_factor_input(A, "LUFactorsCache")
    empty_factors = SparseLUFactors(
        SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
        SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
        Int[], Int[], Float64[],
    )
    c = LUFactorsCache(
        n, common, sym, NumericPtr32(C_NULL), 1, 0.0, ap, ai, ax,
        Cint[], Cint[], Float64[], Cint[], Cint[], Float64[], Cint[], Cint[], Float64[],
        Int[], Int[], empty_factors,
    )
    finalizer(_finalize_lu_factors_cache!, c)
    num = GC.@preserve ap ai ax klu_factor(
        pointer(ap), pointer(ai), pointer(ax), sym, common,
    )
    num == C_NULL && klu_throw(common[], "klu_factor (LUFactorsCache)")
    _install_factorization!(c, num)
    return c
end

"""
    same_pattern(c::LUFactorsCache, A::SparseMatrixCSC) -> Bool

`true` when `A` has the same size, column pointers, and row indices as the
pattern cached in `c`.
"""
function same_pattern(c::LUFactorsCache, A::SparseMatrixCSC)::Bool
    size(A) == (c.n, c.n) || return false
    length(rowvals(A)) == length(c.ai) || return false
    return _offset_pattern_equal(c.ap, getcolptr(A)) &&
           _offset_pattern_equal(c.ai, rowvals(A))
end

"""
    refactor_lu_factors!(c::LUFactorsCache, A::SparseMatrixCSC{Float64, <:Integer}) -> SparseLUFactors

Re-factor `A` on the cached pattern. Throws `ArgumentError` when `A` has a
different size or sparsity pattern than the cached factorization, and
`LinearAlgebra.SingularException` for a singular `A`. On an accepted refactor it
returns the same `SparseLUFactors` object as `lu_factors(c)` and leaves the epoch
unchanged; on a rejected refactor it runs a full `klu_factor`, replaces the
factors, and advances the epoch.
"""
function refactor_lu_factors!(
    c::LUFactorsCache,
    A::SparseMatrixCSC{Float64, <:Integer},
)::SparseLUFactors
    same_pattern(c, A) || throw(
        ArgumentError(
            "refactor_lu_factors!: A must have the same size and sparsity pattern as the cached factorization",
        ),
    )
    copyto!(c.ax, nonzeros(A))
    if _refactor_accepted!(c)
        return _accept_refactor!(c)
    end
    return _reject_refactor!(c)
end

# The bad-pivot rule, mirrored from the lean LU: accept the refactor only when
# `klu_refactor` succeeds and the reciprocal condition estimate of the new
# factorization stays above `LEAN_REJECT_RATIO * rcond0`.
function _refactor_accepted!(c::LUFactorsCache)::Bool
    ap, ai, ax = c.ap, c.ai, c.ax
    rc = GC.@preserve ap ai ax klu_refactor(
        pointer(ap), pointer(ai), pointer(ax), c.sym, c.num, c.common,
    )
    iszero(rc) && return false
    klu_rcond(c.sym, c.num, c.common)
    rcond = c.common[].rcond
    return isfinite(rcond) && rcond >= LEAN_REJECT_RATIO * c.rcond0
end

# Accepted refactor: extract into the kept buffers, write the values into the
# existing factors through the stored sort permutations, and copy the row scales.
function _accept_refactor!(c::LUFactorsCache)::SparseLUFactors
    _klu_extract!(
        c.common, c.num, c.sym, c.lp, c.li, c.lx, c.up, c.ui, c.ux, c.p, c.q, c.rs,
    )
    _write_sorted_values!(c.factors.L, c.lx, c.permL)
    _write_sorted_values!(c.factors.U, c.ux, c.permU)
    copyto!(c.factors.Rs, c.rs)
    return c.factors
end

# Rejected refactor: a full `klu_factor` on the kept symbolic handle, installed
# with new buffers, sort permutations and factors; the epoch advances.
function _reject_refactor!(c::LUFactorsCache)::SparseLUFactors
    ap, ai, ax = c.ap, c.ai, c.ax
    num = GC.@preserve ap ai ax klu_factor(
        pointer(ap), pointer(ai), pointer(ax), c.sym, c.common,
    )
    num == C_NULL && klu_throw(c.common[], "klu_factor (refactor_lu_factors!)")
    factors = _install_factorization!(c, num)
    c.epoch += 1
    return factors
end

"""
    lu_factors(c::LUFactorsCache) -> SparseLUFactors

The factors of the current factorization on `c`.
"""
function lu_factors(c::LUFactorsCache)::SparseLUFactors
    return c.factors
end

"""
    lu_epoch(c::LUFactorsCache) -> Int

The number of full `klu_factor` runs on `c`; it advances by one on every full
factorization and stays fixed on an accepted refactor.
"""
function lu_epoch(c::LUFactorsCache)::Int
    return c.epoch
end

# klu_extract fills each column's row indices in pivot order, not sorted; the
# transpose-copy round trip sorts every column.
function _sorted_lu_matrix(
    n::Int, colptr::Vector{Cint}, rowidx::Vector{Cint}, vals::Vector{Float64},
)
    M = SparseMatrixCSC(n, n, colptr .+ 1, rowidx .+ 1, vals)
    return copy(transpose(copy(transpose(M))))
end
