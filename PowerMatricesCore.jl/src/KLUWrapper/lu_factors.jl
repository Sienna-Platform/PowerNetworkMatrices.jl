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
    common::Ref{KluCommon}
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

# Layout check, buffer allocation, and one `klu_extract` of the current numeric
# factorization. Returns the raw buffers: L colptr, L row indices, L values,
# U colptr, U row indices, U values, row permutation p, column permutation q,
# row scale factors rs.
function _lu_extract_raw(
    common::Ref{KluCommon},
    num::NumericPtr32,
    sym::SymbolicPtr32,
    n::Int,
    n32::Cint,
)
    shead = unsafe_load(Ptr{KluSymbolicHead{Cint}}(sym))
    nhead = unsafe_load(Ptr{KluNumericHead{Cint}}(num))
    (shead.n == n32 && nhead.n == n32) || error(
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
    ok = GC.@preserve lp li lx up ui ux p q rs klu_extract(
        num, sym,
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Cint}(C_NULL),
        common,
    )
    ok == 1 || klu_throw(common[], "klu_extract")
    return lp, li, lx, up, ui, ux, p, q, rs
end

# The sort permutation of one raw extract buffer: sort a copy whose values are
# `1.0:nnz` and read the permutation from the sorted values. `perm[k]` is the
# index in the raw buffer of the entry that lands at sorted position `k`.
function _sort_permutation(n::Int, colptr::Vector{Cint}, rowidx::Vector{Cint})
    nnz = length(rowidx)
    vals = collect(1.0:nnz)
    sorted = _sorted_lu_matrix(n, colptr, rowidx, vals)
    return round.(Int, sorted.nzval)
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

# Free the KLU handles held by `cache`, leaving the Julia-side fields intact so
# the cache stays structurally valid. Idempotent: a second call hits the C_NULL
# guards. Mirrors `_finalize_klu_handles!` for `KLULinSolveCache`.
function _free_lu_factors_handles!(c::LUFactorsCache)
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

function _finalize_lu_factors_cache!(c::LUFactorsCache)
    _PROCESS_EXITING[] && return nothing
    _free_lu_factors_handles!(c)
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
    n, n32, ap, ai, ax, common, sym = _lu_factor_input(A, "extract_lu_factors")
    num = NumericPtr32(C_NULL)
    try
        num = GC.@preserve ap ai ax klu_factor(
            pointer(ap), pointer(ai), pointer(ax), sym, common,
        )
        num == C_NULL && klu_throw(common[], "klu_factor (extract_lu_factors)")
        lp, li, lx, up, ui, ux, p, q, rs = _lu_extract_raw(common, num, sym, n, n32)
        return SparseLUFactors(
            _sorted_lu_matrix(n, lp, li, lx),
            _sorted_lu_matrix(n, up, ui, ux),
            p .+ 1,
            q .+ 1,
            rs,
        )
    finally
        if num != C_NULL
            klu_free_numeric!(Ref(num), common)
        end
        klu_free_symbolic!(Ref(sym), common)
    end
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
    n, n32, ap, ai, ax, common, sym = _lu_factor_input(A, "LUFactorsCache")
    num = NumericPtr32(C_NULL)
    try
        num = GC.@preserve ap ai ax klu_factor(
            pointer(ap), pointer(ai), pointer(ax), sym, common,
        )
        num == C_NULL && klu_throw(common[], "klu_factor (LUFactorsCache)")
        lp, li, lx, up, ui, ux, p, q, rs = _lu_extract_raw(common, num, sym, n, n32)
        permL = _sort_permutation(n, lp, li)
        permU = _sort_permutation(n, up, ui)
        klu_rcond(sym, num, common)
        rcond0 = common[].rcond
        factors = SparseLUFactors(
            _sorted_lu_matrix(n, lp, li, lx),
            _sorted_lu_matrix(n, up, ui, ux),
            p .+ 1,
            q .+ 1,
            copy(rs),
        )
        c = LUFactorsCache(
            n, common, sym, num, 1, rcond0, ap, ai, ax,
            lp, li, lx, up, ui, ux, p, q, rs, permL, permU, factors,
        )
        finalizer(_finalize_lu_factors_cache!, c)
        return c
    catch
        if num != C_NULL
            klu_free_numeric!(Ref(num), common)
        end
        klu_free_symbolic!(Ref(sym), common)
        rethrow()
    end
end

"""
    same_pattern(c::LUFactorsCache, A::SparseMatrixCSC) -> Bool

`true` when `A` has the same size, column pointers, and row indices as the
pattern cached in `c`.
"""
function same_pattern(c::LUFactorsCache, A::SparseMatrixCSC)::Bool
    n = c.n
    if size(A, 1) != n || size(A, 2) != n
        return false
    end
    cp = getcolptr(A)
    rv = rowvals(A)
    if length(cp) != n + 1 || length(rv) != length(c.ai)
        return false
    end
    for j in 1:(n + 1)
        if cp[j] != c.ap[j] + 1
            return false
        end
    end
    for j in eachindex(rv)
        if rv[j] != c.ai[j] + 1
            return false
        end
    end
    return true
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
    lp, li, lx, up, ui, ux, p, q, rs =
        c.lp, c.li, c.lx, c.up, c.ui, c.ux, c.p, c.q, c.rs
    ok = GC.@preserve lp li lx up ui ux p q rs klu_extract(
        c.num, c.sym,
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Cint}(C_NULL),
        c.common,
    )
    ok == 1 || klu_throw(c.common[], "klu_extract (refactor_lu_factors!)")
    _write_sorted_values!(c.factors.L, lx, c.permL)
    _write_sorted_values!(c.factors.U, ux, c.permU)
    copyto!(c.factors.Rs, rs)
    return c.factors
end

# Rejected refactor: a full `klu_factor` on the kept symbolic handle; new buffers,
# sort permutations, and factors; `rcond0` updated; epoch advanced.
function _reject_refactor!(c::LUFactorsCache)::SparseLUFactors
    n = c.n
    ap, ai, ax = c.ap, c.ai, c.ax
    num = GC.@preserve ap ai ax klu_factor(
        pointer(ap), pointer(ai), pointer(ax), c.sym, c.common,
    )
    num == C_NULL && klu_throw(c.common[], "klu_factor (refactor_lu_factors!)")
    old = c.num
    c.num = num
    if old != C_NULL
        klu_free_numeric!(Ref(old), c.common)
    end
    lp, li, lx, up, ui, ux, p, q, rs = _lu_extract_raw(c.common, num, c.sym, n, Int32(n))
    permL = _sort_permutation(n, lp, li)
    permU = _sort_permutation(n, up, ui)
    klu_rcond(c.sym, num, c.common)
    factors = SparseLUFactors(
        _sorted_lu_matrix(n, lp, li, lx),
        _sorted_lu_matrix(n, up, ui, ux),
        p .+ 1,
        q .+ 1,
        copy(rs),
    )
    c.lp, c.li, c.lx = lp, li, lx
    c.up, c.ui, c.ux = up, ui, ux
    c.p, c.q, c.rs = p, q, rs
    c.permL, c.permU = permL, permU
    c.rcond0 = c.common[].rcond
    c.factors = factors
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
