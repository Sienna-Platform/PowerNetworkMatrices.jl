import SparseArrays: SparseMatrixCSC, getcolptr, rowvals, nonzeros

# What the next `factor!` does first.
@enum _OrderState _TRY_STATIC _TRY_KEPT _NO_ORDER

# The factors that `solve!` reads.
@enum _FactorSource _NOT_FACTORED _STATIC_FACTOR _KLU_FACTOR

"""
    KLULinSolveCache{Tv, Ti}

The KLU [`LinearSolverCache`](@ref), for `Tv` in `Float64`, `ComplexF64` and `Ti` in
`Int32`, `Int64`. Build it with `LinearSolverCache(KLUSolver(), A)`. The sparsity pattern
of `A` is fixed at construction.

A cache reuses pivots, and tests them in each [`factor!`](@ref):

  - a static order from [`remember_order!`](@ref) (`Float64` only, see `lean_lu.jl`);
  - else the pivots of the last `klu_factor` of the same sequence, through `klu_refactor`.

A pivot ratio below `LEAN_REJECT_RATIO` times the ratio of the factorization that selected
the pivots, or below `eps(Float64)`, rejects them. The test is not a bound on the error of a
solution.
"""
mutable struct KLULinSolveCache{
    Tv <: Union{Float64, ComplexF64},
    Ti <: Union{Int32, Int64},
} <: LinearSolverCache
    # 0-based pattern. It is never written after construction, so workers share it.
    const colptr::Vector{Ti}
    const rowval::Vector{Ti}
    # `Base.RefValue{KluLCommon}` for Int64 or `Base.RefValue{KluCommon}` for Int32.
    # A union of the two concrete types keeps reads of the field type stable and
    # does not add a third type parameter.
    const common::Union{Base.RefValue{KluCommon}, Base.RefValue{KluLCommon}}
    # Opaque Symbolic/Numeric pointers. `Ptr{Cvoid}` is safe: each callsite
    # threads through the typed `SymbolicPtr` / `SymbolicPtr32` (resp.
    # Numeric) at the ccall boundary; on the Julia side the values are
    # treated as black boxes by every consumer. `symbolic` is C_NULL until a KLU
    # factorization needs it.
    symbolic::Ptr{Cvoid}
    numeric::Ptr{Cvoid}
    # Bounded reusable scratch for `solve_sparse!`. Lazy-grown on first call so
    # the wrapper's working set stays O(n*block) instead of O(n*nrhs); see
    # `solve_sparse_rhs.jl`.
    scratch::Matrix{Tv}
    col_map::Vector{Ti}
    # Task inside a method; see `_with_owner`.
    const owner::Threads.Atomic{UInt}
    # The held static order, empty when there is none. A plan never changes after it is
    # made; `worker_cache` reads this field from other tasks.
    @atomic held::LeanLUPlan
    # `held`, with the column exchanges `exchanged` of this sequence.
    active::LeanLUPlan
    const exchanged::Vector{Tuple{Int, Int}}
    const column_seen::Vector{Bool}
    # Values of the static factor, allocated at the first static factorization.
    vals::LeanLUValues
    next::_OrderState
    source::_FactorSource
    # `klu_rcond` of the last `klu_factor`.
    baseline::Float64
    # Counts the `klu_factor` calls. `LUFactorExtractor` compares it.
    factor_epoch::Int
    # Counts each change of the current factors. A reader of a copy of the factors compares
    # it to find out that the copy is stale.
    value_epoch::Int
end

@inline _dim(cache::KLULinSolveCache{Tv, Ti}) where {Tv, Ti} =
    Ti(length(cache.colptr) - 1)

Base.size(cache::KLULinSolveCache) = (n = Int(_dim(cache)); (n, n))
Base.size(cache::KLULinSolveCache, d::Integer) =
    d <= 2 ? Int(_dim(cache)) : 1
Base.eltype(::Type{KLULinSolveCache{Tv, Ti}}) where {Tv, Ti} = Tv

"""
    is_factored(cache::KLULinSolveCache) -> Bool

Return `true` when `cache` has factors that `solve!` can use: after a successful
`factor!`, until the next `remember_order!`, `start_sequence!` or `finalize`.
"""
is_factored(cache::KLULinSolveCache) = cache.source != _NOT_FACTORED

# ---------------------------------------------------------------------------
# Type-paired dispatch helpers — (Tv, Ti) → libklu entry point
# ---------------------------------------------------------------------------

# Map Ti to its concrete `klu_common` struct type.
@inline _common_type(::Type{Int32}) = KluCommon
@inline _common_type(::Type{Int64}) = KluLCommon

@inline _common(c::KLULinSolveCache{Tv, Int32}) where {Tv} =
    c.common::Base.RefValue{KluCommon}
@inline _common(c::KLULinSolveCache{Tv, Int64}) where {Tv} =
    c.common::Base.RefValue{KluLCommon}

# `klu_defaults` initializer.
@inline _defaults!(::Type{Int32}, common::Ref) = klu_defaults!(common)
@inline _defaults!(::Type{Int64}, common::Ref) = klu_l_defaults!(common)

# `klu_analyze` returns the symbolic handle. n is widened to `Ti` so the
# C argument width matches.
@inline _analyze_call(::Type{Int32}, n, ap, ai, common) =
    klu_analyze(Cint(n), ap, ai, common)
@inline _analyze_call(::Type{Int64}, n, ap, ai, common) =
    klu_l_analyze(Int64(n), ap, ai, common)

# `klu_free_symbolic` — takes the opaque pointer ref and the common ref.
# `sym_ref` is a `Ref{Ptr{Cvoid}}` on the Julia side; we reinterpret it
# to the typed `SymbolicPtr` / `SymbolicPtr32` at the ccall site so libklu
# sees the right pointer width.
@inline function _free_symbolic!(::Type{Int32}, sym_ref::Ref{Ptr{Cvoid}}, common::Ref)
    typed = Ref(reinterpret(SymbolicPtr32, sym_ref[]))
    klu_free_symbolic!(typed, common)
    sym_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end
@inline function _free_symbolic!(::Type{Int64}, sym_ref::Ref{Ptr{Cvoid}}, common::Ref)
    typed = Ref(reinterpret(SymbolicPtr, sym_ref[]))
    klu_l_free_symbolic!(typed, common)
    sym_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end

# `klu_factor` — returns the numeric handle as a typed pointer; we
# reinterpret to `Ptr{Cvoid}` for storage. Dispatch on both Tv and Ti.
@inline function _factor_call(::Type{Float64}, ::Type{Int32}, ap, ai, ax, sym, common)
    return reinterpret(
        Ptr{Cvoid},
        klu_factor(ap, ai, ax, reinterpret(SymbolicPtr32, sym), common),
    )
end
@inline function _factor_call(::Type{Float64}, ::Type{Int64}, ap, ai, ax, sym, common)
    return reinterpret(
        Ptr{Cvoid},
        klu_l_factor(ap, ai, ax, reinterpret(SymbolicPtr, sym), common),
    )
end
@inline function _factor_call(
    ::Type{ComplexF64},
    ::Type{Int32},
    ap,
    ai,
    ax,
    sym,
    common,
)
    return reinterpret(
        Ptr{Cvoid},
        klu_z_factor(ap, ai, ax, reinterpret(SymbolicPtr32, sym), common),
    )
end
@inline function _factor_call(
    ::Type{ComplexF64},
    ::Type{Int64},
    ap,
    ai,
    ax,
    sym,
    common,
)
    return reinterpret(
        Ptr{Cvoid},
        klu_zl_factor(ap, ai, ax, reinterpret(SymbolicPtr, sym), common),
    )
end

@inline function _refactor_call(
    ::Type{Float64},
    ::Type{Int32},
    ap,
    ai,
    ax,
    sym,
    num,
    common,
)
    return klu_refactor(
        ap, ai, ax,
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        common,
    )
end
@inline function _refactor_call(
    ::Type{Float64},
    ::Type{Int64},
    ap,
    ai,
    ax,
    sym,
    num,
    common,
)
    return klu_l_refactor(
        ap, ai, ax,
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        common,
    )
end
@inline function _refactor_call(
    ::Type{ComplexF64},
    ::Type{Int32},
    ap,
    ai,
    ax,
    sym,
    num,
    common,
)
    return klu_z_refactor(
        ap, ai, ax,
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        common,
    )
end
@inline function _refactor_call(
    ::Type{ComplexF64},
    ::Type{Int64},
    ap,
    ai,
    ax,
    sym,
    num,
    common,
)
    return klu_zl_refactor(
        ap, ai, ax,
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        common,
    )
end

@inline function _solve_call(
    ::Type{Float64},
    ::Type{Int32},
    sym,
    num,
    n,
    nrhs,
    b,
    common,
)
    return klu_solve(
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        Cint(n), Cint(nrhs), b, common,
    )
end
@inline function _solve_call(
    ::Type{Float64},
    ::Type{Int64},
    sym,
    num,
    n,
    nrhs,
    b,
    common,
)
    return klu_l_solve(
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        Int64(n), Int64(nrhs), b, common,
    )
end
@inline function _solve_call(
    ::Type{ComplexF64},
    ::Type{Int32},
    sym,
    num,
    n,
    nrhs,
    b,
    common,
)
    return klu_z_solve(
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        Cint(n), Cint(nrhs), b, common,
    )
end
@inline function _solve_call(
    ::Type{ComplexF64},
    ::Type{Int64},
    sym,
    num,
    n,
    nrhs,
    b,
    common,
)
    return klu_zl_solve(
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        Int64(n), Int64(nrhs), b, common,
    )
end

@inline function _tsolve_call(
    ::Type{Float64},
    ::Type{Int32},
    sym,
    num,
    n,
    nrhs,
    b,
    common;
    conjugate::Bool = false,
)
    return klu_tsolve(
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        Cint(n), Cint(nrhs), b, common,
    )
end
@inline function _tsolve_call(
    ::Type{Float64},
    ::Type{Int64},
    sym,
    num,
    n,
    nrhs,
    b,
    common;
    conjugate::Bool = false,
)
    return klu_l_tsolve(
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        Int64(n), Int64(nrhs), b, common,
    )
end
@inline function _tsolve_call(
    ::Type{ComplexF64},
    ::Type{Int32},
    sym,
    num,
    n,
    nrhs,
    b,
    common;
    conjugate::Bool = false,
)
    return klu_z_tsolve(
        reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num),
        Cint(n), Cint(nrhs), b, Cint(conjugate), common,
    )
end
@inline function _tsolve_call(
    ::Type{ComplexF64},
    ::Type{Int64},
    sym,
    num,
    n,
    nrhs,
    b,
    common;
    conjugate::Bool = false,
)
    return klu_zl_tsolve(
        reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num),
        Int64(n), Int64(nrhs), b, Cint(conjugate), common,
    )
end

@inline function _free_numeric!(
    ::Type{Float64},
    ::Type{Int32},
    num_ref::Ref{Ptr{Cvoid}},
    common::Ref,
)
    typed = Ref(reinterpret(NumericPtr32, num_ref[]))
    klu_free_numeric!(typed, common)
    num_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end
@inline function _free_numeric!(
    ::Type{Float64},
    ::Type{Int64},
    num_ref::Ref{Ptr{Cvoid}},
    common::Ref,
)
    typed = Ref(reinterpret(NumericPtr, num_ref[]))
    klu_l_free_numeric!(typed, common)
    num_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end
@inline function _free_numeric!(
    ::Type{ComplexF64},
    ::Type{Int32},
    num_ref::Ref{Ptr{Cvoid}},
    common::Ref,
)
    typed = Ref(reinterpret(NumericPtr32, num_ref[]))
    klu_z_free_numeric!(typed, common)
    num_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end
@inline function _free_numeric!(
    ::Type{ComplexF64},
    ::Type{Int64},
    num_ref::Ref{Ptr{Cvoid}},
    common::Ref,
)
    typed = Ref(reinterpret(NumericPtr, num_ref[]))
    klu_zl_free_numeric!(typed, common)
    num_ref[] = reinterpret(Ptr{Cvoid}, typed[])
    return nothing
end

# Float64 only.
@inline _condest_call(::Type{Int32}, ap, ax, sym, num, common) =
    klu_condest(
        ap,
        ax,
        reinterpret(SymbolicPtr32, sym),
        reinterpret(NumericPtr32, num),
        common,
    )
@inline _condest_call(::Type{Int64}, ap, ax, sym, num, common) =
    klu_l_condest(
        ap,
        ax,
        reinterpret(SymbolicPtr, sym),
        reinterpret(NumericPtr, num),
        common,
    )

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

function _new_cache(
    ::Type{Tv}, colptr::Vector{Ti}, rowval::Vector{Ti}, btf::Cint,
) where {Tv, Ti}
    common = Ref(_common_type(Ti)())
    _defaults!(Ti, common)
    common[].btf = btf
    n = length(colptr) - 1
    cache = KLULinSolveCache{Tv, Ti}(
        colptr, rowval, common, Ptr{Cvoid}(C_NULL), Ptr{Cvoid}(C_NULL),
        Matrix{Tv}(undef, 0, 0), Ti[], Threads.Atomic{UInt}(0),
        _NO_LEAN_PLAN, _NO_LEAN_PLAN, Tuple{Int, Int}[], zeros(Bool, n),
        _NO_LEAN_VALUES, _NO_ORDER, _NOT_FACTORED, 0.0, 0, 0,
    )
    finalizer(_finalize_klu_handles!, cache)
    return cache
end

"""
    KLULinSolveCache(A; btf = true)

A cache for the pattern of the square sparse matrix `A`, without a factorization.
`btf = false` makes KLU factor `A` as one block.

A finalizer frees the libklu handles on GC (but not at process exit, where the OS reclaims
them); `finalize(cache)` frees them at once.
"""
function KLULinSolveCache(
    A::SparseMatrixCSC{Tv, Ti};
    btf::Bool = true,
) where {Tv <: Union{Float64, ComplexF64}, Ti <: Union{Int32, Int64}}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    colptr = Vector{Ti}(getcolptr(A)) .- one(Ti)
    rowval = Vector{Ti}(rowvals(A)) .- one(Ti)
    return _new_cache(Tv, colptr, rowval, Cint(btf))
end

"""
    LinearSolverCache(backend::LinearSolverType, A; single_block = false)

A cache on `backend` for the pattern of `A`, without a factorization.
`single_block = true` makes KLU factor `A` as one block, which `HalfSolves` needs.
"""
function LinearSolverCache(::KLUSolver, A::SparseMatrixCSC; single_block::Bool = false)
    return KLULinSolveCache(A; btf = !single_block)
end

"""
    worker_cache(F) -> F2

A cache for a second task, with the pattern and the held order of `F`. It does not take
ownership of `F`, so tasks can call it while another task uses `F`.
"""
function worker_cache(F::KLULinSolveCache{Tv, Ti}) where {Tv, Ti}
    held = @atomic F.held
    worker = _new_cache(Tv, F.colptr, F.rowval, _common(F)[].btf)
    @atomic worker.held = held
    _begin_sequence!(worker, (), false)
    return worker
end

"""
    _ensure_scratch!(cache, block) -> Nothing

Ensure `cache.scratch` is at least `n × block` and `cache.col_map` length
`block`. Grows in place; reuses across `solve_sparse!` calls.
"""
@inline function _ensure_scratch!(
    cache::KLULinSolveCache{Tv, Ti},
    block::Int,
) where {Tv, Ti}
    n = Int(_dim(cache))
    s = cache.scratch
    if size(s, 1) != n || size(s, 2) < block
        cache.scratch = Matrix{Tv}(undef, n, block)
    end
    if length(cache.col_map) < block
        resize!(cache.col_map, block)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Handles
# ---------------------------------------------------------------------------

function _drop_numeric!(cache::KLULinSolveCache{Tv, Ti}) where {Tv, Ti}
    if cache.numeric != C_NULL
        num_ref = Ref(cache.numeric)
        _free_numeric!(Tv, Ti, num_ref, _common(cache))
        cache.numeric = num_ref[]
    end
    return nothing
end

# Free the libklu handles. The pattern and the held order stay, so the cache can factor
# again. Idempotent.
function _free_klu_handles!(cache::KLULinSolveCache{Tv, Ti}) where {Tv, Ti}
    cache.source = _NOT_FACTORED
    cache.value_epoch += 1
    if cache.next == _TRY_KEPT
        cache.next = _NO_ORDER
    end
    _drop_numeric!(cache)
    if cache.symbolic != C_NULL
        sym_ref = Ref(cache.symbolic)
        _free_symbolic!(Ti, sym_ref, _common(cache))
        cache.symbolic = sym_ref[]
    end
    return nothing
end

function _finalize_klu_handles!(cache::KLULinSolveCache)
    _PROCESS_EXITING[] && return nothing
    _free_klu_handles!(cache)
    return nothing
end

Base.finalize(cache::KLULinSolveCache) = _free_klu_handles!(cache)

# `deepcopy` is unsafe: it would bit-copy the raw libklu `symbolic`/`numeric`
# pointers, aliasing one factorization across two finalizer-owning caches (a
# double-free/use-after-free). Throw so the caller shares the owning matrix by
# reference instead; the backtrace names the offending site.
function Base.deepcopy_internal(::KLULinSolveCache, ::IdDict)
    error(
        "deepcopy of a KLULinSolveCache is unsafe and was attempted: the cache holds " *
        "raw libklu Symbolic/Numeric pointers that deepcopy would alias by value, " *
        "causing a double-free / use-after-free of the factorization (KLU_INVALID or " *
        "SIGSEGV). Share the owning Virtual matrix by reference instead of deepcopying " *
        "it. The backtrace identifies the offending call site.",
    )
end

# ---------------------------------------------------------------------------
# Pattern
# ---------------------------------------------------------------------------

# `zero_based[i] + 1 == one_based[i]` for every i, without writing either array. No early
# exit: the branch-free reduction vectorizes, and a mismatch is the rare (error) case.
function _offset_pattern_equal(
    zero_based::Vector{Ti},
    one_based::AbstractVector{<:Integer},
) where {Ti}
    ok = true
    @inbounds @simd for i in eachindex(zero_based, one_based)
        ok &= zero_based[i] + one(Ti) == one_based[i]
    end
    return ok
end

function _check_matrix(cache::KLULinSolveCache, A::SparseMatrixCSC, op::AbstractString)
    n = Int(_dim(cache))
    size(A) == (n, n) || throw(
        DimensionMismatch("Cannot $op: cache is $(n)×$(n) but A is $(size(A))."),
    )
    Acolptr = getcolptr(A)
    Arowval = rowvals(A)
    (
        length(Acolptr) == length(cache.colptr) &&
        length(Arowval) == length(cache.rowval) &&
        length(nonzeros(A)) == length(cache.rowval) &&
        _offset_pattern_equal(cache.colptr, Acolptr) &&
        _offset_pattern_equal(cache.rowval, Arowval)
    ) || throw(ArgumentError("Cannot $op: matrix has different sparsity structure."))
    return nothing
end

# ---------------------------------------------------------------------------
# Orders and sequences
# ---------------------------------------------------------------------------

"""
    remember_order!(F, A; last_columns = Int[]) -> F

Make an elimination order from `A` and hold it in `F`. It replaces the held order. The
columns in `last_columns` are eliminated last, in that order; the other columns come first.
`F` is not factored after the call, and a new sequence starts.

A backend without a static order only checks the arguments. Throws `ArgumentError` for an
index out of range or a duplicate in `last_columns`, and `SingularException` when `A` is
singular; the earlier held order then stays.
"""
function remember_order!(
    F::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti};
    last_columns::AbstractVector{<:Integer} = Int[],
) where {Tv, Ti}
    return _with_owner(F) do
        _check_matrix(F, A, "remember_order!")
        _check_last_columns(Int(_dim(F)), last_columns)
        _make_order!(F, A, last_columns)
        _begin_sequence!(F, (), false)
        return F
    end
end

# ComplexF64 has no static order.
_make_order!(::KLULinSolveCache{ComplexF64}, ::SparseMatrixCSC, last_columns) = nothing

function _make_order!(
    F::KLULinSolveCache{Float64}, A::SparseMatrixCSC{Float64}, last_columns,
)
    _check_finite(nonzeros(A))
    plan = build_lean_plan(A, last_columns)
    @atomic F.held = plan
    return nothing
end

"""
    start_sequence!(F; exchange = (), fresh = false) -> F

Start the matrices of one solve on the held order. The results then depend, bit for bit,
only on this order, the arguments and the matrices that follow. `F` is not factored after
the call.

`exchange` lists pairs of columns that exchange their roles until the next sequence. A pair
whose columns differ in pattern stays in place; the pivot test judges the result.
`fresh = true` ignores the held order for this sequence.
"""
function start_sequence!(F::KLULinSolveCache; exchange = (), fresh::Bool = false)
    return _with_owner(F) do
        fresh && !isempty(exchange) &&
            throw(
                ArgumentError("start_sequence!: fresh = true takes no exchange."),
            )
        _check_exchange(F, exchange)
        _begin_sequence!(F, exchange, fresh)
        return F
    end
end

function _check_exchange(F::KLULinSolveCache, exchange)
    n = Int(_dim(F))
    seen = fill!(F.column_seen, false)
    for (a, b) in exchange
        (1 <= a <= n && 1 <= b <= n) || throw(
            ArgumentError("start_sequence!: the pair ($a, $b) is outside 1:$n."),
        )
        (a != b && !seen[a] && !seen[b]) || throw(
            ArgumentError("start_sequence!: a column of ($a, $b) is in two places."),
        )
        seen[a] = true
        seen[b] = true
    end
    return nothing
end

function _begin_sequence!(F::KLULinSolveCache, exchange, fresh::Bool)
    F.source = _NOT_FACTORED
    F.value_epoch += 1
    held = @atomic F.held
    if fresh || iszero(held.n)
        F.next = _NO_ORDER
    else
        _install_exchange!(F, held, exchange)
        F.next = _TRY_STATIC
    end
    return nothing
end

# The one exchange rule: columns `a` and `b` exchange places only if they have the same
# pattern.
function _same_column_pattern(plan::LeanLUPlan, a::Integer, b::Integer)
    cp = plan.a_colptr
    ra = cp[a]:(cp[a + 1] - 1)
    rb = cp[b]:(cp[b + 1] - 1)
    length(ra) == length(rb) || return false
    return view(plan.a_rowval, ra) == view(plan.a_rowval, rb)
end

# True when `F.active` is `held` with the pairs of `exchange`. `p` is shared by a plan and
# its exchanged forms, so it identifies the held order.
function _exchange_installed(F::KLULinSolveCache, held::LeanLUPlan, exchange)
    F.active.p === held.p || return false
    applied = F.exchanged
    k = 0
    for (a, b) in exchange
        _same_column_pattern(held, a, b) || continue
        k += 1
        (k <= length(applied) && applied[k] == (Int(a), Int(b))) || return false
    end
    return k == length(applied)
end

function _install_exchange!(F::KLULinSolveCache, held::LeanLUPlan, exchange)
    _exchange_installed(F, held, exchange) && return nothing
    if F.active.p !== held.p
        F.vals = _NO_LEAN_VALUES
    end
    empty!(F.exchanged)
    q = copy(held.q)
    for (a, b) in exchange
        _same_column_pattern(held, a, b) || continue
        ia = findfirst(==(a), q)
        ib = findfirst(==(b), q)
        q[ia] = b
        q[ib] = a
        push!(F.exchanged, (Int(a), Int(b)))
    end
    if isempty(F.exchanged)
        F.active = held
    else
        F.active = _with_column_order(held, q)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Factorization
# ---------------------------------------------------------------------------

"""
    factor!(F, A) -> Pivoting.Value

Factor `A`, which has the pattern of `F`, and test the pivots:

  - `REUSED`: the current pivots passed. The call does not allocate.
  - `REPLACED`: they failed. The call selected new pivots, which stay until the next
    sequence.
  - `FRESH`: there were no pivots to test.

Throws `DimensionMismatch` or `ArgumentError` for another size or pattern, and the present
factor stays. Throws `ArgumentError` for a `NaN` or `Inf` in `A` where the call selects new
pivots, and `SingularException` when new pivots also fail; `F` then has no factor.
"""
function factor!(
    F::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
)::Pivoting.Value where {Tv, Ti}
    return _with_owner(F) do
        _check_matrix(F, A, "factor!")
        F.value_epoch += 1
        F.source = _NOT_FACTORED
        state = F.next
        nzval = nonzeros(A)
        if state == _TRY_STATIC
            _static_factor!(F, nzval) && return Pivoting.REUSED
        elseif state == _TRY_KEPT
            _kept_factor!(F, nzval) && return Pivoting.REUSED
        end
        _new_pivots!(F, nzval)
        if state == _NO_ORDER
            return Pivoting.FRESH
        end
        return Pivoting.REPLACED
    end
end

# The pivot test. `reference` is the ratio of the factorization that selected the pivots. A
# nearly singular matrix gives a reference that accepts almost all pivots, so there is also an
# absolute limit: below `eps(Float64)` the pivots differ by more than the precision of the
# values. `false` for a `NaN` ratio.
function _pivots_pass(ratio::Float64, reference::Float64)
    return ratio >= max(LEAN_REJECT_RATIO * reference, eps(Float64))
end

_static_factor!(::KLULinSolveCache{ComplexF64}, nzval) = false

function _static_factor!(F::KLULinSolveCache{Float64}, nzval::Vector{Float64})
    plan = F.active
    if F.vals === _NO_LEAN_VALUES
        F.vals = LeanLUValues(plan)
    end
    ratio = lean_refactor!(F.vals, plan, nzval)
    _pivots_pass(ratio, plan.rcond0) || return false
    F.source = _STATIC_FACTOR
    return true
end

function _kept_factor!(F::KLULinSolveCache{Tv, Ti}, nzval::Vector{Tv}) where {Tv, Ti}
    common = _common(F)
    ok = GC.@preserve F nzval _refactor_call(
        Tv, Ti, pointer(F.colptr), pointer(F.rowval), pointer(nzval),
        F.symbolic, F.numeric, common,
    )
    isone(ok) || return false
    r = _rcond!(F)
    _pivots_pass(r, F.baseline) || return false
    F.source = _KLU_FACTOR
    return true
end

function _check_finite(nzval::AbstractVector)
    all(isfinite, nzval) ||
        throw(ArgumentError("the matrix holds a NaN or an Inf."))
    return nothing
end

function _analyze!(cache::KLULinSolveCache{Tv, Ti}) where {Tv, Ti}
    common = _common(cache)
    sym = GC.@preserve cache _analyze_call(
        Ti, _dim(cache), pointer(cache.colptr), pointer(cache.rowval), common,
    )
    sym == C_NULL && klu_throw(common[], "klu_analyze")
    cache.symbolic = reinterpret(Ptr{Cvoid}, sym)
    return nothing
end

function _new_pivots!(F::KLULinSolveCache{Tv, Ti}, nzval::Vector{Tv}) where {Tv, Ti}
    # Stays when this call throws.
    F.next = _NO_ORDER
    _check_finite(nzval)
    _drop_numeric!(F)
    F.symbolic == C_NULL && _analyze!(F)
    common = _common(F)
    num = GC.@preserve F nzval _factor_call(
        Tv, Ti, pointer(F.colptr), pointer(F.rowval), pointer(nzval), F.symbolic, common,
    )
    num == C_NULL && klu_throw(common[], "klu_factor")
    F.numeric = num
    r = _rcond!(F)
    if !(isfinite(r) && r > 0.0)
        _drop_numeric!(F)
        throw(LinearAlgebra.SingularException(0))
    end
    F.baseline = r
    F.factor_epoch += 1
    F.next = _TRY_KEPT
    F.source = _KLU_FACTOR
    return nothing
end

"""The count of `klu_factor` calls that made a new numeric factorization for `cache`.
A `klu_refactor` and a static factorization do not change it."""
factor_epoch(cache::KLULinSolveCache) = cache.factor_epoch

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

"""
    condest!(F, A) -> Float64

The estimate of the 1-norm condition number from libklu's `klu_condest`. `A` must be the
matrix of the last `factor!`. Cost is about two solves. `Float64` only.

`klu_condest` cannot read a static factor. The call then factors `A` in a temporary cache,
which it frees before it returns, and does not change `F`.
"""
function condest!(
    cache::KLULinSolveCache{Float64, Ti},
    A::SparseMatrixCSC{Float64, Ti},
) where {Ti}
    return _with_owner(cache) do
        is_factored(cache) || error("condest!: cache must be factored before condest.")
        _check_matrix(cache, A, "condest!")
        cache.source == _STATIC_FACTOR && return _temporary_condest(cache, A)
        return _condest!(cache, nonzeros(A))
    end
end

function _temporary_condest(
    cache::KLULinSolveCache{Float64, Ti},
    A::SparseMatrixCSC{Float64, Ti},
) where {Ti}
    pivoted = _new_cache(Float64, cache.colptr, cache.rowval, _common(cache)[].btf)
    try
        factor!(pivoted, A)
        return _condest!(pivoted, nonzeros(A))
    finally
        finalize(pivoted)
    end
end

function _condest!(cache::KLULinSolveCache{Float64, Ti}, ax::Vector{Float64}) where {Ti}
    common = _common(cache)
    ok = GC.@preserve cache ax _condest_call(
        Ti,
        pointer(cache.colptr),
        pointer(ax),
        cache.symbolic,
        cache.numeric,
        common,
    )
    isone(ok) || klu_throw(common[], "klu_condest")
    return Float64(common[].condest)
end

function _require_klu_numeric(cache::KLULinSolveCache, op::AbstractString)
    cache.source == _STATIC_FACTOR && error(
        "$op: the current factorization has a static order, which supports solve! only.",
    )
    cache.source == _KLU_FACTOR || error("$op: the cache has no KLU factorization.")
    return nothing
end

# True when `L`, `U`, `p`, `q` and `Rs` describe the whole current factorization: a static
# factor, or a KLU numeric factorization of one BTF block.
function _has_single_block(cache::KLULinSolveCache{Float64, Ti})::Bool where {Ti}
    cache.source == _STATIC_FACTOR && return true
    cache.source == _KLU_FACTOR || return false
    head = GC.@preserve cache unsafe_load(Ptr{KluSymbolicHead{Ti}}(cache.symbolic))
    return isone(head.nblocks) && iszero(head.nzoff)
end

"""
    _factor_stats(cache) -> (lnz, unz, nzoff, nblocks, flops)

Fill and work of the cache's current KLU numeric factorization: entries of L and U (each
including its diagonal, summed over the BTF blocks), entries of the off-diagonal BTF
blocks, the number of blocks, and `klu_flops`'s flop count.
"""
function _factor_stats(cache::KLULinSolveCache{Float64, Ti}) where {Ti}
    return _with_owner(cache) do
        _require_klu_numeric(cache, "_factor_stats")
        common = _common(cache)
        stats = GC.@preserve cache begin
            ok = _flops_call(Ti, cache.symbolic, cache.numeric, common)
            isone(ok) || klu_throw(common[], "klu_flops")
            shead = unsafe_load(Ptr{KluSymbolicHead{Ti}}(cache.symbolic))
            nhead = unsafe_load(Ptr{KluNumericHead{Ti}}(cache.numeric))
            (
                lnz = Int(nhead.lnz),
                unz = Int(nhead.unz),
                nzoff = Int(shead.nzoff),
                nblocks = Int(shead.nblocks),
                flops = Float64(common[].flops),
            )
        end
        return stats
    end
end

@inline _flops_call(::Type{Int32}, sym, num, common::Ref{KluCommon}) =
    klu_flops(reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num), common)
@inline _flops_call(::Type{Int64}, sym, num, common::Ref{KluLCommon}) =
    klu_l_flops(reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num), common)

@inline _rcond_call(::Type{Float64}, ::Type{Int32}, sym, num, common) =
    klu_rcond(reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num), common)
@inline _rcond_call(::Type{Float64}, ::Type{Int64}, sym, num, common) =
    klu_l_rcond(reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num), common)
@inline _rcond_call(::Type{ComplexF64}, ::Type{Int32}, sym, num, common) =
    klu_z_rcond(reinterpret(SymbolicPtr32, sym), reinterpret(NumericPtr32, num), common)
@inline _rcond_call(::Type{ComplexF64}, ::Type{Int64}, sym, num, common) =
    klu_zl_rcond(reinterpret(SymbolicPtr, sym), reinterpret(NumericPtr, num), common)

# min|pivot| / max|pivot| of the KLU numeric factorization.
function _rcond!(cache::KLULinSolveCache{Tv, Ti})::Float64 where {Tv, Ti}
    common = _common(cache)
    ok = GC.@preserve cache _rcond_call(Tv, Ti, cache.symbolic, cache.numeric, common)
    isone(ok) || klu_throw(common[], "klu_rcond")
    return common[].rcond
end

# ---------------------------------------------------------------------------
# Old names. They stay until their callers use `factor!`.
# ---------------------------------------------------------------------------

function symbolic_factor!(
    cache::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
) where {Tv, Ti}
    _check_matrix(cache, A, "symbolic_factor!")
    return start_sequence!(cache; fresh = true)
end

function symbolic_refactor!(
    cache::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
) where {Tv, Ti}
    _check_matrix(cache, A, "symbolic_refactor!")
    return cache
end

function numeric_refactor!(
    cache::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
) where {Tv, Ti}
    factor!(cache, A)
    return cache
end

function full_factor!(
    cache::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
) where {Tv, Ti}
    start_sequence!(cache; fresh = true)
    return numeric_refactor!(cache, A)
end

full_refactor!(
    cache::KLULinSolveCache{Tv, Ti},
    A::SparseMatrixCSC{Tv, Ti},
) where {Tv, Ti} = numeric_refactor!(cache, A)

"""
    klu_factorize(A; btf = true) -> KLULinSolveCache

Build a cache for `A` and factor `A`.
"""
function klu_factorize(
    A::SparseMatrixCSC{Tv, Ti};
    btf::Bool = true,
) where {Tv <: Union{Float64, ComplexF64}, Ti <: Union{Int32, Int64}}
    return numeric_refactor!(KLULinSolveCache(A; btf = btf), A)
end
