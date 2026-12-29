# One lock for the library: concurrent libSparse calls have crashed.
const _ACCELERATE_LOCK = ReentrantLock()

"""
The Apple Accelerate [`LinearSolverCache`](@ref): a libSparse LU of a general sparse matrix,
with threshold partial pivoting and Inf-norm equilibration scaling. The element type `T` is
`Float64` or `ComplexF64`. `solve_sparse!` supports `Float64` only. It needs macOS 15.5 or
newer (see `linalg_settings.jl`).

The symbolic analysis depends only on the pattern, so the cache keeps it between two calls of
`factor!`. Each `factor!` selects new pivots.
"""
mutable struct AAFactorCache{T <: Union{Float64, ComplexF64}} <: PivotingCache{T}
    # 0-based pattern in the integer types of Apple. It is never written after construction,
    # so workers share it.
    const columnStarts::Vector{Clong}
    const rowIndices::Vector{Cint}
    # A copy of the values of the last factored matrix.
    const nzval::Vector{T}
    const n::Int
    symbolic::SparseOpaqueSymbolicFactorization
    numeric::SparseOpaqueFactorization_t
    # Bounded reusable scratch for `solve_sparse!`. Lazy-grown on first call.
    scratch::Matrix{T}
    col_map::Vector{Int}
    # Reusable libSparse solve workspace. Sized to
    # `static + nrhs * per_rhs` bytes; supplied to the workspace-aware
    # `SparseSolve` overloads so libSparse does not malloc/free per call.
    # Float64 storage chosen for 16-byte alignment; length is in Float64s.
    solve_workspace::Vector{Float64}
    # Scaling method passed to libSparse at numeric-factor time.
    # `SparseScalingEquilibriationInf` reduces fill on near-symmetric matrices.
    const scaling::SparseScaling_t
    const column_seen::Vector{Bool}
    # Task inside a method; see `_with_owner`.
    const owner::Threads.Atomic{UInt}
end

_library_lock(::AAFactorCache) = _ACCELERATE_LOCK

@inline _dim(cache::AAFactorCache) = cache.n

Base.size(cache::AAFactorCache) = (cache.n, cache.n)
function Base.size(cache::AAFactorCache, d::Integer)
    if d <= 2
        return cache.n
    else
        return 1
    end
end
Base.eltype(::Type{AAFactorCache{T}}) where {T} = T

"""
    is_factored(cache::AAFactorCache) -> Bool

`true` when `cache` holds a valid numeric factorization ready for `solve!` /
`solve_sparse!`. `false` after construction (before `factor!`) or after
the libSparse handles have been finalized.
"""
function is_factored(cache::AAFactorCache)
    return cache.numeric.status == SparseStatusOk && cache.symbolic.status == SparseStatusOk
end

"""
    AAFactorCache(A; scaling = SparseScalingEquilibriationInf)

A cache for the pattern of the square sparse matrix `A`, without a factorization.

A finalizer frees libSparse handles on GC; call `Base.finalize(cache)` to
release them eagerly.
"""
function AAFactorCache(
    A::SparseMatrixCSC{T};
    scaling::SparseScaling_t = SparseScalingEquilibriationInf,
) where {T <: Union{Float64, ComplexF64}}
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    columnStarts = Clong.(getcolptr(A) .- 1)
    rowIndices = Cint.(rowvals(A) .- 1)
    return _new_aa_cache(T, columnStarts, rowIndices, n, scaling)
end

function _new_aa_cache(
    ::Type{T}, columnStarts::Vector{Clong}, rowIndices::Vector{Cint}, n::Int,
    scaling::SparseScaling_t,
) where {T}
    cache = AAFactorCache{T}(
        columnStarts,
        rowIndices,
        Vector{T}(undef, length(rowIndices)),
        n,
        _null_symbolic(),
        _null_factorization(),
        Matrix{T}(undef, 0, 0),
        Int[],
        Float64[],
        scaling,
        zeros(Bool, n),
        Threads.Atomic{UInt}(0),
    )
    finalizer(_finalize_aa_handles!, cache)
    return cache
end

function worker_cache(F::AAFactorCache{T}) where {T}
    return _new_aa_cache(T, F.columnStarts, F.rowIndices, F.n, F.scaling)
end

# --- pattern guard ----------------------------------------------------------

function _check_matrix(cache::AAFactorCache, A::SparseMatrixCSC, op::AbstractString)
    n = cache.n
    size(A) == (n, n) ||
        throw(DimensionMismatch("Cannot $op: cache is $(n)×$(n) but A is $(size(A))."))
    cp = getcolptr(A)
    rv = rowvals(A)
    length(rv) == length(cache.rowIndices) || return _pattern_mismatch(op)
    @inbounds for k in eachindex(cp)
        cache.columnStarts[k] == cp[k] - 1 || return _pattern_mismatch(op)
    end
    @inbounds for k in eachindex(rv)
        cache.rowIndices[k] == rv[k] - 1 || return _pattern_mismatch(op)
    end
    return nothing
end

_pattern_mismatch(op::AbstractString) =
    throw(ArgumentError("Cannot $op: matrix has different sparsity structure."))

"""
Release the libSparse numeric and symbolic handles held by `cache`, leaving
Julia-side state intact. Idempotent.
"""
function _free_handles!(cache::AAFactorCache{T}) where {T}
    _drop_factor!(cache)
    if cache.symbolic.status == SparseStatusOk
        _sparse_cleanup_symbolic!(cache.symbolic)
        cache.symbolic = _null_symbolic()
    end
    return nothing
end

Base.finalize(cache::AAFactorCache) = _in_library(() -> _free_handles!(cache), cache)

# Set at exit, before Julia runs the remaining finalizers, so a finalizer never frees a
# handle that an unawaited task is still factoring or solving on; the OS reclaims it.
const _PROCESS_EXITING = Threads.Atomic{Bool}(false)

function _mark_process_exiting()
    _PROCESS_EXITING[] = true
    return nothing
end

function __init__()
    atexit(_mark_process_exiting)
    return nothing
end

function _finalize_aa_handles!(cache::AAFactorCache)
    _PROCESS_EXITING[] && return nothing
    # A finalizer must not wait for a lock: register again and free at a later collection.
    if !trylock(_ACCELERATE_LOCK)
        finalizer(_finalize_aa_handles!, cache)
        return nothing
    end
    try
        _free_handles!(cache)
    finally
        unlock(_ACCELERATE_LOCK)
    end
    return nothing
end

# `deepcopy` is unsafe: it would bit-copy the raw libSparse factor handles,
# aliasing one factorization across two finalizer-owning caches (a
# double-free/use-after-free). Throw so the caller shares the owning matrix by
# reference instead; the backtrace names the offending site.
function Base.deepcopy_internal(::AAFactorCache, ::IdDict)
    error(
        "deepcopy of an AAFactorCache is unsafe and was attempted: the cache holds raw " *
        "libSparse factor handles that deepcopy would alias by value, causing a " *
        "double-free / use-after-free of the factorization (SIGSEGV/SIGILL in SparseSolve). " *
        "Share the owning Virtual matrix by reference instead of deepcopying it. The " *
        "backtrace identifies the offending call site.",
    )
end

# Build the libSparse `SparseMatrixStructure` view that points into the
# cache's owned arrays. Always marked `ATT_ORDINARY` — the LU path treats
# `cache.nzval` as the full matrix with no symmetry assumed.
function _structure_view(cache::AAFactorCache)
    return SparseMatrixStructure(
        Cint(cache.n),
        Cint(cache.n),
        pointer(cache.columnStarts),
        pointer(cache.rowIndices),
        ATT_ORDINARY,
        UInt8(1),
    )
end

function _matrix_view(cache::AAFactorCache{T}) where {T}
    return SparseMatrix_t{T}(_structure_view(cache), pointer(cache.nzval))
end

# --- factorization ----------------------------------------------------------

function _drop_factor!(cache::AAFactorCache{T}) where {T}
    if cache.numeric.status == SparseStatusOk
        _sparse_cleanup_factor!(T, cache.numeric)
        cache.numeric = _null_factorization()
    end
    return nothing
end

_drop_analysis!(cache::AAFactorCache) = _drop_factor!(cache)

function _analyze!(cache::AAFactorCache{T}) where {T}
    sym = _sparse_symbolic_factor(
        T,
        SparseFactorizationLU,
        _structure_view(cache),
        SparseSymbolicFactorOptions(),
    )
    if sym.status != SparseStatusOk
        # libSparse may have allocated C-side state before deciding to fail —
        # release it before throwing so we don't leak per failed factor.
        _sparse_cleanup_symbolic!(sym)
        _libsparse_throw(sym.status, "symbolic factor")
    end
    cache.symbolic = sym
    return nothing
end

function _numeric_factor!(cache::AAFactorCache{T}, A::SparseMatrixCSC{T}) where {T}
    cache.symbolic.status == SparseStatusOk || _analyze!(cache)
    copyto!(cache.nzval, nonzeros(A))
    num = _sparse_numeric_factor(
        cache.symbolic,
        _matrix_view(cache),
        SparseNumericFactorOptions(cache.scaling),
    )
    if num.status != SparseStatusOk
        # Same rationale as in _analyze!: release before throwing.
        _sparse_cleanup_factor!(T, num)
        _libsparse_throw(num.status, "numeric factor")
    end
    cache.numeric = num
    return nothing
end

# --- Old names. They stay until their callers use `factor!`. ----------------

function symbolic_factor!(cache::AAFactorCache, A::SparseMatrixCSC)
    _check_matrix(cache, A, "symbolic_factor!")
    return start_sequence!(cache)
end

function symbolic_refactor!(cache::AAFactorCache, A::SparseMatrixCSC)
    _check_matrix(cache, A, "symbolic_refactor!")
    return cache
end

function numeric_refactor!(cache::AAFactorCache, A::SparseMatrixCSC)
    factor!(cache, A)
    return cache
end

full_factor!(cache::AAFactorCache, A::SparseMatrixCSC) = numeric_refactor!(cache, A)
full_refactor!(cache::AAFactorCache, A::SparseMatrixCSC) = numeric_refactor!(cache, A)

function aa_factorize(
    A::SparseMatrixCSC;
    scaling::SparseScaling_t = SparseScalingEquilibriationInf,
)
    return numeric_refactor!(AAFactorCache(A; scaling = scaling), A)
end

"""
    _ensure_scratch!(cache, block) -> Nothing

Ensure `cache.scratch` is at least `n × block` and `cache.col_map` length
`block`. Used by `solve_sparse!`.
"""
@inline function _ensure_scratch!(cache::AAFactorCache{T}, block::Int) where {T}
    n = cache.n
    s = cache.scratch
    if size(s, 1) != n || size(s, 2) < block
        cache.scratch = Matrix{T}(undef, n, block)
    end
    if length(cache.col_map) < block
        resize!(cache.col_map, block)
    end
    return nothing
end

"""
    _ensure_solve_workspace!(cache, nrhs) -> Ptr{Cvoid}

Ensure `cache.solve_workspace` is large enough to back a libSparse
`SparseSolve` call with `nrhs` right-hand sides (`static + nrhs * per_rhs`
bytes per the factor's documented requirements). Grows only when too small
— steady state is no-op. Returns a `Ptr{Cvoid}` to pass to the
workspace-aware ccall (16-byte aligned by virtue of `Vector{Float64}`'s
allocator).
"""
@inline function _ensure_solve_workspace!(cache::AAFactorCache, nrhs::Integer)
    nbytes = _solve_workspace_bytes(cache.numeric, nrhs)
    # Round up to whole Float64s; min 1 element so `pointer` is well-defined
    # when libSparse asks for zero bytes (it may still dereference).
    need = max(cld(nbytes, 8), 1)
    if length(cache.solve_workspace) < need
        resize!(cache.solve_workspace, need)
    end
    return convert(Ptr{Cvoid}, pointer(cache.solve_workspace))
end
