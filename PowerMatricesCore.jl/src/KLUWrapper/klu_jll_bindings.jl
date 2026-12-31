# Bindings into libklu (SuiteSparse_jll), covering both index-type
# entry-point families:
#   - `klu_l_*` / `klu_zl_*` for `SuiteSparse_long` (Int64) indices
#   - `klu_*`   / `klu_z_*`  for `int`              (Int32) indices
#
# Each ccall is wrapped in `@klu_lock`, which serializes libklu through
# `_LIBKLU_LOCK` on Windows only; see it in `KLUWrapper.jl`. The
# `klu_*_free_*` calls are never wrapped: they run from GC finalizers, which
# cannot wait on a lock (a contended wait throws "task switch not allowed from
# inside gc finalizer", leaking the handle and eventually killing the
# process), and a free touches only the handle it releases.

import LinearAlgebra
import SuiteSparse_jll: libamd, libklu

# ---------------------------------------------------------------------------
# Status codes and shared error helper
# ---------------------------------------------------------------------------

const KLU_OK = 0
const KLU_SINGULAR = 1
const KLU_OUT_OF_MEMORY = -2
const KLU_INVALID = -3
const KLU_TOO_LARGE = -4

# ---------------------------------------------------------------------------
# Int64 (SuiteSparse_long) family
# ---------------------------------------------------------------------------

# Layout matches `klu_l_common` in upstream `klu.h`. Must stay in sync.
mutable struct KluLCommon
    tol::Cdouble
    memgrow::Cdouble
    initmem_amd::Cdouble
    initmem::Cdouble
    maxwork::Cdouble
    btf::Cint
    ordering::Cint
    scale::Cint
    user_order::Ptr{Cvoid}
    user_data::Ptr{Cvoid}
    halt_if_singular::Cint
    status::Cint
    nrealloc::Cint
    structural_rank::Int64
    numerical_rank::Int64
    singular_col::Int64
    noffdiag::Int64
    flops::Cdouble
    rcond::Cdouble
    condest::Cdouble
    rgrowth::Cdouble
    work::Cdouble
    memusage::Csize_t
    mempeak::Csize_t
    KluLCommon() = new()
end

# Opaque handles. Empty structs let the ccall signatures stay explicit.
mutable struct KluLSymbolic end
mutable struct KluLNumeric end

const SymbolicPtr = Ptr{KluLSymbolic}
const NumericPtr = Ptr{KluLNumeric}

klu_l_defaults!(common::Ref{KluLCommon}) =
    @klu_lock ccall((:klu_l_defaults, libklu), Cint, (Ptr{KluLCommon},), common)

function klu_l_analyze(
    n::Int64,
    ap::Ptr{Int64},
    ai::Ptr{Int64},
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_analyze, libklu),
        SymbolicPtr,
        (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{KluLCommon}),
        n, ap, ai, common,
    )
end

function klu_l_free_symbolic!(
    symbolic_ref::Ref{SymbolicPtr},
    common::Ref{KluLCommon},
)
    return ccall(
        (:klu_l_free_symbolic, libklu),
        Cint,
        (Ptr{SymbolicPtr}, Ptr{KluLCommon}),
        symbolic_ref, common,
    )
end

function klu_l_factor(
    ap::Ptr{Int64},
    ai::Ptr{Int64},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_factor, libklu),
        NumericPtr,
        (Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble}, SymbolicPtr, Ptr{KluLCommon}),
        ap, ai, ax, symbolic, common,
    )
end

function klu_l_refactor(
    ap::Ptr{Int64},
    ai::Ptr{Int64},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_refactor, libklu),
        Cint,
        (
            Ptr{Int64},
            Ptr{Int64},
            Ptr{Cdouble},
            SymbolicPtr,
            NumericPtr,
            Ptr{KluLCommon},
        ),
        ap, ai, ax, symbolic, numeric, common,
    )
end

function klu_l_solve(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    ldim::Int64,
    nrhs::Int64,
    b::Ptr{Cdouble},
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_solve, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Int64, Int64, Ptr{Cdouble}, Ptr{KluLCommon}),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_l_tsolve(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    ldim::Int64,
    nrhs::Int64,
    b::Ptr{Cdouble},
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_tsolve, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Int64, Int64, Ptr{Cdouble}, Ptr{KluLCommon}),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_l_free_numeric!(
    numeric_ref::Ref{NumericPtr},
    common::Ref{KluLCommon},
)
    return ccall(
        (:klu_l_free_numeric, libklu),
        Cint,
        (Ptr{NumericPtr}, Ptr{KluLCommon}),
        numeric_ref, common,
    )
end

# Performance knobs / diagnostics — Int64 family.

# klu_l_sort sorts the columns of the L and U factors in place. KLU's
# numeric phase stores L/U columns in arbitrary order; sorting once after
# the factor improves cache locality on every subsequent solve. Cheap
# (O(nnz_factor)) and idempotent. Call once after the first numeric
# factor; refactor preserves the sort.
function klu_l_sort(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_sort, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Ptr{KluLCommon}),
        symbolic, numeric, common,
    )
end

# klu_l_condest computes a 1-norm condition number estimate, populating
# `common.condest`. Costs roughly two extra solves. Useful for iterative
# refinement (informs tolerance choice) and as a diagnostic for near-singular
# matrices. Caller reads result from `cache.common[].condest`.
function klu_l_condest(
    ap::Ptr{Int64},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_condest, libklu),
        Cint,
        (Ptr{Int64}, Ptr{Cdouble}, SymbolicPtr, NumericPtr, Ptr{KluLCommon}),
        ap, ax, symbolic, numeric, common,
    )
end

# klu_l_rcond fills `common.rcond` with the cheap diagonal-ratio
# reciprocal condition estimate (min(|diag(U)|)/max(|diag(U)|)). Faster
# than condest but less reliable.
function klu_l_rcond(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_rcond, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Ptr{KluLCommon}),
        symbolic, numeric, common,
    )
end

function klu_l_flops(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_flops, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Ptr{KluLCommon}),
        symbolic, numeric, common,
    )
end

# Copy permuted L (unit diagonal first) and U (diagonal last) of P (R\A) Q.
function klu_l_extract(
    numeric::NumericPtr,
    symbolic::SymbolicPtr,
    lp::Ptr{Int64}, li::Ptr{Int64}, lx::Ptr{Cdouble},
    up::Ptr{Int64}, ui::Ptr{Int64}, ux::Ptr{Cdouble},
    fp::Ptr{Int64}, fi::Ptr{Int64}, fx::Ptr{Cdouble},
    p::Ptr{Int64}, q::Ptr{Int64}, rs::Ptr{Cdouble}, r::Ptr{Int64},
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_l_extract, libklu),
        Cint,
        (
            NumericPtr, SymbolicPtr,
            Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble},
            Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble},
            Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble},
            Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble}, Ptr{Int64},
            Ptr{KluLCommon},
        ),
        numeric, symbolic, lp, li, lx, up, ui, ux, fp, fi, fx, p, q, rs, r, common,
    )
end

# Complex / Int64
function klu_zl_factor(
    ap::Ptr{Int64},
    ai::Ptr{Int64},
    ax::Ptr{ComplexF64},
    symbolic::SymbolicPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_zl_factor, libklu),
        NumericPtr,
        (Ptr{Int64}, Ptr{Int64}, Ptr{ComplexF64}, SymbolicPtr, Ptr{KluLCommon}),
        ap, ai, ax, symbolic, common,
    )
end

function klu_zl_refactor(
    ap::Ptr{Int64},
    ai::Ptr{Int64},
    ax::Ptr{ComplexF64},
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_zl_refactor, libklu),
        Cint,
        (
            Ptr{Int64},
            Ptr{Int64},
            Ptr{ComplexF64},
            SymbolicPtr,
            NumericPtr,
            Ptr{KluLCommon},
        ),
        ap, ai, ax, symbolic, numeric, common,
    )
end

function klu_zl_solve(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    ldim::Int64,
    nrhs::Int64,
    b::Ptr{ComplexF64},
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_zl_solve, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Int64, Int64, Ptr{ComplexF64}, Ptr{KluLCommon}),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_zl_tsolve(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    ldim::Int64,
    nrhs::Int64,
    b::Ptr{ComplexF64},
    conj_solve::Cint,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_zl_tsolve, libklu),
        Cint,
        (
            SymbolicPtr,
            NumericPtr,
            Int64,
            Int64,
            Ptr{ComplexF64},
            Cint,
            Ptr{KluLCommon},
        ),
        symbolic, numeric, ldim, nrhs, b, conj_solve, common,
    )
end

function klu_zl_free_numeric!(
    numeric_ref::Ref{NumericPtr},
    common::Ref{KluLCommon},
)
    return ccall(
        (:klu_zl_free_numeric, libklu),
        Cint,
        (Ptr{NumericPtr}, Ptr{KluLCommon}),
        numeric_ref, common,
    )
end

# ---------------------------------------------------------------------------
# Int32 (int) family — mirror of the Int64 set above
# ---------------------------------------------------------------------------

# Layout matches `klu_common` (Int32 path) in upstream `klu.h`. Differs from
# `KluLCommon` only in the four rank/diag fields, which are `int` instead of
# `SuiteSparse_long`.
mutable struct KluCommon
    tol::Cdouble
    memgrow::Cdouble
    initmem_amd::Cdouble
    initmem::Cdouble
    maxwork::Cdouble
    btf::Cint
    ordering::Cint
    scale::Cint
    user_order::Ptr{Cvoid}
    user_data::Ptr{Cvoid}
    halt_if_singular::Cint
    status::Cint
    nrealloc::Cint
    structural_rank::Cint
    numerical_rank::Cint
    singular_col::Cint
    noffdiag::Cint
    flops::Cdouble
    rcond::Cdouble
    condest::Cdouble
    rgrowth::Cdouble
    work::Cdouble
    memusage::Csize_t
    mempeak::Csize_t
    KluCommon() = new()
end

mutable struct KluSymbolic end
mutable struct KluNumeric end

const SymbolicPtr32 = Ptr{KluSymbolic}
const NumericPtr32 = Ptr{KluNumeric}

klu_defaults!(common::Ref{KluCommon}) =
    @klu_lock ccall((:klu_defaults, libklu), Cint, (Ptr{KluCommon},), common)

function klu_analyze(
    n::Cint,
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_analyze, libklu),
        SymbolicPtr32,
        (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{KluCommon}),
        n, ap, ai, common,
    )
end

function klu_analyze_given(
    n::Cint,
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    p::Ptr{Cint},
    q::Ptr{Cint},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_analyze_given, libklu),
        SymbolicPtr32,
        (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{KluCommon}),
        n, ap, ai, p, q, common,
    )
end

const AMD_OK = Cint(0)
const AMD_OK_BUT_JUMBLED = Cint(1)

function _amd_order(n::Cint, ap::Ptr{Cint}, ai::Ptr{Cint}, p::Ptr{Cint})
    return @klu_lock ccall(
        (:amd_order, libamd),
        Cint,
        (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}),
        n, ap, ai, p, C_NULL, C_NULL,
    )
end

function klu_free_symbolic!(
    symbolic_ref::Ref{SymbolicPtr32},
    common::Ref{KluCommon},
)
    return ccall(
        (:klu_free_symbolic, libklu),
        Cint,
        (Ptr{SymbolicPtr32}, Ptr{KluCommon}),
        symbolic_ref, common,
    )
end

function klu_factor(
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_factor, libklu),
        NumericPtr32,
        (Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, SymbolicPtr32, Ptr{KluCommon}),
        ap, ai, ax, symbolic, common,
    )
end

function klu_refactor(
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_refactor, libklu),
        Cint,
        (
            Ptr{Cint},
            Ptr{Cint},
            Ptr{Cdouble},
            SymbolicPtr32,
            NumericPtr32,
            Ptr{KluCommon},
        ),
        ap, ai, ax, symbolic, numeric, common,
    )
end

function klu_solve(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    ldim::Cint,
    nrhs::Cint,
    b::Ptr{Cdouble},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_solve, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Cint, Cint, Ptr{Cdouble}, Ptr{KluCommon}),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_tsolve(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    ldim::Cint,
    nrhs::Cint,
    b::Ptr{Cdouble},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_tsolve, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Cint, Cint, Ptr{Cdouble}, Ptr{KluCommon}),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_free_numeric!(
    numeric_ref::Ref{NumericPtr32},
    common::Ref{KluCommon},
)
    return ccall(
        (:klu_free_numeric, libklu),
        Cint,
        (Ptr{NumericPtr32}, Ptr{KluCommon}),
        numeric_ref, common,
    )
end

# Performance knobs / diagnostics — Int32 family.

function klu_sort(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_sort, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Ptr{KluCommon}),
        symbolic, numeric, common,
    )
end

function klu_condest(
    ap::Ptr{Cint},
    ax::Ptr{Cdouble},
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_condest, libklu),
        Cint,
        (Ptr{Cint}, Ptr{Cdouble}, SymbolicPtr32, NumericPtr32, Ptr{KluCommon}),
        ap, ax, symbolic, numeric, common,
    )
end

function klu_rcond(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_rcond, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Ptr{KluCommon}),
        symbolic, numeric, common,
    )
end

function klu_flops(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_flops, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Ptr{KluCommon}),
        symbolic, numeric, common,
    )
end

# Copies the factors out in permuted index space: L (unit diagonal stored first in each
# column) and U (diagonal stored last) of the row-scaled P (R\A) Q. A C_NULL output is
# skipped, but L and U are filled only when their value arrays are passed too.
function klu_extract(
    numeric::NumericPtr32,
    symbolic::SymbolicPtr32,
    lp::Ptr{Cint}, li::Ptr{Cint}, lx::Ptr{Cdouble},
    up::Ptr{Cint}, ui::Ptr{Cint}, ux::Ptr{Cdouble},
    fp::Ptr{Cint}, fi::Ptr{Cint}, fx::Ptr{Cdouble},
    p::Ptr{Cint}, q::Ptr{Cint}, rs::Ptr{Cdouble}, r::Ptr{Cint},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_extract, libklu),
        Cint,
        (
            NumericPtr32, SymbolicPtr32,
            Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
            Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
            Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
            Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cint},
            Ptr{KluCommon},
        ),
        numeric, symbolic, lp, li, lx, up, ui, ux, fp, fi, fx, p, q, rs, r, common,
    )
end

# Complex / Int32
function klu_z_factor(
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    ax::Ptr{ComplexF64},
    symbolic::SymbolicPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_z_factor, libklu),
        NumericPtr32,
        (Ptr{Cint}, Ptr{Cint}, Ptr{ComplexF64}, SymbolicPtr32, Ptr{KluCommon}),
        ap, ai, ax, symbolic, common,
    )
end

function klu_z_refactor(
    ap::Ptr{Cint},
    ai::Ptr{Cint},
    ax::Ptr{ComplexF64},
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_z_refactor, libklu),
        Cint,
        (
            Ptr{Cint},
            Ptr{Cint},
            Ptr{ComplexF64},
            SymbolicPtr32,
            NumericPtr32,
            Ptr{KluCommon},
        ),
        ap, ai, ax, symbolic, numeric, common,
    )
end

function klu_z_solve(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    ldim::Cint,
    nrhs::Cint,
    b::Ptr{ComplexF64},
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_z_solve, libklu),
        Cint,
        (
            SymbolicPtr32,
            NumericPtr32,
            Cint,
            Cint,
            Ptr{ComplexF64},
            Ptr{KluCommon},
        ),
        symbolic, numeric, ldim, nrhs, b, common,
    )
end

function klu_z_tsolve(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    ldim::Cint,
    nrhs::Cint,
    b::Ptr{ComplexF64},
    conj_solve::Cint,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_z_tsolve, libklu),
        Cint,
        (
            SymbolicPtr32,
            NumericPtr32,
            Cint,
            Cint,
            Ptr{ComplexF64},
            Cint,
            Ptr{KluCommon},
        ),
        symbolic, numeric, ldim, nrhs, b, conj_solve, common,
    )
end

function klu_z_free_numeric!(
    numeric_ref::Ref{NumericPtr32},
    common::Ref{KluCommon},
)
    return ccall(
        (:klu_z_free_numeric, libklu),
        Cint,
        (Ptr{NumericPtr32}, Ptr{KluCommon}),
        numeric_ref, common,
    )
end

function klu_z_rcond(
    symbolic::SymbolicPtr32,
    numeric::NumericPtr32,
    common::Ref{KluCommon},
)
    return @klu_lock ccall(
        (:klu_z_rcond, libklu),
        Cint,
        (SymbolicPtr32, NumericPtr32, Ptr{KluCommon}),
        symbolic, numeric, common,
    )
end

function klu_zl_rcond(
    symbolic::SymbolicPtr,
    numeric::NumericPtr,
    common::Ref{KluLCommon},
)
    return @klu_lock ccall(
        (:klu_zl_rcond, libklu),
        Cint,
        (SymbolicPtr, NumericPtr, Ptr{KluLCommon}),
        symbolic, numeric, common,
    )
end

# ---------------------------------------------------------------------------
# Leading fields of `klu_symbolic` / `klu_numeric` (`klu_l_*` when Ti = Int64), read with
# `unsafe_load`; the layout must match upstream `klu.h`.
# ---------------------------------------------------------------------------

struct KluSymbolicHead{Ti}
    symmetry::Cdouble
    est_flops::Cdouble
    lnz::Cdouble
    unz::Cdouble
    Lnz::Ptr{Cdouble}
    n::Ti
    nz::Ti
    P::Ptr{Ti}
    Q::Ptr{Ti}
    R::Ptr{Ti}
    nzoff::Ti
    nblocks::Ti
end

struct KluNumericHead{Ti}
    n::Ti
    nblocks::Ti
    lnz::Ti
    unz::Ti
    max_lnz_block::Ti
    max_unz_block::Ti
    Pnum::Ptr{Ti}
    Pinv::Ptr{Ti}
    Lip::Ptr{Ti}
    Uip::Ptr{Ti}
    Llen::Ptr{Ti}
    Ulen::Ptr{Ti}
    LUbx::Ptr{Ptr{Cvoid}}
    LUsize::Ptr{Csize_t}
    Udiag::Ptr{Cvoid}
    Rs::Ptr{Cdouble}
end

# ---------------------------------------------------------------------------
# Shared error throw — dispatches on the common-struct width
# ---------------------------------------------------------------------------

function klu_throw(status::Integer, singular_col::Integer, op::AbstractString)
    status == KLU_SINGULAR &&
        throw(LinearAlgebra.SingularException(Int(singular_col + 1)))
    status == KLU_OUT_OF_MEMORY && throw(OutOfMemoryError())
    status == KLU_INVALID && throw(ArgumentError("KLU $(op) failed: invalid argument"))
    status == KLU_TOO_LARGE && throw(OverflowError("KLU $(op) failed: integer overflow"))
    return error("KLU $(op) failed: status=$(status)")
end

function klu_throw(common::Union{KluLCommon, KluCommon}, op::AbstractString)
    return klu_throw(common.status, common.singular_col, op)
end
