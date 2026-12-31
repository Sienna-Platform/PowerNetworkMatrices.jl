import Libdl
import LinearAlgebra
import Random
import SparseArrays

const _KW = PMC.KLUWrapper

_extract_name(::Type{Float64}, ::Type{Int32}) = "klu_extract"
_extract_name(::Type{Float64}, ::Type{Int64}) = "klu_l_extract"
_extract_name(::Type{ComplexF64}, ::Type{Int32}) = "klu_z_extract"
_extract_name(::Type{ComplexF64}, ::Type{Int64}) = "klu_zl_extract"

function _extract_ptr(::Type{Tv}, ::Type{Ti}) where {Tv, Ti}
    return Libdl.dlsym(Libdl.dlopen(_KW.libklu), _extract_name(Tv, Ti))
end

# The libraries write the real and the imaginary parts to two arrays.
function _call_extract(
    ::Type{Float64}, ::Type{Ti}, F, lp, li, lx, lz, up, ui, ux, uz, p, q, rs, common,
) where {Ti}
    return @ccall $(_extract_ptr(Float64, Ti))(
        F.numeric::Ptr{Cvoid}, F.symbolic::Ptr{Cvoid},
        lp::Ptr{Ti}, li::Ptr{Ti}, lx::Ptr{Cdouble},
        up::Ptr{Ti}, ui::Ptr{Ti}, ux::Ptr{Cdouble},
        C_NULL::Ptr{Ti}, C_NULL::Ptr{Ti}, C_NULL::Ptr{Cdouble},
        p::Ptr{Ti}, q::Ptr{Ti}, rs::Ptr{Cdouble}, C_NULL::Ptr{Ti},
        common::Ptr{Cvoid},
    )::Cint
end

function _call_extract(
    ::Type{ComplexF64}, ::Type{Ti}, F, lp, li, lx, lz, up, ui, ux, uz, p, q, rs, common,
) where {Ti}
    return @ccall $(_extract_ptr(ComplexF64, Ti))(
        F.numeric::Ptr{Cvoid}, F.symbolic::Ptr{Cvoid},
        lp::Ptr{Ti}, li::Ptr{Ti}, lx::Ptr{Cdouble}, lz::Ptr{Cdouble},
        up::Ptr{Ti}, ui::Ptr{Ti}, ux::Ptr{Cdouble}, uz::Ptr{Cdouble},
        C_NULL::Ptr{Ti}, C_NULL::Ptr{Ti}, C_NULL::Ptr{Cdouble}, C_NULL::Ptr{Cdouble},
        p::Ptr{Ti}, q::Ptr{Ti}, rs::Ptr{Cdouble}, C_NULL::Ptr{Ti},
        common::Ptr{Cvoid},
    )::Cint
end

_join_parts(::Type{Float64}, x, z) = x
_join_parts(::Type{ComplexF64}, x, z) = complex.(x, z)

# The columns of L (unit diagonal first) and of U (diagonal last) of `klu_extract`, with the
# matrix numbers of the rows. `L` and `U` hold the entries without the diagonals.
function _extracted_factors(F::PMC.KLULinSolveCache{Tv, Ti}) where {Tv, Ti}
    n = size(F, 1)
    nhead = unsafe_load(Ptr{_KW.KluNumericHead{Ti}}(F.numeric))
    lp = Vector{Ti}(undef, n + 1)
    up = Vector{Ti}(undef, n + 1)
    li = Vector{Ti}(undef, nhead.lnz)
    ui = Vector{Ti}(undef, nhead.unz)
    lx = zeros(Float64, nhead.lnz)
    ux = zeros(Float64, nhead.unz)
    lz = zeros(Float64, nhead.lnz)
    uz = zeros(Float64, nhead.unz)
    p = Vector{Ti}(undef, n)
    q = Vector{Ti}(undef, n)
    rs = Vector{Float64}(undef, n)
    common = _KW._common(F)
    ok = GC.@preserve F lp up li ui lx ux lz uz p q rs common _call_extract(
        Tv, Ti, F, pointer(lp), pointer(li), pointer(lx), pointer(lz),
        pointer(up), pointer(ui), pointer(ux), pointer(uz), pointer(p), pointer(q),
        pointer(rs),
        Ptr{Cvoid}(Base.unsafe_convert(Ptr{typeof(common[])}, common)),
    )
    isone(ok) || error("klu_extract failed")
    l = _join_parts(Tv, lx, lz)
    u = _join_parts(Tv, ux, uz)
    return (; lp, li, l, up, ui, u, p, q, rs)
end

# Upper block triangular matrix with the given block sizes, permuted at random.
function _btf_matrix(rng, ::Type{Tv}, ::Type{Ti}, sizes; decades = 0) where {Tv, Ti}
    n = sum(sizes)
    A = zeros(Tv, n, n)
    first = 1
    for s in sizes
        last = first + s - 1
        A[first:last, first:last] .= randn(rng, Tv, s, s) .+ ifelse(s > 1, 0.0, 3.0)
        A[1:(first - 1), first:last] .=
            randn(rng, Tv, first - 1, s) .* (rand(rng, first - 1, s) .< 0.3)
        first = last + 1
    end
    A .*= 10.0 .^ (decades .* (rand(rng, n) .- 0.5))
    perm = Random.randperm(rng, n)
    return SparseArrays.SparseMatrixCSC{Tv, Ti}(SparseArrays.sparse(A[perm, perm]))
end

# The largest value of L, and of U against the pivot of its row, of the unscaled matrix. A dense
# LU without pivoting of each diagonal block of `A[p, q]` gives them, with `p` and `q` from
# `klu_extract`: the independent reference for the reader of the KLU storage.
function _reference_ratios(F::PMC.KLULinSolveCache{Tv, Ti}, A) where {Tv, Ti}
    ex = _extracted_factors(F)
    M = Matrix(A)[ex.p .+ 1, ex.q .+ 1]
    shead = unsafe_load(Ptr{_KW.KluSymbolicHead{Ti}}(F.symbolic))
    first_columns = unsafe_wrap(Array, shead.R, Int(shead.nblocks) + 1)
    lmax = 0.0
    umax = 0.0
    for b in 1:Int(shead.nblocks)
        k1 = Int(first_columns[b])
        nk = Int(first_columns[b + 1]) - k1
        isone(nk) && continue
        B = M[(k1 + 1):(k1 + nk), (k1 + 1):(k1 + nk)]
        for j in 1:(nk - 1), i in (j + 1):nk
            B[i, j] /= B[j, j]
            B[i, (j + 1):nk] .-= B[i, j] .* B[j, (j + 1):nk]
        end
        for j in 1:nk, i in 1:nk
            if i > j
                lmax = max(lmax, abs(B[i, j]))
            elseif i < j
                umax = max(umax, abs(B[i, j]) / abs(B[i, i]))
            end
        end
    end
    return (lmax, umax)
end

@testset "KLU pivot check: KluNumericHead layout ($Tv, $Ti)" for Tv in
                                                                 (Float64, ComplexF64),
    Ti in (Int32, Int64)

    rng = Random.MersenneTwister(3)
    A = _btf_matrix(rng, Tv, Ti, [1, 7, 1, 1, 12, 3, 1])
    F = klu_factored(A)
    nhead = unsafe_load(Ptr{_KW.KluNumericHead{Ti}}(F.numeric))
    shead = unsafe_load(Ptr{_KW.KluSymbolicHead{Ti}}(F.symbolic))
    n = size(A, 1)
    @test nhead.n == n
    @test nhead.nblocks == shead.nblocks > 1
    llen = unsafe_wrap(Array, nhead.Llen, n)
    ulen = unsafe_wrap(Array, nhead.Ulen, n)
    # `lnz` and `unz` count the diagonals, which are not stored.
    @test nhead.lnz == sum(llen) + n
    @test nhead.unz == sum(ulen) + n
    @test nhead.max_lnz_block >= 1
    @test nhead.max_unz_block >= 1
end

@testset "KLU pivot check: reader matches the dense LU ($Tv, $Ti)" for Tv in (
        Float64,
        ComplexF64,
    ),
    Ti in (Int32, Int64)

    rng = Random.MersenneTwister(11)
    for sizes in ([40], [1, 7, 1, 1, 12, 3, 1], [5, 1, 30, 2]), refactored in (false, true)
        A = _btf_matrix(rng, Tv, Ti, sizes; decades = 12)
        F = klu_factored(A)
        if refactored
            B = copy(A)
            SparseArrays.nonzeros(B) .*= 1.0 .+ 0.3 .* rand(rng, SparseArrays.nnz(B))
            nzval = SparseArrays.nonzeros(B)
            ok = GC.@preserve F nzval _KW._refactor_call(
                Tv, Ti, pointer(F.colptr), pointer(F.rowval), pointer(nzval),
                F.symbolic, F.numeric, _KW._common(F),
            )
            @test isone(ok)
            A = B
        end
        lmax, umax = _reference_ratios(F, A)
        @test lmax > 0.0
        @test umax > 0.0
        up = 1 + 1e-6
        down = 1 - 1e-6
        big = floatmax(Float64)
        # Each limit alone, then both: the test finds the largest value of each factor.
        @test _KW._kept_dominates(F, lmax * up, big)
        @test !_KW._kept_dominates(F, lmax * down, big)
        @test _KW._kept_dominates(F, big, umax * up)
        @test !_KW._kept_dominates(F, big, umax * down)
        @test _KW._kept_dominates(F, lmax * up, umax * up)
        @test iszero(@allocated _KW._kept_dominates(F))
    end
end

@testset "KLU pivot check: a small pivot is not dominant" begin
    A0 = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    A1 = SparseArrays.sparse([1e-7 1.0; 1.0 1.0])
    F = klu_factored(A0)
    @test _KW._kept_dominates(F)
    # Pivots of `A0` on `A1`: the refactor makes a large value of L.
    ok = GC.@preserve F A1 _KW._refactor_call(
        Float64, Int64, pointer(F.colptr), pointer(F.rowval),
        pointer(SparseArrays.nonzeros(A1)), F.symbolic, F.numeric, _KW._common(F),
    )
    @test isone(ok)
    @test !_KW._kept_dominates(F)
end

@testset "KLU pivot check: factor! has no probe on healthy pivots" begin
    rng = Random.MersenneTwister(5)
    A = _btf_matrix(rng, Float64, Int64, [1, 20, 3])
    B = copy(A)
    SparseArrays.nonzeros(B) .*= 1.0 .+ 0.05 .* rand(rng, SparseArrays.nnz(B))
    F = PMC.KLULinSolveCache(A)
    @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
    @test iszero(F.error0)
    # A probe solve writes its buffers. A kept call on healthy pivots leaves them unchanged.
    fill!(F.probe.x, 12345.0)
    fill!(F.probe.size, 12345.0)
    @test PMC.factor!(F, B) == PMC.Pivoting.REUSED
    @test iszero(F.error0)
    @test all(==(12345.0), F.probe.x)
    @test all(==(12345.0), F.probe.size)
    b = randn(rng, 24)
    x = PMC.solve!(F, copy(b))
    @test B * x ≈ b rtol = 1e-10
    @test iszero(@allocated PMC.factor!(F, A))
    PMC.start_sequence!(F)
    @test iszero(F.error0)
end

@testset "KLU pivot check: a probe rejection selects new pivots and measures error0" begin
    A0 = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    A1 = SparseArrays.sparse([1e-7 1.0; 1.0 1.0])
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    # The ratio test of the pivots does not reject, so the probe decides.
    F.baseline = 0.0
    @test PMC.factor!(F, A1) == PMC.Pivoting.REPLACED
    @test PMC.is_factored(F)
    b = [1.0, 2.0]
    @test A1 * PMC.solve!(F, copy(b)) ≈ b rtol = 1e-10
    error0 = F.error0
    @test error0 > 0.0
    @test _KW._kept_error!(F, A1) == error0
    @test PMC.factor!(F, A1) == PMC.Pivoting.REUSED
end

@testset "KLU pivot check: a probe that throws leaves no KLU factor ($Ti)" for Ti in
                                                                               (
    Int32,
    Int64,
)
    A0 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1.0; 1.0 2.0]))
    A1 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([1e-7 1.0; 1.0 1.0]))
    b = [1.0, 2.0]
    function check_recovers(F)
        @test !PMC.is_factored(F)
        @test F.numeric == C_NULL
        PMC.factor!(F, A0)
        @test A0 * PMC.solve!(F, copy(b)) ≈ b rtol = 1e-10
    end
    # The probe of the kept pivots.
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    F.baseline = 0.0
    resize!(F.probe.v, 1)
    @test_throws DimensionMismatch PMC.factor!(F, A1)
    resize!(F.probe.v, 2)
    check_recovers(F)
    # The measure of `error0` for new pivots.
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    resize!(F.probe.v, 1)
    @test_throws DimensionMismatch _KW._kept_error!(F, A0)
    resize!(F.probe.v, 2)
    check_recovers(F)
end
