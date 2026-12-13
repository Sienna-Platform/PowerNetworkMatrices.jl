import SparseArrays
import LinearAlgebra
import Random

function _lu_identity_error(A)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    lhs = f.L * f.U
    rhs = LinearAlgebra.Diagonal(f.Rs) \ A[f.p, f.q]
    return LinearAlgebra.norm(lhs - rhs) / LinearAlgebra.norm(A), f
end

@testset "extract_lu_factors: identity, triangularity, sorted rows" begin
    rng = Random.MersenneTwister(7)
    n = 200
    A = SparseArrays.sprand(rng, n, n, 0.02) + 10.0 * LinearAlgebra.I
    err, f = _lu_identity_error(A)
    @test err < 1e-12
    @test LinearAlgebra.istril(f.L)
    @test LinearAlgebra.istriu(f.U)
    @test all(isone, LinearAlgebra.diag(f.L))
    @test sort(f.p) == 1:n
    @test sort(f.q) == 1:n
    @test all(f.Rs .> 0.0)
    for M in (f.L, f.U), j in 1:n
        @test issorted(SparseArrays.rowvals(M)[SparseArrays.nzrange(M, j)])
    end
end

@testset "extract_lu_factors: Int64 input matches the Int32 factors" begin
    rng = Random.MersenneTwister(7)
    n = 200
    A = SparseArrays.sprand(rng, n, n, 0.02) + 10.0 * LinearAlgebra.I
    f64 = PMC.KLUWrapper.extract_lu_factors(A)
    f32 = PMC.KLUWrapper.extract_lu_factors(SparseArrays.SparseMatrixCSC{Float64, Int32}(A))
    @test f64.L == f32.L
    @test f64.U == f32.U
    @test f64.p == f32.p
    @test f64.q == f32.q
    @test f64.Rs == f32.Rs
end

@testset "extract_lu_factors: a matrix that needs row pivoting" begin
    # Zero diagonal: every pivot must come from an off-diagonal row.
    n = 6
    A = SparseArrays.sparse(
        vcat(2:n, 1, 1:n),
        vcat(1:(n - 1), n, 1:n),
        vcat(fill(4.0, n), fill(0.0, n)),
        n,
        n,
    )
    A = SparseArrays.dropzeros(A) + SparseArrays.sparse([1], [2], [1.0], n, n)
    err, _ = _lu_identity_error(A)
    @test err < 1e-12
end

@testset "extract_lu_factors: errors" begin
    S = SparseArrays.sparse([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0])
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.extract_lu_factors(S)
    R = SparseArrays.sprand(Random.MersenneTwister(1), 4, 5, 0.5)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors(R)
end

function _lu_err(f, A)
    return LinearAlgebra.norm(f.L * f.U - LinearAlgebra.Diagonal(f.Rs) \ A[f.p, f.q]) /
           LinearAlgebra.norm(A)
end

# ctmp is unreachable after the call, so GC clears ex.cache_ref.
function _extract_then_drop!(ex, A)
    ctmp = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    PMC.KLUWrapper.full_factor!(ctmp, A)
    PMC.KLUWrapper.extract_lu_factors!(ex, ctmp)
    return nothing
end

@testset "klu_l_extract: one-block Int64 factorization" begin
    T = SparseArrays.SparseMatrixCSC{Float64, Int64}(
        SparseArrays.sparse([2.0 1 0; 0 2 1; 0 0 2]),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(T; btf = false)
    PMC.KLUWrapper.full_factor!(c, T)
    stats = PMC.KLUWrapper._factor_stats(c)
    lp = zeros(Int64, 4)
    up = zeros(Int64, 4)
    li = zeros(Int64, stats.lnz)
    ui = zeros(Int64, stats.unz)
    lx = zeros(Float64, stats.lnz)
    ux = zeros(Float64, stats.unz)
    p = zeros(Int64, 3)
    q = zeros(Int64, 3)
    rs = zeros(Float64, 3)
    ret = GC.@preserve c lp li lx up ui ux p q rs PMC.KLUWrapper.klu_l_extract(
        reinterpret(PMC.KLUWrapper.NumericPtr, c.numeric),
        reinterpret(PMC.KLUWrapper.SymbolicPtr, c.symbolic),
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        Ptr{Int64}(C_NULL), Ptr{Int64}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Int64}(C_NULL),
        c.common,
    )
    @test ret == 1
    @test lp[end] == stats.lnz
    @test up[end] == stats.unz
    @test sort(p) == 0:2
    @test all(rs .> 0)
end

for Ti in (Int32, Int64)
    @testset "LUFactorExtractor: first extract" begin
        A = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(7), 200, 200, 0.02) +
            10.0 * LinearAlgebra.I,
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.full_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test _lu_err(f, A) < 1e-12
        @test LinearAlgebra.istril(f.L)
        @test LinearAlgebra.istriu(f.U)
        @test all(isone, LinearAlgebra.diag(f.L))
        for M in (f.L, f.U), j in 1:200
            @test issorted(SparseArrays.rowvals(M)[SparseArrays.nzrange(M, j)])
        end
    end

    @testset "LUFactorExtractor: refresh after an accepted refactor" begin
        A = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(7), 200, 200, 0.02) +
            10.0 * LinearAlgebra.I,
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.full_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        p0 = copy(f.p)
        Lrows0 = copy(SparseArrays.rowvals(f.L))
        Urows0 = copy(SparseArrays.rowvals(f.U))
        A2 = copy(A)
        SparseArrays.nonzeros(A2) .*=
            1 .+ 1e-3 .* randn(Random.MersenneTwister(8), SparseArrays.nnz(A2))
        @test PMC.KLUWrapper.checked_refactor!(c, A2) == true
        f2 = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f2 === f
        @test f2.p == p0
        @test SparseArrays.rowvals(f2.L) == Lrows0
        @test SparseArrays.rowvals(f2.U) == Urows0
        @test _lu_err(f2, A2) < 1e-12
        PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test (@allocated PMC.KLUWrapper.extract_lu_factors!(ex, c)) == 0
    end

    @testset "LUFactorExtractor: rebuild after a rejected refactor" begin
        I3 = repeat(1:3, 3)
        J3 = repeat(1:3; inner = 3)
        A1 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        A3 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1e-12 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A1; btf = false)
        PMC.KLUWrapper.full_factor!(c, A1)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f.p == [1, 2, 3]
        @test PMC.KLUWrapper.checked_refactor!(c, A3) == false
        @test PMC.KLUWrapper.factor_epoch(c) == 2
        f3 = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f3 !== f
        @test f3.p == [2, 1, 3]
        @test _lu_err(f3, A3) < 1e-12
    end

    @testset "LUFactorExtractor: errors and cache identity" begin
        A = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(7), 200, 200, 0.02) +
            10.0 * LinearAlgebra.I,
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.full_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        T = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([2.0 1 0; 0 2 1; 0 0 2]),
        )
        cT = PMC.KLUWrapper.KLULinSolveCache(T; btf = true)
        PMC.KLUWrapper.full_factor!(cT, T)
        @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors!(ex, cT)
        @test PMC.KLUWrapper.extract_lu_factors!(ex, c) === f
        cs = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.symbolic_factor!(cs, A)
        @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors!(ex, cs)
        c1 = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.full_factor!(c1, A)
        A_c2 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(9), 200, 200, 0.02) +
            10.0 * LinearAlgebra.I,
        )
        c2 = PMC.KLUWrapper.KLULinSolveCache(A_c2; btf = false)
        PMC.KLUWrapper.full_factor!(c2, A_c2)
        PMC.KLUWrapper.extract_lu_factors!(ex, c1)
        @test _lu_err(PMC.KLUWrapper.extract_lu_factors!(ex, c2), A_c2) < 1e-12
        _extract_then_drop!(ex, A)
        GC.gc()
        @test ex.cache_ref.value === nothing
    end
end

@testset "LUFactorExtractor: rebuild after a new pattern" begin
    for Ti in (Int32, Int64)
        A = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(7), 200, 200, 0.02) +
            10.0 * LinearAlgebra.I,
        )
        B = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(21), 200, 200, 0.06) +
            10.0 * LinearAlgebra.I,
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.KLUWrapper.full_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        fA = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        PMC.KLUWrapper.symbolic_factor!(c, B)
        PMC.KLUWrapper.numeric_refactor!(c, B)
        fB = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test fB !== fA
        @test SparseArrays.nnz(fB.L) != SparseArrays.nnz(fA.L)
        @test _lu_err(fB, B) < 1e-12
    end
end
