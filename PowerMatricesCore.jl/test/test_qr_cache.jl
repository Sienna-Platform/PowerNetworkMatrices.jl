import SparseArrays
import LinearAlgebra
import Random

const _RNG = Random.MersenneTwister(11)

"A random sparse matrix with independent columns"
function _tall_matrix(m, n)
    A = SparseArrays.sprand(_RNG, m, n, 0.1)
    return A + SparseArrays.sparse(1:n, 1:n, fill(2.0, n), m, n)
end

_qr_solve(cache, b) = PMC.solve!(zeros(size(cache, 2)), cache, b)

@testset "QR cache: least squares of a $m x $n matrix, $Ti" for (m, n) in
                                                                ((60, 60), (90, 40)),
    Ti in (Int32, Int64)

    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(_tall_matrix(m, n))
    b = randn(_RNG, m)
    b_before = copy(b)
    cache = PMC.QRLinSolveCache(A)
    @test cache isa PMC.LinearSolverCache
    @test size(cache) == (m, n)
    @test !PMC.is_factored(cache)
    PMC.full_factor!(cache, A)
    @test PMC.is_factored(cache)
    @test _qr_solve(cache, b) ≈ Matrix(A) \ b
    @test b == b_before
    # Views with a step
    long_b, long_x = repeat(b; inner = 2), zeros(2n)
    PMC.solve!(view(long_x, 1:2:(2n)), cache, view(long_b, 1:2:(2m)))
    @test long_x[1:2:end] ≈ Matrix(A) \ b

    # New values with the same pattern, several times
    for _ in 1:3
        A.nzval .*= 1.0 .+ rand(_RNG, length(A.nzval))
        PMC.numeric_refactor!(cache, A)
        @test _qr_solve(cache, b) ≈ Matrix(A) \ b
    end
end

@testset "QR cache: a symmetric matrix" begin
    A = _tall_matrix(30, 30)
    A = A + A'
    b = randn(_RNG, 30)
    cache = PMC.full_factor!(PMC.QRLinSolveCache(A), A)
    @test _qr_solve(cache, b) ≈ Matrix(A) \ b
end

@testset "QR cache: a matrix without full rank" begin
    # The columns add up to zero, and the last row is zero.
    L = SparseArrays.sparse([2.0 -1.0 -1.0; -1.0 2.0 -1.0; -1.0 -1.0 2.0; 0.0 0.0 0.0])
    empty_column = SparseArrays.sparse([1.0 0.0; 2.0 0.0; 0.0 0.0])
    for A in (L, empty_column)
        b = randn(_RNG, size(A, 1))
        x = _qr_solve(PMC.full_factor!(PMC.QRLinSolveCache(A), A), b)
        @test all(isfinite, x)
        @test LinearAlgebra.norm(A' * (A * x - b)) < 1e-12
    end
end

@testset "QR cache: wrong use is an error" begin
    A = _tall_matrix(12, 8)
    cache = PMC.QRLinSolveCache(A)
    @test_throws DimensionMismatch PMC.QRLinSolveCache(SparseArrays.sparse(A'))
    @test_throws ErrorException PMC.numeric_refactor!(cache, A)
    @test_throws ErrorException _qr_solve(cache, zeros(12))
    PMC.symbolic_factor!(cache, A)
    @test_throws ErrorException _qr_solve(cache, zeros(12))
    PMC.numeric_refactor!(cache, A)
    @test_throws DimensionMismatch _qr_solve(cache, zeros(8))
    @test_throws DimensionMismatch PMC.numeric_refactor!(cache, _tall_matrix(13, 8))
    other = SparseArrays.sparse(1:8, 1:8, ones(8), 12, 8)
    @test_throws ArgumentError PMC.numeric_refactor!(cache, other)
    @test_throws ErrorException deepcopy(cache)
end

@testset "QR cache: a finalized cache can be used again" begin
    A = _tall_matrix(20, 10)
    b = randn(_RNG, 20)
    cache = PMC.full_factor!(PMC.QRLinSolveCache(A), A)
    x = _qr_solve(cache, b)
    finalize(cache)
    @test !PMC.is_factored(cache)
    PMC.full_factor!(cache, A)
    @test _qr_solve(cache, b) ≈ x
end
