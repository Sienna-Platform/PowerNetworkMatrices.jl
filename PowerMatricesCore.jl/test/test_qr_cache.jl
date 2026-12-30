import SparseArrays
import LinearAlgebra
import Random

const _RNG = Random.MersenneTwister(11)

"A random sparse matrix with independent columns"
function _tall_matrix(m, n)
    A = SparseArrays.sprand(_RNG, m, n, 0.1)
    return A + SparseArrays.sparse(1:n, 1:n, fill(2.0, n), m, n)
end

_qr_cache(A) = PMC.LinearSolverCache(PMC.linear_solver_backend("SparseQR"), A)
_qr_solve(F, b) = PMC.solve!(zeros(size(F, 2)), F, b)

@testset "QR cache: least squares of a $m x $n matrix, $Ti" for (m, n) in
                                                                ((60, 60), (90, 40)),
    Ti in (Int32, Int64)

    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(_tall_matrix(m, n))
    b = randn(_RNG, m)
    b_before = copy(b)
    F = _qr_cache(A)
    @test size(F) == (size(F, 1), size(F, 2)) == (m, n)
    @test !PMC.is_factored(F)
    @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
    @test PMC.is_factored(F)
    @test _qr_solve(F, b) ≈ Matrix(A) \ b
    @test b == b_before
    # Views with a step
    long_b, long_x = repeat(b; inner = 2), zeros(2n)
    PMC.solve!(view(long_x, 1:2:(2n)), F, view(long_b, 1:2:(2m)))
    @test long_x[1:2:end] ≈ Matrix(A) \ b
    # Several right-hand sides
    B = randn(_RNG, m, 3)
    @test PMC.solve!(zeros(n, 3), F, B) ≈ Matrix(A) \ B
    @test PMC.solve!(zeros(n, 0), F, zeros(m, 0)) == zeros(n, 0)
    # Views with a gap between the columns, and with the columns in reverse order
    padded_B, padded_X = [B; ones(2, 3)], zeros(n + 2, 3)
    PMC.solve!(view(padded_X, 1:n, :), F, view(padded_B, 1:m, :))
    @test padded_X[1:n, :] ≈ Matrix(A) \ B
    @test iszero(padded_X[(n + 1):end, :])
    @test PMC.solve!(zeros(n, 3), F, view(B, :, 3:-1:1)) ≈ Matrix(A) \ B[:, 3:-1:1]

    # New values with the same pattern, several times
    for _ in 1:3
        A.nzval .*= 1.0 .+ rand(_RNG, length(A.nzval))
        @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
        x = _qr_solve(F, b)
        @test x ≈ Matrix(A) \ b
        # The results do not depend on the earlier matrices.
        G = _qr_cache(A)
        PMC.factor!(G, A)
        @test _qr_solve(G, b) == x
    end
end

@testset "QR cache: solve! in place" begin
    A = _tall_matrix(30, 30)
    A = A + A'
    F = _qr_cache(A)
    PMC.factor!(F, A)
    for b in (randn(_RNG, 30), randn(_RNG, 30, 2))
        x = copy(b)
        @test PMC.solve!(F, x) === x
        @test x ≈ Matrix(A) \ b
        @test PMC.solve_w_refinement(F, A, b) ≈ x
    end
    B = SparseArrays.sprand(_RNG, 30, 4, 0.2)
    @test PMC.solve_sparse!(F, B, zeros(30, 4)) ≈ Matrix(A) \ Matrix(B)
end

@testset "QR cache: a matrix without full rank" begin
    # The columns add up to zero, and the last row is zero.
    L = SparseArrays.sparse([2.0 -1.0 -1.0; -1.0 2.0 -1.0; -1.0 -1.0 2.0; 0.0 0.0 0.0])
    empty_column = SparseArrays.sparse([1.0 0.0; 2.0 0.0; 0.0 0.0])
    for A in (L, L[1:3, :], empty_column)
        b = randn(_RNG, size(A, 1))
        F = _qr_cache(A)
        @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
        x = _qr_solve(F, b)
        @test all(isfinite, x)
        @test LinearAlgebra.norm(A' * (A * x - b)) < 1e-12
    end
end

@testset "QR cache: orders and sequences" begin
    A = _tall_matrix(12, 8)
    b = randn(_RNG, 12)
    F = _qr_cache(A)
    PMC.factor!(F, A)
    x = _qr_solve(F, b)
    for start in (
        () -> PMC.remember_order!(F, A; last_columns = [8, 1]),
        () -> PMC.start_sequence!(F; exchange = ((1, 8),)),
        () -> PMC.start_sequence!(F; fresh = true),
    )
        @test start() === F
        @test_throws ErrorException _qr_solve(F, b)
        PMC.factor!(F, A)
        @test _qr_solve(F, b) == x
    end
    # The limit is the number of columns, not of rows.
    @test_throws ArgumentError PMC.remember_order!(F, A; last_columns = [9])
    @test_throws ArgumentError PMC.start_sequence!(F; exchange = ((1, 9),))
end

@testset "QR cache: several tasks" begin
    A = _tall_matrix(60, 40)
    b = randn(_RNG, 60)
    matrices = [k * A for k in 1.0:16.0]
    F = _qr_cache(A)
    PMC.factor!(F, A)
    tasks = map(matrices) do M
        worker = PMC.worker_cache(F)
        Threads.@spawn begin
            PMC.factor!(worker, M)
            _qr_solve(worker, b)
        end
    end
    for (M, x) in zip(matrices, fetch.(tasks))
        @test x ≈ Matrix(M) \ b
    end
    @test PMC.is_factored(F)

    PMC._with_owner(F) do
        @test_throws TaskFailedException fetch(Threads.@spawn PMC.factor!(F, A))
    end
end

@testset "QR cache: wrong use is an error" begin
    A = _tall_matrix(12, 8)
    @test_throws DimensionMismatch _qr_cache(SparseArrays.sparse(A'))
    F = _qr_cache(A)
    @test_throws ErrorException _qr_solve(F, zeros(12))
    PMC.factor!(F, A)
    b = randn(_RNG, 12)
    x = _qr_solve(F, b)
    @test_throws DimensionMismatch _qr_solve(F, zeros(8))
    @test_throws DimensionMismatch PMC.solve!(F, zeros(12))
    # Another size or pattern keeps the factor.
    @test_throws DimensionMismatch PMC.factor!(F, _tall_matrix(13, 8))
    other = SparseArrays.sparse(1:8, 1:8, ones(8), 12, 8)
    @test_throws ArgumentError PMC.factor!(F, other)
    @test _qr_solve(F, b) == x
    @test_throws ErrorException deepcopy(F)
    @test_throws ArgumentError PMC.tsolve!(F, b)
    @test_throws ArgumentError PMC.condest!(F, A)
    # A NaN leaves no factor.
    bad = copy(A)
    bad.nzval[1] = NaN
    @test_throws ArgumentError PMC.factor!(F, bad)
    @test !PMC.is_factored(F)
    # The pattern of the cache is a copy.
    PMC.factor!(F, A)
    @test F.colptr == SparseArrays.getcolptr(A) .- 1
    @test F.rowval == SparseArrays.rowvals(A) .- 1
end

@testset "QR cache: a finalized cache can be used again" begin
    A = _tall_matrix(20, 10)
    b = randn(_RNG, 20)
    F = _qr_cache(A)
    PMC.factor!(F, A)
    x = _qr_solve(F, b)
    finalize(F)
    @test !PMC.is_factored(F)
    PMC.factor!(F, A)
    @test _qr_solve(F, b) == x
end

@testset "QR is not a solver of the network matrices" begin
    # A singular network matrix must stay an error.
    ABA = SparseArrays.sparse([1.0 -1.0; -1.0 1.0])
    @test_throws "got PowerMatricesCore.SparseQRSolver" PMC._create_factorization(
        PMC.SparseQRSolver(), ABA,
    )
    @test_throws "Unsupported linear solver" PMC.resolve_linear_solver("SparseQR")
end

@testset "QR cache: an error of the library does not damage the task" begin
    # No computer can give the workspace for these rows.
    huge = SparseArrays.spzeros(2^62, 3)
    A = _tall_matrix(12, 8)
    b = randn(_RNG, 12)
    F = _qr_cache(huge)
    for _ in 1:2
        @test_throws OutOfMemoryError PMC.factor!(F, huge)
        @test !PMC.is_factored(F)
        G = _qr_cache(A)
        PMC.factor!(G, A)
        @test _qr_solve(G, b) ≈ Matrix(A) \ b
        # The error handler of `SparseArrays` is in place again.
        @test LinearAlgebra.qr(A) \ b ≈ Matrix(A) \ b
    end
end
