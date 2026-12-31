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
        () -> PMC.start_sequence!(F; swapped_columns = ((1, 8),)),
        () -> PMC.start_sequence!(F; fresh = true),
    )
        @test start() === F
        @test_throws ErrorException _qr_solve(F, b)
        PMC.factor!(F, A)
        @test _qr_solve(F, b) == x
    end
    # The limit is the number of columns, not of rows.
    @test_throws ArgumentError PMC.remember_order!(F, A; last_columns = [9])
    @test_throws ArgumentError PMC.start_sequence!(F; swapped_columns = ((1, 9),))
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

@testset "QR cache: solve_sparse! of a tall matrix" begin
    A = _tall_matrix(50, 20)
    F = _qr_cache(A)
    PMC.factor!(F, A)
    B = SparseArrays.sprand(_RNG, 50, 4, 0.2)
    out = zeros(20, 4)
    @test PMC.solve_sparse!(F, B, out) === out
    @test out ≈ Matrix(A) \ Matrix(B)
    @test_throws DimensionMismatch PMC.solve_sparse!(F, B, zeros(50, 4))
    # A view of a larger matrix, and a right side with no columns.
    padded = zeros(22, 6)
    view_out = view(padded, 1:20, 2:5)
    @test PMC.solve_sparse!(F, B, view_out) === view_out
    @test view_out ≈ Matrix(A) \ Matrix(B)
    @test iszero(padded[21:22, :]) && iszero(padded[:, [1, 6]])
    @test isempty(PMC.solve_sparse!(F, SparseArrays.spzeros(50, 0), zeros(20, 0)))
end

@testset "QR cache: refinement needs a square matrix" begin
    A = _tall_matrix(50, 20)
    F = _qr_cache(A)
    PMC.factor!(F, A)
    b = randn(_RNG, 50)
    @test_throws ArgumentError PMC.solve_w_refinement(F, A, b)
    @test_throws "solve!(X, F, B)" PMC.solve_w_refinement(F, A, b)
    @test_throws ArgumentError PMC.solve_w_refinement!(F, A, zeros(50), b)
end

function _copy_dense!(X, source)
    reference = Ref(source)
    GC.@preserve reference begin
        pointer = Base.unsafe_convert(Ptr{SparseArrays.CHOLMOD.cholmod_dense}, reference)
        return PMC._copy_dense!(X, pointer)
    end
end

@testset "QR cache: copy of the solution to X" begin
    n = 7
    values = randn(_RNG, n, 3)
    padded = [values; zeros(2, 3)]
    for (d, storage) in ((n, values), (n + 2, padded))
        source = SparseArrays.CHOLMOD.cholmod_dense()
        source.nrow, source.ncol, source.d = n, 3, d
        source.x = pointer(storage)
        GC.@preserve values padded begin
            for X in (
                zeros(n, 3),
                view(zeros(n + 2, 3), 1:n, :),
                view(zeros(n, 6), :, 1:2:5),
                view(zeros(n, 3), :, 3:-1:1),
            )
                _copy_dense!(X, source)
                @test X == values
            end
            x = zeros(n)
            source.ncol = 1
            _copy_dense!(x, source)
            @test x == values[:, 1]
            y = zeros(2n)
            _copy_dense!(view(y, 1:2:(2n)), source)
            @test y[1:2:end] == values[:, 1]
            @test_throws ErrorException _copy_dense!(zeros(n + 1), source)
        end
    end
    @test PMC._is_contiguous(zeros(n, 3))
    @test PMC._is_contiguous(view(zeros(n + 2, 3), :, 1:2))
    @test !PMC._is_contiguous(view(zeros(n + 2, 3), 1:n, :))
    @test !PMC._is_contiguous(view(zeros(n, 6), :, 1:2:5))
    @test !PMC._is_contiguous(view(zeros(2n), 1:2:(2n)))
end

@testset "QR cache: a library call starts with a clean status" begin
    common = SparseArrays.CHOLMOD.getcommon(Int)
    common[].status = SparseArrays.CHOLMOD.CHOLMOD_OUT_OF_MEMORY
    @test PMC._without_error_handler(c -> c[].status) == SparseArrays.CHOLMOD.CHOLMOD_OK
end

@testset "QR cache: the status is clean after a failed call" begin
    CH = SparseArrays.CHOLMOD
    common = CH.getcommon(Int)
    @test_throws "status = $(CH.CHOLMOD_INVALID)" PMC._without_error_handler() do c
        c[].status = CH.CHOLMOD_INVALID
        PMC._throw_spqr(c, "test")
    end
    @test common[].status == CH.CHOLMOD_OK
end

@testset "QR cache: rank" begin
    L = SparseArrays.sparse([2.0 -1.0 -1.0; -1.0 2.0 -1.0; -1.0 -1.0 2.0])
    gap = SparseArrays.sparse([1.0 0.0 3.0; 2.0 0.0 1.0; 0.0 0.0 2.0])
    cases = (
        (SparseArrays.sparse(LinearAlgebra.I, 5, 5) * 1.0, 5),
        (L, 2),
        (gap, 2),
        (SparseArrays.sparse([1.0 1e-14; 0.0 1e-14]), 1),
        (_tall_matrix(90, 40), 40),
        (SparseArrays.sparse(hcat(randn(_RNG, 30), randn(_RNG, 30), zeros(30))), 2),
    )
    for (A, r) in cases
        F = _qr_cache(A)
        @test_throws "factor!" LinearAlgebra.rank(F)
        PMC.factor!(F, A)
        @test LinearAlgebra.rank(F) == r
    end

    # A worker has its own rank, and a new factor updates it.
    F = _qr_cache(L)
    PMC.factor!(F, L)
    worker = PMC.worker_cache(F)
    @test_throws "factor!" LinearAlgebra.rank(worker)
    full = L + 1.0 * LinearAlgebra.I
    PMC.factor!(worker, full)
    @test LinearAlgebra.rank(worker) == 3
    @test LinearAlgebra.rank(F) == 2
    PMC.factor!(F, full)
    @test LinearAlgebra.rank(F) == 3

    # The singular solution is basic: the dropped unknown is zero.
    T = SparseArrays.sparse([1.0 1e-14; 0.0 1e-14])
    Q = _qr_cache(T)
    PMC.factor!(Q, T)
    @test LinearAlgebra.rank(Q) < size(Q, 2)
    @test iszero(_qr_solve(Q, [1.0, 1.0])[2])
end

@testset "QR cache: tol" begin
    T = SparseArrays.sparse([1.0 1e-14; 0.0 1e-14])
    tight = PMC.LinearSolverCache(PMC.SparseQRSolver(), T; tol = 1e-16)
    PMC.factor!(tight, T)
    @test LinearAlgebra.rank(tight) == 2
    @test _qr_solve(tight, [1.0, 1.0]) ≈ [0.0, 1e14] atol = 1e-3
    loose = PMC.LinearSolverCache(PMC.SparseQRSolver(), T; tol = 1e-10)
    PMC.factor!(loose, T)
    @test LinearAlgebra.rank(loose) == 1
    zero_tol = PMC.LinearSolverCache(PMC.SparseQRSolver(), T; tol = 0)
    PMC.factor!(zero_tol, T)
    @test LinearAlgebra.rank(zero_tol) == 2
    # A worker keeps the tolerance.
    worker = PMC.worker_cache(loose)
    PMC.factor!(worker, T)
    @test worker.tol == 1e-10
    @test LinearAlgebra.rank(worker) == 1
    for bad in (-1.0, -0.5, -2.0, -2, NaN, Inf, -Inf)
        @test_throws ArgumentError PMC.LinearSolverCache(PMC.SparseQRSolver(), T; tol = bad)
    end
end
