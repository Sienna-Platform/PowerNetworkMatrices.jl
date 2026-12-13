import SparseArrays
import LinearAlgebra
import Random

@testset "Linear-solver caches share the LinearSolverCache supertype" begin
    @test PMC.KLULinSolveCache{Float64, Int32} <: PMC.LinearSolverCache
    @test PMC.KLULinSolveCache{Float64, Int64} <: PMC.LinearSolverCache
    @test PMC.AAFactorCache <: PMC.LinearSolverCache
end

@testset "KLU wrapper: real round-trip and refactor" begin
    n = 50
    rng_vals = collect(1.0:n)
    A = SparseArrays.spdiagm(0 => rng_vals .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    x = collect(1.0:n)
    b = A * x

    cache = PMC.klu_factorize(A)
    @test PMC.is_factored(cache)
    @test size(cache) == (n, n)

    y = copy(b)
    PMC.solve!(cache, y)
    @test isapprox(y, x, atol = 1e-10)

    # Refactor with new values, same pattern.
    A2 = SparseArrays.spdiagm(0 => rng_vals .+ 2.0,
        1 => fill(0.2, n - 1), -1 => fill(0.2, n - 1))
    x2 = randn(n)
    b2 = A2 * x2
    PMC.numeric_refactor!(cache, A2)
    y2 = copy(b2)
    PMC.solve!(cache, y2)
    @test isapprox(y2, x2, atol = 1e-9)

    # Pattern change should be rejected with check_pattern=true.
    A3 = copy(A2)
    A3[2, n] = 1.0
    @test_throws ArgumentError PMC.numeric_refactor!(cache, A3)
end

@testset "KLU wrapper: tsolve! solves Aᵀ x = b" begin
    n = 30
    # Asymmetric matrix so transposing actually exercises the transpose path.
    A = SparseArrays.spdiagm(
        0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.5, n - 1),
        -1 => fill(0.1, n - 1),
    )
    cache = PMC.klu_factorize(A)

    # Single RHS.
    x = randn(n)
    b = transpose(A) * x
    y = copy(b)
    PMC.tsolve!(cache, y)
    @test isapprox(y, x, atol = 1e-10)

    # Multiple RHS, dense matrix path.
    X = randn(n, 4)
    B = transpose(A) * X
    Y = copy(B)
    PMC.tsolve!(cache, Y)
    @test isapprox(Y, X, atol = 1e-10)
end

@testset "KLU wrapper: reuse_symbolic=false rebuilds analysis on refactor" begin
    n = 25
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    x = collect(1.0:n)
    b = A * x

    cache = PMC.klu_factorize(A; reuse_symbolic = false)
    @test PMC.is_factored(cache)
    y = copy(b)
    PMC.solve!(cache, y)
    @test isapprox(y, x, atol = 1e-10)

    # A pattern change is allowed because each refactor reruns
    # `symbolic_factor!` from scratch.
    A2 = copy(A)
    A2[1, n] = 0.25
    x2 = randn(n)
    b2 = A2 * x2
    PMC.full_refactor!(cache, A2)
    y2 = copy(b2)
    PMC.solve!(cache, y2)
    @test isapprox(y2, x2, atol = 1e-9)
end

@testset "KLU wrapper: solve_sparse matches dense path" begin
    n, m = 30, 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)

    # Build a deliberately sparse RHS.
    rows = vcat([1, 5, 12, n], [3, 9, n - 1])
    cols = vcat(fill(2, 4), fill(7, 3))
    vals = [1.0, -2.0, 3.5, -0.5, 2.0, -1.0, 1.5]
    B = SparseArrays.sparse(rows, cols, vals, n, m)

    out = PMC.solve_sparse(cache, B)
    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(out, Bdense, atol = 1e-10)
end

@testset "KLU wrapper: solve_sparse zeros empty columns" begin
    n = 20
    A = SparseArrays.spdiagm(0 => fill(2.0, n), 1 => fill(-1.0, n - 1),
        -1 => fill(-1.0, n - 1))
    cache = PMC.klu_factorize(A)
    rows = [3, 7]
    cols = [3, 3]
    vals = [1.0, 2.0]
    B = SparseArrays.sparse(rows, cols, vals, n, 5)

    out = PMC.solve_sparse(cache, B)
    @test all(==(0.0), out[:, 1])
    @test all(==(0.0), out[:, 2])
    @test all(==(0.0), out[:, 4])
    @test all(==(0.0), out[:, 5])
    @test !all(==(0.0), out[:, 3])

    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(out, Bdense, atol = 1e-12)
end

@testset "KLU wrapper: backslash" begin
    n = 25
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)
    x = randn(n)
    b = A * x
    @test isapprox(cache \ b, x, atol = 1e-10)
end

@testset "KLU wrapper: ComplexF64 path" begin
    n = 12
    A = SparseArrays.spdiagm(
        0 => ComplexF64.(collect(1.0:n) .+ 1.0im),
        1 => fill(0.1 + 0.0im, n - 1),
        -1 => fill(0.1 + 0.0im, n - 1),
    )
    x = ComplexF64.(randn(n) .+ 1im .* randn(n))
    b = A * x

    cache = PMC.klu_factorize(A)
    y = copy(b)
    PMC.solve!(cache, y)
    @test isapprox(y, x, atol = 1e-10)

    # Sparse RHS path on the complex cache.
    rows = [1, n]
    cols = [1, 2]
    vals = ComplexF64.([1.0 + 0.5im, 2.0 - 0.3im])
    B = SparseArrays.sparse(rows, cols, vals, n, 3)
    out = PMC.solve_sparse(cache, B)
    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(out, Bdense, atol = 1e-10)
end

@testset "KLU wrapper: solve_sparse! into a view" begin
    n = 15
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 5.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)
    nrhs = 6
    B = SparseArrays.sprand(n, nrhs, 0.2)

    full = zeros(n + 4, nrhs)
    PMC.solve_sparse!(cache, B, view(full, 3:(n + 2), :))

    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(full[3:(n + 2), :], Bdense, atol = 1e-10)
    @test all(==(0.0), full[1:2, :])
    @test all(==(0.0), full[(n + 3):end, :])
end

@testset "KLU wrapper: solve_sparse! block chunking matches monolithic solve" begin
    # Many sparse columns with small block must give the same answer as a
    # large block: defends the bottleneck-preservation contract from the
    # original plan (n × block working set, not n × nrhs).
    n = 80
    nrhs = 250
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 5.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)
    B = SparseArrays.sprand(n, nrhs, 0.05)

    Xbig = PMC.solve_sparse(cache, B; block = 256)
    Xsmall = PMC.solve_sparse(cache, B; block = 7)
    @test isapprox(Xbig, Xsmall, atol = 1e-12)

    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(Xsmall, Bdense, atol = 1e-10)
end

@testset "KLU wrapper: warm solve! / numeric_refactor! are non-allocating" begin
    n = 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)
    b = randn(n)

    # Warm-up to compile.
    y = copy(b)
    PMC.solve!(cache, y)
    A2 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 2.0,
        1 => fill(0.2, n - 1), -1 => fill(0.2, n - 1))
    PMC.numeric_refactor!(cache, A2)

    # Hot path: solve! mutates the buffer in place; no allocations.
    y .= b
    alloc_solve = @allocated PMC.solve!(cache, y)
    @test alloc_solve == 0

    alloc_refactor = @allocated PMC.numeric_refactor!(cache, A2)
    @test alloc_refactor == 0
end

@testset "KLU wrapper: solve_sparse! warm working set is bounded" begin
    n = 50
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)
    B = SparseArrays.sprand(n, 100, 0.05)
    out = Matrix{Float64}(undef, n, 100)

    PMC.solve_sparse!(cache, B, out; block = 32)
    # Warm call must not scale with `n * nrhs`; bound is well below that.
    alloc_warm = @allocated PMC.solve_sparse!(cache, B, out; block = 32)
    @test alloc_warm < n * size(B, 2) * sizeof(Float64) ÷ 4
end

# ---------------------------------------------------------------------------
# Int32 index-type path
# ---------------------------------------------------------------------------

@testset "KLU wrapper: Int32 real round-trip and refactor" begin
    n = 50
    rng_vals = collect(1.0:n)
    A64 = SparseArrays.spdiagm(0 => rng_vals .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    A = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    x = collect(1.0:n)
    b = A64 * x

    cache = PMC.klu_factorize(A)
    @test PMC.is_factored(cache)
    @test cache isa PMC.KLUWrapper.KLULinSolveCache{Float64, Int32}
    @test size(cache) == (n, n)

    y = copy(b)
    PMC.solve!(cache, y)
    @test isapprox(y, x, atol = 1e-10)

    # Refactor with new values, same pattern.
    A2_64 = SparseArrays.spdiagm(0 => rng_vals .+ 2.0,
        1 => fill(0.2, n - 1), -1 => fill(0.2, n - 1))
    A2 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A2_64)
    x2 = randn(n)
    b2 = A2_64 * x2
    PMC.numeric_refactor!(cache, A2)
    y2 = copy(b2)
    PMC.solve!(cache, y2)
    @test isapprox(y2, x2, atol = 1e-9)
end

@testset "KLU wrapper: Int32 vs Int64 solves agree bit-for-bit" begin
    # KLU is deterministic; identical entries and identical permutation give
    # identical solves regardless of the C entry point's index width.
    Random.seed!(0xC0FFEE)
    n = 200
    A64 = SparseArrays.spdiagm(0 => 4.0 .+ rand(n), 1 => 0.1 .* rand(n - 1),
        -1 => 0.1 .* rand(n - 1))
    A32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)

    c64 = PMC.klu_factorize(A64)
    c32 = PMC.klu_factorize(A32)
    @test c64 isa PMC.KLUWrapper.KLULinSolveCache{Float64, Int64}
    @test c32 isa PMC.KLUWrapper.KLULinSolveCache{Float64, Int32}

    b = randn(n)
    y64 = copy(b)
    y32 = copy(b)
    PMC.solve!(c64, y64)
    PMC.solve!(c32, y32)
    @test y64 == y32   # bit-equal
end

@testset "KLU wrapper: Int32 solve_sparse! agrees with dense reference" begin
    Random.seed!(0xBEEF)
    n = 80
    A_dense = Matrix(SparseArrays.sprandn(n, n, 0.1)) + 4 * LinearAlgebra.I
    A = SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.sparse(A_dense))
    cache = PMC.klu_factorize(A)

    B_dense = SparseArrays.sprandn(n, 20, 0.1)
    B = SparseArrays.SparseMatrixCSC{Float64, Int32}(B_dense)

    out = PMC.solve_sparse(cache, B)
    @test isapprox(out, A_dense \ Matrix(B_dense); atol = 1e-9)
end

@testset "KLU wrapper: Int32 numeric_refactor! is allocation-free" begin
    n = 100
    A64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.05, n - 1), -1 => fill(0.05, n - 1))
    A = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    cache = PMC.klu_factorize(A)

    A2_64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.5,
        1 => fill(0.07, n - 1), -1 => fill(0.07, n - 1))
    A2 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A2_64)

    # Warm up specialization on the Int32 path.
    PMC.numeric_refactor!(cache, A2)
    alloc = @allocated PMC.numeric_refactor!(cache, A2)
    @test alloc == 0
end

# ---------------------------------------------------------------------------
# Performance-knob surface
# ---------------------------------------------------------------------------

@testset "KLU wrapper: condest! works on both index types" begin
    n = 60
    A64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    A32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)

    for cache in (PMC.klu_factorize(A64), PMC.klu_factorize(A32))
        b = randn(n)
        y = copy(b)
        PMC.solve!(cache, y)
        @test isapprox(y, A64 \ b, atol = 1e-10)

        c = PMC.KLUWrapper.condest!(cache)
        @test c > 0
    end
end

@testset "KLU wrapper: same-nnz pattern mismatch errors and leaves the cache intact" begin
    n = 30
    D = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0)
    one_at(i, j) = SparseArrays.sparse([i], [j], [0.5], n, n)
    A = D + one_at(1, n)
    for Ti in (Int64, Int32)
        At = SparseArrays.SparseMatrixCSC{Float64, Ti}(A)
        cache = PMC.klu_factorize(At)
        colptr = copy(cache.colptr)
        rowval = copy(cache.rowval)
        # Same nnz: a different row in the same column, then a different column.
        for B in (D + one_at(2, n), D + one_at(n, 1))
            Bt = SparseArrays.SparseMatrixCSC{Float64, Ti}(B)
            @test SparseArrays.nnz(Bt) == SparseArrays.nnz(At)
            @test_throws ArgumentError PMC.numeric_refactor!(cache, Bt)
            @test_throws ArgumentError PMC.KLUWrapper.symbolic_refactor!(cache, Bt)
            @test cache.colptr == colptr
            @test cache.rowval == rowval
        end
        PMC.numeric_refactor!(cache, At)
        y = ones(n)
        PMC.solve!(cache, y)
        @test isapprox(y, A \ ones(n); atol = 1e-12)
    end
end

@testset "KLU wrapper: snapshot_values = false" begin
    n = 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    A2 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 2.0,
        1 => fill(0.2, n - 1), -1 => fill(0.2, n - 1))
    for Ti in (Int64, Int32)
        At = SparseArrays.SparseMatrixCSC{Float64, Ti}(A)
        A2t = SparseArrays.SparseMatrixCSC{Float64, Ti}(A2)
        on = PMC.klu_factorize(At)
        off = PMC.klu_factorize(At; snapshot_values = false)
        PMC.numeric_refactor!(on, A2t)
        PMC.numeric_refactor!(off, A2t)
        @test isempty(off.nzval)
        b = randn(n)
        y_on = copy(b)
        y_off = copy(b)
        PMC.solve!(on, y_on)
        PMC.solve!(off, y_off)
        @test y_on == y_off
        @test (@allocated PMC.numeric_refactor!(off, A2t)) == 0
        # Snapshot-dependent paths error loudly; the explicit-matrix condest! works.
        @test_throws ErrorException PMC.KLUWrapper.condest!(off)
        @test_throws ErrorException PMC.KLUWrapper._recover_factorization!(off)
        @test PMC.KLUWrapper.condest!(off, A2t) == PMC.KLUWrapper.condest!(on)
        @test PMC.KLUWrapper.condest!(on, A2t) == PMC.KLUWrapper.condest!(on)
        @test_throws ArgumentError PMC.KLUWrapper.condest!(
            off,
            SparseArrays.SparseMatrixCSC{Float64, Ti}(
                A2 + SparseArrays.sparse([1], [n], [1.0], n, n),
            ),
        )
    end
end

# ---------------------------------------------------------------------------
# Iterative refinement
# ---------------------------------------------------------------------------

@testset "KLU wrapper: solve_w_refinement matches direct solve on well-conditioned A" begin
    Random.seed!(2)
    n = 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = PMC.klu_factorize(A)

    x_true = randn(n)
    b = A * x_true
    X = PMC.solve_w_refinement(cache, A, b)
    @test isapprox(X, x_true, atol = 1e-12)
end

@testset "KLU wrapper: solve_w_refinement! recovers ill-conditioned solve" begin
    # Build a noticeably ill-conditioned tridiagonal so a single back-solve
    # leaves residual headroom that refinement actually closes.
    Random.seed!(3)
    n = 50
    A = SparseArrays.spdiagm(0 => fill(1.0, n), 1 => fill(1.0 - 1e-10, n - 1))
    cache = PMC.klu_factorize(A)

    x_true = randn(n)
    b = A * x_true
    X = zeros(n)
    PMC.solve_w_refinement!(cache, A, X, b; tol = 1e-12)
    @test isapprox(X, x_true, atol = 1e-8)
end

@testset "KLU wrapper: solve_w_refinement requires a factored cache" begin
    n = 10
    A = SparseArrays.spdiagm(0 => 1.0:n)
    cache = PMC.KLUWrapper.KLULinSolveCache(A)  # not factored
    b = randn(n)
    @test_throws ErrorException PMC.solve_w_refinement(cache, A, b)
end

@testset "KLU wrapper: solve_w_refinement rejects mismatched element types" begin
    n = 10
    A = SparseArrays.spdiagm(0 => 1.0:n)
    cache = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(cache, A)
    @test_throws MethodError PMC.solve_w_refinement(cache, A, rand(Float32, n))
    Ac = SparseArrays.spdiagm(0 => ComplexF64.(1.0:n))
    @test_throws ArgumentError PMC.solve_w_refinement(cache, Ac, rand(ComplexF64, n))
end

@testset "KLU wrapper: solve_w_refinement works on Int32 cache" begin
    Random.seed!(4)
    n = 30
    A64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.05, n - 1), -1 => fill(0.05, n - 1))
    A = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    cache = PMC.klu_factorize(A)
    x_true = randn(n)
    b = A64 * x_true
    X = PMC.solve_w_refinement(cache, A, b)
    @test isapprox(X, x_true, atol = 1e-10)
end

@testset "make_linear_solver_cache and factorization_ok on KLU" begin
    A = SparseArrays.spdiagm(0 => fill(2.0, 5), 1 => fill(0.1, 4), -1 => fill(0.1, 4))
    cache = PMC.make_linear_solver_cache(PMC.KLUSolver(), A; snapshot_values = false)
    @test cache isa PMC.KLULinSolveCache{Float64, Int}
    @test !cache.snapshot_values
    @test PMC.make_linear_solver_cache(PMC.KLUSolver(), A).snapshot_values
    PMC.full_factor!(cache, A)
    @test PMC.factorization_ok(cache, A)
end

@testset "KLULinSolveCache: btf keyword" begin
    Random.seed!(7)
    A = SparseArrays.blockdiag(
        SparseArrays.sprand(Random.MersenneTwister(5), 40, 40, 0.1) + 10 * LinearAlgebra.I,
        SparseArrays.sprand(Random.MersenneTwister(6), 40, 40, 0.1) + 10 * LinearAlgebra.I,
    )
    x_true = randn(80)
    b = A * x_true

    cache = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(cache, A)
    @test PMC.KLUWrapper._factor_stats(cache).nblocks >= 2
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    PMC.KLUWrapper.full_factor!(cache, A)
    @test PMC.KLUWrapper._factor_stats(cache).nblocks == 1
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = PMC.klu_factorize(A; btf = false)
    @test PMC.KLUWrapper._factor_stats(cache).nblocks == 1
end

@testset "KLULinSolveCache: factor_epoch" begin
    I3 = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    J3 = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    A1 = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3),
    )
    cache = PMC.KLUWrapper.KLULinSolveCache(A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 0
    PMC.KLUWrapper.full_factor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 1
    PMC.KLUWrapper.numeric_refactor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 1
    PMC.KLUWrapper.pivoted_factor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 2
    PMC.KLUWrapper.drop_numeric!(cache)
    PMC.KLUWrapper.numeric_refactor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 3
    x = [1.0, 2.0, 3.0]
    b = A1 * x
    e = PMC.KLUWrapper.factor_epoch(cache)
    PMC.KLUWrapper._recover_factorization!(cache)
    @test PMC.KLUWrapper.factor_epoch(cache) == e + 1
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A1 * y - b) < 1e-10
end

@testset "KLULinSolveCache: checked_refactor!" begin
    Random.seed!(7)
    I3 = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    J3 = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    A1 = SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3)
    A3 = SparseArrays.sparse(I3, J3, vec([1e-12 2 1; 8 1 1; 1 1 4]), 3, 3)
    x = randn(3)
    b3 = A3 * x
    for idx_type in (Int32, Int64)
        A1i = SparseArrays.SparseMatrixCSC{Float64, idx_type}(A1)
        A3i = SparseArrays.SparseMatrixCSC{Float64, idx_type}(A3)
        cache = PMC.KLUWrapper.KLULinSolveCache(A1i)
        PMC.KLUWrapper.full_factor!(cache, A1i)
        @test PMC.KLUWrapper.factor_epoch(cache) == 1
        @test PMC.KLUWrapper.checked_refactor!(cache, A1i * 1.01)
        @test PMC.KLUWrapper.factor_epoch(cache) == 1
        @test !PMC.KLUWrapper.checked_refactor!(cache, A3i)
        @test PMC.KLUWrapper.factor_epoch(cache) == 2
        y = copy(b3)
        PMC.solve!(cache, y)
        @test LinearAlgebra.norm(A3i * y - b3) / LinearAlgebra.norm(b3) < 1e-10
    end
    cache = PMC.KLUWrapper.KLULinSolveCache(A1)
    PMC.KLUWrapper.symbolic_factor!(cache, A1)
    @test !PMC.KLUWrapper.checked_refactor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 1
    # The baseline belongs to the factorization `factor_epoch` names: a fresh
    # factorization replaces it, so the next call re-reads it.
    G = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse(I3, J3, vec([4.0 1 0; 1 4 1; 0 1 4]), 3, 3),
    )
    C = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse(I3, J3, vec([1.0 1 0; 1 1+1e-6 0; 0 0 1]), 3, 3),
    )
    # Broadcast over a sparse matrix drops stored zeros; build the scaled
    # matrices from the dense ones so their pattern matches G and C.
    G1 = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse(I3, J3, vec(1.01 .* [4.0 1 0; 1 4 1; 0 1 4]), 3, 3),
    )
    C1 = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse(I3, J3, vec(1.01 .* [1.0 1 0; 1 1+1e-6 0; 0 0 1]), 3, 3),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(G)
    PMC.KLUWrapper.full_factor!(c, G)
    @test PMC.KLUWrapper.checked_refactor!(c, G1)
    PMC.KLUWrapper.full_factor!(c, C)
    epoch = PMC.KLUWrapper.factor_epoch(c)
    @test PMC.KLUWrapper.checked_refactor!(c, C1)
    @test PMC.KLUWrapper.factor_epoch(c) == epoch
    # The pattern check runs before any refactor attempt, so a mismatched
    # pattern throws instead of factoring through the cached structure.
    D = SparseArrays.SparseMatrixCSC{Float64, Int32}(
        SparseArrays.sparse([1, 2, 3], [1, 2, 3], [2.0, 2, 2], 3, 3),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(G)
    PMC.KLUWrapper.symbolic_factor!(c, G)
    @test_throws ArgumentError PMC.KLUWrapper.checked_refactor!(c, D)
    # A refactor before the first checked call leaves the baseline stale, so the
    # first checked call re-pivots instead of accepting A against its own factors.
    for Ti in (Int32, Int64)
        A1i = SparseArrays.SparseMatrixCSC{Float64, Ti}(A1)
        G2 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1; 1 2]))
        C2 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([1.0 1; 1 1+1e-6]),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(G2)
        PMC.KLUWrapper.full_factor!(c, G2)
        PMC.KLUWrapper.numeric_refactor!(c, C2)
        @test PMC.KLUWrapper.checked_refactor!(c, C2; reject_ratio = 0.5) == false
        @test PMC.KLUWrapper.factor_epoch(c) == 2
        # A NaN value gives the fresh factorization an rcond of 0, which errors.
        AN = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([NaN 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A1i)
        PMC.KLUWrapper.full_factor!(c, A1i)
        @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c, AN)
        # A symbolic-only cache gets a real factorization on the first checked call.
        c = PMC.KLUWrapper.KLULinSolveCache(A1i)
        PMC.KLUWrapper.symbolic_factor!(c, A1i)
        @test PMC.KLUWrapper.checked_refactor!(c, A1i) == false
        @test PMC.KLUWrapper.factor_epoch(c) == 1
        b = A1i * x
        y = copy(b)
        PMC.solve!(c, y)
        @test LinearAlgebra.norm(A1i * y - b) / LinearAlgebra.norm(b) < 1e-12
    end
end

@testset "KLULinSolveCache: deepcopy is an error" begin
    A = SparseArrays.sparse([4.0 1.0; 1.0 3.0])
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    @test_throws ErrorException deepcopy(c)
    @test_throws ErrorException deepcopy([c])
end

@testset "numeric_refactor!: a failed refactor drops the numeric factorization" begin
    A = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    e0 = PMC.KLUWrapper.factor_epoch(c)
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.numeric_refactor!(
        c,
        SparseArrays.sparse([1.0 1.0; 1.0 1.0]),
    )
    @test !PMC.KLUWrapper.is_factored(c)
    PMC.KLUWrapper.numeric_refactor!(c, A)
    @test PMC.KLUWrapper.factor_epoch(c) == e0 + 1
    y = [3.0, 3.0]
    PMC.solve!(c, y)
    @test isapprox(y, [1.0, 1.0]; atol = 1e-12)
end

@testset "numeric_refactor!: the pattern check also runs after a dropped factorization" begin
    A = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.numeric_refactor!(
        c,
        SparseArrays.sparse([1.0 1.0; 1.0 1.0]),
    )
    @test_throws ArgumentError PMC.KLUWrapper.numeric_refactor!(
        c,
        SparseArrays.sparse([2.0 0.0; 1.0 2.0]),
    )
end

@testset "checked_refactor!: a failed baseline drops the numeric factorization" begin
    A = SparseArrays.sparse(fill(1.0, 1, 1))
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.symbolic_factor!(c, A)
    @test_throws Exception PMC.KLUWrapper.checked_refactor!(
        c,
        SparseArrays.sparse(fill(NaN, 1, 1)),
    )
    @test !PMC.KLUWrapper.is_factored(c)
    @test PMC.KLUWrapper.checked_refactor!(c, A) == false
    @test PMC.KLUWrapper.is_factored(c)
end
