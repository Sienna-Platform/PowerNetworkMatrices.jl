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

function _klu_full_sparse_3x3(M::AbstractMatrix{Float64}, ::Type{Ti}) where {Ti}
    I3 = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    J3 = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    return SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse(I3, J3, vec(Float64.(M)), 3, 3),
    )
end

function _measure_checked_refactor_alloc(
    cache::PMC.KLUWrapper.KLULinSolveCache{Float64, Ti},
    A::SparseArrays.SparseMatrixCSC{Float64, Ti},
) where {Ti}
    PMC.KLUWrapper.checked_refactor!(cache, A)
    return @allocated PMC.KLUWrapper.checked_refactor!(cache, A)
end

@testset "KLULinSolveCache: btf keyword ($Ti)" for Ti in (Int32, Int64)
    rng = Random.MersenneTwister(7)
    A64 = SparseArrays.blockdiag(
        SparseArrays.sprand(Random.MersenneTwister(5), 40, 40, 0.1) + 10 * LinearAlgebra.I,
        SparseArrays.sprand(Random.MersenneTwister(6), 40, 40, 0.1) + 10 * LinearAlgebra.I,
    )
    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(A64)
    x_true = randn(rng, 80)
    b = A * x_true

    cache = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(cache, A)
    @test PMC.KLUWrapper._factor_stats(cache).nblocks >= 2
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    PMC.KLUWrapper.full_factor!(cache, A)
    @test isone(PMC.KLUWrapper._factor_stats(cache).nblocks)
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = PMC.klu_factorize(A; btf = false)
    @test isone(PMC.KLUWrapper._factor_stats(cache).nblocks)
end

@testset "KLULinSolveCache: factor_epoch ($Ti)" for Ti in (Int32, Int64)
    A1 = _klu_full_sparse_3x3([1.0 2 1; 8 1 1; 1 1 4], Ti)
    cache = PMC.KLUWrapper.KLULinSolveCache(A1)
    @test iszero(PMC.KLUWrapper.factor_epoch(cache))
    PMC.KLUWrapper.full_factor!(cache, A1)
    @test isone(PMC.KLUWrapper.factor_epoch(cache))
    PMC.KLUWrapper.numeric_refactor!(cache, A1)
    @test isone(PMC.KLUWrapper.factor_epoch(cache))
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

@testset "KLULinSolveCache: checked_refactor! ($Ti)" for Ti in (Int32, Int64)
    rng = Random.MersenneTwister(7)
    A1 = _klu_full_sparse_3x3([1.0 2 1; 8 1 1; 1 1 4], Ti)
    A3 = _klu_full_sparse_3x3([1e-12 2 1; 8 1 1; 1 1 4], Ti)
    x = randn(rng, 3)

    @testset "accepts well-conditioned update and re-pivots on bad pivot" begin
        b3 = A3 * x
        cache = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(cache, A1)
        @test isone(PMC.KLUWrapper.factor_epoch(cache))
        @test PMC.KLUWrapper.checked_refactor!(cache, A1 * 1.01)
        @test isone(PMC.KLUWrapper.factor_epoch(cache))
        @test !PMC.KLUWrapper.checked_refactor!(cache, A3)
        @test PMC.KLUWrapper.factor_epoch(cache) == 2
        y = copy(b3)
        PMC.solve!(cache, y)
        @test LinearAlgebra.norm(A3 * y - b3) / LinearAlgebra.norm(b3) < 1e-10
    end

    @testset "pattern check and baseline tracking" begin
        # Build scaled matrices from dense arrays so stored zeros stay in the pattern.
        G = _klu_full_sparse_3x3([4.0 1 0; 1 4 1; 0 1 4], Ti)
        C = _klu_full_sparse_3x3([1.0 1 0; 1 1+1e-6 0; 0 0 1], Ti)
        G1 = _klu_full_sparse_3x3(1.01 .* [4.0 1 0; 1 4 1; 0 1 4], Ti)
        C1 = _klu_full_sparse_3x3(1.01 .* [1.0 1 0; 1 1+1e-6 0; 0 0 1], Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(G)
        PMC.KLUWrapper.full_factor!(c, G)
        @test PMC.KLUWrapper.checked_refactor!(c, G1)
        PMC.KLUWrapper.full_factor!(c, C)
        epoch = PMC.KLUWrapper.factor_epoch(c)
        @test PMC.KLUWrapper.checked_refactor!(c, C1)
        @test PMC.KLUWrapper.factor_epoch(c) == epoch

        D = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([1, 2, 3], [1, 2, 3], [2.0, 2, 2], 3, 3),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(G)
        PMC.KLUWrapper.symbolic_factor!(c, G)
        @test_throws ArgumentError PMC.KLUWrapper.checked_refactor!(c, D)
    end

    @testset "stale baseline after numeric_refactor! and symbolic-only init" begin
        G2 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1; 1 2]))
        C2 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([1.0 1; 1 1+1e-6]),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(G2)
        PMC.KLUWrapper.full_factor!(c, G2)
        PMC.KLUWrapper.numeric_refactor!(c, C2)
        @test !PMC.KLUWrapper.checked_refactor!(c, C2; reject_ratio = 0.5)
        @test PMC.KLUWrapper.factor_epoch(c) == 2

        AN = _klu_full_sparse_3x3([NaN 2 1; 8 1 1; 1 1 4], Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(c, A1)
        @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c, AN)

        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.symbolic_factor!(c, A1)
        @test !PMC.KLUWrapper.checked_refactor!(c, A1)
        @test isone(PMC.KLUWrapper.factor_epoch(c))
        b = A1 * x
        y = copy(b)
        PMC.solve!(c, y)
        @test LinearAlgebra.norm(A1 * y - b) / LinearAlgebra.norm(b) < 1e-12
    end
end

@testset "KLULinSolveCache: deepcopy is an error" begin
    A = SparseArrays.sparse([4.0 1.0; 1.0 3.0])
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    @test_throws ErrorException deepcopy(c)
    @test_throws ErrorException deepcopy([c])
end

@testset "numeric_refactor!: failed refactor drops numeric ($Ti)" for Ti in (Int32, Int64)
    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1.0; 1.0 2.0]))
    A_sing = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse([1.0 1.0; 1.0 1.0]),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    e0 = PMC.KLUWrapper.factor_epoch(c)
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.numeric_refactor!(
        c,
        A_sing,
    )
    @test !PMC.KLUWrapper.is_factored(c)
    PMC.KLUWrapper.numeric_refactor!(c, A)
    @test PMC.KLUWrapper.factor_epoch(c) == e0 + 1
    y = [3.0, 3.0]
    PMC.solve!(c, y)
    @test isapprox(y, [1.0, 1.0]; atol = 1e-12)
end

@testset "numeric_refactor!: pattern check after dropped factorization ($Ti)" for Ti in (
    Int32,
    Int64,
)
    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1.0; 1.0 2.0]))
    A_sing = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse([1.0 1.0; 1.0 1.0]),
    )
    A_diff = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse([2.0 0.0; 1.0 2.0]),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    PMC.KLUWrapper.full_factor!(c, A)
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.numeric_refactor!(
        c,
        A_sing,
    )
    @test_throws ArgumentError PMC.KLUWrapper.numeric_refactor!(c, A_diff)
end

@testset "checked_refactor!: failed baseline drops numeric ($Ti)" for Ti in (Int32, Int64)
    A_good = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.spdiagm(0 => [2.0, 3.0]),
    )
    A_ill = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.spdiagm(0 => [1e-200, 1e200]),
    )
    b_good = [4.0, 9.0]

    # Symbolic-only cache: failed baseline drops numeric and leaves nzval empty.
    c_sym = PMC.KLUWrapper.KLULinSolveCache(A_good)
    c_sym.common[].scale = Cint(0)
    PMC.KLUWrapper.symbolic_factor!(c_sym, A_good)
    @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c_sym, A_ill)
    @test !PMC.KLUWrapper.is_factored(c_sym)
    @test !c_sym.numeric_fresh
    @test isempty(c_sym.nzval)
    @test !PMC.KLUWrapper.checked_refactor!(c_sym, A_good)
    @test PMC.KLUWrapper.is_factored(c_sym)
    @test c_sym.numeric_fresh
    y_sym = copy(b_good)
    PMC.solve!(c_sym, y_sym)
    @test isapprox(y_sym, [2.0, 3.0]; atol = 1e-12)

    # Factored cache: failed baseline preserves nzval and resets numeric_fresh.
    c = PMC.KLUWrapper.KLULinSolveCache(A_good)
    c.common[].scale = Cint(0)
    PMC.KLUWrapper.full_factor!(c, A_good)
    nz0 = copy(c.nzval)
    @test c.numeric_fresh
    @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c, A_ill)
    @test !PMC.KLUWrapper.is_factored(c)
    @test !c.numeric_fresh
    @test c.nzval == nz0
    @test !PMC.KLUWrapper.checked_refactor!(c, A_good)
    @test PMC.KLUWrapper.is_factored(c)
    @test c.numeric_fresh
    y = copy(b_good)
    PMC.solve!(c, y)
    @test isapprox(y, [2.0, 3.0]; atol = 1e-12)
end

@testset "checked_refactor!: Task 1 regression and hardening ($Ti)" for Ti in (Int32, Int64)
    rng = Random.MersenneTwister(17)
    A1 = _klu_full_sparse_3x3([1.0 2.0 1.0; 8.0 1.0 1.0; 1.0 1.0 4.0], Ti)
    x = randn(rng, 3)

    @testset "non-finite entries preserve prior factorization" begin
        A_off_ok = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(
                [1, 1, 2, 1, 3],
                [1, 2, 2, 3, 3],
                [2.0, 1.0, 2.0, 3.0, 2.0],
                3,
                3,
            ),
        )
        A_off_nan = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(
                [1, 1, 2, 1, 3],
                [1, 2, 2, 3, 3],
                [2.0, NaN, 2.0, 3.0, 2.0],
                3,
                3,
            ),
        )
        for use_btf in (true, false)
            c = PMC.KLUWrapper.KLULinSolveCache(A_off_ok; btf = use_btf)
            PMC.KLUWrapper.full_factor!(c, A_off_ok)
            ep0 = PMC.KLUWrapper.factor_epoch(c)
            nz0 = copy(c.nzval)
            @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c, A_off_nan)
            @test PMC.KLUWrapper.is_factored(c)
            @test PMC.KLUWrapper.factor_epoch(c) == ep0
            @test c.nzval == nz0
            b_ok = A_off_ok * x
            y = copy(b_ok)
            PMC.solve!(c, y)
            @test LinearAlgebra.norm(A_off_ok * y - b_ok) / LinearAlgebra.norm(b_ok) < 1e-12
        end

        A_diag_nan = _klu_full_sparse_3x3([NaN 2.0 1.0; 8.0 1.0 1.0; 1.0 1.0 4.0], Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(c, A1)
        ep0 = PMC.KLUWrapper.factor_epoch(c)
        nz0 = copy(c.nzval)
        @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c, A_diag_nan)
        @test PMC.KLUWrapper.is_factored(c)
        @test PMC.KLUWrapper.factor_epoch(c) == ep0
        @test c.nzval == nz0
        b1 = A1 * x
        y = copy(b1)
        PMC.solve!(c, y)
        @test LinearAlgebra.norm(A1 * y - b1) / LinearAlgebra.norm(b1) < 1e-12
    end

    @testset "dimension and nonzeros length guards" begin
        I3 = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        J3 = [1, 1, 1, 2, 2, 2, 3, 3, 3]
        A_rect = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1.0 2.0 1.0; 8.0 1.0 1.0; 1.0 1.0 4.0]), 5, 3),
        )
        A_short = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.spdiagm(0 => [1.0, 2.0, 3.0]),
        )
        for cp in (true, false)
            c = PMC.KLUWrapper.KLULinSolveCache(A1; check_pattern = cp)
            PMC.KLUWrapper.full_factor!(c, A1)
            @test_throws DimensionMismatch PMC.KLUWrapper.symbolic_refactor!(c, A_rect)
            @test_throws DimensionMismatch PMC.KLUWrapper.checked_refactor!(c, A_rect)
            @test_throws DimensionMismatch PMC.KLUWrapper.numeric_refactor!(c, A_rect)
            @test_throws DimensionMismatch PMC.KLUWrapper.pivoted_factor!(c, A_rect)
            @test_throws DimensionMismatch PMC.KLUWrapper.condest!(c, A_rect)
        end
        c_nocheck = PMC.KLUWrapper.KLULinSolveCache(A1; check_pattern = false)
        PMC.KLUWrapper.full_factor!(c_nocheck, A1)
        @test_throws ArgumentError PMC.KLUWrapper.checked_refactor!(c_nocheck, A_short)
        @test_throws ArgumentError PMC.KLUWrapper.numeric_refactor!(c_nocheck, A_short)
    end

    @testset "reject_ratio validation" begin
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(c, A1)
        @test_throws ArgumentError PMC.KLUWrapper.checked_refactor!(
            c,
            A1;
            reject_ratio = NaN,
        )
        @test_throws ArgumentError PMC.KLUWrapper.checked_refactor!(
            c,
            A1;
            reject_ratio = -0.1,
        )
    end

    @testset "stale zero-rcond baseline recovers via re-pivot" begin
        A_ill = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.spdiagm(0 => [1e-200, 1e200]),
        )
        A_good = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.spdiagm(0 => [2.0, 3.0]),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A_ill)
        c.common[].scale = Cint(0)
        PMC.KLUWrapper.full_factor!(c, A_ill)
        @test iszero(PMC.KLUWrapper._rcond!(c))
        @test !PMC.KLUWrapper.checked_refactor!(c, A_good)
        @test PMC.KLUWrapper.factor_epoch(c) == 2
        b_good = [4.0, 9.0]
        y = copy(b_good)
        PMC.solve!(c, y)
        @test isapprox(y, [2.0, 3.0]; atol = 1e-12)
    end

    @testset "exact-zero pivot refactor falls through to re-pivot" begin
        A_zero_piv = _klu_full_sparse_3x3([0.0 2.0 1.0; 8.0 1.0 1.0; 1.0 1.0 4.0], Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(c, A1)
        @test !PMC.KLUWrapper.checked_refactor!(c, A_zero_piv)
        @test PMC.KLUWrapper.factor_epoch(c) == 2
        b_zp = A_zero_piv * x
        y = copy(b_zp)
        PMC.solve!(c, y)
        @test LinearAlgebra.norm(A_zero_piv * y - b_zp) / LinearAlgebra.norm(b_zp) < 1e-12
    end

    @testset "genuinely singular matrix drops numeric without clobbering nzval" begin
        A_sing = _klu_full_sparse_3x3([1.0 1.0 1.0; 1.0 1.0 1.0; 1.0 1.0 4.0], Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        PMC.KLUWrapper.full_factor!(c, A1)
        nz0 = copy(c.nzval)
        @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.checked_refactor!(
            c,
            A_sing,
        )
        @test !PMC.KLUWrapper.is_factored(c)
        @test c.nzval == nz0
    end

    @testset "snapshot_values = false, lean_active error, inference, and 0 B allocation" begin
        A1_scaled =
            _klu_full_sparse_3x3(1.01 .* [1.0 2.0 1.0; 8.0 1.0 1.0; 1.0 1.0 4.0], Ti)
        c_nosnap = PMC.KLUWrapper.KLULinSolveCache(A1; snapshot_values = false)
        PMC.KLUWrapper.full_factor!(c_nosnap, A1)
        @test Test.@inferred PMC.KLUWrapper.checked_refactor!(c_nosnap, A1_scaled)
        @test isempty(c_nosnap.nzval)
        @test iszero(_measure_checked_refactor_alloc(c_nosnap, A1_scaled))

        c_snap = Test.@inferred PMC.KLUWrapper.KLULinSolveCache(A1; btf = false)
        PMC.KLUWrapper.full_factor!(c_snap, A1)
        @test isone(Test.@inferred(PMC.KLUWrapper.factor_epoch(c_snap)))
        @test Test.@inferred(PMC.KLUWrapper._rcond!(c_snap)) > 0.0
        @test Test.@inferred PMC.KLUWrapper.checked_refactor!(c_snap, A1_scaled)
        @test iszero(_measure_checked_refactor_alloc(c_snap, A1_scaled))

        plan = PMC.KLUWrapper.build_lean_plan(A1)
        PMC.KLUWrapper.set_lean_plan!(c_snap, plan)
        PMC.KLUWrapper.numeric_refactor!(c_snap, A1)
        @test PMC.KLUWrapper.lean_active(c_snap)
        @test_throws ErrorException PMC.KLUWrapper.checked_refactor!(c_snap, A1_scaled)
    end

    @testset "snapshot invalidation on symbolic_factor! and short nzval guard" begin
        A_mid = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.spdiagm(
                0 => [4.0, 4.0, 4.0],
                1 => [1.0, 1.0],
                -1 => [1.0, 1.0],
            ),
        )
        A_large = _klu_full_sparse_3x3([4.0 1.0 1.0; 1.0 4.0 1.0; 1.0 1.0 4.0], Ti)
        A_small = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.spdiagm(0 => [2.0, 3.0, 4.0]),
        )

        # Larger nnz after symbolic_factor! must not read past nzval.
        c_large = PMC.klu_factorize(A_mid)
        PMC.KLUWrapper.symbolic_factor!(c_large, A_large)
        @test isempty(c_large.nzval)
        @test_throws ErrorException PMC.KLUWrapper._recover_factorization!(c_large)
        @test !PMC.KLUWrapper.is_factored(c_large)

        # Smaller nnz after symbolic_factor! must not build a hybrid factorization.
        c_small = PMC.klu_factorize(A_mid)
        PMC.KLUWrapper.symbolic_factor!(c_small, A_small)
        @test isempty(c_small.nzval)
        @test_throws ErrorException PMC.KLUWrapper._recover_factorization!(c_small)
        @test !PMC.KLUWrapper.is_factored(c_small)

        # Non-empty but shortened nzval fails _check_value_snapshot before ccall.
        c_short = PMC.klu_factorize(A_large)
        resize!(c_short.nzval, 3)
        @test_throws ErrorException PMC.KLUWrapper._recover_factorization!(c_short)
        @test_throws ErrorException PMC.KLUWrapper.condest!(c_short)
    end

    @testset "_rcond! rejects unfactored and dropped-numeric caches" begin
        c = PMC.KLUWrapper.KLULinSolveCache(A1)
        @test_throws ErrorException PMC.KLUWrapper._rcond!(c)

        PMC.KLUWrapper.symbolic_factor!(c, A1)
        @test_throws ErrorException PMC.KLUWrapper._rcond!(c)

        PMC.KLUWrapper.numeric_refactor!(c, A1)
        @test PMC.KLUWrapper._rcond!(c) > 0.0

        PMC.KLUWrapper.drop_numeric!(c)
        @test !c.numeric_fresh
        @test_throws ErrorException PMC.KLUWrapper._rcond!(c)

        PMC.KLUWrapper.numeric_refactor!(c, A1)
        finalize(c)
        @test !c.numeric_fresh
        @test_throws ErrorException PMC.KLUWrapper._rcond!(c)
    end

    @testset "unanalyzed checked_refactor! names checked_refactor!" begin
        c_unana = PMC.KLUWrapper.KLULinSolveCache(A1)
        @test_throws ErrorException(
            "KLULinSolveCache: call symbolic_factor! before checked_refactor!.",
        ) PMC.KLUWrapper.checked_refactor!(c_unana, A1)
        @test_throws ErrorException(
            "KLULinSolveCache: call symbolic_factor! before pivoted_factor!.",
        ) PMC.KLUWrapper.pivoted_factor!(c_unana, A1)

        c_fin = PMC.klu_factorize(A1)
        finalize(c_fin)
        @test_throws ErrorException(
            "KLULinSolveCache: call symbolic_factor! before checked_refactor!.",
        ) PMC.KLUWrapper.checked_refactor!(c_fin, A1)
    end
end
