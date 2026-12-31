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

    cache = klu_factored(A)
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
    PMC.factor!(cache, A2)
    y2 = copy(b2)
    PMC.solve!(cache, y2)
    @test isapprox(y2, x2, atol = 1e-9)

    # A pattern change is an error.
    A3 = copy(A2)
    A3[2, n] = 1.0
    @test_throws ArgumentError PMC.factor!(cache, A3)
end

@testset "KLU wrapper: tsolve! solves Aᵀ x = b" begin
    n = 30
    # Asymmetric matrix so transposing actually exercises the transpose path.
    A = SparseArrays.spdiagm(
        0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.5, n - 1),
        -1 => fill(0.1, n - 1),
    )
    cache = klu_factored(A)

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

@testset "KLU wrapper: solve_sparse matches dense path" begin
    n, m = 30, 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = klu_factored(A)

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
    cache = klu_factored(A)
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
    cache = klu_factored(A)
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

    cache = klu_factored(A)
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
    cache = klu_factored(A)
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
    cache = klu_factored(A)
    B = SparseArrays.sprand(n, nrhs, 0.05)

    Xbig = PMC.solve_sparse(cache, B; block = 256)
    Xsmall = PMC.solve_sparse(cache, B; block = 7)
    @test isapprox(Xbig, Xsmall, atol = 1e-12)

    Bdense = Matrix(B)
    PMC.solve!(cache, Bdense)
    @test isapprox(Xsmall, Bdense, atol = 1e-10)
end

@testset "KLU wrapper: warm solve! / factor! are non-allocating" begin
    n = 40
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = klu_factored(A)
    b = randn(n)

    # Warm-up to compile.
    y = copy(b)
    PMC.solve!(cache, y)
    A2 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 2.0,
        1 => fill(0.2, n - 1), -1 => fill(0.2, n - 1))
    PMC.factor!(cache, A2)

    # Hot path: solve! mutates the buffer in place; no allocations.
    y .= b
    alloc_solve = @allocated PMC.solve!(cache, y)
    @test alloc_solve == 0

    alloc_refactor = @allocated PMC.factor!(cache, A2)
    @test alloc_refactor == 0
end

@testset "KLU wrapper: solve_sparse! warm working set is bounded" begin
    n = 50
    A = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.1, n - 1), -1 => fill(0.1, n - 1))
    cache = klu_factored(A)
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

    cache = klu_factored(A)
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
    PMC.factor!(cache, A2)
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

    c64 = klu_factored(A64)
    c32 = klu_factored(A32)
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
    cache = klu_factored(A)

    B_dense = SparseArrays.sprandn(n, 20, 0.1)
    B = SparseArrays.SparseMatrixCSC{Float64, Int32}(B_dense)

    out = PMC.solve_sparse(cache, B)
    @test isapprox(out, A_dense \ Matrix(B_dense); atol = 1e-9)
end

@testset "KLU wrapper: Int32 factor! is allocation-free" begin
    n = 100
    A64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.0,
        1 => fill(0.05, n - 1), -1 => fill(0.05, n - 1))
    A = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    cache = klu_factored(A)

    A2_64 = SparseArrays.spdiagm(0 => collect(1.0:n) .+ 1.5,
        1 => fill(0.07, n - 1), -1 => fill(0.07, n - 1))
    A2 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A2_64)

    # Warm up specialization on the Int32 path.
    PMC.factor!(cache, A2)
    alloc = @allocated PMC.factor!(cache, A2)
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

    for A in (A64, A32)
        cache = klu_factored(A)
        b = randn(n)
        y = copy(b)
        PMC.solve!(cache, y)
        @test isapprox(y, A64 \ b, atol = 1e-10)

        c = PMC.condest!(cache, A)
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
        cache = klu_factored(At)
        colptr = copy(cache.colptr)
        rowval = copy(cache.rowval)
        # Same nnz: a different row in the same column, then a different column.
        for B in (D + one_at(2, n), D + one_at(n, 1))
            Bt = SparseArrays.SparseMatrixCSC{Float64, Ti}(B)
            @test SparseArrays.nnz(Bt) == SparseArrays.nnz(At)
            @test_throws ArgumentError PMC.factor!(cache, Bt)
            @test_throws ArgumentError PMC.remember_order!(cache, Bt)
            @test cache.colptr == colptr
            @test cache.rowval == rowval
        end
        PMC.factor!(cache, At)
        y = ones(n)
        PMC.solve!(cache, y)
        @test isapprox(y, A \ ones(n); atol = 1e-12)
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
    cache = klu_factored(A)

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
    cache = klu_factored(A)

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
    fresh_factor!(cache, A)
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
    cache = klu_factored(A)
    x_true = randn(n)
    b = A64 * x_true
    X = PMC.solve_w_refinement(cache, A, b)
    @test isapprox(X, x_true, atol = 1e-10)
end

function _klu_full_sparse_3x3(M::AbstractMatrix{Float64}, ::Type{Ti}) where {Ti}
    I3 = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    J3 = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    return SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse(I3, J3, vec(Float64.(M)), 3, 3),
    )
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
    fresh_factor!(cache, A)
    @test PMC.KLUWrapper._factor_stats(cache).nblocks >= 2
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    fresh_factor!(cache, A)
    @test isone(PMC.KLUWrapper._factor_stats(cache).nblocks)
    y = copy(b)
    PMC.solve!(cache, y)
    @test LinearAlgebra.norm(A * y - b) < 1e-10

    cache = klu_factored(A; btf = false)
    @test isone(PMC.KLUWrapper._factor_stats(cache).nblocks)
end

@testset "KLULinSolveCache: factor_epoch ($Ti)" for Ti in (Int32, Int64)
    A1 = _klu_full_sparse_3x3([1.0 2 1; 8 1 1; 1 1 4], Ti)
    cache = PMC.KLUWrapper.KLULinSolveCache(A1)
    @test iszero(PMC.KLUWrapper.factor_epoch(cache))
    fresh_factor!(cache, A1)
    @test isone(PMC.KLUWrapper.factor_epoch(cache))
    PMC.factor!(cache, A1)
    @test isone(PMC.KLUWrapper.factor_epoch(cache))
    fresh_factor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 2
    finalize(cache)
    @test !PMC.KLUWrapper.is_factored(cache)
    PMC.factor!(cache, A1)
    @test PMC.KLUWrapper.factor_epoch(cache) == 3
end

@testset "KLULinSolveCache: deepcopy is an error" begin
    A = SparseArrays.sparse([4.0 1.0; 1.0 3.0])
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    fresh_factor!(c, A)
    @test_throws ErrorException deepcopy(c)
    @test_throws ErrorException deepcopy([c])
end

@testset "factor!: failed refactor drops numeric ($Ti)" for Ti in (Int32, Int64)
    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1.0; 1.0 2.0]))
    A_sing = SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sparse([1.0 1.0; 1.0 1.0]),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(A)
    fresh_factor!(c, A)
    e0 = PMC.KLUWrapper.factor_epoch(c)
    @test_throws LinearAlgebra.SingularException PMC.factor!(
        c,
        A_sing,
    )
    @test !PMC.KLUWrapper.is_factored(c)
    PMC.factor!(c, A)
    @test PMC.KLUWrapper.factor_epoch(c) == e0 + 1
    y = [3.0, 3.0]
    PMC.solve!(c, y)
    @test isapprox(y, [1.0, 1.0]; atol = 1e-12)
end

@testset "factor!: pattern check after dropped factorization ($Ti)" for Ti in (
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
    fresh_factor!(c, A)
    @test_throws LinearAlgebra.SingularException PMC.factor!(
        c,
        A_sing,
    )
    @test_throws ArgumentError PMC.factor!(c, A_diff)
end

@testset "finalize of a cache that another task uses is an error" begin
    A = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    F = klu_factored(A)
    inside, leave = Channel{Nothing}(1), Channel{Nothing}(1)
    holder = Threads.@spawn PMC._with_owner(F) do
        put!(inside, nothing)
        take!(leave)
    end
    take!(inside)
    @test_throws ErrorException finalize(F)
    put!(leave, nothing)
    wait(holder)
    @test PMC.is_factored(F)
    finalize(F)
    @test !PMC.is_factored(F)
end

@testset "KLU wrapper: column stride of a right side ($Tv, $label)" for (Tv, label, hold) in
                                                                        (
    (Float64, "KLU factor", false),
    (Float64, "held order", true),
    (ComplexF64, "KLU factor", false),
)
    n = 20
    rng = Random.MersenneTwister(5)
    A = SparseArrays.sparse(
        SparseArrays.sprand(rng, Tv, n, n, 0.15) + 10.0 * LinearAlgebra.I)
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    hold && PMC.remember_order!(F, A)
    PMC.factor!(F, A)
    B = rand(rng, Tv, n, 3)
    for (op!, M) in ((PMC.solve!, Matrix(A)), (PMC.tsolve!, Matrix(transpose(A))))
        for (rows, cols) in ((n + 2, 1:3), (n, 1:2:5), (n, 4:-1:4))
            parent = rand(rng, Tv, rows, 5)
            X = view(parent, 1:n, cols)
            X .= view(B, :, 1:length(cols))
            expected = copy(parent)
            view(expected, 1:n, cols) .= M \ view(B, :, 1:length(cols))
            op!(F, X)
            @test parent ≈ expected rtol = 1e-10
        end
        parent = rand(rng, Tv, n, 3)
        @test_throws ArgumentError op!(F, view(parent, :, 3:-1:1))
    end
end
