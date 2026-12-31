import LinearAlgebra
import SparseArrays
import Random

const _AA_TEST_SEED = 0xABCDEF

function _random_spd(n::Int; density::Float64 = 0.05, scale::Real = 4)
    M = SparseArrays.sprandn(n, n, density)
    return SparseArrays.sparse(M + M' + scale * n * LinearAlgebra.I)
end

# A general (non-symmetric) real sparse system: diagonally dominant so it
# is nonsingular but structurally and numerically unsymmetric.
function _random_unsymmetric(n::Int; density::Float64 = 0.04)
    M = SparseArrays.sprandn(n, n, density)
    return SparseArrays.sparse(M + (2 * n) * LinearAlgebra.I)
end

# A ring of `n` buses with no shunt. Each row sums to zero, so the matrix is numerically
# singular, but every row and column has entries, so it is structurally nonsingular.
function _floating_complex_ring(n::Int)
    y = 1.0 - 10.0im
    L = SparseArrays.spzeros(ComplexF64, n, n)
    for k in 1:n
        j = mod1(k + 1, n)
        L[k, k] += y
        L[j, j] += y
        L[k, j] -= y
        L[j, k] -= y
    end
    return L
end

@testset "AccelerateWrapper: smoke" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 200
    ABA = _random_spd(n)

    cache = aa_factored(ABA)
    @test PMC.AccelerateWrapper.is_factored(cache)

    b = randn(n)
    x = copy(b)
    PMC.AccelerateWrapper.solve!(cache, x)
    @test isapprox(ABA * x, b; atol = 1e-9)

    B = SparseArrays.sprandn(n, 120, 0.03)
    for j in 1:5:120
        B[:, j] .= 0
    end
    SparseArrays.dropzeros!(B)
    out = zeros(n, 120)
    PMC.AccelerateWrapper.solve_sparse!(cache, B, out)
    @test isapprox(out, ABA \ Matrix(B); atol = 1e-9)
end

@testset "AccelerateWrapper: _create_factorization dispatch" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 200
    ABA = _random_spd(n)

    K_klu = PMC._create_factorization(PMC.KLUSolver(), ABA)
    K_aa = PMC._create_factorization(PMC.AppleAccelerateLUSolver(), ABA)
    @test K_klu isa PMC.KLULinSolveCache{Float64}
    @test K_aa isa PMC.AAFactorCache

    b_klu = randn(n)
    b_aa = copy(b_klu)
    PMC._solve_factorization(K_klu, b_klu)
    PMC._solve_factorization(K_aa, b_aa)
    @test isapprox(b_klu, b_aa; atol = 1e-9)
end

@testset "AccelerateWrapper: with_solver resolves to concrete method" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 200
    ABA = _random_spd(n)
    K_aa = PMC._create_factorization(PMC.AppleAccelerateLUSolver(), ABA)

    work = [zeros(n)]
    tmp = [zeros(n)]
    lk = ReentrantLock()
    b = randn(n)
    copyto!(work[1], b)

    result = PMC.with_solver(K_aa, work, tmp, lk) do K, wba, _td
        PMC._solve_factorization(K, wba)
        return copy(wba)
    end
    @test isapprox(ABA * result, b; atol = 1e-9)
end

@testset "AccelerateWrapper: KLU vs AA per-column solve parity" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 200
    nbranches = 40
    ABA = _random_spd(n)
    BA = SparseArrays.sprandn(n, nbranches, 0.03)

    K_klu = PMC._create_factorization(PMC.KLUSolver(), ABA)
    K_aa = PMC._create_factorization(PMC.AppleAccelerateLUSolver(), ABA)

    work_klu = zeros(n)
    work_aa = zeros(n)
    for col in 1:nbranches
        work_klu .= Vector(BA[:, col])
        copyto!(work_aa, work_klu)
        PMC._solve_factorization(K_klu, work_klu)
        PMC._solve_factorization(K_aa, work_aa)
        @test isapprox(work_klu, work_aa; atol = 1e-9)
    end
end

@testset "AccelerateWrapper: solve_w_refinement matches direct solve on AA cache" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 60
    ABA = _random_spd(n)
    cache = aa_factored(ABA)

    x_true = randn(n)
    b = ABA * x_true
    X = PMC.solve_w_refinement(cache, ABA, b)
    @test isapprox(X, x_true; atol = 1e-10)
end

@testset "AccelerateWrapper: solve_w_refinement! recovers ill-conditioned AA solve" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 1)
    n = 80
    # Symmetric ill-conditioned tridiagonal — back-solve leaves residual that
    # refinement closes. Less pathological than the KLU equivalent because
    # AA's LU (threshold partial pivoting) keeps a higher effective pivot
    # floor than KLU's BTF + LU on a nearly-defective tridiagonal.
    A = SparseArrays.spdiagm(
        0 => fill(1.0, n),
        1 => fill(1.0 - 1e-6, n - 1),
        -1 => fill(1.0 - 1e-6, n - 1),
    )
    cache = aa_factored(A)

    x_true = randn(n)
    b = A * x_true
    X = zeros(n)
    PMC.solve_w_refinement!(cache, A, X, b; tol = 1e-12)
    @test isapprox(X, x_true; atol = 1e-8)
end

@testset "AccelerateWrapper: solve_w_refinement requires a factored AA cache" begin
    PMC._has_apple_accelerate_backend() || return
    n = 12
    A = SparseArrays.sparse(Float64.(LinearAlgebra.I(n)))
    cache = PMC.AAFactorCache(A)  # not factored
    b = randn(n)
    @test_throws ErrorException PMC.solve_w_refinement(cache, A, b)
end

@testset "AccelerateWrapper: solve_w_refinement KLU vs AA parity" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 2)
    n = 50
    A = _random_spd(n)
    x_true = randn(n)
    b = A * x_true

    K_klu = klu_factored(A)
    K_aa = aa_factored(A)

    X_klu = PMC.solve_w_refinement(K_klu, A, b)
    X_aa = PMC.solve_w_refinement(K_aa, A, b)
    @test isapprox(X_klu, X_aa; atol = 1e-10)
end

@testset "AccelerateWrapper: LU non-symmetric vs KLU parity" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 220
    A = _random_unsymmetric(n)
    @test A != permutedims(A)  # genuinely unsymmetric

    K_klu = PMC._create_factorization(PMC.KLUSolver(), A)
    K_aa = aa_factored(A)
    @test PMC.AccelerateWrapper.is_factored(K_aa)

    b = randn(n)
    x_klu = copy(b)
    x_aa = copy(b)
    PMC._solve_factorization(K_klu, x_klu)
    PMC.AccelerateWrapper.solve!(K_aa, x_aa)
    @test isapprox(x_aa, x_klu; rtol = 1e-9)
    @test isapprox(A * x_aa, b; rtol = 1e-9)
end

@testset "AccelerateWrapper: LU symmetric-ABA regression (solve_sparse!)" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 260
    ABA = _random_spd(n)  # still works; LU has no symmetry requirement

    K_aa = aa_factored(ABA)

    B = SparseArrays.sprandn(n, 64, 0.03)
    out_aa = zeros(n, 64)
    PMC.AccelerateWrapper.solve_sparse!(K_aa, B, out_aa)
    @test isapprox(out_aa, ABA \ Matrix(B); rtol = 1e-8)
end

@testset "AccelerateWrapper: LU factor! reuse parity" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED)
    n = 180
    A1 = _random_unsymmetric(n)
    cache = aa_factored(A1)

    # Same pattern, different values.
    A2 = SparseArrays.SparseMatrixCSC(
        n, n, copy(SparseArrays.getcolptr(A1)), copy(SparseArrays.rowvals(A1)),
        SparseArrays.nonzeros(A1) .+ 0.5,
    )
    PMC.factor!(cache, A2)
    b = randn(n)
    x = copy(b)
    PMC.AccelerateWrapper.solve!(cache, x)
    @test isapprox(A2 * x, b; rtol = 1e-8)
end

@testset "AccelerateWrapper: LU singular throws on factor (KLU parity)" begin
    PMC._has_apple_accelerate_backend() || return
    n = 50
    S = SparseArrays.sparse(1.0 * LinearAlgebra.I, n, n)
    S[n, n] = 0.0  # exactly singular
    SparseArrays.dropzeros!(S)
    # Both backends detect singularity at factor time and throw the same type.
    @test_throws LinearAlgebra.SingularException PMC._create_factorization(
        PMC.KLUSolver(),
        S,
    )
    @test_throws LinearAlgebra.SingularException aa_factored(S)
end

@testset "AccelerateWrapper: complex singular matrices" begin
    PMC._has_apple_accelerate_backend() || return
    S = SparseArrays.spdiagm(0 => ComplexF64[1, 1, 1, 0])
    SparseArrays.dropzeros!(S)
    @test_throws LinearAlgebra.SingularException aa_factored(S)

    # libSparse can factor a numerically singular matrix with no error. The forward error
    # of one solve must then show the problem; PowerFlows' GA check relies on this.
    L = _floating_complex_ring(4)
    v = ComplexF64.(1:4)
    detected = try
        cache = aa_factored(L)
        x = L * v
        PMC.AccelerateWrapper.solve!(cache, x)
        !(all(isfinite, x) &&
          LinearAlgebra.norm(x - v) <= 1e-6 * LinearAlgebra.norm(v))
    catch e
        typeof(e) == LinearAlgebra.SingularException
    end
    @test detected
end

@testset "AccelerateWrapper: solve! validates column stride on StridedMatrix views" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 3)
    n = 30
    A = _random_unsymmetric(n)
    cache = aa_factored(A)
    B = randn(n, 3)
    ref = Matrix(A) \ B

    # Padded rows (stride(view, 2) > n): valid and exact.
    pad = fill(NaN, n + 4, 3)
    pad[2:(n + 1), :] .= B
    V_pad = view(pad, 2:(n + 1), :)
    PMC.AccelerateWrapper.solve!(cache, V_pad)
    @test V_pad ≈ ref atol = 1e-10
    @test all(isnan, pad[1, :]) && all(isnan, pad[(n + 2):end, :])

    # Strided columns (stride(view, 2) == 2n): valid and exact.
    wide = fill(NaN, n, 6)
    wide[:, 1:2:5] .= B
    V_stride = view(wide, :, 1:2:5)
    PMC.AccelerateWrapper.solve!(cache, V_stride)
    @test V_stride ≈ ref atol = 1e-10
    @test all(isnan, wide[:, 2:2:6])

    # Reversed columns (stride(view, 2) == -n < n): rejected before libSparse.
    rev = copy(B)
    V_rev = view(rev, :, 3:-1:1)
    @test_throws ArgumentError PMC.AccelerateWrapper.solve!(cache, V_rev)
end

@testset "AccelerateWrapper: worker_cache retains symbolic analysis safely" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 4)
    n = 120
    A1 = _random_unsymmetric(n)
    A2 = SparseArrays.SparseMatrixCSC(
        n, n, copy(SparseArrays.getcolptr(A1)), copy(SparseArrays.rowvals(A1)),
        SparseArrays.nonzeros(A1) .* 1.1,
    )

    parent = aa_factored(A1)
    worker = PMC.worker_cache(parent)
    @test worker.symbolic.status == PMC.AccelerateWrapper.SparseStatusOk
    @test worker.symbolic.factorization == parent.symbolic.factorization
    @test !PMC.is_factored(worker)

    # Finalizing parent must not invalidate worker's retained symbolic handle.
    finalize(parent)
    PMC.factor!(worker, A2)
    b = randn(n)
    x = copy(b)
    PMC.solve!(worker, x)
    @test isapprox(A2 * x, b; rtol = 1e-9)

    # Finalizing worker must not invalidate parent's symbolic handle either.
    parent2 = aa_factored(A1)
    worker2 = PMC.worker_cache(parent2)
    finalize(worker2)
    PMC.factor!(parent2, A2)
    x2 = copy(b)
    PMC.solve!(parent2, x2)
    @test isapprox(A2 * x2, b; rtol = 1e-9)
    finalize(parent2)
end

@testset "AccelerateWrapper: factor! does not retain A's nzval after return" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 5)
    n = 100
    A = _random_unsymmetric(n)
    A_ref = copy(A)
    cache = aa_factored(A)
    fill!(SparseArrays.nonzeros(A), NaN)

    b = randn(n)
    x = copy(b)
    PMC.solve!(cache, x)
    @test isapprox(A_ref * x, b; rtol = 1e-9)
end

@testset "AccelerateWrapper: solve_sparse! bounds workspace, skips scratch, supports ComplexF64" begin
    PMC._has_apple_accelerate_backend() || return
    Random.seed!(_AA_TEST_SEED + 6)
    n = 200
    A = _random_unsymmetric(n)
    cache = aa_factored(A)

    # 1-column RHS must not size workspace or scratch to default block = 64.
    B1 = SparseArrays.sprandn(n, 1, 0.05)
    B1[1, 1] = 1.0
    out1 = fill(NaN, n, 1)
    PMC.solve_sparse!(cache, B1, out1)
    @test out1 ≈ Matrix(A) \ Matrix(B1) atol = 1e-10
    @test size(cache.scratch, 2) == 0
    ws_for_1 = cld(PMC.AccelerateWrapper._solve_workspace_bytes(cache.numeric, 1), 8)
    ws_for_64 = cld(PMC.AccelerateWrapper._solve_workspace_bytes(cache.numeric, 64), 8)
    @test length(cache.solve_workspace) == max(ws_for_1, 1)
    @test length(cache.solve_workspace) < ws_for_64

    # Warm in-place solve (no empty columns) allocates 0 bytes and leaves scratch empty.
    B_full = SparseArrays.sprandn(n, 10, 0.05)
    for j in 1:10
        B_full[j, j] = 1.0
    end
    out_full = Matrix{Float64}(undef, n, 10)
    PMC.solve_sparse!(cache, B_full, out_full; block = 4)
    @test out_full ≈ Matrix(A) \ Matrix(B_full) atol = 1e-10
    @test size(cache.scratch, 2) == 0
    @test (@allocated PMC.solve_sparse!(cache, B_full, out_full; block = 4)) == 0

    # Warm solve with empty columns uses bounded scratch and allocates 0 bytes.
    B_mixed = copy(B_full)
    B_mixed[:, 3] .= 0.0
    SparseArrays.dropzeros!(B_mixed)
    out_mixed = fill(NaN, n, 10)
    PMC.solve_sparse!(cache, B_mixed, out_mixed; block = 4)
    @test out_mixed ≈ Matrix(A) \ Matrix(B_mixed) atol = 1e-10
    @test all(iszero, out_mixed[:, 3])
    @test size(cache.scratch, 2) == 4
    @test (@allocated PMC.solve_sparse!(cache, B_mixed, out_mixed; block = 4)) == 0

    # Reversed-column view on solve_sparse! falls back safely to packed scratch.
    rev_out = fill(NaN, n, 10)
    rev_view = view(rev_out, :, 10:-1:1)
    PMC.solve_sparse!(cache, B_full, rev_view; block = 4)
    @test rev_view ≈ Matrix(A) \ Matrix(B_full) atol = 1e-10

    # ComplexF64 sparse RHS solve (including an empty column) works via AccelerateWrapper.
    Ac = SparseArrays.sparse(A + 0.5im * LinearAlgebra.I)
    cache_c = aa_factored(Ac)
    Bc = SparseArrays.sprandn(ComplexF64, n, 6, 0.05)
    for j in 1:6
        Bc[j, j] = 1.0 + 0.5im
    end
    Bc[:, 2] .= 0.0
    SparseArrays.dropzeros!(Bc)
    out_c = fill(NaN + NaN * im, n, 6)
    PMC.solve_sparse!(cache_c, Bc, out_c; block = 4)
    @test out_c ≈ Matrix(Ac) \ Matrix(Bc) atol = 1e-10
    @test all(iszero, out_c[:, 2])
    @test (@allocated PMC.solve_sparse!(cache_c, Bc, out_c; block = 4)) == 0
end
