import LinearAlgebra
import SparseArrays
import Random

const _AA_TEST_SEED = 0xABCDEF

function _random_unsymmetric(n::Int; density::Float64 = 0.04)
    M = SparseArrays.sprandn(n, n, density)
    return SparseArrays.sparse(M + (2 * n) * LinearAlgebra.I)
end

@testset "AccelerateWrapper: complex LU matches KLU" begin
    PNM._has_apple_accelerate_backend() || return
    rng = Random.MersenneTwister(_AA_TEST_SEED)
    Y = _complex_ybus_block()
    n = size(Y, 1)
    cache = aa_factored(Y)
    @test typeof(cache) == PNM.AAFactorCache{ComplexF64}
    @test eltype(cache) == ComplexF64
    @test PNM.AccelerateWrapper.is_factored(cache)

    klu = klu_factored(Y)
    b = randn(rng, ComplexF64, n)
    x_klu = copy(b)
    PNM.solve!(klu, x_klu)
    x_aa = copy(b)
    PNM.AccelerateWrapper.solve!(cache, x_aa)
    @test isapprox(x_aa, x_klu; rtol = 1e-10)
    @test isapprox(cache \ b, x_klu; rtol = 1e-10)

    B = randn(rng, ComplexF64, n, 3)
    X = copy(B)
    PNM.AccelerateWrapper.solve!(cache, X)
    @test isapprox(Y * X, B; rtol = 1e-10)
end

@testset "AccelerateWrapper: complex factor! keeps the analysis" begin
    PNM._has_apple_accelerate_backend() || return
    Y = _complex_ybus_block()
    cache = aa_factored(Y)
    Y2 = copy(Y)
    SparseArrays.nonzeros(Y2) .*= (1.0 + 0.5im)
    PNM.factor!(cache, Y2)
    b = ones(ComplexF64, size(Y, 1))
    x = copy(b)
    PNM.AccelerateWrapper.solve!(cache, x)
    @test isapprox(Y2 * x, b; rtol = 1e-10)

    Y3 = copy(Y)
    SparseArrays.nonzeros(Y3)[1] = 0
    SparseArrays.dropzeros!(Y3)
    @test_throws ArgumentError PNM.factor!(cache, Y3)
end

@testset "AAFactorCache: factor! tests the factor with a probe" begin
    PNM._has_apple_accelerate_backend() || return
    for Y in (_random_unsymmetric(30), _complex_ybus_block())
        T = eltype(Y)
        cache = PNM.LinearSolverCache(PNM.AppleAccelerateLUSolver(), Y)
        @test cache isa PNM.AAFactorCache{T}
        @test PNM.factor!(cache, Y) == PNM.Pivoting.FRESH
        @test PNM.is_factored(cache)
        PNM.factor!(cache, Y)
        b = ones(T, size(Y, 1))
        x = copy(b)
        PNM.solve!(cache, x)
        @test isapprox(Y * x, b; rtol = 1e-9)
    end

    # The probe sees a singular matrix that libSparse factors without an error.
    L = _floating_complex_ring(4)
    cache = PNM.LinearSolverCache(PNM.AppleAccelerateLUSolver(), L)
    @test_throws LinearAlgebra.SingularException PNM.factor!(cache, L)
    @test !PNM.is_factored(cache)
end
