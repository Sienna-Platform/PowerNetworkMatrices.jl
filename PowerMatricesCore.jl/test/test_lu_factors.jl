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

@testset "LUFactorsCache: refactor keeps pattern, pivots and object" begin
    rng = Random.MersenneTwister(7)
    A = SparseArrays.sprand(rng, 200, 200, 0.02) + 10.0 * LinearAlgebra.I
    c = PMC.KLUWrapper.LUFactorsCache(A)
    f = PMC.KLUWrapper.lu_factors(c)
    @test _lu_err(f, A) < 1e-12
    @test PMC.KLUWrapper.lu_epoch(c) == 1
    p0, Lrows, Urows =
        copy(f.p), copy(SparseArrays.rowvals(f.L)), copy(SparseArrays.rowvals(f.U))
    A2 = copy(A)
    SparseArrays.nonzeros(A2) .*=
        1 .+ 1e-3 .* randn(Random.MersenneTwister(8), SparseArrays.nnz(A2))
    @test PMC.KLUWrapper.same_pattern(c, A2)
    f2 = PMC.KLUWrapper.refactor_lu_factors!(c, A2)
    @test f2 === f
    @test PMC.KLUWrapper.lu_epoch(c) == 1
    @test _lu_err(f2, A2) < 1e-12
    @test f2.p == p0
    @test SparseArrays.rowvals(f2.L) == Lrows
    @test SparseArrays.rowvals(f2.U) == Urows
    for M in (f2.L, f2.U), j in 1:200
        @test issorted(SparseArrays.rowvals(M)[SparseArrays.nzrange(M, j)])
    end
end

@testset "LUFactorsCache: a bad pivot forces a full factorization" begin
    I3 = repeat(1:3, 3)
    J3 = repeat(1:3; inner = 3)
    A1 = SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3)
    A3 = SparseArrays.sparse(I3, J3, vec([1e-12 2 1; 8 1 1; 1 1 4]), 3, 3)
    c = PMC.KLUWrapper.LUFactorsCache(A1)
    @test PMC.KLUWrapper.lu_factors(c).p == [1, 2, 3]
    f3 = PMC.KLUWrapper.refactor_lu_factors!(c, A3)
    @test PMC.KLUWrapper.lu_epoch(c) == 2
    @test f3.p == [2, 1, 3]
    @test _lu_err(f3, A3) < 1e-12
end

@testset "LUFactorsCache: errors" begin
    rng = Random.MersenneTwister(7)
    A = SparseArrays.sprand(rng, 50, 50, 0.05) + 10.0 * LinearAlgebra.I
    c = PMC.KLUWrapper.LUFactorsCache(A)
    B = A + SparseArrays.sparse([1], [49], [1.0], 50, 50)   # A[1, 49] is not stored
    @test !PMC.KLUWrapper.same_pattern(c, B)
    @test_throws ArgumentError PMC.KLUWrapper.refactor_lu_factors!(c, B)
    S = SparseArrays.sparse([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0])
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.LUFactorsCache(S)
end

@testset "LUFactorsCache: deepcopy is an error" begin
    A = SparseArrays.sparse([4.0 1.0; 1.0 3.0])
    c = PMC.KLUWrapper.LUFactorsCache(A)
    @test_throws ErrorException deepcopy(c)
    @test_throws ErrorException deepcopy([c])
end
