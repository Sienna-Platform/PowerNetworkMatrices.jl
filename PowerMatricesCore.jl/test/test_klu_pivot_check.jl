import LinearAlgebra
import Random
import SparseArrays

const _KW = PMC.KLUWrapper

# Upper block triangular matrix with the given block sizes, permuted at random.
function _btf_matrix(rng, ::Type{Tv}, ::Type{Ti}, sizes; decades = 0) where {Tv, Ti}
    n = sum(sizes)
    A = zeros(Tv, n, n)
    first = 1
    for s in sizes
        last = first + s - 1
        A[first:last, first:last] .= randn(rng, Tv, s, s) .+ ifelse(s > 1, 0.0, 3.0)
        A[1:(first - 1), first:last] .=
            randn(rng, Tv, first - 1, s) .* (rand(rng, first - 1, s) .< 0.3)
        first = last + 1
    end
    A .*= 10.0 .^ (decades .* (rand(rng, n) .- 0.5))
    perm = Random.randperm(rng, n)
    return SparseArrays.SparseMatrixCSC{Tv, Ti}(SparseArrays.sparse(A[perm, perm]))
end

@testset "KLU pivot check: healthy pivots stay, and each kept call runs the probe" begin
    rng = Random.MersenneTwister(5)
    A = _btf_matrix(rng, Float64, Int64, [1, 20, 3])
    B = copy(A)
    SparseArrays.nonzeros(B) .*= 1.0 .+ 0.05 .* rand(rng, SparseArrays.nnz(B))
    F = PMC.KLULinSolveCache(A)
    @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
    @test iszero(F.error0)
    fill!(F.probe.x, 12345.0)
    @test PMC.factor!(F, B) == PMC.Pivoting.REUSED
    @test iszero(F.error0)
    @test !any(==(12345.0), F.probe.x)
    b = randn(rng, 24)
    x = PMC.solve!(F, copy(b))
    @test B * x ≈ b rtol = 1e-10
    @test iszero(@allocated PMC.factor!(F, A))
    PMC.start_sequence!(F)
    @test iszero(F.error0)
end

# No value of L or of U against its pivot is above 5e5 with the pivots of `A0`, and the pivot
# ratio passes. Only the probe shows the growth of the product.
@testset "KLU pivot check: moderate L and U with a large product are rejected" begin
    A = SparseArrays.sparse(
        [
            0.0002662222223365725 -4.8522197434835205e-11 -2.5081157829821433e-5 0.24317316623832672 -0.33414065053200165
            118.29815754526477 36.22842447934589 -0.09269617946012387 -121.48066685051451 -0.023955656929973052
            -12.614059279411004 -75295.39382639134 7.143056253465023e-7 0.006382735132864188 -0.00016406269452178278
            -7.140615642046981e-7 -450.86224366363405 -0.002195238149331095 -0.00016128481771583432 -1.034156609345342e-6
            0.5804107624306032 -5.069781359554171e6 -273.5892920069592 -9.51212162088781e-5 -6.070182507811427e-21
        ],
    )
    A0 = SparseArrays.sparse(10.0 * LinearAlgebra.I(5) .+ 0.1)
    F = PMC.KLULinSolveCache(A0)
    @test PMC.factor!(F, A0) == PMC.Pivoting.FRESH
    @test PMC.factor!(F, A) == PMC.Pivoting.REPLACED
    b = A * [1.0, -0.7, 1.0, -0.7, 1.0]
    x = PMC.solve!(F, copy(b))
    @test maximum(abs.(A * x .- b) ./ (abs.(A) * abs.(x))) < 1e-12
end

@testset "KLU pivot check: a probe rejection selects new pivots and measures error0" begin
    A0 = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    A1 = SparseArrays.sparse([1e-7 1.0; 1.0 1.0])
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    # The ratio test of the pivots does not reject, so the probe decides.
    F.baseline = 0.0
    @test PMC.factor!(F, A1) == PMC.Pivoting.REPLACED
    @test PMC.is_factored(F)
    b = [1.0, 2.0]
    @test A1 * PMC.solve!(F, copy(b)) ≈ b rtol = 1e-10
    error0 = F.error0
    @test error0 > 0.0
    @test _KW._kept_error!(F, A1) == error0
    @test PMC.factor!(F, A1) == PMC.Pivoting.REUSED
end

@testset "KLU pivot check: a probe that throws leaves no KLU factor ($Ti)" for Ti in
                                                                               (
    Int32,
    Int64,
)
    A0 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([2.0 1.0; 1.0 2.0]))
    A1 = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse([1e-7 1.0; 1.0 1.0]))
    b = [1.0, 2.0]
    function check_recovers(F)
        @test !PMC.is_factored(F)
        @test F.numeric == C_NULL
        PMC.factor!(F, A0)
        @test A0 * PMC.solve!(F, copy(b)) ≈ b rtol = 1e-10
    end
    # The probe of the kept pivots.
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    F.baseline = 0.0
    resize!(F.probe.v, 1)
    @test_throws DimensionMismatch PMC.factor!(F, A1)
    resize!(F.probe.v, 2)
    check_recovers(F)
    # The measure of `error0` for new pivots.
    F = PMC.KLULinSolveCache(A0)
    PMC.factor!(F, A0)
    resize!(F.probe.v, 1)
    @test_throws DimensionMismatch _KW._kept_error!(F, A0)
    resize!(F.probe.v, 2)
    check_recovers(F)
end
