import LinearAlgebra
import Random
import SparseArrays

# Two states for each bus: a random bus graph with full 2 x 2 blocks.
function _bus_pair_matrix(rng, n_bus::Int)
    G = SparseArrays.sprand(rng, n_bus, n_bus, 3 / n_bus)
    pattern = SparseArrays.kron(G + G' + LinearAlgebra.I, ones(2, 2))
    A = SparseArrays.sparse(pattern)
    SparseArrays.nonzeros(A) .= randn(rng, SparseArrays.nnz(A))
    return A + 8.0 * LinearAlgebra.I
end

@testset "lean LU: refactor and solve match the matrix" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(7)
    kinds = Set{Tuple{UInt8, UInt8}}()
    quads = 0
    for A in (
        _bus_pair_matrix(rng, 150),
        SparseArrays.sprandn(rng, 200, 200, 0.02) + 8.0 * LinearAlgebra.I,
        SparseArrays.sparse(randn(rng, 9, 9) + 20.0 * LinearAlgebra.I),
        SparseArrays.sparse(fill(2.0, 1, 1)),
    )
        n = size(A, 1)
        plan = KW.build_lean_plan(A)
        union!(kinds, zip(plan.lkind, plan.ukind))
        quads += count(plan.lquad)
        vals = KW.LeanLUValues(plan)
        B = copy(A)
        SparseArrays.nonzeros(B) .*= 1.0 .+ 0.1 .* rand(rng, SparseArrays.nnz(B))
        for M in (A, B)
            @test KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(M)) > 0.0
            @test all(iszero, vals.work)
            b = randn(rng, n)
            @test M * KW.lean_solve!(copy(b), plan, vals) ≈ b rtol = 1e-10
            f = KW._lean_factors(plan, vals)
            @test f.L * f.U ≈ M[f.p, f.q] rtol = 1e-12
            unit = zeros(n)
            unit[end] = 1.0
            @test M * KW.lean_solve!(copy(unit), plan, vals) ≈ unit rtol = 1e-10
        end
        # A rejected refactor leaves the work vector clean for the next one.
        bad = copy(SparseArrays.nonzeros(A))
        bad[1] = NaN
        @test iszero(KW.lean_refactor!(vals, plan, bad))
        @test all(iszero, vals.work)
        @test KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(A)) > 0.0
    end
    # The cases cover single columns, pairs, columns paired in one factor only, and nested pairs.
    @test (0x00, 0x00) in kinds && (0x01, 0x01) in kinds
    @test any(k -> iszero(k[1]) != iszero(k[2]), kinds)
    @test quads > 0
end

@testset "lean LU: a pivot with an infinite inverse" begin
    KW = PMC.KLUWrapper
    plan = KW.build_lean_plan(SparseArrays.sparse(fill(1.0, 1, 1)))
    vals = KW.LeanLUValues(plan)
    @test KW.lean_refactor!(vals, plan, [1e-310]) == 1.0
    @test KW.lean_solve!([1e-310], plan, vals) == [1.0]
end

@testset "lean LU: values of another plan are rejected" begin
    KW = PMC.KLUWrapper
    diagonal(n) = SparseArrays.sparse(1.0 * LinearAlgebra.I, n, n)
    plan = KW.build_lean_plan(diagonal(100))
    vals = KW.LeanLUValues(KW.build_lean_plan(diagonal(1)))
    @test_throws DimensionMismatch KW.lean_refactor!(vals, plan, ones(100))
    @test_throws DimensionMismatch KW.lean_solve!(ones(100), plan, vals)
end
