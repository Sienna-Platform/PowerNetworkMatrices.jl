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
        plan = KW._build_lean_plan(A)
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
            @test transpose(M) * KW.lean_tsolve!(copy(b), plan, vals) ≈ b rtol = 1e-10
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
    plan = KW._build_lean_plan(SparseArrays.sparse(fill(1.0, 1, 1)))
    vals = KW.LeanLUValues(plan)
    @test KW.lean_refactor!(vals, plan, [1e-310]) == 1.0
    @test KW.lean_solve!([1e-310], plan, vals) == [1.0]
end

@testset "lean LU: values of another plan are rejected" begin
    KW = PMC.KLUWrapper
    diagonal(n) = SparseArrays.sparse(1.0 * LinearAlgebra.I, n, n)
    plan = KW._build_lean_plan(diagonal(100))
    vals = KW.LeanLUValues(KW._build_lean_plan(diagonal(1)))
    @test_throws DimensionMismatch KW.lean_refactor!(vals, plan, ones(100))
    @test_throws DimensionMismatch KW.lean_solve!(ones(100), plan, vals)
end

# `A` with one bordered equation for each of `states`. A fixed row is `x[m + i] = b`. A free row reads
# its state, and its diagonal is zero. Both have the same stored entries.
function _bordered_matrix(A, states, free::Bool)
    m, k = size(A, 1), length(states)
    B = SparseArrays.sparse(states, 1:k, fill(1.0, k), m, k)
    C = SparseArrays.sparse(1:k, states, fill(Float64(free), k), k, m)
    D = SparseArrays.sparse(1:k, 1:k, fill(Float64(!free), k), k, k)
    return SparseArrays.hvcat((2, 2), A, B, C, D)
end

@testset "lean LU: a given order" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(11)
    A = _bus_pair_matrix(rng, 150)
    n = size(A, 1)
    @test KW._build_lean_plan(A).q == KW._amd_column_order(A)
    order = Random.randperm(rng, n)
    plan = KW._build_lean_plan(A, order)
    @test plan.q == plan.p == order
    vals = KW.LeanLUValues(plan)
    @test KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(A)) > 0.0
    b = randn(rng, n)
    @test A * KW.lean_solve!(copy(b), plan, vals) ≈ b rtol = 1e-8
    # A partial list is eliminated last, after the others.
    @test KW._build_lean_plan(A, [3, 1]).q[(end - 1):end] == [3, 1]
    for bad in (fill(1, n), 0:(n - 1), [n + 1])
        @test_throws ArgumentError KW._build_lean_plan(A, bad)
    end
end

@testset "lean LU: bordered equations with a zero diagonal" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(11)
    states = [20, 81, 140, 233]
    A = _bus_pair_matrix(rng, 150)
    fixed = _bordered_matrix(A, states, false)
    free = _bordered_matrix(A, states, true)
    @test fixed.colptr == free.colptr && fixed.rowval == free.rowval
    m, n = size(A, 1), size(fixed, 1)
    bordered_last = [KW._amd_column_order(A); (m + 1):n]
    @test KW._build_lean_plan(fixed, bordered_last).p[(m + 1):n] == (m + 1):n

    # With the default order, the cache rejects the free values and selects new pivots.
    for (last_columns, used) in (
        (bordered_last, PMC.Pivoting.REUSED),
        (Int[], PMC.Pivoting.REPLACED),
    )
        cache = PMC.LinearSolverCache(PMC.KLUSolver(), fixed)
        PMC.remember_order!(cache, fixed; last_columns = last_columns)
        for (M, expected) in ((fixed, PMC.Pivoting.REUSED), (free, used))
            PMC.start_sequence!(cache)
            @test PMC.factor!(cache, M) == expected
            b = randn(rng, n)
            @test M * PMC.solve!(cache, copy(b)) ≈ b rtol = 1e-8
        end
    end

    # On free values, KLU can take a bordered row as an early pivot. The fixed row is zero there.
    small = SparseArrays.sparse([1e-5 1.0 1.0; 0.5 1.0 0.0; 0.9 0.0 1.0])
    early = KW._build_lean_plan(small, 1:3)
    @test early.p[end] != 3
    SparseArrays.nonzeros(small)[3] = 0.0
    @test iszero(
        KW.lean_refactor!(KW.LeanLUValues(early), early, SparseArrays.nonzeros(small)))
end

# The cache adds nothing to the numeric kernels: equal bit for bit, with and without an
# exchange of the two columns of some nodes.
@testset "lean LU: the cache gives the solutions of the kernels" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(5)
    A = _bus_pair_matrix(rng, 150)
    plan = KW._build_lean_plan(A)
    exchange = [(2i - 1, 2i) for i in 1:7:150]
    swapped = collect(1:size(A, 1))
    for (a, b) in exchange
        swapped[a], swapped[b] = b, a
    end
    exchanged_plan = KW._with_column_order(plan, Int32.(swapped[plan.q]))
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    b = randn(rng, size(A, 1))
    for (M, pairs, reference) in
        ((A, (), plan), (A[:, swapped], exchange, exchanged_plan), (A, (), plan))
        vals = KW.LeanLUValues(reference)
        KW.lean_refactor!(vals, reference, SparseArrays.nonzeros(M))
        PMC.start_sequence!(F; exchange = pairs)
        @test PMC.factor!(F, M) == PMC.Pivoting.REUSED
        @test PMC.solve!(F, copy(b)) == KW.lean_solve!(copy(b), reference, vals)
    end
end
