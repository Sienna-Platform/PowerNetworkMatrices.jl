import LinearAlgebra
import Random
import SparseArrays

# Two states for each bus: a random bus graph with full 2 x 2 blocks.
@testset "lean LU: refactor and solve match the matrix" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(7)
    kinds = Set{Tuple{UInt8, UInt8}}()
    quads = 0
    uquads = 0
    for A in (
        _block_matrix(rng, Float64, Int, 150),
        SparseArrays.sprandn(rng, 200, 200, 0.02) + 8.0 * LinearAlgebra.I,
        SparseArrays.sparse(randn(rng, 9, 9) + 20.0 * LinearAlgebra.I),
        SparseArrays.sparse(fill(2.0, 1, 1)),
    )
        n = size(A, 1)
        plan = KW._build_lean_plan(A)
        union!(kinds, zip(plan.lkind, plan.ukind))
        quads += count(plan.lquad)
        uquads += count(plan.uquad)
        vals = KW.LeanLUValues(plan)
        B = copy(A)
        SparseArrays.nonzeros(B) .*= 1.0 .+ 0.1 .* rand(rng, SparseArrays.nnz(B))
        for M in (A, B)
            @test first(KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(M))) > 0.0
            @test all(iszero, vals.work)
            @test vals.inv_d == 1.0 ./ vals.d
            b = randn(rng, n)
            @test M * KW.lean_solve!(copy(b), plan, vals) ≈ b rtol = 1e-10
            @test transpose(M) * KW.lean_tsolve!(copy(b), plan, vals) ≈ b rtol = 1e-10
            f = KW._lean_factors(plan, vals)
            @test f.L * f.U ≈ M[f.p, f.q] rtol = 1e-12
            for position in (1, n ÷ 2 + 1, n)
                unit = zeros(n)
                unit[position] = 1.0
                @test M * KW.lean_solve!(copy(unit), plan, vals) ≈ unit rtol = 1e-10
                @test transpose(M) * KW.lean_tsolve!(copy(unit), plan, vals) ≈ unit rtol =
                    1e-10
            end
        end
        # A rejected refactor leaves the work vector clean for the next one.
        bad = copy(SparseArrays.nonzeros(A))
        bad[1] = NaN
        @test KW.lean_refactor!(vals, plan, bad) == (0.0, false)
        @test all(iszero, vals.work)
        @test first(KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(A))) > 0.0
    end
    # The cases cover single columns, pairs, columns paired in one factor only, and nested pairs.
    @test (0x00, 0x00) in kinds && (0x01, 0x01) in kinds
    @test any(k -> iszero(k[1]) != iszero(k[2]), kinds)
    @test quads > 0 && uquads > 0
end

# `dominant` from the kernel equals its definition on the dense factors.
@testset "lean LU: dominant matches L and U" begin
    KW = PMC.KLUWrapper
    limit = KW.PIVOT_DOMINANCE_LIMIT
    rng = Random.MersenneTwister(11)
    outcomes = Set{Tuple{Bool, Bool}}()
    for A in (
        _block_matrix(rng, Float64, Int, 150),
        SparseArrays.sprandn(rng, 200, 200, 0.02) + 8.0 * LinearAlgebra.I,
    )
        plan = KW._build_lean_plan(A)
        vals = KW.LeanLUValues(plan)
        for trial in 1:60
            M = copy(A)
            if trial > 1
                j = rand(rng, 1:size(A, 1))
                M[j, j] *= 10.0^(-rand(rng, 6:12))
            end
            ratio, dominant = KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(M))
            f = KW._lean_factors(plan, vals)
            L = SparseArrays.tril(f.L, -1)
            U = SparseArrays.triu(f.U, 1)
            pivots = abs.(LinearAlgebra.diag(f.U))
            by_l = all(<=(limit), abs.(SparseArrays.nonzeros(L)))
            by_u = all(
                abs(U[i, j]) <= limit * pivots[i] for j in 1:size(U, 2)
                for i in SparseArrays.rowvals(U)[SparseArrays.nzrange(U, j)]
            )
            @test dominant == (by_l && by_u)
            push!(outcomes, (by_l, by_u))
        end
    end
    @test (true, true) in outcomes && (false, true) in outcomes
end

# One value above the limit at each type of position makes `dominant` false.
@testset "lean LU: one value above the limit at each position" begin
    KW = PMC.KLUWrapper
    limit = KW.PIVOT_DOMINANCE_LIMIT
    rng = Random.MersenneTwister(3)
    solo = Set{Tuple{Symbol, UInt8, Bool}}()
    for rep in 1:4
        A = if iseven(rep)
            _block_matrix(rng, Float64, Int, 60)
        else
            SparseArrays.sprandn(rng, 120, 120, 0.03) + 8.0 * LinearAlgebra.I
        end
        plan = KW._build_lean_plan(A)
        vals = KW.LeanLUValues(plan)
        n = size(A, 1)
        for e in 1:SparseArrays.nnz(A), scale in (1e7, 1e-7)
            M = copy(A)
            SparseArrays.nonzeros(M)[e] *= scale
            ratio, dominant = KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(M))
            iszero(ratio) && continue
            f = KW._lean_factors(plan, vals)
            pivots = abs.(LinearAlgebra.diag(f.U))
            above = Set{Tuple{Symbol, UInt8, Bool}}()
            count = 0
            for j in 1:n, t in SparseArrays.nzrange(f.L, j)
                i = SparseArrays.rowvals(f.L)[t]
                if i != j && abs(SparseArrays.nonzeros(f.L)[t]) > limit
                    push!(above, (:L, plan.lkind[j], i == j + 1))
                    count += 1
                end
            end
            for j in 1:n, t in SparseArrays.nzrange(f.U, j)
                i = SparseArrays.rowvals(f.U)[t]
                if i != j && abs(SparseArrays.nonzeros(f.U)[t]) > limit * pivots[i]
                    push!(above, (:U, plan.ukind[j], i == j - 1))
                    count += 1
                end
            end
            @test dominant == iszero(count)
            if isone(count)
                union!(solo, above)
            end
        end
    end
    # L(k + 1, k) of a pair is in column k (kind 1); U(k, k + 1) is in column k + 1 (kind 2).
    for position in (
        (:L, 0x00, false), (:L, 0x00, true), (:L, 0x01, false), (:L, 0x01, true),
        (:L, 0x02, false), (:U, 0x00, false), (:U, 0x00, true), (:U, 0x01, false),
        (:U, 0x02, false), (:U, 0x02, true),
    )
        @test position in solo
    end
end

@testset "lean LU: a zero value of L with an infinite inverse is not dominant" begin
    KW = PMC.KLUWrapper
    A = SparseArrays.sparse([1, 2, 3, 3], [1, 2, 3, 1], [1.0, 1.0, 1.0, 1.0], 3, 3)
    plan = KW._build_lean_plan(A)
    vals = KW.LeanLUValues(plan)
    nz = fill(1e-310, SparseArrays.nnz(A))
    nz[findfirst(==(3), SparseArrays.rowvals(A))] = 0.0
    ratio, dominant = KW.lean_refactor!(vals, plan, nz)
    @test !dominant
    @test any(isnan, vals.l)
    # A cache with a held order does not accept the NaN factor.
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    PMC.factor!(F, A)
    M = copy(A)
    SparseArrays.nonzeros(M) .= nz
    status = PMC.factor!(F, M)
    @test status != PMC.Pivoting.REUSED
end

@testset "lean LU: a pivot with an infinite inverse" begin
    KW = PMC.KLUWrapper
    plan = KW._build_lean_plan(SparseArrays.sparse(fill(1.0, 1, 1)))
    vals = KW.LeanLUValues(plan)
    @test KW.lean_refactor!(vals, plan, [1e-310]) == (0.0, false)
    @test KW.lean_refactor!(vals, plan, [1e-300]) == (1.0, true)
    # A plan build on such a matrix throws, and the held order stays.
    A = SparseArrays.sparse([2.0 0.0; 0.0 1.0])
    tiny = SparseArrays.sparse([1e-310 0.0; 0.0 1.0])
    @test_throws LinearAlgebra.SingularException KW._build_lean_plan(tiny)
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    held = @atomic F.held
    @test_throws LinearAlgebra.SingularException PMC.remember_order!(F, tiny)
    @test (@atomic F.held) === held
    # The pivot ratio underflows to zero.
    identity2 = SparseArrays.sparse([1.0 0.0; 0.0 1.0])
    plan2 = PMC.KLUWrapper._build_lean_plan(identity2)
    @test PMC.KLUWrapper.lean_refactor!(
        PMC.KLUWrapper.LeanLUValues(plan2), plan2, [1e-200, 1e200]) == (0.0, false)
end

@testset "lean LU: the work vector grows at the first refactor" begin
    KW = PMC.KLUWrapper
    A = _block_matrix(Random.MersenneTwister(3), Float64, Int, 150)
    plan = KW._build_lean_plan(A)
    vals = KW.LeanLUValues(plan)
    @test isempty(vals.work)
    nz = SparseArrays.nonzeros(A)
    KW.lean_refactor!(vals, plan, nz)
    @test length(vals.work) == 4 * size(A, 1)
    @test all(iszero, vals.work)
    @test iszero(@allocated PMC.KLUWrapper.lean_refactor!(vals, plan, nz))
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
@testset "lean LU: a given order" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(11)
    A = _block_matrix(rng, Float64, Int, 150)
    n = size(A, 1)
    @test KW._build_lean_plan(A).q == KW._amd_column_order(A)
    order = Random.randperm(rng, n)
    plan = KW._build_lean_plan(A, order)
    @test plan.q == plan.p == order
    vals = KW.LeanLUValues(plan)
    @test first(KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(A))) > 0.0
    b = randn(rng, n)
    @test A * KW.lean_solve!(copy(b), plan, vals) ≈ b rtol = 1e-8
    # A partial list is eliminated last, after the others.
    @test KW._build_lean_plan(A, [3, 1]).q[(end - 1):end] == [3, 1]
    for bad in (fill(1, n), 0:(n - 1), [n + 1])
        @test_throws ArgumentError KW._build_lean_plan(A, bad)
    end
    # The pivot rows go to C as a permutation.
    for rows in ([1], fill(1, n), [1:(n - 1); n + 1])
        @test_throws ArgumentError KW._build_lean_plan(A, collect(1:n), rows)
    end
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    @test_throws "pivot_rows" PMC.remember_order!(
        F, A; last_columns = [1, 2], pivot_rows = [1, 1])
    @test_throws OverflowError KW._int32_or_error(typemax(Int32), "nnz(A)")
end

@testset "lean LU: bordered equations with a zero diagonal" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(11)
    states = [20, 81, 140, 233]
    A = _block_matrix(rng, Float64, Int, 150)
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
    @test KW.lean_refactor!(
        KW.LeanLUValues(early), early, SparseArrays.nonzeros(small)) == (0.0, false)
end

# The cache adds nothing to the numeric kernels: equal bit for bit, with and without an
# swap of the two columns of some nodes.
@testset "lean LU: the cache gives the solutions of the kernels" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(5)
    A = _block_matrix(rng, Float64, Int, 150)
    plan = KW._build_lean_plan(A)
    swapped_columns = [(2i - 1, 2i) for i in 1:7:150]
    swapped = collect(1:size(A, 1))
    for (a, b) in swapped_columns
        swapped[a], swapped[b] = b, a
    end
    q_swapped = Int32.(swapped[plan.q])
    swapped_plan = KW._with_column_order(plan, q_swapped, Int32.(invperm(q_swapped)))
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    b = randn(rng, size(A, 1))
    for (M, pairs, reference) in
        ((A, (), plan), (A[:, swapped], swapped_columns, swapped_plan), (A, (), plan))
        vals = KW.LeanLUValues(reference)
        KW.lean_refactor!(vals, reference, SparseArrays.nonzeros(M))
        PMC.start_sequence!(F; swapped_columns = pairs)
        @test PMC.factor!(F, M) == PMC.Pivoting.REUSED
        @test PMC.solve!(F, copy(b)) == KW.lean_solve!(copy(b), reference, vals)
    end
end

@testset "lean LU: qinv is the inverse of q, also after swaps" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(5)
    A = _block_matrix(rng, Float64, Int, 150)
    plan = KW._build_lean_plan(A)
    @test plan.qinv == invperm(plan.q)
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    held = F.held
    @test held.qinv == invperm(held.q)
    for swapped_columns in ([(1, 2)], [(1, 2), (5, 6), (13, 14)], [(5, 6)])
        PMC.start_sequence!(F; swapped_columns = swapped_columns)
        active = F.active
        @test active.qinv == invperm(active.q)
        @test active.q != held.q
        @test held.qinv == invperm(held.q)
    end
    # A pair of columns with different patterns is skipped. The next sequence returns to the
    # held order.
    other = findfirst(c -> !KW._same_column_pattern(held, 1, c), 2:size(A, 2)) + 1
    PMC.start_sequence!(F; swapped_columns = [(5, 6), (1, other)])
    @test F.swapped == [(5, 6)]
    @test F.active.qinv == invperm(F.active.q)
    PMC.start_sequence!(F)
    @test isempty(F.swapped)
    @test F.active.q == held.q && F.active.qinv == held.qinv
end

@testset "lean LU: a complete last_columns list is the exact order" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(13)
    A = _block_matrix(rng, Float64, Int, 150)
    n = size(A, 1)
    complete = Random.randperm(rng, n)
    @test complete != KW._amd_column_order(A)
    plan = KW._build_lean_plan(A, complete)
    @test plan.q == complete
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A; last_columns = complete)
    @test F.held.q == complete
    @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
    b = randn(rng, n)
    @test A * PMC.solve!(F, copy(b)) ≈ b rtol = 1e-8
end

# Two unknowns for each node: `G` is the node graph, a node has a full 2 x 2 block.
function _pair_matrix(rng, G)
    pattern = SparseArrays.kron(G + G' + LinearAlgebra.I, ones(2, 2))
    A = SparseArrays.SparseMatrixCSC{Float64, Int}(pattern)
    SparseArrays.nonzeros(A) .= randn(rng, SparseArrays.nnz(A))
    return A + 10.0 * LinearAlgebra.I
end

# Node graphs with wide supernodes: banded, block-arrow, a dense trailing block, and random.
function _wide_matrices(rng, n_node)
    border = min(n_node - 1, 12)
    tail = (n_node - border + 1):n_node
    banded = [Float64(abs(i - j) <= 6) for i in 1:n_node, j in 1:n_node]
    arrow = Matrix{Float64}(LinearAlgebra.I, n_node, n_node)
    arrow[tail, :] .= 1.0
    arrow[:, tail] .= 1.0
    dense_tail = Matrix{Float64}(LinearAlgebra.I, n_node, n_node)
    dense_tail[tail, tail] .= 1.0
    random = Matrix(SparseArrays.sprand(rng, n_node, n_node, min(1.0, 3 / n_node)))
    return [
        _pair_matrix(rng, SparseArrays.sparse(Float64.(G .!= 0))) for
        G in (banded, arrow, dense_tail, random)
    ]
end

# The number of joint pair and joint quad groups in the blocks of `plan`.
function _joint_groups(plan)
    pairs = 0
    quads = 0
    for k in eachindex(plan.block_tail)
        iszero(plan.block_tail[k]) && continue
        t = Int(plan.block_ptr[k])
        te = Int(plan.block_ptr[k + 1]) - 1
        while t <= te
            j = Int(plan.block_row[t])
            f = plan.block_flag[t]
            if f == 0x03 && plan.lkind[j] == 0x01 && t < te &&
               plan.block_row[t + 1] == j + 1 && plan.block_flag[t + 1] == f
                if plan.lquad[j] && t + 2 < te && plan.block_row[t + 3] == j + 3 &&
                   plan.block_flag[t + 2] == f && plan.block_flag[t + 3] == f
                    quads += 1
                    t += 4
                else
                    pairs += 1
                    t += 2
                end
            else
                t += 1
            end
        end
    end
    return pairs, quads
end

@testset "lean LU: blocks of two U pairs match dense LU" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(21)
    flags = Set{UInt8}()
    joint_pairs = 0
    joint_quads = 0
    blocks = 0
    for n_node in (1, 2, 3, 5, 8, 20, 50, 100)
        for A in _wide_matrices(rng, n_node)
            n = size(A, 1)
            plan = KW._build_lean_plan(A)
            blocks += count(!iszero, plan.block_tail)
            union!(flags, plan.block_flag)
            pairs, quads = _joint_groups(plan)
            joint_pairs += pairs
            joint_quads += quads
            vals = KW.LeanLUValues(plan)
            for scale in (1.0, 1.3)
                M = copy(A)
                SparseArrays.nonzeros(M) .*= scale .+ 0.1 .* randn(rng, SparseArrays.nnz(M))
                @test first(KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(M))) > 0.0
                @test all(iszero, vals.work)
                b = randn(rng, n)
                @test KW.lean_solve!(copy(b), plan, vals) ≈ Matrix(M) \ b rtol = 1e-8
                @test KW.lean_tsolve!(copy(b), plan, vals) ≈ transpose(Matrix(M)) \ b rtol =
                    1e-8
            end
        end
    end
    # Each new path ran: blocks, the three flags, joint pairs and joint quads.
    @test blocks > 0
    @test flags == Set(UInt8[1, 2, 3])
    @test joint_pairs > 0 && joint_quads > 0
end

# A tridiagonal matrix with dense last `tail` rows and columns: the tail columns have one pattern.
function _dense_tail_matrix(rng, n, tail)
    M = LinearAlgebra.diagm(
        -1 => randn(rng, n - 1), 0 => zeros(n), 1 => randn(rng, n - 1),
    )
    M[:, (n - tail + 1):n] .= randn(rng, n, tail)
    M[(n - tail + 1):n, :] .= randn(rng, tail, n)
    M[LinearAlgebra.diagind(M)] .+= 20.0
    return SparseArrays.sparse(M)
end

@testset "lean LU: blocks solve correctly after swaps" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(22)
    for (A, swaps) in (
        (_block_matrix(rng, Float64, Int, 150), ([(1, 2)], [(1, 2), (5, 6), (13, 14)])),
        # Columns of two different pairs with one pattern.
        (_dense_tail_matrix(rng, 80, 40), ([(61, 65)], [(61, 65), (62, 70)])),
    )
        F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
        PMC.remember_order!(F, A)
        @test any(!iszero, F.held.block_tail)
        b = randn(rng, size(A, 1))
        for swapped_columns in swaps
            @test all(e -> KW._same_column_pattern(F.held, e...), swapped_columns)
            PMC.start_sequence!(F; swapped_columns = swapped_columns)
            @test !isempty(F.swapped)
            @test any(!iszero, F.active.block_tail)
            PMC.factor!(F, A)
            @test Matrix(A) \ b ≈ PMC.solve!(F, copy(b)) rtol = 1e-8
        end
    end
end

@testset "lean LU: a complete last_columns list skips the AMD order" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(23)
    A = _block_matrix(rng, Float64, Int, 60)
    default = KW._build_lean_plan(A)
    complete = KW._build_lean_plan(A, Int.(default.q))
    for name in fieldnames(KW.LeanLUPlan)
        @test getfield(default, name) == getfield(complete, name)
    end
    empty_plan = KW.LeanLUPlan()
    @test eltype(empty_plan.uquad) == Bool && eltype(empty_plan.a_row) == Int32
    @test length(empty_plan.block_ptr) == 1
end

@testset "default column order" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(31)
    A = _block_matrix(rng, Float64, Int, 40)
    n = size(A, 1)
    ones_pattern = copy(A)
    SparseArrays.nonzeros(ones_pattern) .= 1.0
    for Ti in (Int32, Int64), Tv in (Float64, ComplexF64, Bool)
        M = SparseArrays.SparseMatrixCSC{Tv, Ti}(ones_pattern)
        order = KW._amd_column_order(M)
        @test eltype(order) == Int
        @test sort(order) == 1:n
        @test order == KW._amd_column_order(A)
    end
    # A pattern that is not symmetric: the order is that of A + A'.
    U = SparseArrays.sparse(LinearAlgebra.triu(A))
    @test sort(KW._amd_column_order(U)) == 1:n
    @test KW._amd_column_order(U) ==
          KW._amd_column_order(U + SparseArrays.sparse(transpose(U)))
    @test_throws DimensionMismatch KW._amd_column_order(SparseArrays.sprand(rng, 5, 6, 0.5))
    @test_throws DimensionMismatch KW._amd_column_order(SparseArrays.sprand(rng, 6, 5, 0.5))
    @test KW._amd_column_order(SparseArrays.spzeros(0, 0)) == Int[]
    # The default order of `remember_order!`.
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    @test F.held.q == KW._amd_column_order(A)
end

@testset "lean LU: a matrix solve equals the solves of its columns" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(31)
    for A in (
        _block_matrix(rng, Float64, Int, 60),
        SparseArrays.sprandn(rng, 90, 90, 0.04) + 8.0 * LinearAlgebra.I,
        SparseArrays.sparse(randn(rng, 7, 7) + 20.0 * LinearAlgebra.I),
        SparseArrays.sparse(fill(2.0, 1, 1)),
        SparseArrays.sparse(LinearAlgebra.Diagonal([2.0, 3.0, 4.0])),
    )
        n = size(A, 1)
        plan = KW._build_lean_plan(A)
        vals = KW.LeanLUValues(plan)
        KW.lean_refactor!(vals, plan, SparseArrays.nonzeros(A))
        @test isempty(vals.block)
        width = KW.LEAN_BLOCK_WIDTH
        for m in (0:20..., 3 * width + 1, 3 * width + KW.LEAN_HALF_BLOCK_WIDTH)
            B = randn(rng, n, m)
            # Zero columns, and a zero block.
            B[:, 2:3:end] .= 0.0
            m >= 2width && (B[:, (width + 1):(2width)] .= 0.0)
            X = KW.lean_solve!(copy(B), plan, vals)
            for j in 1:m
                @test X[:, j] == KW.lean_solve!(B[:, j], plan, vals)
            end
        end
        # A view with a stride above the number of rows, with a gap between the columns, and
        # with reversed columns.
        for columns in (1:14, 1:2:13, 14:-3:1)
            big = randn(rng, n + 5, 14)
            tail = big[(n + 1):end, :]
            expected = [KW.lean_solve!(big[1:n, j], plan, vals) for j in columns]
            KW.lean_solve!(view(big, 1:n, columns), plan, vals)
            @test big[1:n, columns] == hcat(expected...)
            @test big[(n + 1):end, :] == tail
        end
        @test_throws DimensionMismatch KW.lean_solve!(zeros(n + 1, 5), plan, vals)
        # The solve of a few columns does not touch the scratch of blocks.
        fresh = KW.LeanLUValues(plan)
        KW.lean_refactor!(fresh, plan, SparseArrays.nonzeros(A))
        KW.lean_solve!(randn(rng, n, KW.LEAN_HALF_BLOCK_WIDTH - 1), plan, fresh)
        KW.lean_solve!(randn(rng, n), plan, fresh)
        @test isempty(fresh.block)
        KW.lean_solve!(randn(rng, n, KW.LEAN_HALF_BLOCK_WIDTH), plan, fresh)
        @test length(fresh.block) == width * n
    end
end

@testset "lean LU: a matrix solve through the cache" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(32)
    A = _block_matrix(rng, Float64, Int, 150)
    n = size(A, 1)
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
    @test isempty(F.vals.block)
    B = randn(rng, n, 37)
    B[:, 5:9] .= 0.0
    X = PMC.solve!(F, copy(B))
    @test A * X ≈ B rtol = 1e-10
    @test X == hcat([PMC.solve!(F, B[:, j]) for j in 1:37]...)
    # Sparse right sides.
    S = SparseArrays.sprandn(rng, n, 50, 0.01)
    S[:, 7] .= 0.0
    SparseArrays.dropzeros!(S)
    out = PMC.solve_sparse!(F, S, zeros(n, 50))
    @test out == hcat([PMC.solve!(F, Vector(S[:, j])) for j in 1:50]...)
    # Warm calls allocate nothing.
    work = copy(B)
    PMC.solve!(F, work)
    @test iszero(@allocated PMC.solve!(F, work))
    @test iszero(@allocated PMC.solve!(F, view(work, :, 1:2:37)))
    @test iszero(@allocated PMC.solve!(F, view(work, :, 1:3)))
    # Exchanged columns.
    swapped_columns = [(1, 2), (5, 6)]
    swapped = collect(1:n)
    for (a, b) in swapped_columns
        swapped[a], swapped[b] = b, a
    end
    PMC.start_sequence!(F; swapped_columns = swapped_columns)
    @test PMC.factor!(F, A[:, swapped]) == PMC.Pivoting.REUSED
    X = PMC.solve!(F, copy(B))
    @test X == hcat([PMC.solve!(F, B[:, j]) for j in 1:37]...)
    @test A[:, swapped] * X ≈ B rtol = 1e-10
end

@testset "lean LU: two worker caches solve blocks in two tasks" begin
    rng = Random.MersenneTwister(33)
    A = _block_matrix(rng, Float64, Int, 150)
    n = size(A, 1)
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A)
    PMC.factor!(F, A)
    B = randn(rng, n, 41)
    expected = PMC.solve!(F, copy(B))
    workers = [PMC.worker_cache(F) for _ in 1:2]
    for K in workers
        @test PMC.factor!(K, A) == PMC.Pivoting.REUSED
        @test K.vals !== F.vals
    end
    tasks = [
        Threads.@spawn(
            begin
                X = copy(B)
                for _ in 1:20
                    copyto!(X, B)
                    PMC.solve!(K, X)
                end
                X
            end
        ) for K in workers
    ]
    for t in tasks
        @test fetch(t) == expected
    end
    @test all(K -> !isempty(K.vals.block), workers)
end

@testset "preferred pivot rows" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(41)
    n = 12
    # The strong entries of each 2x2 block are off the diagonal, and a neighbor block has a
    # larger entry in the same column.
    D = 0.01 .* randn(rng, 2n, 2n)
    for i in 1:n
        D[2i - 1, 2i] = 4.0
        D[2i, 2i - 1] = 4.0
        j = mod1(i + 1, n)
        D[2j, 2i - 1] = 5.0
    end
    A = SparseArrays.sparse(D)
    columns = collect(1:(2n))
    rows = [c + ifelse(isodd(c), 1, -1) for c in columns]
    plan = KW._build_lean_plan(A, columns, rows)
    @test plan.q == columns
    @test plan.p == rows
    @test KW._build_lean_plan(A, columns).p != rows
    F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
    PMC.remember_order!(F, A; last_columns = columns, pivot_rows = rows)
    @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
    b = randn(rng, 2n)
    @test A * PMC.solve!(F, copy(b)) ≈ b
    # The other columns keep the diagonal. A preferred entry of zero loses.
    last_two = [2n - 1, 2n]
    partial = KW._build_lean_plan(A + 100.0 * LinearAlgebra.I, last_two, reverse(last_two))
    @test partial.q[(end - 1):end] == last_two
    Z = copy(A)
    Z[2, 1] = 0.0
    @test KW._build_lean_plan(Z, columns, rows).p[1] != rows[1]
    for bad in ([1], [1, 1], [1, 3])
        @test_throws ArgumentError PMC.remember_order!(
            F, A; last_columns = [1, 2], pivot_rows = bad)
    end
end

@testset "remember_order_and_factor! takes the decision of factor!" begin
    KW = PMC.KLUWrapper
    rng = Random.MersenneTwister(3)
    for seed in 1:20
        B = randn(rng, 6, 5)
        A = SparseArrays.sparse(B * B')
        outcome(f) =
            try
                f()
            catch e
                typeof(e)
            end
        together = outcome() do
            F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
            KW.remember_order_and_factor!(F, A)
            PMC.solve!(F, ones(6))
        end
        apart = outcome() do
            F = PMC.LinearSolverCache(PMC.KLUSolver(), A)
            PMC.remember_order!(F, A)
            PMC.factor!(F, A)
            PMC.solve!(F, ones(6))
        end
        @test isequal(together, apart)
    end
end

# A limit of 5e5 times a pivot of 1e304 overflows. One case for each place of an infinite U.
@testset "lean LU: an infinite U with an infinite limit ($label)" for (
    label,
    I_,
    J_,
    values,
) in
                                                                      (
    (
        "single column",
        [1, 2, 2, 1, 3], [1, 1, 2, 3, 3],
        [1e304, -1e308, 1e304, 1e308, 1e304],
    ),
    (
        "inside a pair",
        [1, 2, 3, 2, 3, 1, 2, 3, 1, 4], [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
        [1e304, 1e304, -1e308, 1e304, 1e304, 1e304, 1e308, 1e304, 1e308, 1e308],
    ),
    (
        "above a pair",
        [1, 2, 2, 1, 2, 3, 4, 1, 3, 4], [1, 1, 2, 3, 3, 3, 3, 4, 4, 4],
        [1e304, 1e308, 1e304, 1e308, 1e304, 1e304, -1e304, 1e308, 1e304, 1e304],
    ),
)
    KW = PMC.KLUWrapper
    n = maximum(J_)
    moderate = SparseArrays.sparse(I_, J_, [i == j ? 10.0 : 1.0 for (i, j) in zip(I_, J_)])
    A = SparseArrays.sparse(I_, J_, values)
    plan = KW._build_lean_plan(moderate, collect(1:n))
    @test !last(
        KW.lean_refactor!(KW.LeanLUValues(plan), plan, SparseArrays.nonzeros(A)))
    F = PMC.LinearSolverCache(PMC.KLUSolver(), moderate)
    PMC.remember_order!(F, moderate; last_columns = collect(1:n))
    @test PMC.factor!(F, A) === PMC.Pivoting.REPLACED
    b = fill(1e304, n)
    @test PMC.solve!(F, copy(b)) ≈ Float64.(big.(Matrix(A)) \ big.(b)) rtol = 1e-8
end
