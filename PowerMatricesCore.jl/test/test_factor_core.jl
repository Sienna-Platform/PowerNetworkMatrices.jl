import LinearAlgebra
import Random
import SparseArrays

@testset "FactorCore: PTDF row matches a dense solve on a 5-bus case" begin
    bus_ax = [1, 2, 3, 4, 5]
    arc_ax = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)]
    b = [10.0, 5.0, 8.0, 4.0, 6.0, 7.0]
    n_bus = length(bus_ax)
    n_arc = length(arc_ax)
    A = SparseArrays.spzeros(Int8, n_arc, n_bus)
    BA = SparseArrays.spzeros(Float64, n_bus, n_arc)
    for (e, (f, t)) in enumerate(arc_ax)
        A[e, f] = 1
        A[e, t] = -1
        BA[f, e] = b[e]
        BA[t, e] = -b[e]
    end
    subnetwork_axes = Dict(1 => (copy(arc_ax), copy(bus_ax)))

    core = PMC.FactorCore(
        BA,
        A,
        Set([1]),
        (arc_ax, bus_ax),
        subnetwork_axes,
        ones(Int, n_arc);
        network_data = nothing,
        linear_solver = "KLU",
        tol = 0.0,
    )
    @test isnothing(PMC.get_network_data(core))
    @test PMC.get_arc_axis(core) == arc_ax
    @test PMC.get_bus_axis(core) == bus_ax
    @test PMC.get_ref_bus(core) == [1]

    valid = 2:n_bus
    Ad = Matrix{Float64}(A)
    B = Ad' * LinearAlgebra.Diagonal(b) * Ad
    X = zeros(n_bus, n_bus)
    X[valid, valid] = inv(B[valid, valid])
    dense_ptdf = LinearAlgebra.Diagonal(b) * Ad * X

    for e in 1:n_arc
        row = PMC.with_solver(
            core.K, core.work_ba_col, core.temp_data, core.solver_lock,
        ) do K, work_ba_col, temp_data
            copy(PMC.ptdf_row!(temp_data, K, work_ba_col, core, e))
        end
        @test isapprox(row, dense_ptdf[e, :]; atol = 1e-12)
        @test iszero(row[1])
        @test PMC.ptdf_row(core, e) == row
    end
    @test_throws "Arc index 0 is outside the 6 arcs" PMC.ptdf_row(core, 0)
    @test_throws "Arc index 7 is outside the 6 arcs" PMC.ptdf_row(core, n_arc + 1)

    weights = [0.0, 1.0, 1.0, 0.0, 2.0] ./ 4
    for e in 1:n_arc
        expected = dense_ptdf[e, :] .- LinearAlgebra.dot(dense_ptdf[e, :], weights)
        row = PMC.apply_dist_slack!(PMC.ptdf_row(core, e), core, weights)
        @test isapprox(row, expected; atol = 1e-12)
        @test isapprox(LinearAlgebra.dot(row, weights), 0.0; atol = 1e-12)
    end

    # Arcs 4 and 5 are the only paths to the buses 4 and 5.
    kept = PMC.NetworkModification("one arc", [PMC.ArcModification(1, -b[1])])
    wf = PMC.compute_woodbury_factors(core, kept)
    @test !wf.is_islanding
    post = PMC.apply_woodbury_correction(core, 2, wf)
    expected = post .- LinearAlgebra.dot(post, weights)
    @test PMC.apply_dist_slack!(post, core, weights, wf) == expected
    cut = PMC.NetworkModification(
        "cut",
        [PMC.ArcModification(4, -b[4]), PMC.ArcModification(5, -b[5])],
        PMC.ShuntModification[],
        true,
    )
    wf_cut = PMC.compute_woodbury_factors(core, cut)
    @test wf_cut.is_islanding
    @test_throws "islands the network" PMC.apply_dist_slack!(
        zeros(n_bus),
        core,
        weights,
        wf_cut,
    )

    diag_ref = [dense_ptdf[e, arc_ax[e][1]] - dense_ptdf[e, arc_ax[e][2]] for e in 1:n_arc]
    @test isapprox(PMC.get_PTDF_A_diag(core), diag_ref; atol = 1e-12)
end

@testset "FactorCore: distributed slack needs one reference bus" begin
    arc_ax = [(1, 2), (3, 4)]
    bus_ax = [1, 2, 3, 4]
    core = PMC.FactorCore(
        [1.0, 1.0],
        Set([1, 3]),
        (arc_ax, bus_ax),
        Dict(1 => ([(1, 2)], [1, 2]), 3 => ([(3, 4)], [3, 4])),
        [1, 1];
        network_data = nothing,
        linear_solver = "KLU",
        tol = 0.0,
    )
    @test_throws "multiple reference buses" PMC.apply_dist_slack!(
        zeros(4),
        core,
        fill(0.25, 4),
    )
end

@testset "FactorCore: arc-susceptance constructor accepts verify_factorization" begin
    bus_ax = [1, 2, 3, 4]
    arc_ax = [(1, 2), (2, 3), (3, 4), (1, 4)]
    b = [10.0, 5.0, 8.0, 4.0]
    subnetwork_axes = Dict(1 => (copy(arc_ax), copy(bus_ax)))
    build(; kwargs...) = PMC.FactorCore(
        b,
        Set([1]),
        (arc_ax, bus_ax),
        subnetwork_axes,
        ones(Int, length(arc_ax));
        network_data = nothing,
        linear_solver = "KLU",
        tol = 0.0,
        kwargs...,
    )
    default_core = build()
    for verify in (false, true)
        core = build(; verify_factorization = verify)
        for e in eachindex(arc_ax)
            @test PMC.ptdf_row(core, e) == PMC.ptdf_row(default_core, e)
        end
    end
end

@testset "FactorCore: verify_factorization reaches the check" begin
    arc_ax = [(1, 2), (2, 3), (3, 2)]
    bus_ax = [1, 2, 3]
    build(verify::Bool) = PMC.FactorCore(
        [1.0, 5.0, -5.0],
        Set([1]),
        (arc_ax, bus_ax),
        Dict(1 => (copy(arc_ax), copy(bus_ax))),
        ones(Int, 3);
        network_data = nothing,
        linear_solver = "KLU",
        tol = 0.0,
        verify_factorization = verify,
    )
    @test_throws "arc susceptances" build(true)
    err = try
        build(false)
        nothing
    catch e
        e
    end
    @test !occursin("arc susceptances", sprint(showerror, err))
end

# Two chains of `n` buses with random susceptances. Bus 1 is the reference of the first
# chain, so the second has none and ABA has rank one below its size.
function _island_without_reference(rng, n)
    f = Int[]
    t = Int[]
    b = Float64[]
    for s in 0:1
        o = s * n
        for i in 2:n
            push!(f, o + rand(rng, max(1, i - 5):(i - 1)))
            push!(t, o + i)
            push!(b, 1 + rand(rng))
        end
        for _ in 1:(n ÷ 2)
            i, j = rand(rng, 1:n, 2)
            i == j && continue
            push!(f, o + i)
            push!(t, o + j)
            push!(b, 1 + rand(rng))
        end
    end
    m = length(f)
    A = SparseArrays.sparse([1:m; 1:m], [f; t], [ones(m); -ones(m)], m, 2n)
    L = A' * LinearAlgebra.Diagonal(b) * A
    return SparseArrays.SparseMatrixCSC{Float64, Int}(L[2:end, 2:end])
end

@testset "_create_factorization: KLU holds a static order" begin
    core = _five_bus_core()
    ABA = PMC.calculate_ABA_matrix(core.A, core.BA, Set([1]))
    K = PMC._create_factorization(PMC.KLUSolver(), ABA)
    @test K.numeric == C_NULL
    @test PMC.supports_half_solves(K)
    plain = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.factor!(plain, ABA)
    rhs = collect(1.0:size(ABA, 1))
    @test PMC.solve!(K, copy(rhs)) ≈ PMC.solve!(plain, copy(rhs)) rtol = 1e-12

    # A singular matrix has no order, and `factor!` reports it as it did before.
    singular = SparseArrays.sparse([1.0 -1.0; -1.0 1.0])
    expected = LinearAlgebra.SingularException(2)
    @test_throws expected PMC.factor!(
        PMC.LinearSolverCache(PMC.KLUSolver(), singular), singular)
    @test_throws expected PMC._create_factorization(PMC.KLUSolver(), singular)
    @test_throws "singular (column $(expected.info))" PMC._create_verified_factorization(
        PMC.KLUSolver(), singular,
    )

    # A rounding-singular matrix has an order and no zero pivot: only the check solve rejects it.
    ABA = _island_without_reference(Random.MersenneTwister(5), 6)
    @test LinearAlgebra.rank(Matrix(ABA)) < size(ABA, 1)
    held = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.remember_order!(held, ABA)
    PMC.factor!(held, ABA)
    @test PMC.is_factored(held)
    @test_throws LinearAlgebra.SingularException(0) PMC._create_factorization(
        PMC.KLUSolver(), ABA)
    msg = try
        PMC._create_verified_factorization(PMC.KLUSolver(), ABA)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("is singular. A susceptance", msg)

    # A worker core holds the same order and gives the same rows bit for bit.
    worker = PMC.worker_core(core, nothing)
    for e in 1:size(core.BA, 2)
        @test PMC.ptdf_row(worker, e) == PMC.ptdf_row(core, e)
    end
end

@testset "remember_order_and_factor!: the result of remember_order! and factor!" begin
    core = _five_bus_core()
    ABA = PMC.calculate_ABA_matrix(core.A, core.BA, Set([1]))
    rhs = collect(1.0:size(ABA, 1))
    both = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.KLUWrapper.remember_order_and_factor!(both, ABA)
    two = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.remember_order!(two, ABA)
    @test !PMC.is_factored(two)
    @test PMC.factor!(two, ABA) == PMC.Pivoting.REUSED
    @test PMC.is_factored(both)
    @test PMC.solve!(both, copy(rhs)) == PMC.solve!(two, copy(rhs))

    # New values still run the factorization on the held order.
    scaled = copy(ABA)
    SparseArrays.nonzeros(scaled) .*= 1.5
    @test PMC.factor!(both, scaled) == PMC.Pivoting.REUSED
    @test PMC.solve!(both, copy(rhs)) ≈ Matrix(scaled) \ rhs rtol = 1e-12

    # A new sequence drops the factor and keeps the order.
    PMC.start_sequence!(both)
    @test !PMC.is_factored(both)
    @test PMC.factor!(both, ABA) == PMC.Pivoting.REUSED
    @test PMC.solve!(both, copy(rhs)) == PMC.solve!(two, copy(rhs))
end

# `I - z z'` with `z` orthogonal to `ones` is singular, and `ones` is in its range: a solve
# for `ones` has a small residual and a solution of normal size.
@testset "_create_factorization: a cancelled diagonal does not reject a regular matrix" begin
    # The condition number is about 2.6.
    ABA = SparseArrays.sparse([1.0e-30 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0])
    K = PMC._create_factorization(PMC.KLUSolver(), ABA)
    b = [1.0, 2.0, 3.0]
    @test ABA * PMC.solve!(K, copy(b)) ≈ b
end

@testset "_create_factorization: a singular matrix whose range holds ones" begin
    for n in (8, 50), seed in 1:20
        rng = Random.MersenneTwister(seed)
        z = randn(rng, n)
        z .-= sum(z) / n
        z ./= LinearAlgebra.norm(z)
        M = SparseArrays.SparseMatrixCSC{Float64, Int}(
            SparseArrays.sparse(LinearAlgebra.I - z * z'),
        )
        @test LinearAlgebra.norm(M * ones(n) - ones(n)) < 1e-12
        @test_throws LinearAlgebra.SingularException PMC._create_factorization(
            PMC.KLUSolver(), M,
        )
    end
end

# A grid with one tie to the reference bus. The values have no random part.
function _grounded_grid(m)
    rows, cols, values = Int[], Int[], Float64[]
    function add(i, j, b)
        append!(rows, (i, j, i, j))
        append!(cols, (i, j, j, i))
        return append!(values, (b, b, -b, -b))
    end
    for r in 1:m, c in 1:m
        i = (r - 1) * m + c
        c < m && add(i, i + 1, 1.0 + mod(7i, 11))
        r < m && add(i, i + m, 1.0 + mod(5i, 13))
    end
    A = SparseArrays.sparse(rows, cols, values, m * m, m * m)
    A[1, 1] += 10.0
    return A
end

@testset "_create_factorization: an island without a reference bus is singular" begin
    # A ring of three buses at the first indexes, with no tie to the reference bus. A solve
    # test alone accepts these values.
    for (m, b) in (
        (45, [58.45, 77.65, 1.25]),
        (100, [73.35, 41.99, 5.51]),
        (100, [70.1, 82.8, 6.13]),
    )
        island = SparseArrays.sparse(
            [b[1]+b[3] -b[1] -b[3]; -b[1] b[1]+b[2] -b[2]; -b[3] -b[2] b[2]+b[3]],
        )
        A = SparseArrays.blockdiag(island, _grounded_grid(m))
        @test_throws LinearAlgebra.SingularException PMC._create_factorization(
            PMC.KLUSolver(), A)
    end
end
