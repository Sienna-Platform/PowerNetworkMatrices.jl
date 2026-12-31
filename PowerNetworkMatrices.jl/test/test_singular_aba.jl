import LinearAlgebra

# Lines with x = 0 and r > 0 have no susceptance, so the susceptance graph of c_sys14 splits
# and its ABA matrix is singular. Every KLU consumer of the ABA matrix must throw.
function _sys14_with_cut_susceptance_graph()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for name in ("Line1", "Line2", "Line11")
        line = PSY.get_component(PSY.Line, sys, name)
        PSY.set_x!(line, 0.0 * PSY.u"SU")
        PSY.set_r!(line, 0.05 * PSY.u"SU")
    end
    return sys
end

@testset "Singular ABA matrix: KLU consumers throw" begin
    sys = _sys14_with_cut_susceptance_graph()
    ybus = PNM.Ybus(sys)
    ABA = PNM.ABA_Matrix(ybus).data
    @test LinearAlgebra.rank(Matrix(ABA)) < size(ABA, 1)
    @test_throws "singular" PNM.ABA_Matrix(sys; factorize = true, linear_solver = "KLU")
    @test_throws "singular" PNM.VirtualPTDF(sys; linear_solver = "KLU")
    @test_throws "singular" PNM.VirtualLODF(sys; linear_solver = "KLU")
    @test_throws "singular" PNM.VirtualMODF(sys; linear_solver = "KLU")
    @test_throws "singular" PNM.PTDF(sys; linear_solver = "KLU")
end

# A tree of 5000 buses where 1000 arcs have b = 1e6 and the others about 1.5 gives a valid ABA
# with a condition number near 1e13. The forward error of a solve on the held order is above
# 1e-6, so a limit of 1e-6 on that error rejects it.
function _ill_conditioned_tree_aba()
    rng = Random.MersenneTwister(2)
    n = 5000
    from = Int[]
    to = Int[]
    b = Float64[]
    for i in 2:n
        push!(from, rand(rng, max(1, i - 5):(i - 1)))
        push!(to, i)
        push!(b, 1 + rand(rng))
    end
    m = length(from)
    for e in Random.randperm(rng, m)[1:1000]
        b[e] = 1e6
    end
    A = PMC.SparseArrays.sparse([1:m; 1:m], [from; to], [ones(m); -ones(m)], m, n)
    ABA = (A' * LinearAlgebra.Diagonal(b) * A)[2:end, 2:end]
    return PMC.SparseArrays.SparseMatrixCSC{Float64, Int}(ABA)
end

@testset "Valid ill-conditioned ABA matrix: KLU accepts" begin
    ABA = _ill_conditioned_tree_aba()
    n = size(ABA, 1)
    v = collect((1:n) ./ n)
    held = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.remember_order!(held, ABA)
    PMC.factor!(held, ABA)
    x = ABA * v
    PMC.solve!(held, x)
    @test LinearAlgebra.norm(x - v) / LinearAlgebra.norm(v) > 1e-6
    K = PMC._create_factorization(PMC.KLUSolver(), ABA)
    y = ABA * v
    PMC.solve!(K, y)
    @test LinearAlgebra.norm(y - v) / LinearAlgebra.norm(v) < 1e-3
end
