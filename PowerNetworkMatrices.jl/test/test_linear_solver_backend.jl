@testset "linear_solver_backend through the public names" begin
    backend = linear_solver_backend("KLU")
    @test backend === PNM.KLUSolver()
    @test backend isa LinearSolverType
    @test_throws "Unsupported linear solver" linear_solver_backend("nope")
end
