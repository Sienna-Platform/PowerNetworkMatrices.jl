include(joinpath(@__DIR__, "contract_tests.jl"))

# Only KLU has the `LinearSolverCache` interface at present.
@testset "contract: KLU $Tv $Ti" for Tv in (Float64, ComplexF64), Ti in (Int32, Int64)
    contract_tests(PMC.KLUSolver(), Tv, Ti)
end
