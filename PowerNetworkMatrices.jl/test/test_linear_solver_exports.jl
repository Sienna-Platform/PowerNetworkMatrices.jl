# The complete list of the exported linear solver names. A change of this list is a change of
# the public interface.
const EXPORTED_SOLVER_NAMES = [
    :LinearSolverCache,
    :LinearSolverType,
    :linear_solver_backend,
    :factor!,
    :remember_order!,
    :amd_order,
    :start_sequence!,
    :worker_cache,
    :Pivoting,
    :tsolve!,
    :condest!,
    :solve_w_refinement,
    :HalfSolves,
    :HalfAccumulator,
    :supports_half_solves,
    :half_solve_blocks,
    :half_solve_order,
    :left_solve!,
    :right_solve!,
    :reload!,
]

# A name is a solver name when the solver files of PowerMatricesCore define it.
const SOLVER_FILES = [
    "linear_solver_cache.jl", "linalg_settings.jl", "half_solves.jl",
    "iterative_refinement.jl", "pardiso_cache.jl", "qr_cache.jl", "solver_dispatch.jl",
    "KLUWrapper", "AccelerateWrapper",
]

@testset "exported linear solver names" begin
    exported = names(PowerNetworkMatrices)
    @test issubset(EXPORTED_SOLVER_NAMES, exported)
    # Another package exports its own `solve!`.
    @test !(:solve! in exported)
    @test !(:is_factored in exported)
    @test isdefined(PowerNetworkMatrices, :solve!)
    @test isdefined(PowerNetworkMatrices, :is_factored)

    core_src = dirname(Base.find_package("PowerMatricesCore"))
    function in_solver_file(name)
        return any(methods(getfield(PowerNetworkMatrices, name))) do m
            # The first part of the path inside `src`.
            part = first(splitpath(relpath(String(m.file), core_src)))
            return part in SOLVER_FILES
        end
    end
    others = setdiff(exported, EXPORTED_SOLVER_NAMES, [:PowerNetworkMatrices])
    @test isempty(filter(in_solver_file, others))
end
