"The element type of the stored Ybus entries and of the Ybus deltas of an `ArcModification`."
const YBUS_ELTYPE = ComplexF32

const MODF_ISLANDING_TOLERANCE = 1e-10
# At or above this bus count a default `AutoTolerance` sparsifies the on-demand
# (virtual) matrices; below it, AutoTolerance is a no-op so small systems are
# returned exactly. Sparsification only pays off — and is only wanted — at scale.
const AUTO_TOLERANCE_BUS_LIMIT = 2000

# Right-hand sides that one `left_solve!` or `right_solve!` pass of `HalfSolves` solves.
const HALF_SOLVE_WIDTH = 16

# Fewest columns that `selected_tsolve!` solves in one pass over `L`.
const SELECTED_BLOCK_MIN = 4

# Columns of BA that `_get_PTDF_A_diag` solves in one dense block without half solves.
const PTDF_A_DIAG_BLOCK_WIDTH = 32

"""
Supertype of the linear solver backends. [`linear_solver_backend`](@ref) returns one.
Each backend is a singleton type, so that dispatch resolves it at compile time.
"""
abstract type LinearSolverType end
struct KLUSolver <: LinearSolverType end
struct DenseSolver <: LinearSolverType end
struct MKLPardisoSolver <: LinearSolverType end
struct AppleAccelerateLUSolver <: LinearSolverType end
struct SparseQRSolver <: LinearSolverType end

# The solvers of the network matrices. `SparseQRSolver` is not one of them: it gives a
# least-squares solution for a singular matrix, and a network matrix needs the error.
const SUPPORTED_LINEAR_SOLVERS =
    ("KLU", "MKLPardiso", "AppleAccelerateLU", "Dense")

@inline function resolve_linear_solver(s::String)
    s == "KLU" && return KLUSolver()
    s == "Dense" && return DenseSolver()
    s == "MKLPardiso" && return MKLPardisoSolver()
    s == "AppleAccelerateLU" && return AppleAccelerateLUSolver()
    s == "AppleAccelerate" && return AppleAccelerateLUSolver()
    error("Unsupported linear solver: $s. Supported: $SUPPORTED_LINEAR_SOLVERS")
end
