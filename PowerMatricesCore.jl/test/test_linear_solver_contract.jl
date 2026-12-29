include(joinpath(@__DIR__, "contract_tests.jl"))

# A backend without a static order on the dense LU of Julia. It runs the common code of the
# Accelerate and Pardiso caches on a computer that has neither library.
struct DenseDoubleSolver <: PMC.LinearSolverType end

mutable struct DenseDoubleCache{T} <: PMC.PivotingCache{T}
    const pattern::SparseArrays.SparseMatrixCSC{T, Int}
    factors::LinearAlgebra.LU{T, Matrix{T}, Vector{Int}}
    factored::Bool
    const column_seen::Vector{Bool}
    const probe_v::Vector{T}
    const probe_x::Vector{T}
    const owner::Threads.Atomic{UInt}
end

const _DENSE_DOUBLE_LOCK = ReentrantLock()
# Makes the solve of the double fail as a library call can.
const _DENSE_DOUBLE_SOLVE_FAILS = Ref(false)

function PMC.LinearSolverCache(
    ::DenseDoubleSolver,
    A::SparseArrays.SparseMatrixCSC{T};
    single_block::Bool = false,
) where {T}
    return DenseDoubleCache{T}(
        SparseArrays.SparseMatrixCSC{T, Int}(A),
        LinearAlgebra.lu(zeros(T, 0, 0); check = false),
        false,
        zeros(Bool, size(A, 2)),
        PMC._probe_buffers(T, size(A, 2))...,
        Threads.Atomic{UInt}(0),
    )
end

PMC._library_lock(::DenseDoubleCache) = _DENSE_DOUBLE_LOCK
PMC.is_factored(F::DenseDoubleCache) = F.factored
Base.size(F::DenseDoubleCache) = size(F.pattern)
PMC._drop_factor!(F::DenseDoubleCache) = (F.factored = false; nothing)
PMC._drop_analysis!(F::DenseDoubleCache) = PMC._drop_factor!(F)
PMC.worker_cache(F::DenseDoubleCache) =
    PMC.LinearSolverCache(DenseDoubleSolver(), F.pattern)

function PMC._check_matrix(F::DenseDoubleCache, A, op)
    size(A) == size(F.pattern) || throw(DimensionMismatch("Cannot $op: size."))
    (
        SparseArrays.getcolptr(A) == SparseArrays.getcolptr(F.pattern) &&
        SparseArrays.rowvals(A) == SparseArrays.rowvals(F.pattern)
    ) || throw(ArgumentError("Cannot $op: pattern."))
    return nothing
end

# Without a check, so that the probe solve finds a singular matrix.
function PMC._numeric_factor!(F::DenseDoubleCache, A)
    F.factors = LinearAlgebra.lu(Matrix(A); check = false)
    F.factored = true
    return nothing
end

function PMC.solve!(F::DenseDoubleCache, B)
    return PMC._in_library(F) do
        F.factored || error("DenseDoubleCache: not factored.")
        _DENSE_DOUBLE_SOLVE_FAILS[] && throw(ArgumentError("library failure"))
        return LinearAlgebra.ldiv!(F.factors, B)
    end
end

_ct_backends() = Any[PMC.KLUSolver(), DenseDoubleSolver()]
function _ct_add_if!(backends, available::Bool, backend)
    if available
        push!(backends, backend)
    end
    return backends
end

const _CT_BACKENDS = let backends = _ct_backends()
    accelerate = PMC.AppleAccelerateLUSolver()
    pardiso = PMC.MKLPardisoSolver()
    _ct_add_if!(backends, PMC.is_available(accelerate), accelerate)
    _ct_add_if!(backends, PMC.is_available(pardiso), pardiso)
end

@testset "a probe solve that throws leaves no factor" begin
    A = SparseArrays.sparse([2.0 1.0; 1.0 2.0])
    F = PMC.LinearSolverCache(DenseDoubleSolver(), A)
    _DENSE_DOUBLE_SOLVE_FAILS[] = true
    try
        @test_throws ArgumentError PMC.factor!(F, A)
    finally
        _DENSE_DOUBLE_SOLVE_FAILS[] = false
    end
    @test !PMC.is_factored(F)
end

@testset "contract: $(nameof(typeof(backend))) $Tv $Ti" for backend in _CT_BACKENDS,
    Tv in (Float64, ComplexF64),
    Ti in (Int32, Int64)

    contract_tests(backend, Tv, Ti)
end
