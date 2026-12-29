module MKLPardisoExt

import PowerMatricesCore as PMC
using Pardiso
import SparseArrays
import SparseArrays: SparseMatrixCSC, getcolptr, rowvals, nonzeros
import LinearAlgebra

PMC._mkl_is_available() = Pardiso.mkl_is_available()

"""
Function for internal use only.

Computes the PTDF matrix by means of the MKL Pardiso for dense matrices.

# Arguments
- `A::SparseArrays.SparseMatrixCSC{Int8, Int}`:
        Incidence Matrix
- `BA::SparseArrays.SparseMatrixCSC{Float64, Int}`:
        BA matrix
- `ref_bus_positions::Set{Int}`:
        vector containing the indexes of the reference slack buses.
- `dist_slack::Vector{Float64}`:
        vector containing the weights for the distributed slacks.
"""
function PMC._calculate_PTDF_matrix_MKLPardiso(
    A::SparseArrays.SparseMatrixCSC{Int8, Int},
    BA::SparseArrays.SparseMatrixCSC{Float64, Int},
    ref_bus_positions::Set{Int},
    dist_slack::Vector{Float64})
    linecount = size(BA, 2)
    buscount = size(BA, 1)

    ABA = PMC.calculate_ABA_matrix(A, BA, ref_bus_positions)
    @assert LinearAlgebra.issymmetric(ABA)
    ps = Pardiso.MKLPardisoSolver()
    Pardiso.set_matrixtype!(ps, Pardiso.REAL_SYM)
    Pardiso.pardisoinit(ps)
    # Pardiso.set_msglvl!(ps, Pardiso.MESSAGE_LEVEL_ON)
    defaults = Pardiso.get_iparms(ps)
    Pardiso.set_iparm!(ps, 1, 1)
    for (ix, v) in enumerate(defaults[2:end])
        Pardiso.set_iparm!(ps, ix + 1, v)
    end
    Pardiso.set_iparm!(ps, 2, 2)
    Pardiso.set_iparm!(ps, 59, 2)
    Pardiso.set_iparm!(ps, 6, 1)
    Pardiso.set_iparm!(ps, 12, 1)
    Pardiso.set_iparm!(ps, 11, 0)
    Pardiso.set_iparm!(ps, 13, 0)
    Pardiso.set_iparm!(ps, 32, 1)

    # initialize matrices for evaluation
    valid_ix = setdiff(1:buscount, ref_bus_positions)
    PTDFm_t = zeros(buscount, linecount)

    full_BA = Matrix(BA[valid_ix, :])
    if !isempty(dist_slack) && length(ref_bus_positions) != 1
        error(
            "Distributed slack is not supported for systems with multiple reference buses.",
        )
    elseif isempty(dist_slack) && length(ref_bus_positions) != buscount
        Pardiso.pardiso(ps, PTDFm_t[valid_ix, :], ABA, full_BA)
        PTDFm_t[valid_ix, :] = full_BA
        Pardiso.set_phase!(ps, Pardiso.RELEASE_ALL)
        Pardiso.pardiso(ps)
        return PTDFm_t
    elseif length(dist_slack) == buscount
        @info "Distributed bus"
        Pardiso.pardiso(ps, PTDFm_t[valid_ix, :], ABA, full_BA)
        PTDFm_t[valid_ix, :] = full_BA
        Pardiso.set_phase!(ps, Pardiso.RELEASE_ALL)
        Pardiso.pardiso(ps)
        slack_array = dist_slack / sum(dist_slack)
        slack_array = reshape(slack_array, 1, buscount)
        return PTDFm_t - ones(buscount, 1) * (slack_array * PTDFm_t)
    else
        error("Distributed bus specification doesn't match the number of buses.")
    end
    return
end

_pardiso_matrix_type(::Type{Float64}) = Pardiso.REAL_NONSYM
_pardiso_matrix_type(::Type{ComplexF64}) = Pardiso.COMPLEX_NONSYM

function PMC._make_pardiso_cache(
    A::SparseMatrixCSC{T},
) where {T <: Union{Float64, ComplexF64}}
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square; got $(size(A))"))
    return _new_cache(T, n, Vector{Int32}(getcolptr(A)), Vector{Int32}(rowvals(A)))
end

function PMC.worker_cache(F::PMC.PardisoLinSolveCache{T}) where {T}
    return _new_cache(T, size(F.A, 1), getcolptr(F.A), rowvals(F.A))
end

function _new_cache(
    ::Type{T}, n::Int, colptr::Vector{Int32}, rowval::Vector{Int32},
) where {T}
    if !Pardiso.mkl_is_available()
        error(
            "MKLPardiso backend selected but MKL is not available on this platform. " *
            "MKL Pardiso requires x86_64 Linux or Windows; it is unavailable on Apple " *
            "Silicon.",
        )
    end
    ps = Pardiso.MKLPardisoSolver()
    # The order is necessary: matrix type, then init (it sets the defaults for that type),
    # then the iparm changes, then the transpose flag.
    Pardiso.set_matrixtype!(ps, _pardiso_matrix_type(T))
    Pardiso.pardisoinit(ps)
    Pardiso.set_iparm!(ps, 8, 2)
    # Pardiso reads CSR and Julia stores CSC. For MKL, `fix_iparm!(ps, :N)` sets
    # iparm[12] = 2, a plain transpose (not conjugate), so Pardiso solves A·x = b for
    # real and complex A.
    Pardiso.fix_iparm!(ps, :N)
    matrix = SparseMatrixCSC(n, n, colptr, rowval, zeros(T, length(rowval)))
    return PMC.PardisoLinSolveCache{T}(
        ps, matrix, false, false, T[], Matrix{T}(undef, 0, 0), zeros(Bool, n),
        Threads.Atomic{UInt}(0),
    )
end

# The Pardiso.jl solver object frees the MKL handle in its own finalizer.

function PMC._drop_factor!(cache::PMC.PardisoLinSolveCache)
    cache.is_factored = false
    return nothing
end

function PMC._drop_analysis!(cache::PMC.PardisoLinSolveCache)
    cache.is_factored = false
    cache.analyzed || return nothing
    cache.analyzed = false
    Pardiso.set_phase!(cache.ps, Pardiso.RELEASE_ALL)
    Pardiso.pardiso(cache.ps)
    return nothing
end

function PMC._numeric_factor!(
    cache::PMC.PardisoLinSolveCache{T},
    A::SparseMatrixCSC{T},
) where {T}
    copyto!(nonzeros(cache.A), nonzeros(A))
    if !cache.analyzed
        Pardiso.set_phase!(cache.ps, Pardiso.ANALYSIS)
        Pardiso.pardiso(cache.ps, cache.A, T[])
        cache.analyzed = true
    end
    Pardiso.set_phase!(cache.ps, Pardiso.NUM_FACT)
    try
        Pardiso.pardiso(cache.ps, cache.A, T[])
    catch e
        PMC._drop_analysis!(cache)
        # Zero pivot.
        e isa Pardiso.PardisoPosDefException || rethrow()
        throw(LinearAlgebra.SingularException(0))
    end
    cache.is_factored = true
    return nothing
end

# Old names. They stay until their callers use `factor!`.

function PMC.symbolic_factor!(cache::PMC.PardisoLinSolveCache, A::SparseMatrixCSC)
    PMC._check_matrix(cache, A, "symbolic_factor!")
    return PMC.start_sequence!(cache)
end

function PMC.numeric_refactor!(cache::PMC.PardisoLinSolveCache, A::SparseMatrixCSC)
    PMC.factor!(cache, A)
    return cache
end

PMC.full_factor!(cache::PMC.PardisoLinSolveCache, A::SparseMatrixCSC) =
    PMC.numeric_refactor!(cache, A)

# Pardiso solves out of place. The scratch buffers only avoid an allocation of the
# output. Pardiso.jl converts the index arrays on each call.
function PMC.solve!(cache::PMC.PardisoLinSolveCache{T}, b::StridedVector{T}) where {T}
    return PMC._in_library(cache) do
        cache.is_factored || error("PardisoLinSolveCache: call factor! before solve!.")
        Pardiso.set_phase!(cache.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
        if length(cache.scratch) != length(b)
            resize!(cache.scratch, length(b))
        end
        Pardiso.pardiso(cache.ps, cache.scratch, cache.A, b)
        copyto!(b, cache.scratch)
        return b
    end
end

function PMC.solve!(cache::PMC.PardisoLinSolveCache{T}, B::StridedMatrix{T}) where {T}
    return PMC._in_library(cache) do
        cache.is_factored || error("PardisoLinSolveCache: call factor! before solve!.")
        Pardiso.set_phase!(cache.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
        if size(cache.scratch_mat) != size(B)
            cache.scratch_mat = Matrix{T}(undef, size(B))
        end
        Pardiso.pardiso(cache.ps, cache.scratch_mat, cache.A, B)
        copyto!(B, cache.scratch_mat)
        return B
    end
end

# `SOLVE_ITERATIVE_REFINE` refines in the solve phase, so `A`, `tol` and `max_iters` are unused.
function PMC.solve_w_refinement(
    cache::PMC.PardisoLinSolveCache{T},
    ::SparseMatrixCSC{T},
    b::StridedVecOrMat{T};
    tol::Real = 0.0,
    max_iters::Int = 0,
) where {T}
    x = copy(b)
    PMC.solve!(cache, x)
    return x
end

end # module
