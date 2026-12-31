import SparseArrays
import LinearAlgebra
import Random

function _sso_caches(A)
    caches = Any[klu_factored(A)]
    if PMC._has_apple_accelerate_backend()
        push!(caches, aa_factored(A))
    end
    return caches
end

# Columns of `empty` have no entry.
function _sso_rhs(rng, n, m, empty)
    B = SparseArrays.sprand(rng, n, m, 0.05)
    for j in 1:m
        if j in empty
            B[:, j] .= 0.0
        elseif iszero(SparseArrays.nnz(B[:, j]))
            B[1, j] = 1.0
        end
    end
    return SparseArrays.dropzeros!(B)
end

@testset "solve_sparse!: every column of out is written (empty columns: $label)" for (
    label,
    empty,
) in (
    ("none", Int[]),
    ("first", [1]),
    ("last", [30]),
    ("adjacent", [4, 5, 6]),
    ("block edges", [8, 9, 16, 17]),
    ("all", collect(1:30)),
)
    n, m = 60, 30
    rng = Random.MersenneTwister(21)
    A = SparseArrays.sprand(rng, n, n, 0.05) + 10.0 * LinearAlgebra.I
    B = _sso_rhs(rng, n, m, Set(empty))
    ref = Matrix(A) \ Matrix(B)
    for cache in _sso_caches(A), block in (64, 8)
        out = fill(NaN, n, m)
        @test PMC.solve_sparse!(cache, B, out; block = block) === out
        @test out ≈ ref atol = 1e-12 rtol = 0
        for j in empty
            @test all(iszero, out[:, j])
        end

        buf = fill(NaN, n + 4, m + 2)
        outview = view(buf, 3:(n + 2), 2:(m + 1))
        PMC.solve_sparse!(cache, B, outview; block = block)
        @test outview ≈ ref atol = 1e-12 rtol = 0
        @test all(isnan, buf[1:2, :]) && all(isnan, buf[(n + 3):end, :])
        @test all(isnan, buf[:, 1]) && all(isnan, buf[:, end])
    end
end

# A matrix whose column axis starts at 0.
struct _ZeroColumns <: AbstractMatrix{Float64}
    parent::Matrix{Float64}
end
Base.size(A::_ZeroColumns) = size(A.parent)
Base.axes(A::_ZeroColumns) = (axes(A.parent, 1), Base.IdentityUnitRange(0:(size(A, 2) - 1)))

@testset "solve_sparse!: scratch size and axes of out" begin
    n = 60
    rng = Random.MersenneTwister(21)
    A = SparseArrays.sprand(rng, n, n, 0.05) + 10.0 * LinearAlgebra.I
    B = _sso_rhs(rng, n, 1, Set{Int}())
    for cache in _sso_caches(A)
        PMC.solve_sparse!(cache, B, zeros(n, 1))
        @test size(cache.scratch, 2) == 1
        @test_throws ArgumentError PMC.solve_sparse!(
            cache, B, _ZeroColumns(zeros(n, 1)))
    end
end
