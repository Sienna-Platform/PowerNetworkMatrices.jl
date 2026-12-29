import SparseArrays
import LinearAlgebra
import LinearAlgebra: dot, axpy!
import Random

const _HS_N = 120

# Rows with very different scales, and large entries off the diagonal, so that the
# factorization pivots and scales.
function _hs_matrix(rng, n)
    A = SparseArrays.sprand(rng, n, n, 0.03) + 4.0 * LinearAlgebra.I
    P = Random.randperm(rng, n)
    D = LinearAlgebra.Diagonal(10.0 .^ rand(rng, -4:4, n))
    return SparseArrays.sparse(D * A[P, :])
end

# Diagonally dominant, for the lean factor.
_hs_dominant(rng, n) = SparseArrays.sprand(rng, n, n, 0.03) + 10.0 * LinearAlgebra.I

# Columns with no entry, one entry, a few entries and all entries.
function _hs_rhs(rng, n, m)
    B = SparseArrays.sprand(rng, n, m, 0.05)
    B[:, 1] .= 0.0
    B[:, 2] .= 0.0
    B[3, 2] = 2.0
    B[:, 3] .= randn(rng, n)
    SparseArrays.dropzeros!(B)
    return B
end

function _hs_plain(A)
    c = PMC.make_linear_solver_cache(PMC.KLUSolver(), A; single_block = true)
    return PMC.full_factor!(c, A)
end

function _hs_lean(A)
    c = PMC.make_linear_solver_cache(PMC.KLUSolver(), A; single_block = true)
    PMC.symbolic_factor!(c, A)
    PMC.KLUWrapper.set_lean_plan!(c, PMC.KLUWrapper.build_lean_plan(A))
    PMC.numeric_refactor!(c, A)
    @assert PMC.KLUWrapper.lean_active(c)
    return c
end

# All pairs `cᵢᵀ A⁻¹ bⱼ` by blocks, and the diagonal against a weighted sum of all `bⱼ`.
function _hs_pairs(h, C, B)
    m = size(C, 2)
    G = zeros(m, size(B, 2))
    for ci in PMC.half_solve_blocks(m), cj in PMC.half_solve_blocks(size(B, 2))
        l = PMC.left_solve!(h, C, ci)
        r = PMC.right_solve!(h, B, cj)
        for i in ci, j in cj
            G[i, j] = dot(l, i, r, j)
        end
    end
    return G
end

function _hs_accumulated(h, C, B, α)
    s = PMC.HalfAccumulator(h)
    for cols in PMC.half_solve_blocks(size(B, 2))
        r = PMC.right_solve!(h, B, cols)
        for j in cols
            axpy!(α[j], r, j, s)
        end
    end
    out = zeros(size(C, 2))
    for cols in PMC.half_solve_blocks(size(C, 2))
        l = PMC.left_solve!(h, C, cols)
        for i in cols
            out[i] = dot(l, i, s)
        end
    end
    return out
end

# The scale of the terms of each pair, so that the tolerance holds for badly scaled rows.
_hs_close(X, A, C, B) =
    all(
        abs.(X .- Matrix(C)' * (Matrix(A) \ Matrix(B))) .<=
        1e-8 .* (1 .+ abs.(Matrix(C))' * abs.(inv(Matrix(A))) * abs.(Matrix(B))),
    )

function _hs_warm(h, C, B, s, c, A)
    PMC.numeric_refactor!(c, A)
    PMC.reload!(h)
    empty!(s)
    l = PMC.left_solve!(h, C, 1:5)
    r = PMC.right_solve!(h, B, 1:5)
    axpy!(2.0, r, 2, s)
    return dot(l, 3, r, 3) + dot(l, 4, s)
end

_hs_alloc(h, C, B, s, c, A) = @allocated _hs_warm(h, C, B, s, c, A)

@testset "HalfSolves against the dense inverse ($kind, $Ti)" for (kind, build, matrix) in (
        ("plain KLU", _hs_plain, _hs_matrix),
        ("lean", _hs_lean, _hs_dominant),
    ),
    Ti in (Int32, Int64)

    rng = Random.MersenneTwister(5)
    A = SparseArrays.SparseMatrixCSC{Float64, Ti}(matrix(rng, _HS_N))
    C = _hs_rhs(rng, _HS_N, 37)
    B = _hs_rhs(rng, _HS_N, 21)
    c = build(A)
    @test PMC.supports_half_solves(c)
    h = PMC.HalfSolves(c)
    if kind == "plain KLU"
        @test h.f.p != 1:_HS_N
        @test h.f.q != 1:_HS_N
        @test !all(isone, h.f.Rs)
    end
    @test _hs_close(_hs_pairs(h, C, B), A, C, B)
    α = randn(rng, size(B, 2))
    @test _hs_close(_hs_accumulated(h, C, B, α), A, C, reshape(B * α, :, 1))
    order = PMC.half_solve_order(h, B)
    @test isperm(order)
    @test _hs_close(_hs_pairs(h, C, B[:, order]), A, C, B[:, order])

    s = PMC.HalfAccumulator(h)
    _hs_warm(h, C, B, s, c, A)
    _hs_alloc(h, C, B, s, c, A)
    @test iszero(_hs_alloc(h, C, B, s, c, A))
end

@testset "HalfSolves: a changed factorization is an error ($kind)" for (kind, build) in (
    ("plain KLU", _hs_plain),
    ("lean", _hs_lean),
)
    rng = Random.MersenneTwister(6)
    A = _hs_dominant(rng, _HS_N)
    B = _hs_rhs(rng, _HS_N, 4)
    c = build(A)
    h = PMC.HalfSolves(c)
    l = PMC.left_solve!(h, B, 1:4)
    r = PMC.right_solve!(h, B, 1:4)
    s = PMC.HalfAccumulator(h)

    A2 = copy(A)
    SparseArrays.nonzeros(A2) .*= 1 .+ 0.1 .* rand(rng, SparseArrays.nnz(A2))
    PMC.numeric_refactor!(c, A2)
    @test_throws ArgumentError dot(l, 3, r, 3)
    @test_throws ArgumentError dot(l, 3, s)
    @test_throws ArgumentError axpy!(1.0, r, 3, s)
    @test_throws ArgumentError PMC.left_solve!(h, B, 1:4)
    @test_throws ArgumentError PMC.right_solve!(h, B, 1:4)
    @test_throws ArgumentError empty!(s)
    @test_throws ArgumentError PMC.half_solve_order(h, B)

    PMC.reload!(h)
    # The blocks and the sum from before the change stay invalid.
    @test_throws ArgumentError dot(l, 3, r, 3)
    l = PMC.left_solve!(h, B, 1:4)
    r = PMC.right_solve!(h, B, 1:4)
    @test_throws ArgumentError dot(l, 3, s)
    @test dot(l, 3, r, 3) ≈ B[:, 3]' * (Matrix(A2) \ Vector(B[:, 3]))

    PMC.KLUWrapper.drop_numeric!(c)
    @test_throws ArgumentError dot(l, 3, r, 3)
    @test_throws ArgumentError PMC.reload!(h)
    @test_throws ArgumentError PMC.HalfSolves(c)
end

@testset "HalfSolves: argument errors and several blocks" begin
    rng = Random.MersenneTwister(7)
    A = _hs_dominant(rng, _HS_N)
    B = _hs_rhs(rng, _HS_N, 40)
    h = PMC.HalfSolves(_hs_plain(A))
    l = PMC.left_solve!(h, B, 1:4)
    r = PMC.right_solve!(h, B, 5:8)
    @test_throws ArgumentError dot(l, 5, r, 5)
    @test_throws ArgumentError dot(l, 1, r, 4)
    @test_throws ArgumentError PMC.left_solve!(h, B, 1:17)
    @test_throws BoundsError PMC.left_solve!(h, B, 39:41)
    @test_throws DimensionMismatch PMC.left_solve!(h, B[1:10, :], 1:4)
    other = PMC.HalfSolves(_hs_plain(A))
    @test_throws ArgumentError dot(l, 1, PMC.right_solve!(other, B, 5:8), 5)

    # Upper triangular, so KLU splits it into blocks of one.
    T = SparseArrays.sparse(LinearAlgebra.triu(Matrix(A)))
    split = PMC.klu_factorize(T)
    @test !PMC.supports_half_solves(split)
    @test_throws "single_block" PMC.HalfSolves(split)
    one_block = _hs_plain(T)
    @test PMC.supports_half_solves(one_block)
    @test _hs_close(_hs_pairs(PMC.HalfSolves(one_block), B, B), T, B, B)

    @test !PMC.supports_half_solves(PMC.KLULinSolveCache(A))
    complex = PMC.klu_factorize(SparseArrays.SparseMatrixCSC{ComplexF64, Int}(A))
    @test !PMC.supports_half_solves(complex)
    @test_throws ArgumentError PMC.HalfSolves(complex)
    @test_throws ErrorException deepcopy(h)
end

@testset "HalfSolves: two tasks with two workspaces on one factorization" begin
    rng = Random.MersenneTwister(8)
    A = _hs_matrix(rng, _HS_N)
    c = _hs_plain(A)
    Bs = [_hs_rhs(rng, _HS_N, 40) for _ in 1:2]
    hs = [PMC.HalfSolves(c) for _ in 1:2]
    tasks = map(1:2) do t
        Threads.@spawn [_hs_pairs(hs[t], Bs[t], Bs[t]) for _ in 1:20]
    end
    for t in 1:2
        results = fetch(tasks[t])
        @test _hs_close(results[1], A, Bs[t], Bs[t])
        @test all(==(results[1]), results)
    end
end
