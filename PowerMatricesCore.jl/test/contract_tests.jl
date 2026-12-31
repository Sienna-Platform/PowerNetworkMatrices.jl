# The contract of `LinearSolverCache`, for one backend and one element and index type.
# `test_linear_solver_contract.jl` runs it for each backend that it can.

import LinearAlgebra
import LinearAlgebra: norm
import Random
import SparseArrays
import SparseArrays: SparseMatrixCSC, nonzeros

# What a backend keeps between two calls of `factor!`, and which operations it has.
_ct_reuses_pivots(::PMC.LinearSolverType) = false
_ct_reuses_pivots(::PMC.KLUSolver) = true
_ct_has_static_order(::PMC.KLUSolver, ::Type{Float64}) = true
_ct_has_static_order(::PMC.LinearSolverType, ::Type) = false
_ct_has_tsolve(::PMC.LinearSolverType) = false
_ct_has_tsolve(::PMC.KLUSolver) = true
_ct_has_condest(::PMC.LinearSolverType, ::Type) = false
_ct_has_condest(::PMC.KLUSolver, ::Type{Float64}) = true
# Pardiso.jl allocates in each call of the library.
_ct_solve_allocates(::PMC.LinearSolverType) = false
_ct_solve_allocates(::PMC.MKLPardisoSolver) = true

# Results of two factorizations of one matrix. The threads of Accelerate change the last bits.
_ct_same(::PMC.LinearSolverType, x, y) = x == y
_ct_same(::PMC.AppleAccelerateLUSolver, x, y) = isapprox(x, y; rtol = 1e-12)

_ct_matrix(::Type{Tv}, ::Type{Ti}, M) where {Tv, Ti} =
    SparseMatrixCSC{Tv, Ti}(SparseArrays.sparse(Tv.(M)))

# The 2 x 2 matrix `[1 1; 1 2]` with entry (1, 1) set to `v`, on the same pattern.
# Only a `Float64` KLU cache reads a native handle for this query.
_ct_half_solve_owner(F) = nothing
_ct_half_solve_owner(F::PMC.KLULinSolveCache{Float64}) =
    @test_throws ErrorException PMC.supports_half_solves(F)

function _ct_small(::Type{Tv}, ::Type{Ti}, v = 1) where {Tv, Ti}
    A = _ct_matrix(Tv, Ti, [1 1; 1 2])
    nonzeros(A)[1] = v
    return A
end

function _ct_perturbed(rng, A, scale = 0.1)
    B = copy(A)
    nonzeros(B) .*= 1 .+ scale .* (rand(rng, SparseArrays.nnz(B)) .- 0.5)
    return B
end

# Columns 1 and 2 swap their roles between `pv` and `ref`. The static order of `pv` puts an
# exact zero of `ref` on a pivot. All entries are stored, so the columns have the same pattern.
function _ct_swap_matrices(::Type{Tv}, ::Type{Ti}) where {Tv, Ti}
    pv = [0.0 10.0 1.0 -10.0; -1.0 2.0 -3.0 1.0; 0.0 -10.0 2.0 12.0; 0.0 -2.0 9.0 -1.0]
    ref = copy(pv)
    ref[:, 1] = [-1.0, 0.0, 0.0, 0.0]
    ref[:, 2] = [0.0, -1.0, 0.0, 0.0]
    dense(M) = SparseMatrixCSC{Tv, Ti}(
        SparseArrays.sparse(repeat(1:4, 4), repeat(1:4; inner = 4), Tv.(vec(M)), 4, 4),
    )
    return dense(pv), dense(ref)
end

# `conjugate` has no effect on the real path.
_ct_adjoint_solve(M, b) = adjoint(M) \ b

# `klu_condest` is an estimate of the 1-norm condition number, from below.
function _ct_check_condest(F, A, dense)
    exact = LinearAlgebra.cond(dense, 1)
    estimate = PMC.condest!(F, A)
    @test 0.3 * exact <= estimate <= 1.01 * exact
    return
end

_ct_residual(A, x, b) = norm(A * x - b) / norm(b)
_ct_rhs(A) = A * ones(eltype(A), size(A, 1))

function _ct_solve(F, b)
    return PMC.solve!(F, copy(b))
end

_ct_tsolve_alloc(F, x) = @allocated PMC.tsolve!(F, x)
_ct_factor_alloc(F, A) = @allocated PMC.factor!(F, A)
_ct_solve_alloc(F, x) = @allocated PMC.solve!(F, x)
_ct_start_alloc(F, swapped_columns) =
    @allocated PMC.start_sequence!(F; swapped_columns = swapped_columns)

# Only a backend that reuses pivots needs many random matrices.
_ct_trials(::PMC.LinearSolverType) = 20
_ct_trials(::PMC.KLUSolver) = 300

# False when the backend rejects `A` as singular.
function _ct_factors(F, A)
    try
        PMC.factor!(F, A)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    return true
end

# One sequence for each matrix, so the result of a matrix does not depend on its task.
function _ct_run(workers, matrices, swaps, b; delay_seed)
    n_task = length(workers)
    out = Vector{typeof(b)}(undef, length(matrices))
    used = Vector{PMC.Pivoting.Value}(undef, length(matrices))
    @sync for t in 1:n_task
        Threads.@spawn begin
            rng = Random.MersenneTwister(delay_seed + t)
            F = workers[t]
            for i in t:n_task:length(matrices)
                sleep(rand(rng) / 1000)
                PMC.start_sequence!(F; swapped_columns = swaps[i])
                used[i] = PMC.factor!(F, matrices[i])
                out[i] = PMC.solve!(F, copy(b))
            end
        end
    end
    return out, used
end

function contract_tests(backend, ::Type{Tv}, ::Type{Ti}) where {Tv, Ti}
    new_cache(A) = PMC.LinearSolverCache(backend, A)
    static = _ct_has_static_order(backend, Tv)
    reuses = _ct_reuses_pivots(backend)

    @testset "solve! without a factor is an error" begin
        A = _ct_small(Tv, Ti)
        F = new_cache(A)
        b = _ct_rhs(A)
        @test !PMC.is_factored(F)
        @test_throws ErrorException PMC.solve!(F, copy(b))
        @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
        @test PMC.is_factored(F)
        @test PMC.remember_order!(F, A) === F
        @test_throws ErrorException PMC.solve!(F, copy(b))
        PMC.factor!(F, A)
        @test PMC.start_sequence!(F) === F
        @test_throws ErrorException PMC.solve!(F, copy(b))
    end

    # Brief tests 1 and 2: a bad kept order, with a small pivot and with an exact zero.
    @testset "a kept order that fails is replaced (pivot $v)" for v in (1e-17, 0.0)
        A0, A1 = _ct_small(Tv, Ti), _ct_small(Tv, Ti, v)
        b = _ct_rhs(A1)
        for hold in (false, true)
            F = new_cache(A0)
            if hold
                PMC.remember_order!(F, A0)
            end
            PMC.factor!(F, A0)
            used = PMC.factor!(F, A1)
            if reuses
                @test used == PMC.Pivoting.REPLACED
            end
            @test _ct_residual(A1, _ct_solve(F, b), b) < 1e-12
        end
    end

    # The order comes from a nearly singular matrix, so the relative limit of the pivot test
    # accepts the small pivots of `bad`. The absolute limit rejects them. A backend that probes
    # each factorization can reject `near`.
    if reuses
        @testset "an order from a nearly singular matrix" begin
            near = _ct_small(Tv, Ti)
            nonzeros(near)[end] = 1 + 4 * eps(Float64)
            bad = _ct_small(Tv, Ti, 5e-9)
            b = _ct_rhs(bad)
            for hold in (false, true)
                F = new_cache(near)
                if hold
                    PMC.remember_order!(F, near)
                end
                PMC.factor!(F, near)
                @test PMC.factor!(F, bad) == PMC.Pivoting.REPLACED
                @test _ct_residual(bad, _ct_solve(F, b), b) < 1e-12
            end
        end
    end

    @testset "a singular matrix" begin
        A = _ct_small(Tv, Ti)
        S = _ct_matrix(Tv, Ti, [1 1; 1 1])
        b = _ct_rhs(A)
        for hold in (false, true)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
            end
            PMC.factor!(F, A)
            @test_throws LinearAlgebra.SingularException PMC.factor!(F, S)
            @test !PMC.is_factored(F)
            @test_throws ErrorException PMC.solve!(F, copy(b))
            # The held order is tested again. Without one there are no pivots.
            if hold && static
                @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
            else
                @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
            end
            @test _ct_residual(A, _ct_solve(F, b), b) < 1e-12
        end
        F = new_cache(S)
        @test_throws LinearAlgebra.SingularException PMC.factor!(F, S)
        @test !PMC.is_factored(F)
    end

    # Row 3 is the sum of rows 1 and 2, up to rounding: the rank is 2 and no pivot is zero.
    @testset "a matrix that is singular within rounding" begin
        M = [0.1 0.7 0.3; 0.5 0.2 0.9; 0.0 0.0 0.0]
        M[3, :] = M[1, :] + M[2, :]
        S = _ct_matrix(Tv, Ti, M)
        A = _ct_matrix(Tv, Ti, M + LinearAlgebra.I)
        b = _ct_rhs(A)
        for hold in (false, true)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
                PMC.factor!(F, A)
            end
            @test_throws LinearAlgebra.SingularException PMC.factor!(F, S)
            @test !PMC.is_factored(F)
            @test_throws ErrorException PMC.solve!(F, copy(b))
            PMC.factor!(F, A)
            @test _ct_residual(A, _ct_solve(F, b), b) < 1e-12
        end
    end

    # A regular matrix whose pivot ratio is far below `eps`. The other backends reject a wide
    # column scaling.
    if reuses
        @testset "wide column or row scaling" begin
            B = [4.0 1 0; 1 3 1; 0 1 2]
            x = [1.0, 2.0, 3.0]
            for s in ([1.0, 1.0, 1e-20], [1e-20, 1.0, 1e-20]),
                columns in (true, false), hold in (false, true)

                D = LinearAlgebra.Diagonal(s)
                if columns
                    M, solution = B * D, x ./ s
                else
                    M, solution = D * B, x
                end
                A = _ct_matrix(Tv, Ti, M)
                expected = Tv.(solution)
                F = new_cache(A)
                if hold
                    PMC.remember_order!(F, A)
                end
                PMC.factor!(F, A)
                @test PMC.solve!(F, A * expected) ≈ expected rtol = 1e-12
            end
        end
    end

    # The scales of the rows and columns hide a bad pivot from the pivot ratio. The error is
    # measured on the unknowns without these scales, and compared with the error of new pivots:
    # KLU can lose accuracy on such a matrix with new pivots too. `small` is the exponent range of
    # the entries that almost vanish.
    @testset "reused pivots are as good as new ones: n = $n, columns 1e$cols, rows 1e$rows" for (
        n, density, cols, rows, small, share,
    ) in (
        (3, 1.0, 14, 0, 16, 0.3), (4, 1.0, 6, 0, 10, 0.3), (10, 0.5, 14, 0, 16, 0.2),
        (20, 0.25, 14, 0, 14, 0.1), (20, 0.25, 0, 0, 14, 0.2), (4, 1.0, 0, 14, 16, 0.3),
        (20, 0.25, 0, 8, 12, 0.2),
    )
        rng = Random.MersenneTwister(470)
        n_bad = 0
        n_compared = [0, 0]
        for _ in 1:_ct_trials(backend)
            pattern = SparseArrays.sprand(rng, n, n, density) + LinearAlgebra.I
            random_values() = _ct_perturbed(rng, pattern, 40.0)
            good, bad = random_values(), random_values()
            for k in eachindex(nonzeros(bad))
                if rand(rng) < share
                    nonzeros(bad)[k] *= 10.0^(-small * rand(rng))
                end
            end
            LinearAlgebra.cond(Matrix(bad)) < 1e5 || continue
            D = LinearAlgebra.Diagonal(10.0 .^ (cols .* (rand(rng, n) .- 0.5)))
            R = LinearAlgebra.Diagonal(10.0 .^ (rows .* (rand(rng, n) .- 0.5)))
            A0 = SparseMatrixCSC{Tv, Ti}(R * good * D)
            A1 = SparseMatrixCSC{Tv, Ti}(R * bad * D)
            y = randn(rng, Tv, n)
            error_of(F) = norm(D * PMC.solve!(F, R * (bad * y)) - y) / norm(y)
            fresh = new_cache(A1)
            _ct_factors(fresh, A1) || continue
            limit = max(1e-6, 100 * error_of(fresh))
            for (i, hold) in enumerate((false, true))
                F = new_cache(A0)
                _ct_factors(F, A0) || continue
                if hold
                    PMC.remember_order!(F, A0)
                end
                # A backend that probes each factorization can reject a matrix near its limit.
                if _ct_factors(F, A1)
                    n_compared[i] += 1
                    # A `NaN` error is bad.
                    n_bad += !(error_of(F) <= limit)
                else
                    n_bad += reuses
                end
            end
        end
        @test iszero(n_bad)
        if reuses
            @test all(>(0), n_compared)
        end
    end

    # The size of the matrix and the place of a bad pivot do not hide it.
    if reuses
        @testset "a bad pivot in a large matrix ($place)" for place in (:first, :last)
            n = 2000
            good, bad = [4.0 1.0; 1.0 4.0], [1e-9 1.0; 1.0 4.0]
            # The scale hides the pivot: 1e-9 * 1e9 = 1.
            D = LinearAlgebra.Diagonal([1e9, 1.0])
            rest = SparseArrays.sparse(1.0 * LinearAlgebra.I, n - 2, n - 2)
            function in_large(M)
                block = SparseArrays.sparse(M * D)
                if place == :first
                    return SparseMatrixCSC{Tv, Ti}(SparseArrays.blockdiag(block, rest))
                end
                return SparseMatrixCSC{Tv, Ti}(SparseArrays.blockdiag(rest, block))
            end
            A0, A1 = in_large(good), in_large(bad)
            for hold in (false, true)
                F = new_cache(A0)
                if hold
                    PMC.remember_order!(F, A0)
                end
                PMC.factor!(F, A0)
                @test PMC.factor!(F, A0) == PMC.Pivoting.REUSED
                @test PMC.factor!(F, A1) == PMC.Pivoting.REPLACED
            end
        end
    end

    @testset "NaN and Inf are an ArgumentError" begin
        A = _ct_small(Tv, Ti)
        for v in (NaN, Inf), hold in (false, true)
            bad = _ct_small(Tv, Ti, v)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
                PMC.factor!(F, A)
            end
            @test_throws ArgumentError PMC.factor!(F, bad)
            @test !PMC.is_factored(F)
            # The current pivots stay.
            if hold && reuses
                @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
            else
                @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
            end
        end
        # This entry is in the last column to eliminate, so it reaches no pivot test.
        U = _ct_matrix(Tv, Ti, [2 1; 0 3])
        F = new_cache(U)
        PMC.remember_order!(F, U; last_columns = [1, 2])
        U[1, 2] = NaN
        @test_throws ArgumentError PMC.factor!(F, U)
        @test !PMC.is_factored(F)
    end

    @testset "after REPLACED the next factor! keeps the new pivots" begin
        A0, A1 = _ct_small(Tv, Ti), _ct_small(Tv, Ti, 0.0)
        A2 = _ct_small(Tv, Ti, 0.01)
        b = _ct_rhs(A2)
        F = new_cache(A0)
        PMC.remember_order!(F, A0)
        PMC.factor!(F, A1)
        used = PMC.factor!(F, A2)
        x = _ct_solve(F, b)
        G = new_cache(A0)
        PMC.factor!(G, A1)
        PMC.factor!(G, A2)
        @test _ct_same(backend, x, _ct_solve(G, b))
        if reuses
            @test used == PMC.Pivoting.REUSED
        end
    end

    @testset "after a SingularException in a sequence the held order is tested again" begin
        A, bad = _ct_small(Tv, Ti), _ct_small(Tv, Ti, 0.0)
        S = _ct_matrix(Tv, Ti, [1 1; 1 1])
        b = _ct_rhs(A)
        F = new_cache(A)
        PMC.remember_order!(F, A)
        PMC.factor!(F, bad)
        @test_throws LinearAlgebra.SingularException PMC.factor!(F, S)
        used = PMC.factor!(F, A)
        G = new_cache(A)
        PMC.remember_order!(G, A)
        @test used == PMC.factor!(G, A)
        @test _ct_same(backend, _ct_solve(F, b), _ct_solve(G, b))
        # `fresh = true` ignores the held order also after a SingularException.
        PMC.start_sequence!(F; fresh = true)
        @test_throws LinearAlgebra.SingularException PMC.factor!(F, S)
        @test PMC.factor!(F, A) == PMC.Pivoting.FRESH
    end

    @testset "solve_sparse! equals the dense solve of the KLU path" begin
        rng = Random.MersenneTwister(21)
        A = _block_matrix(rng, Tv, Ti, 40)
        n = size(A, 1)
        B = SparseMatrixCSC{Tv, Ti}(SparseArrays.sprand(rng, Tv, n, 70, 0.05))
        B[:, 2] .= 0
        SparseArrays.dropzeros!(B)
        G = PMC.LinearSolverCache(PMC.KLUSolver(), A)
        PMC.factor!(G, A)
        reference = PMC.solve!(G, Matrix(B))
        for hold in (false, true)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
            end
            PMC.factor!(F, A)
            out = fill(Tv(NaN), n, 70)
            @test PMC.solve_sparse!(F, B, out) === out
            @test out ≈ reference rtol = 1e-10
        end
    end

    # Brief test 5.
    @testset "start_sequence!(fresh = true) equals a new object" begin
        rng = Random.MersenneTwister(3)
        A = _block_matrix(rng, Tv, Ti, 40)
        b = randn(rng, Tv, size(A, 1))
        F = new_cache(A)
        PMC.remember_order!(F, A)
        PMC.factor!(F, A)
        PMC.start_sequence!(F; swapped_columns = ((1, 2),))
        PMC.factor!(F, _ct_perturbed(rng, A, 1.0))
        zeroed = copy(A)
        nonzeros(zeroed) .= 0
        @test_throws LinearAlgebra.SingularException PMC.factor!(F, zeroed)
        M = _ct_perturbed(rng, A)
        @test PMC.start_sequence!(F; fresh = true) === F
        @test PMC.factor!(F, M) == PMC.Pivoting.FRESH
        G = new_cache(A)
        PMC.factor!(G, M)
        @test _ct_same(backend, _ct_solve(F, b), _ct_solve(G, b))
    end

    # Brief test 6.
    @testset "last_columns" begin
        rng = Random.MersenneTwister(11)
        states = [20, 81, 140, 233]
        A = _block_matrix(rng, Tv, Ti, 150)
        fixed = _bordered_matrix(A, states, false)
        free = _bordered_matrix(A, states, true)
        m, n = size(A, 1), size(fixed, 1)
        complete = Random.randperm(rng, n)
        F = new_cache(fixed)
        for cols in ([3, 1], complete, (m + 1):n)
            @test PMC.remember_order!(F, fixed; last_columns = cols) === F
        end
        for bad in ([1, 1], [0], [n + 1])
            @test_throws ArgumentError PMC.remember_order!(F, fixed; last_columns = bad)
        end
        b = randn(rng, Tv, n)
        for M in (fixed, free)
            used = PMC.factor!(F, M)
            @test _ct_residual(M, _ct_solve(F, b), b) < 1e-8
            if static
                @test used == PMC.Pivoting.REUSED
            end
        end
    end

    # Brief test 7: two periods, in which two columns swap their roles and back.
    @testset "swapped columns" begin
        A0, A1 = _ct_swap_matrices(Tv, Ti)
        b = Tv[1, 2, 3, 4]
        F = new_cache(A0)
        PMC.remember_order!(F, A0)
        period(M; kwargs...) = begin
            PMC.start_sequence!(F; kwargs...)
            used = PMC.factor!(F, M)
            return used, _ct_solve(F, b)
        end
        _, x0 = period(A0)
        used, x1 = period(A1; swapped_columns = ((1, 2),))
        without, y1 = period(A1)
        _, x0_again = period(A0)
        @test _ct_residual(A1, x1, b) < 1e-12
        @test _ct_residual(A1, y1, b) < 1e-12
        @test _ct_same(backend, x0_again, x0)
        if static
            @test used == PMC.Pivoting.REUSED
            @test without == PMC.Pivoting.REPLACED
        end
        @test x1 ≈ y1 rtol = 1e-12

        for bad in (((1, 2), (2, 3)), ((1, 1),), ((0, 1),), ((1, 5),))
            @test_throws ArgumentError PMC.start_sequence!(F; swapped_columns = bad)
        end
        @test_throws ArgumentError PMC.start_sequence!(
            F; swapped_columns = ((1, 2),), fresh = true,
        )
        # A pair whose columns differ in pattern stays in place.
        sparse_pv = SparseArrays.dropzeros(A0)
        G = new_cache(sparse_pv)
        PMC.remember_order!(G, sparse_pv)
        PMC.factor!(G, sparse_pv)
        kept = _ct_solve(G, b)
        PMC.start_sequence!(G; swapped_columns = ((1, 2),))
        PMC.factor!(G, sparse_pv)
        @test _ct_same(backend, _ct_solve(G, b), kept)
    end

    @testset "remember_order! on a singular matrix keeps the earlier order" begin
        rng = Random.MersenneTwister(4)
        A = _block_matrix(rng, Tv, Ti, 40)
        S = copy(A)
        nonzeros(S) .= 0
        b = randn(rng, Tv, size(A, 1))
        F = new_cache(A)
        PMC.remember_order!(F, A; last_columns = [2, 1])
        PMC.factor!(F, A)
        x = _ct_solve(F, b)
        if static
            @test_throws LinearAlgebra.SingularException PMC.remember_order!(F, S)
            @test _ct_solve(F, b) == x
        end
        PMC.start_sequence!(F)
        used = PMC.factor!(F, A)
        if static
            @test used == PMC.Pivoting.REUSED
            @test _ct_solve(F, b) == x
        end
    end

    # Brief test 12: a static factor and a KLU factor, against a dense reference.
    @testset "tsolve! and condest!" begin
        rng = Random.MersenneTwister(12)
        A = _block_matrix(rng, Tv, Ti, 40)
        n = size(A, 1)
        dense = Matrix(A)
        B = randn(rng, Tv, n, 3)
        for hold in (false, true)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
            end
            used = PMC.factor!(F, A)
            if static && hold
                @test used == PMC.Pivoting.REUSED
            end
            before = _ct_solve(F, B[:, 3])
            if _ct_has_tsolve(backend)
                @test PMC.tsolve!(F, copy(B)) ≈ transpose(dense) \ B rtol = 1e-10
                @test PMC.tsolve!(F, B[:, 1]) ≈ transpose(dense) \ B[:, 1] rtol = 1e-10
                @test PMC.tsolve!(F, B[:, 1]; conjugate = true) ≈
                      _ct_adjoint_solve(dense, B[:, 1]) rtol = 1e-10
                x = B[:, 2]
                _ct_tsolve_alloc(F, x)
                @test iszero(_ct_tsolve_alloc(F, x))
            else
                @test_throws ArgumentError PMC.tsolve!(F, B[:, 1])
            end
            if _ct_has_condest(backend, Tv)
                _ct_check_condest(F, A, dense)
            else
                @test_throws ArgumentError PMC.condest!(F, A)
            end
            @test _ct_solve(F, B[:, 3]) == before
        end
    end

    # Brief test 9.
    @testset "workers do not depend on the number of tasks" begin
        rng = Random.MersenneTwister(9)
        A = _block_matrix(rng, Tv, Ti, 64)
        b = randn(rng, Tv, size(A, 1))
        matrices = map(1:64) do i
            M = _ct_perturbed(rng, A)
            if iszero(i % 7)
                # A collapsed pivot somewhere, so that some sequences replace the order.
                M[i, i] = 1e-14
            end
            return M
        end
        swaps = [[(2i - 1, 2i)] for i in 1:64]
        for i in 1:2:64
            empty!(swaps[i])
        end
        F = new_cache(A)
        PMC.remember_order!(F, A)
        workers = fetch.([Threads.@spawn PMC.worker_cache(F) for _ in 1:8])
        @test all(w -> w isa typeof(F) && !PMC.is_factored(w), workers)
        one_task, one_used = _ct_run(workers[1:1], matrices, swaps, b; delay_seed = 1)
        other = Threads.@spawn PMC.remember_order!(
            F, A; last_columns = 1:size(A, 1),
        )
        for n_task in (2, 8)
            out, used = _ct_run(workers[1:n_task], matrices, swaps, b; delay_seed = 2)
            @test all(_ct_same.(Ref(backend), out, one_task))
            @test used == one_used
        end
        wait(other)
        @test all(i -> _ct_residual(matrices[i], one_task[i], b) < 1e-8, 1:64)
    end

    @testset "a second task inside one object is an error" begin
        A = _ct_small(Tv, Ti)
        F = new_cache(A)
        PMC.factor!(F, A)
        inside, leave = Channel{Nothing}(1), Channel{Nothing}(1)
        holder = Threads.@spawn PMC._with_owner(F) do
            put!(inside, nothing)
            take!(leave)
        end
        take!(inside)
        b = _ct_rhs(A)
        @test_throws ErrorException PMC.factor!(F, A)
        @test_throws ErrorException PMC.solve!(F, copy(b))
        @test_throws ErrorException PMC.remember_order!(F, A)
        @test_throws ErrorException PMC.start_sequence!(F)
        _ct_half_solve_owner(F)
        # A worker takes no ownership of its parent.
        @test PMC.worker_cache(F) isa typeof(F)
        put!(leave, nothing)
        wait(holder)
        @test _ct_residual(A, _ct_solve(F, b), b) < 1e-12
        @test_throws ErrorException deepcopy(F)
    end

    @testset "the factor does not read the matrix of the caller" begin
        for hold in (false, true)
            A = _ct_small(Tv, Ti)
            b = _ct_rhs(A)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
            end
            PMC.factor!(F, A)
            x = _ct_solve(F, b)
            nonzeros(A) .*= 3
            @test _ct_solve(F, b) == x
        end
    end

    @testset "a different size or pattern keeps the present factor" begin
        A = _ct_small(Tv, Ti)
        b = _ct_rhs(A)
        F = new_cache(A)
        PMC.factor!(F, A)
        x = _ct_solve(F, b)
        other_pattern = _ct_matrix(Tv, Ti, [1 0; 1 2])
        other_size = _ct_matrix(Tv, Ti, [1 1 0; 1 2 0; 0 0 1])
        for f in (PMC.factor!, PMC.remember_order!)
            @test_throws ArgumentError f(F, other_pattern)
            @test_throws DimensionMismatch f(F, other_size)
            @test _ct_solve(F, b) == x
        end
    end

    # The second scale makes KLU probe the reused pivots.
    @testset "warm calls do not allocate (column scale $scale)" for scale in (1.0, 1e-10)
        rng = Random.MersenneTwister(13)
        A = _block_matrix(rng, Tv, Ti, 40)
        if !reuses && scale != 1.0
            continue
        end
        nonzeros(A)[SparseArrays.nzrange(A, 1)] .*= scale
        x = randn(rng, Tv, size(A, 1))
        swapped_columns = [(1, 2), (5, 6)]
        for hold in (false, true)
            F = new_cache(A)
            if hold
                PMC.remember_order!(F, A)
            end
            PMC.factor!(F, A)
            if reuses
                # The first reused factorization of a kept order does not allocate.
                if !hold
                    _ct_factor_alloc(F, A)
                    G = new_cache(A)
                    PMC.factor!(G, A)
                    @test iszero(_ct_factor_alloc(G, A))
                end
                @test PMC.factor!(F, A) == PMC.Pivoting.REUSED
                _ct_factor_alloc(F, A)
                @test iszero(_ct_factor_alloc(F, A))
            end
            if !_ct_solve_allocates(backend)
                _ct_solve_alloc(F, x)
                @test iszero(_ct_solve_alloc(F, x))
            end
            PMC.start_sequence!(F; swapped_columns = swapped_columns)
            _ct_start_alloc(F, swapped_columns)
            @test iszero(_ct_start_alloc(F, swapped_columns))
        end
    end

    return
end
