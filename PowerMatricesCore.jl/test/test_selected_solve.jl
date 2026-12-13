import SparseArrays
import LinearAlgebra
import Random

@testset "SelectedRowsSolve: closure of the selected rows" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) + 10.0 * LinearAlgebra.I
    f = PMC.KLUWrapper.extract_lu_factors(A)
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    # Independent reference for N: a plain fixpoint loop over the nonzero
    # pattern of L, starting at invperm(f.p)[rows].
    Lb = Matrix(f.L)
    N = Set(invperm(f.p)[rows])
    changed = true
    while changed
        changed = false
        for k in collect(N)
            for m in 1:n
                if Lb[m, k] != 0 && m != k && !(m in N)
                    push!(N, m)
                    changed = true
                end
            end
        end
    end
    @test PMC.KLUWrapper.closure_size(s) == length(N)
    @test s.norder == sort(collect(N); rev = true)
end

@testset "SelectedRowsSolve: empty rows and invalid rows" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) + 10.0 * LinearAlgebra.I
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, Int[])
    @test PMC.KLUWrapper.closure_size(s) == 0
    @test isempty(s.norder)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(f, [0])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(f, [201])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(f, [3, 3])
end

function _selected_solve(A, B, rows)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    return X
end

function _matches_dense_reference(X, A, B, rows)
    Xref = (Matrix(A)' \ Matrix(B))[rows, :]
    return maximum(abs, X - Xref) <= 1e-12 * maximum(abs, Xref)
end

@testset "selected_tsolve!: random sparse A against the dense reference" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    X = _selected_solve(A, B, rows)
    @test _matches_dense_reference(X, A, B, rows)
end

@testset "selected_tsolve!: the row-pivoting matrix" begin
    n = 6
    A = SparseArrays.sparse(
        vcat(2:n, 1, 1:n),
        vcat(1:(n - 1), n, 1:n),
        vcat(fill(4.0, n), fill(0.0, n)),
        n,
        n,
    )
    A = SparseArrays.dropzeros(A) + SparseArrays.sparse([1], [2], [1.0], n, n)
    rows = [2, 5]
    B = SparseArrays.sparse(collect(1:n), collect(1:n), fill(1.0, n), n, n)
    X = _selected_solve(A, B, rows)
    @test _matches_dense_reference(X, A, B, rows)
end

@testset "selected_tsolve!: full row selection and an empty B column" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = collect(1:n)
    Bd = Matrix(SparseArrays.sprand(Random.MersenneTwister(12), n, 8, 0.03))
    Bd[:, 3] .= 0.0
    B = SparseArrays.sparse(Bd)
    X = _selected_solve(A, B, rows)
    @test _matches_dense_reference(X, A, B, rows)
    @test all(iszero, X[:, 3])
end

@testset "selected_tsolve!: a values-only refresh needs no rebuild" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    PMC.KLUWrapper.full_factor!(c, A)
    ex = PMC.KLUWrapper.LUFactorExtractor{Int64}()
    f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    A2 = copy(A)
    SparseArrays.nonzeros(A2) .*=
        1 .+ 1e-3 .* randn(Random.MersenneTwister(8), SparseArrays.nnz(A2))
    @test PMC.KLUWrapper.checked_refactor!(c, A2) == true
    @test PMC.KLUWrapper.extract_lu_factors!(ex, c) === f
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    Xref = (Matrix(A2)' \ Matrix(B))[rows, :]
    @test maximum(abs, X - Xref) <= 1e-12 * maximum(abs, Xref)
end

@testset "selected_tsolve!: a warm call allocates nothing" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    @test (@allocated PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)) == 0
end

@testset "selected_tsolve!: dimension errors" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    Xwrong = zeros(Float64, length(rows) + 1, size(B, 2))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(Xwrong, s, B, ws)
    B199 = SparseArrays.sprand(Random.MersenneTwister(12), n - 1, 16, 0.03)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, B199, ws)
end

@testset "SelectedRowsSolve: factors without a stored diagonal are an error" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    f = PMC.KLUWrapper.extract_lu_factors(A)
    Ubad = copy(f.U)
    Ubad = Ubad - SparseArrays.sparse([5], [5], [Ubad[5, 5]], n, n)
    SparseArrays.dropzeros!(Ubad)
    fbad = PMC.KLUWrapper.SparseLUFactors(f.L, Ubad, f.p, f.q, f.Rs)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fbad, [1, 2])
    Lbad = copy(f.L)
    Lbad = Lbad - SparseArrays.sparse([7], [7], [Lbad[7, 7]], n, n)
    SparseArrays.dropzeros!(Lbad)
    fbad = PMC.KLUWrapper.SparseLUFactors(Lbad, f.U, f.p, f.q, f.Rs)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fbad, [1, 2])
end

@testset "selected_tsolve!: a workspace of another size is an error" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    s = PMC.KLUWrapper.SelectedRowsSolve(PMC.KLUWrapper.extract_lu_factors(A), rows)
    A_small = A[1:50, 1:50]
    s_small = PMC.KLUWrapper.SelectedRowsSolve(
        PMC.KLUWrapper.extract_lu_factors(A_small),
        Int[],
    )
    ws_small = PMC.KLUWrapper.SelectedRowsWorkspace(s_small)
    X = zeros(Float64, length(rows), size(B, 2))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, B, ws_small)
end

@testset "SelectedRowsSolve: factor shapes are checked" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    f = PMC.KLUWrapper.extract_lu_factors(A)
    build = PMC.KLUWrapper.SparseLUFactors
    Ubad = hcat(f.U, SparseArrays.spzeros(n, 3))
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(f.L, Ubad, f.p, f.q, f.Rs),
        [1, 2],
    )
    Lbad = f.L[1:(n - 1), 1:(n - 1)]
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(Lbad, f.U, f.p, f.q, f.Rs),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(f.L, f.U, f.p, f.q, f.Rs[1:3]),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(f.L, f.U, f.p[1:(n - 1)], f.q, f.Rs),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(f.L, f.U, f.p, f.q[1:(n - 1)], f.Rs),
        [1, 2],
    )
end

@testset "SelectedRowsSolve: only the checked constructor exists" begin
    @test length(methods(PMC.KLUWrapper.SelectedRowsSolve)) == 1
    @test length(methods(PMC.KLUWrapper.SelectedRowsWorkspace)) == 1
end

@testset "selected_tsolve!: a replaced workspace vector is an error" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    s = PMC.KLUWrapper.SelectedRowsSolve(PMC.KLUWrapper.extract_lu_factors(A), rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    ws.v = zeros(3)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
end

@testset "selected_tsolve!: unsorted rows, one row, n = 1" begin
    n = 200
    A = SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
        10.0 * LinearAlgebra.I
    B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    rows = [17, 3, 150]
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    @test _matches_dense_reference(X, A, B, rows)
    @test all(iszero, ws.w) && all(iszero, ws.v)
    s_one = PMC.KLUWrapper.SelectedRowsSolve(f, [42])
    ws_one = PMC.KLUWrapper.SelectedRowsWorkspace(s_one)
    X_one = zeros(Float64, 1, size(B, 2))
    PMC.KLUWrapper.selected_tsolve!(X_one, s_one, B, ws_one)
    @test _matches_dense_reference(X_one, A, B, [42])
    @test all(iszero, ws_one.w) && all(iszero, ws_one.v)
    A1 = SparseArrays.sparse([4.0;;])
    B1 = SparseArrays.sparse([2.0;;])
    s_1 = PMC.KLUWrapper.SelectedRowsSolve(PMC.KLUWrapper.extract_lu_factors(A1), [1])
    ws_1 = PMC.KLUWrapper.SelectedRowsWorkspace(s_1)
    X_1 = zeros(Float64, 1, 1)
    PMC.KLUWrapper.selected_tsolve!(X_1, s_1, B1, ws_1)
    @test X_1 == [0.5;;]
    @test all(iszero, ws_1.w) && all(iszero, ws_1.v)
end
