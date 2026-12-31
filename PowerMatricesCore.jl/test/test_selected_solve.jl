import SparseArrays
import LinearAlgebra
import Random

function _ss_matrix(n::Int = 200)
    return SparseArrays.sprand(Random.MersenneTwister(11), n, n, 0.02) +
           10.0 * LinearAlgebra.I
end

function _ss_rows(n::Int = 200)
    return sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
end

function _ss_rhs(n::Int = 200, ncols::Int = 16)
    return SparseArrays.sprand(Random.MersenneTwister(12), n, ncols, 0.03)
end

function _ss_fixture()
    n = 200
    A = _ss_matrix(n)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    rows = _ss_rows(n)
    B = _ss_rhs(n, 16)
    return (; n, A, f, rows, B)
end

function _ss_pivoting_scaled_matrix()
    n = 6
    A_base = SparseArrays.sparse(
        vcat(2:n, 1, 1),
        vcat(1:(n - 1), n, 2),
        vcat(fill(4.0, n), 1.0),
        n,
        n,
    )
    D = LinearAlgebra.Diagonal([1e-4, 1.0, 1e5, 0.2, 50.0, 1e-2])
    A = SparseArrays.sparse(D * A_base)
    rows = [2, 5]
    B = SparseArrays.sparse(collect(1:n), collect(1:n), fill(1.0, n), n, n)
    return (; A, B, rows)
end

function _selected_solve(A, B, rows)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(B, 2))
    out = PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    return out, ws
end

function _matches_dense_reference(X, A, B, rows)
    Xref = (transpose(Matrix(A)) \ Matrix(B))[rows, :]
    if isempty(X)
        return isempty(Xref)
    end
    if iszero(Xref)
        return all(iszero, X)
    end
    return maximum(abs, X - Xref) <= 1e-12 * maximum(abs, Xref)
end

function _measure_tsolve_alloc(X, s, B, ws)
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    return @allocated PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
end

function _ss_full_sparse_3x3(M::Matrix{Float64}, ::Type{Ti}) where {Ti <: Integer}
    I3 = Ti[1, 2, 3, 1, 2, 3, 1, 2, 3]
    J3 = Ti[1, 1, 1, 2, 2, 2, 3, 3, 3]
    return SparseArrays.sparse(I3, J3, vec(M), 3, 3)
end

function _ss_small_solve()
    A = SparseArrays.sparse([4.0 1.0; 1.0 3.0])
    B = SparseArrays.sparse([1.0; 2.0;;])
    f = PMC.KLUWrapper.extract_lu_factors(A)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, [1, 2])
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, 2, 1)
    return (; f, s, ws, B, X)
end

function _ss_assert_alias_rejected(X_alias, sm, rs_orig, l_orig, u_orig)
    @test_throws ArgumentError PMC.KLUWrapper.selected_tsolve!(
        X_alias, sm.s, sm.B, sm.ws,
    )
    @test all(iszero, sm.ws.w) && all(iszero, sm.ws.v)
    @test sm.f.Rs == rs_orig
    @test SparseArrays.nonzeros(sm.f.L) == l_orig
    @test SparseArrays.nonzeros(sm.f.U) == u_orig
    return nothing
end

@testset "SelectedRowsSolve: docstring metadata" begin
    md = Base.Docs.meta(PMC.KLUWrapper)[Base.Docs.Binding(
        PMC.KLUWrapper, :SelectedRowsSolve,
    )]
    doc_text = join((join(v.text, "\n") for v in values(md.docs)), "\n")
    @test occursin("SelectedRowsSolve(f::SparseLUFactors", doc_text)
    @test occursin("DimensionMismatch", doc_text)
    @test occursin("ArgumentError", doc_text)
end

@testset "SelectedRowsSolve: closure of the selected rows" begin
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    # Independent reference for N: a plain fixpoint loop over the nonzero
    # pattern of L, starting at invperm(f.p)[rows].
    Lb = Matrix(fx.f.L)
    N = Set(invperm(fx.f.p)[fx.rows])
    changed = true
    while changed
        changed = false
        for k in collect(N)
            for m in 1:(fx.n)
                if !iszero(Lb[m, k]) && m != k && !(m in N)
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
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, Int[])
    @test iszero(PMC.KLUWrapper.closure_size(s))
    @test isempty(s.norder)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, [0])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, [fx.n + 1])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, [3, 3])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, Bool[true])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, Integer[true])
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        fx.f,
        UInt128[typemax(UInt128)],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(fx.f, Int128[-1])
    s32 = PMC.KLUWrapper.SelectedRowsSolve(fx.f, Int32[1, 5])
    @test s32.rows == [1, 5]
end

@testset "selected_tsolve!: random sparse A against the dense reference" begin
    fx = _ss_fixture()
    X, _ = _selected_solve(fx.A, fx.B, fx.rows)
    @test _matches_dense_reference(X, fx.A, fx.B, fx.rows)
end

@testset "selected_tsolve!: row pivoting with heterogeneous row scaling" begin
    piv = _ss_pivoting_scaled_matrix()
    f = PMC.KLUWrapper.extract_lu_factors(piv.A)
    @test f.p != f.q
    @test maximum(f.Rs) / minimum(f.Rs) > 1e6
    s = PMC.KLUWrapper.SelectedRowsSolve(f, piv.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = fill(NaN, length(piv.rows), size(piv.B, 2))
    ret = PMC.KLUWrapper.selected_tsolve!(X, s, piv.B, ws)
    @test ret === X
    @test _matches_dense_reference(X, piv.A, piv.B, piv.rows)
    @test all(iszero, ws.w) && all(iszero, ws.v)
end

@testset "selected_tsolve!: full row selection and an empty B column" begin
    n = 200
    A = _ss_matrix(n)
    rows = collect(1:n)
    Bd = Matrix(_ss_rhs(n, 8))
    Bd[:, 3] .= 0.0
    B = SparseArrays.sparse(Bd)
    X, _ = _selected_solve(A, B, rows)
    @test _matches_dense_reference(X, A, B, rows)
    @test all(iszero, X[:, 3])
end

@testset "selected_tsolve!: blocks of columns equal one column at a time" begin
    n = 200
    A = _ss_matrix(n)
    f = PMC.KLUWrapper.extract_lu_factors(A)
    rows = _ss_rows(n)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    # 1 to 3 columns use the column kernel; 16 is one full block; 17, 33 and 40 leave a tail.
    for m in (1, 3, 4, 5, 16, 17, 33, 40)
        Bd = Matrix(_ss_rhs(n, m))
        Bd[:, 1] .= 0.0
        Bd[:, m] .= 0.0
        Bd[:, div(m, 2) + 1] .= 0.0
        B = SparseArrays.sparse(Bd)
        X = fill(NaN, length(rows), m)
        PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
        @test _matches_dense_reference(X, A, B, rows)
        for j in 1:m
            xj = fill(NaN, length(rows), 1)
            PMC.KLUWrapper.selected_tsolve!(xj, s, B[:, j:j], ws)
            @test X[:, j] == xj[:, 1]
        end
        @test all(iszero, ws.w) && all(iszero, ws.v) && all(iszero, ws.block)
        @test iszero(_measure_tsolve_alloc(X, s, B, ws))
    end
end

@testset "selected_tsolve!: Int32 RHS, SubArray X, @inferred, and 0 B allocs" begin
    fx = _ss_fixture()
    s = Test.@inferred PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    @test Test.@inferred(PMC.KLUWrapper.closure_size(s)) == length(s.norder)
    ws = Test.@inferred PMC.KLUWrapper.SelectedRowsWorkspace(s)
    B32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(fx.B)

    X64 = fill(NaN, length(fx.rows), size(fx.B, 2))
    ret64 = Test.@inferred PMC.KLUWrapper.selected_tsolve!(X64, s, fx.B, ws)
    @test ret64 === X64
    @test _matches_dense_reference(X64, fx.A, fx.B, fx.rows)
    @test iszero(_measure_tsolve_alloc(X64, s, fx.B, ws))

    X32 = fill(NaN, length(fx.rows), size(B32, 2))
    ret32 = Test.@inferred PMC.KLUWrapper.selected_tsolve!(X32, s, B32, ws)
    @test ret32 === X32
    @test _matches_dense_reference(X32, fx.A, B32, fx.rows)
    @test iszero(_measure_tsolve_alloc(X32, s, B32, ws))

    buf = fill(NaN, length(fx.rows) + 4, size(fx.B, 2) + 2)
    Xview = view(buf, 2:(length(fx.rows) + 1), 2:(size(fx.B, 2) + 1))
    ret_view = Test.@inferred PMC.KLUWrapper.selected_tsolve!(Xview, s, fx.B, ws)
    @test ret_view === Xview
    @test _matches_dense_reference(Xview, fx.A, fx.B, fx.rows)
    @test iszero(_measure_tsolve_alloc(Xview, s, fx.B, ws))

    fill!(Xview, NaN)
    ret_view32 = Test.@inferred PMC.KLUWrapper.selected_tsolve!(Xview, s, B32, ws)
    @test ret_view32 === Xview
    @test _matches_dense_reference(Xview, fx.A, B32, fx.rows)
    @test iszero(_measure_tsolve_alloc(Xview, s, B32, ws))
end

@testset "selected_tsolve!: values-only refresh and rejected-refactor rebuild ($Ti)" for Ti in
                                                                                         (
    Int32, Int64,
)
    fx = _ss_fixture()
    Ai = SparseArrays.SparseMatrixCSC{Float64, Ti}(fx.A)
    Bi = SparseArrays.SparseMatrixCSC{Float64, Ti}(fx.B)
    c = PMC.KLUWrapper.KLULinSolveCache(Ai; btf = false)
    fresh_factor!(c, Ai)
    ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
    f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
    s = PMC.KLUWrapper.SelectedRowsSolve(f, fx.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(fx.rows), size(Bi, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, Bi, ws)
    A2 = copy(Ai)
    SparseArrays.nonzeros(A2) .*=
        1 .+ 1e-3 .* randn(Random.MersenneTwister(8), SparseArrays.nnz(A2))
    @test PMC.factor!(c, A2) == PMC.Pivoting.REUSED
    @test PMC.KLUWrapper.extract_lu_factors!(ex, c) === f
    PMC.KLUWrapper.selected_tsolve!(X, s, Bi, ws)
    @test _matches_dense_reference(X, A2, Bi, fx.rows)

    A1 = _ss_full_sparse_3x3([1.0 2 1; 8 1 1; 1 1 4], Ti)
    A3 = _ss_full_sparse_3x3([1e-12 2 1; 8 1 1; 1 1 4], Ti)
    B3 = SparseArrays.sparse(Ti[1, 3], Ti[1, 2], [2.0, -3.0], 3, 2)
    c3 = PMC.KLUWrapper.KLULinSolveCache(A1; btf = false)
    fresh_factor!(c3, A1)
    ex3 = PMC.KLUWrapper.LUFactorExtractor{Ti}()
    f1 = PMC.KLUWrapper.extract_lu_factors!(ex3, c3)
    s1 = PMC.KLUWrapper.SelectedRowsSolve(f1, [1, 3])
    ws1 = PMC.KLUWrapper.SelectedRowsWorkspace(s1)
    @test PMC.factor!(c3, A3) == PMC.Pivoting.REPLACED
    f3 = PMC.KLUWrapper.extract_lu_factors!(ex3, c3)
    @test f3 !== f1
    @test_throws "replaced s.f" PMC.KLUWrapper.selected_tsolve!(
        fill(NaN, 2, 2), s1, B3, ws1,
    )
    s3 = PMC.KLUWrapper.SelectedRowsSolve(f3, [1, 3])
    ws3 = PMC.KLUWrapper.SelectedRowsWorkspace(s3)
    X3 = fill(NaN, 2, 2)
    PMC.KLUWrapper.selected_tsolve!(X3, s3, B3, ws3)
    @test _matches_dense_reference(X3, A3, B3, [1, 3])
end

@testset "selected_tsolve!: edge cases (empty rows, 0-col B, all-zero B)" begin
    fx = _ss_fixture()
    s_empty = PMC.KLUWrapper.SelectedRowsSolve(fx.f, Int[])
    ws_empty = PMC.KLUWrapper.SelectedRowsWorkspace(s_empty)
    ws_empty.stamp = 7
    X_empty = zeros(Float64, 0, size(fx.B, 2))
    @test PMC.KLUWrapper.selected_tsolve!(X_empty, s_empty, fx.B, ws_empty) === X_empty
    @test ws_empty.stamp == 7

    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    B_0col = SparseArrays.spzeros(fx.n, 0)
    X_0col = zeros(Float64, length(fx.rows), 0)
    @test PMC.KLUWrapper.selected_tsolve!(X_0col, s, B_0col, ws) === X_0col

    B_zero = SparseArrays.spzeros(fx.n, 4)
    X_zero = fill(NaN, length(fx.rows), 4)
    @test PMC.KLUWrapper.selected_tsolve!(X_zero, s, B_zero, ws) === X_zero
    @test all(iszero, X_zero)
    @test all(iszero, ws.w) && all(iszero, ws.v)

    A2 = SparseArrays.sparse([1.0 0.0; 0.0 1.0])
    B2 = SparseArrays.sparse([1.0 3.0; 2.0 4.0])
    s2 = PMC.KLUWrapper.SelectedRowsSolve(PMC.KLUWrapper.extract_lu_factors(A2), [1, 2])
    ws2 = PMC.KLUWrapper.SelectedRowsWorkspace(s2)
    @test_throws MethodError PMC.KLUWrapper.selected_tsolve!(
        LinearAlgebra.Diagonal([0.0, 0.0]), s2, B2, ws2,
    )
    @test_throws MethodError PMC.KLUWrapper.selected_tsolve!(transpose(B2), s2, B2, ws2)
    X_alias = reshape(SparseArrays.nonzeros(B2), 2, 2)
    @test_throws ArgumentError PMC.KLUWrapper.selected_tsolve!(X_alias, s2, B2, ws2)
    @test all(iszero, ws2.w) && all(iszero, ws2.v)
end

@testset "selected_tsolve!: workspace reuse across patterns and stamp wraparound" begin
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    B1 = SparseArrays.sprand(Random.MersenneTwister(21), fx.n, 10, 0.04)
    B2 = SparseArrays.sprand(Random.MersenneTwister(22), fx.n, 10, 0.04)
    X = fill(NaN, length(fx.rows), 10)
    PMC.KLUWrapper.selected_tsolve!(X, s, B1, ws)
    @test _matches_dense_reference(X, fx.A, B1, fx.rows)
    @test all(iszero, ws.w) && all(iszero, ws.v)

    PMC.KLUWrapper.selected_tsolve!(X, s, B2, ws)
    @test _matches_dense_reference(X, fx.A, B2, fx.rows)
    @test all(iszero, ws.w) && all(iszero, ws.v)

    ws.stamp = typemax(Int)
    PMC.KLUWrapper.selected_tsolve!(X, s, B1, ws)
    @test _matches_dense_reference(X, fx.A, B1, fx.rows)
    @test ws.stamp == size(B1, 2)
    @test all(iszero, ws.w) && all(iszero, ws.v)
end

@testset "selected_tsolve!: dimension errors" begin
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(fx.rows), size(fx.B, 2))
    Xwrong_rows = zeros(Float64, length(fx.rows) + 1, size(fx.B, 2))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        Xwrong_rows, s, fx.B, ws,
    )
    Xwrong_cols = zeros(Float64, length(fx.rows), size(fx.B, 2) + 1)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        Xwrong_cols, s, fx.B, ws,
    )
    B199 = SparseArrays.sprand(Random.MersenneTwister(12), fx.n - 1, 16, 0.03)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, B199, ws)
end

@testset "SelectedRowsSolve: malformed factors throw ArgumentError" begin
    fx = _ss_fixture()
    build = PMC.KLUWrapper.SparseLUFactors
    Ubad = copy(fx.f.U)
    Ubad = Ubad - SparseArrays.sparse([5], [5], [Ubad[5, 5]], fx.n, fx.n)
    SparseArrays.dropzeros!(Ubad)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(fx.f.L, Ubad, fx.f.p, fx.f.q, fx.f.Rs), [1, 2],
    )
    Lbad = copy(fx.f.L)
    Lbad = Lbad - SparseArrays.sparse([7], [7], [Lbad[7, 7]], fx.n, fx.n)
    SparseArrays.dropzeros!(Lbad)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(Lbad, fx.f.U, fx.f.p, fx.f.q, fx.f.Rs), [1, 2],
    )

    L3 =
        SparseArrays.SparseMatrixCSC(3, 3, [1, 2, 4, 5], [1, 2, 3, 3], [1.0, 1.0, 0.5, 1.0])
    U3 =
        SparseArrays.SparseMatrixCSC(3, 3, [1, 2, 3, 5], [1, 2, 1, 3], [2.0, 3.0, 0.5, 4.0])
    p3 = [1, 2, 3]
    q3 = [1, 2, 3]
    Rs3 = [1.0, 1.0, 1.0]

    L_unsorted = SparseArrays.SparseMatrixCSC(
        3, 3, [1, 2, 4, 5], [1, 2, 1, 3], [1.0, 1.0, 0.5, 1.0],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L_unsorted, U3, p3, q3, Rs3), [1, 2],
    )
    L_upper = SparseArrays.sparse([1, 1, 2, 3], [1, 2, 2, 3], [1.0, 0.5, 1.0, 1.0], 3, 3)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L_upper, U3, p3, q3, Rs3), [1, 2],
    )
    U_cyclic = SparseArrays.SparseMatrixCSC(
        3, 3, [1, 2, 4, 6], [1, 3, 2, 2, 3], [2.0, 0.5, 3.0, 0.5, 4.0],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U_cyclic, p3, q3, Rs3), [1, 2],
    )
    U_lower = SparseArrays.sparse([1, 2, 2, 3], [1, 1, 2, 3], [2.0, 0.5, 3.0, 4.0], 3, 3)
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U_lower, p3, q3, Rs3), [1, 2],
    )
    L_nonunit = SparseArrays.SparseMatrixCSC(
        3, 3, [1, 2, 4, 5], [1, 2, 3, 3], [1.0, 2.0, 0.5, 1.0],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L_nonunit, U3, p3, q3, Rs3), [1, 2],
    )
    U_zero_diag = SparseArrays.SparseMatrixCSC(
        3, 3, [1, 2, 3, 5], [1, 2, 1, 3], [2.0, 0.0, 0.5, 4.0],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U_zero_diag, p3, q3, Rs3), [1, 2],
    )
    for bad_val in (NaN, Inf, -Inf)
        U_bad_diag = SparseArrays.SparseMatrixCSC(
            3, 3, [1, 2, 3, 5], [1, 2, 1, 3], [2.0, bad_val, 0.5, 4.0],
        )
        @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
            build(L3, U_bad_diag, p3, q3, Rs3), [1, 2],
        )
        U_bad_offdiag = SparseArrays.SparseMatrixCSC(
            3, 3, [1, 2, 3, 5], [1, 2, 1, 3], [2.0, 3.0, bad_val, 4.0],
        )
        @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
            build(L3, U_bad_offdiag, p3, q3, Rs3), [1, 2],
        )
        L_bad_offdiag = SparseArrays.SparseMatrixCSC(
            3, 3, [1, 2, 4, 5], [1, 2, 3, 3], [1.0, 1.0, bad_val, 1.0],
        )
        @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
            build(L_bad_offdiag, U3, p3, q3, Rs3), [1, 2],
        )
    end
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U3, p3, q3, [1.0, 0.0, 1.0]), [1, 2],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U3, p3, q3, [1.0, -1.0, 1.0]), [1, 2],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U3, p3, q3, [1.0, NaN, 1.0]), [1, 2],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U3, [1, 1, 3], q3, Rs3), [1, 2],
    )
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        build(L3, U3, p3, [0, 2, 3], Rs3), [1, 2],
    )
end

@testset "selected_tsolve!: a workspace of another size is an error" begin
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    A_small = fx.A[1:50, 1:50]
    s_small = PMC.KLUWrapper.SelectedRowsSolve(
        PMC.KLUWrapper.extract_lu_factors(A_small),
        Int[],
    )
    ws_small = PMC.KLUWrapper.SelectedRowsWorkspace(s_small)
    X = zeros(Float64, length(fx.rows), size(fx.B, 2))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, fx.B, ws_small)
end

@testset "SelectedRowsSolve: factor shapes are checked" begin
    fx = _ss_fixture()
    build = PMC.KLUWrapper.SparseLUFactors
    Ubad = hcat(fx.f.U, SparseArrays.spzeros(fx.n, 3))
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(fx.f.L, Ubad, fx.f.p, fx.f.q, fx.f.Rs),
        [1, 2],
    )
    Lrect = hcat(fx.f.L, SparseArrays.spzeros(fx.n, 1))
    @test_throws DimensionMismatch(
        "SelectedRowsSolve: L has size ($(fx.n), $(fx.n + 1)); expected ($(fx.n), $(fx.n)).",
    ) PMC.KLUWrapper.SelectedRowsSolve(
        build(Lrect, fx.f.U, fx.f.p, fx.f.q, fx.f.Rs),
        [1, 2],
    )
    Lsmall = fx.f.L[1:(fx.n - 1), 1:(fx.n - 1)]
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(Lsmall, fx.f.U, fx.f.p, fx.f.q, fx.f.Rs),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(fx.f.L, fx.f.U, fx.f.p, fx.f.q, fx.f.Rs[1:3]),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(fx.f.L, fx.f.U, fx.f.p[1:(fx.n - 1)], fx.f.q, fx.f.Rs),
        [1, 2],
    )
    @test_throws DimensionMismatch PMC.KLUWrapper.SelectedRowsSolve(
        build(fx.f.L, fx.f.U, fx.f.p, fx.f.q[1:(fx.n - 1)], fx.f.Rs),
        [1, 2],
    )
end

@testset "SelectedRowsSolve: only the checked constructor exists" begin
    @test isone(length(methods(PMC.KLUWrapper.SelectedRowsSolve)))
    @test isone(length(methods(PMC.KLUWrapper.SelectedRowsWorkspace)))
end

@testset "selected_tsolve!: a replaced workspace vector is an error" begin
    fx = _ss_fixture()
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, fx.rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(fx.rows), size(fx.B, 2))
    ws.v = zeros(3)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(X, s, fx.B, ws)
end

@testset "selected_tsolve!: mutated factor buffers throw DimensionMismatch" begin
    sm = _ss_small_solve()
    sizehint!(empty!(sm.f.Rs), 0)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.nonzeros(sm.f.L))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.nonzeros(sm.f.U))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.rowvals(sm.f.L))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.rowvals(sm.f.U))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.getcolptr(sm.f.L))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    pop!(SparseArrays.getcolptr(sm.f.U))
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    # dropzeros! after a zero diagonal empties a U column.
    sm = _ss_small_solve()
    sm.f.U[1, 1] = 0.0
    SparseArrays.dropzeros!(sm.f.U)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )

    sm = _ss_small_solve()
    SparseArrays.nonzeros(sm.f.L)[end] = 0.0
    SparseArrays.dropzeros!(sm.f.L)
    @test_throws DimensionMismatch PMC.KLUWrapper.selected_tsolve!(
        sm.X, sm.s, sm.B, sm.ws,
    )
end

@testset "SelectedRowsSolve: 0 × 0 placeholder factors throw ArgumentError" begin
    @test_throws ArgumentError PMC.KLUWrapper.SelectedRowsSolve(
        PMC.KLUWrapper.LUFactorExtractor{Int64}().factors,
        Int[],
    )
end

@testset "selected_tsolve!: aliasing ws or s.f throws ArgumentError" begin
    sm = _ss_small_solve()
    rs_orig = copy(sm.f.Rs)
    l_orig = copy(SparseArrays.nonzeros(sm.f.L))
    u_orig = copy(SparseArrays.nonzeros(sm.f.U))
    _ss_assert_alias_rejected(reshape(sm.ws.w, 2, 1), sm, rs_orig, l_orig, u_orig)
    _ss_assert_alias_rejected(reshape(sm.ws.v, 2, 1), sm, rs_orig, l_orig, u_orig)
    _ss_assert_alias_rejected(reshape(sm.f.Rs, 2, 1), sm, rs_orig, l_orig, u_orig)
    _ss_assert_alias_rejected(
        view(reshape(SparseArrays.nonzeros(sm.f.L), :, 1), 1:2, 1:1),
        sm,
        rs_orig,
        l_orig,
        u_orig,
    )
    _ss_assert_alias_rejected(
        view(reshape(SparseArrays.nonzeros(sm.f.U), :, 1), 1:2, 1:1),
        sm,
        rs_orig,
        l_orig,
        u_orig,
    )
end

@testset "selected_tsolve!: unsorted rows, one row, n = 1" begin
    fx = _ss_fixture()
    rows = [17, 3, 150]
    s = PMC.KLUWrapper.SelectedRowsSolve(fx.f, rows)
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    X = zeros(Float64, length(rows), size(fx.B, 2))
    PMC.KLUWrapper.selected_tsolve!(X, s, fx.B, ws)
    @test _matches_dense_reference(X, fx.A, fx.B, rows)
    @test all(iszero, ws.w) && all(iszero, ws.v)
    s_one = PMC.KLUWrapper.SelectedRowsSolve(fx.f, [42])
    ws_one = PMC.KLUWrapper.SelectedRowsWorkspace(s_one)
    X_one = zeros(Float64, 1, size(fx.B, 2))
    PMC.KLUWrapper.selected_tsolve!(X_one, s_one, fx.B, ws_one)
    @test _matches_dense_reference(X_one, fx.A, fx.B, [42])
    @test all(iszero, ws_one.w) && all(iszero, ws_one.v)
    A1 = SparseArrays.sparse([4.0;;])
    B1 = SparseArrays.sparse([2.0;;])
    X_1, ws_1 = _selected_solve(A1, B1, [1])
    @test X_1 == [0.5;;]
    @test all(iszero, ws_1.w) && all(iszero, ws_1.v)
end

@testset "selected_tsolve!: a block of the wrong height is replaced" begin
    n = 60
    A = _ss_matrix(n)
    s = PMC.KLUWrapper.SelectedRowsSolve(
        PMC.KLUWrapper.extract_lu_factors(A), _ss_rows(n))
    ws = PMC.KLUWrapper.SelectedRowsWorkspace(s)
    ws.block = zeros(8, n)
    B = _ss_rhs(n, 16)
    X = zeros(length(_ss_rows(n)), 16)
    PMC.KLUWrapper.selected_tsolve!(X, s, B, ws)
    @test _matches_dense_reference(X, A, B, _ss_rows(n))
    @test size(ws.block) == (PMC.KLUWrapper.HALF_SOLVE_WIDTH, n)
end
