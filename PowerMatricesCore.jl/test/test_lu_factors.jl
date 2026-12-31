import SparseArrays
import LinearAlgebra
import Random

function _lu_err(f, A)
    return LinearAlgebra.norm(f.L * f.U - LinearAlgebra.Diagonal(f.Rs) \ A[f.p, f.q]) /
           LinearAlgebra.norm(A)
end

function _lu_test_matrix(n::Int, ::Type{Ti}, seed::Int = 7) where {Ti}
    return SparseArrays.SparseMatrixCSC{Float64, Ti}(
        SparseArrays.sprand(Random.MersenneTwister(seed), n, n, 0.02) +
        10.0 * LinearAlgebra.I,
    )
end

function _lu_pivoting_scaled_matrix(::Type{Ti}) where {Ti}
    n = 6
    A_base = SparseArrays.sparse(
        vcat(2:n, 1, 1),
        vcat(1:(n - 1), n, 2),
        vcat(fill(4.0, n), 1.0),
        n,
        n,
    )
    D = LinearAlgebra.Diagonal([1e-4, 1.0, 1e5, 0.2, 50.0, 1e-2])
    return SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.sparse(D * A_base))
end

function _lu_check_structure(f::PMC.KLUWrapper.SparseLUFactors, n::Int)
    @test LinearAlgebra.istril(f.L)
    @test LinearAlgebra.istriu(f.U)
    @test all(isone, LinearAlgebra.diag(f.L))
    @test sort(f.p) == 1:n
    @test sort(f.q) == 1:n
    @test all(x -> x > 0.0, f.Rs)
    for M in (f.L, f.U), j in 1:n
        @test issorted(SparseArrays.rowvals(M)[SparseArrays.nzrange(M, j)])
    end
    return nothing
end

# Drop the temporary cache after extract so GC clears ex.cache_ref.
function _lu_extract_then_drop!(ex, A)
    ctmp = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    fresh_factor!(ctmp, A)
    PMC.KLUWrapper.extract_lu_factors!(ex, ctmp)
    return nothing
end

function _lu_measure_extract_alloc(ex, c)
    PMC.KLUWrapper.extract_lu_factors!(ex, c)
    return @allocated PMC.KLUWrapper.extract_lu_factors!(ex, c)
end

function _lu_lean_cache(
    A::SparseArrays.SparseMatrixCSC{Float64, Ti};
    btf = false,
) where {Ti}
    c = PMC.KLUWrapper.KLULinSolveCache(A; btf = btf)
    PMC.remember_order!(c, A)
    PMC.factor!(c, A)
    return c
end

function _lu_sort_cache!(c::PMC.KLUWrapper.KLULinSolveCache{Float64, Int32})
    return GC.@preserve c PMC.KLUWrapper.klu_sort(
        reinterpret(PMC.KLUWrapper.SymbolicPtr32, c.symbolic),
        reinterpret(PMC.KLUWrapper.NumericPtr32, c.numeric),
        PMC.KLUWrapper._common(c),
    )
end

function _lu_sort_cache!(c::PMC.KLUWrapper.KLULinSolveCache{Float64, Int64})
    return GC.@preserve c PMC.KLUWrapper.klu_l_sort(
        reinterpret(PMC.KLUWrapper.SymbolicPtr, c.symbolic),
        reinterpret(PMC.KLUWrapper.NumericPtr, c.numeric),
        PMC.KLUWrapper._common(c),
    )
end

function _lu_check_shortened_buffer(
    A::SparseArrays.SparseMatrixCSC{Float64, Ti},
    mutate!,
) where {Ti}
    c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
    fresh_factor!(c, A)
    ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
    f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
    mutate!(ex, f)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors!(ex, c)
    return nothing
end

@testset "extract_lu_factors: identity, triangularity, sorted rows" begin
    n = 200
    A = _lu_test_matrix(n, Int64, 7)
    f = Test.@inferred PMC.KLUWrapper.extract_lu_factors(A)
    @test _lu_err(f, A) < 1e-12
    _lu_check_structure(f, n)
end

@testset "extract_lu_factors: Int64 input matches Int32 factors" begin
    A64 = _lu_test_matrix(200, Int64, 7)
    A32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    f64 = PMC.KLUWrapper.extract_lu_factors(A64)
    f32 = PMC.KLUWrapper.extract_lu_factors(A32)
    @test f64.L == f32.L
    @test f64.U == f32.U
    @test f64.p == f32.p
    @test f64.q == f32.q
    @test f64.Rs == f32.Rs
end

@testset "extract_lu_factors: pivoting and heterogeneous row scaling" begin
    for Ti in (Int32, Int64)
        A = _lu_pivoting_scaled_matrix(Ti)
        f = Test.@inferred PMC.KLUWrapper.extract_lu_factors(A)
        @test f.p != f.q
        @test maximum(f.Rs) / minimum(f.Rs) >= 1e8
        @test _lu_err(f, A) < 1e-12
        _lu_check_structure(f, size(A, 1))
    end
end

@testset "extract_lu_factors: multi-block blockdiag disables BTF" begin
    B1 = SparseArrays.sparse([2.0 1.0 0.0; 0.0 2.0 1.0; 1.0 0.0 3.0])
    B2 = SparseArrays.sparse([3.0 0.5 0.0; 1.0 4.0 0.5; 0.0 1.0 2.0])
    B = SparseArrays.blockdiag(B1, B2)
    c_btf = PMC.KLUWrapper.KLULinSolveCache(B; btf = true)
    fresh_factor!(c_btf, B)
    @test PMC.KLUWrapper._factor_stats(c_btf).nblocks > 1
    for Ti in (Int32, Int64)
        BT = SparseArrays.SparseMatrixCSC{Float64, Ti}(B)
        f = PMC.KLUWrapper.extract_lu_factors(BT)
        @test _lu_err(f, BT) < 1e-12
        _lu_check_structure(f, size(BT, 1))
    end
end

@testset "extract_lu_factors: errors" begin
    S = SparseArrays.sparse([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0])
    @test_throws LinearAlgebra.SingularException PMC.KLUWrapper.extract_lu_factors(S)
    R64 = SparseArrays.sprand(Random.MersenneTwister(1), 4, 5, 0.5)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors(R64)
    R32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(R64)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors(R32)
    E64 = SparseArrays.spzeros(Float64, 0, 3)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors(E64)
    E32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(E64)
    @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors(E32)
    Z64 = SparseArrays.spzeros(Float64, 0, 0)
    @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors(Z64)
    Z32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(Z64)
    @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors(Z32)
end

@testset "klu_l_extract: one-block Int64 factorization" begin
    T = SparseArrays.SparseMatrixCSC{Float64, Int64}(
        SparseArrays.sparse([2.0 1 0; 0 2 1; 0 0 2]),
    )
    c = PMC.KLUWrapper.KLULinSolveCache(T; btf = false)
    fresh_factor!(c, T)
    stats = PMC.KLUWrapper._factor_stats(c)
    lp = zeros(Int64, 4)
    up = zeros(Int64, 4)
    li = zeros(Int64, stats.lnz)
    ui = zeros(Int64, stats.unz)
    lx = zeros(Float64, stats.lnz)
    ux = zeros(Float64, stats.unz)
    p = zeros(Int64, 3)
    q = zeros(Int64, 3)
    rs = zeros(Float64, 3)
    ret = GC.@preserve c lp li lx up ui ux p q rs PMC.KLUWrapper.klu_l_extract(
        reinterpret(PMC.KLUWrapper.NumericPtr, c.numeric),
        reinterpret(PMC.KLUWrapper.SymbolicPtr, c.symbolic),
        pointer(lp),
        pointer(li),
        pointer(lx),
        pointer(up),
        pointer(ui),
        pointer(ux),
        Ptr{Int64}(C_NULL),
        Ptr{Int64}(C_NULL),
        Ptr{Cdouble}(C_NULL),
        pointer(p),
        pointer(q),
        pointer(rs),
        Ptr{Int64}(C_NULL),
        PMC.KLUWrapper._common(c),
    )
    @test isone(ret)
    @test lp[end] == stats.lnz
    @test up[end] == stats.unz
    @test sort(p) == 0:2
    @test all(x -> x > 0.0, rs)
end

@testset "LUFactorExtractor: Int64 matches Int32" begin
    A64 = _lu_test_matrix(200, Int64, 7)
    A32 = SparseArrays.SparseMatrixCSC{Float64, Int32}(A64)
    c64 = PMC.KLUWrapper.KLULinSolveCache(A64; btf = false)
    c32 = PMC.KLUWrapper.KLULinSolveCache(A32; btf = false)
    fresh_factor!(c64, A64)
    fresh_factor!(c32, A32)
    ex64 = PMC.KLUWrapper.LUFactorExtractor{Int64}()
    ex32 = PMC.KLUWrapper.LUFactorExtractor{Int32}()
    f64 = PMC.KLUWrapper.extract_lu_factors!(ex64, c64)
    f32 = PMC.KLUWrapper.extract_lu_factors!(ex32, c32)
    @test f64.L == f32.L
    @test f64.U == f32.U
    @test f64.p == f32.p
    @test f64.q == f32.q
    @test f64.Rs == f32.Rs
end

@testset "LUFactorExtractor ($Ti)" for Ti in (Int32, Int64)
    @testset "first extract and inference" begin
        n = 200
        A = _lu_test_matrix(n, Ti, 7)
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = Test.@inferred PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = Test.@inferred PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test _lu_err(f, A) < 1e-12
        _lu_check_structure(f, n)
    end

    @testset "pivoting and heterogeneous scaling" begin
        A = _lu_pivoting_scaled_matrix(Ti)
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = Test.@inferred PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f.p != f.q
        @test maximum(f.Rs) / minimum(f.Rs) >= 1e8
        @test _lu_err(f, A) < 1e-12
        _lu_check_structure(f, size(A, 1))
        @test iszero(_lu_measure_extract_alloc(ex, c))
    end

    @testset "refresh after an accepted refactor" begin
        A = _lu_test_matrix(200, Ti, 7)
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        p0 = copy(f.p)
        q0 = copy(f.q)
        Lrows0 = copy(SparseArrays.rowvals(f.L))
        Urows0 = copy(SparseArrays.rowvals(f.U))
        A2 = copy(A)
        SparseArrays.nonzeros(A2) .*=
            1 .+ 1e-3 .* randn(Random.MersenneTwister(8), SparseArrays.nnz(A2))
        @test PMC.factor!(c, A2) == PMC.Pivoting.REUSED
        f2 = Test.@inferred PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f2 === f
        @test f2.p == p0
        @test f2.q == q0
        @test SparseArrays.rowvals(f2.L) == Lrows0
        @test SparseArrays.rowvals(f2.U) == Urows0
        @test _lu_err(f2, A2) < 1e-12
        @test iszero(_lu_measure_extract_alloc(ex, c))
    end

    @testset "rebuild after a rejected refactor" begin
        I3 = repeat(1:3, 3)
        J3 = repeat(1:3; inner = 3)
        A1 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        A3 = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1e-12 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A1; btf = false)
        fresh_factor!(c, A1)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f.p == [1, 2, 3]
        @test PMC.factor!(c, A3) == PMC.Pivoting.REPLACED
        @test PMC.KLUWrapper.factor_epoch(c) == 2
        f3 = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f3 !== f
        @test f3.p == [2, 1, 3]
        @test _lu_err(f3, A3) < 1e-12
    end

    @testset "rebuild for another cache and pattern" begin
        A = _lu_test_matrix(200, Ti, 7)
        B = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sprand(Random.MersenneTwister(21), 200, 200, 0.06) +
            10.0 * LinearAlgebra.I,
        )
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        fA = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        cB = PMC.KLUWrapper.KLULinSolveCache(B; btf = false)
        fresh_factor!(cB, B)
        fB = PMC.KLUWrapper.extract_lu_factors!(ex, cB)
        @test fB !== fA
        @test SparseArrays.nnz(fB.L) != SparseArrays.nnz(fA.L)
        @test _lu_err(fB, B) < 1e-12
    end

    @testset "errors, dropped numeric recovery, static order, and cache identity" begin
        A = _lu_test_matrix(200, Ti, 7)
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)

        T = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([2.0 1 0; 0 2 1; 0 0 2]),
        )
        cT = PMC.KLUWrapper.KLULinSolveCache(T; btf = true)
        fresh_factor!(cT, T)
        @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors!(ex, cT)
        @test PMC.KLUWrapper.extract_lu_factors!(ex, c) === f

        cs = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        PMC.start_sequence!(cs; fresh = true)
        @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors!(ex, cs)

        # Failed factor! drops numeric; extract_lu_factors! errors until recovery.
        I3 = repeat(1:3, 3)
        J3 = repeat(1:3; inner = 3)
        A3_ok = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, vec([1.0 2 1; 8 1 1; 1 1 4]), 3, 3),
        )
        A3_sing = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse(I3, J3, zeros(9), 3, 3),
        )
        cdrop = PMC.KLUWrapper.KLULinSolveCache(A3_ok; btf = false)
        fresh_factor!(cdrop, A3_ok)
        ex_drop = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f_drop0 = PMC.KLUWrapper.extract_lu_factors!(ex_drop, cdrop)
        @test_throws LinearAlgebra.SingularException PMC.factor!(
            cdrop,
            A3_sing,
        )
        @test cdrop.numeric == C_NULL
        @test_throws ArgumentError PMC.KLUWrapper.extract_lu_factors!(ex_drop, cdrop)
        PMC.factor!(cdrop, A3_ok)
        f_rec = PMC.KLUWrapper.extract_lu_factors!(ex_drop, cdrop)
        @test f_rec !== f_drop0
        @test _lu_err(f_rec, A3_ok) < 1e-12

        # A shortened caller-visible Rs vector fails before calling klu_extract.
        c_rs = PMC.KLUWrapper.KLULinSolveCache(A3_ok; btf = false)
        fresh_factor!(c_rs, A3_ok)
        ex_rs = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f_rs = PMC.KLUWrapper.extract_lu_factors!(ex_rs, c_rs)
        pop!(f_rs.Rs)
        @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors!(ex_rs, c_rs)

        c1 = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c1, A)
        A_c2 = _lu_test_matrix(200, Ti, 9)
        c2 = PMC.KLUWrapper.KLULinSolveCache(A_c2; btf = false)
        fresh_factor!(c2, A_c2)
        PMC.KLUWrapper.extract_lu_factors!(ex, c1)
        @test _lu_err(PMC.KLUWrapper.extract_lu_factors!(ex, c2), A_c2) < 1e-12
        _lu_extract_then_drop!(ex, A)
        GC.gc()
        @test isnothing(ex.cache_ref.value)
    end

    @testset "warm buffer length checks" begin
        A = _lu_pivoting_scaled_matrix(Ti)
        for mutate! in (
            (ex, _) -> pop!(ex.lp),
            (ex, _) -> pop!(ex.up),
            (ex, _) -> pop!(ex.li),
            (ex, _) -> pop!(ex.lx),
            (ex, _) -> pop!(ex.ui),
            (ex, _) -> pop!(ex.ux),
            (ex, _) -> pop!(ex.permL),
            (ex, _) -> pop!(ex.permU),
            (_, f) -> pop!(SparseArrays.nonzeros(f.L)),
            (_, f) -> pop!(SparseArrays.nonzeros(f.U)),
            (_, f) -> pop!(f.Rs),
        )
            _lu_check_shortened_buffer(A, mutate!)
        end

        # Shortening f.L.nzval throws before klu_extract runs, leaving f.Rs unchanged.
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        rs_before = copy(f.Rs)
        epoch0 = PMC.KLUWrapper.factor_epoch(c)
        A10 = 10.0 * A
        @test PMC.factor!(c, A10) == PMC.Pivoting.REUSED
        @test PMC.KLUWrapper.factor_epoch(c) == epoch0
        pop!(SparseArrays.nonzeros(f.L))
        @test_throws DimensionMismatch PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f.Rs == rs_before

        # Confirm refactoring onto 10.0 * A actually changes Rs on an intact extractor.
        ex_ok = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f_ok = PMC.KLUWrapper.extract_lu_factors!(ex_ok, c)
        @test f_ok.Rs != rs_before
        @test _lu_err(f_ok, A10) < 1e-12
    end

    @testset "refresh after in-place klu_sort" begin
        n = 200
        A = _lu_test_matrix(n, Ti, 7)
        c = PMC.KLUWrapper.KLULinSolveCache(A; btf = false)
        fresh_factor!(c, A)
        ex = PMC.KLUWrapper.LUFactorExtractor{Ti}()
        f = PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f.p != collect(1:n)
        @test f.q != collect(1:n)
        @test !iszero(ex.invL)
        @test !iszero(ex.invU)
        @test ex.permL != collect(1:length(ex.permL))
        @test ex.permU != collect(1:length(ex.permU))
        @test isone(_lu_sort_cache!(c))
        f2 = Test.@inferred PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f2 === f
        @test iszero(ex.invL)
        @test iszero(ex.invU)
        @test ex.permL == collect(1:length(ex.permL))
        @test ex.permU == collect(1:length(ex.permU))
        @test _lu_err(f2, A) < 1e-12
        _lu_check_structure(f2, n)
        @test iszero(_lu_measure_extract_alloc(ex, c))

        # Subsequent accepted refactor keeps the sorted order and 0 B warm path.
        A2 = copy(A)
        SparseArrays.nonzeros(A2) .*=
            1 .+ 1e-3 .* randn(Random.MersenneTwister(19), SparseArrays.nnz(A2))
        @test PMC.factor!(c, A2) == PMC.Pivoting.REUSED
        f3 = Test.@inferred PMC.KLUWrapper.extract_lu_factors!(ex, c)
        @test f3 === f
        @test _lu_err(f3, A2) < 1e-12
        @test iszero(_lu_measure_extract_alloc(ex, c))
    end

    @testset "static-order extraction" begin
        KW = PMC.KLUWrapper
        n = 200
        A = _lu_test_matrix(n, Ti, 7)
        c = _lu_lean_cache(A)
        @test c.factored && c.numeric == C_NULL
        ex = KW.LUFactorExtractor{Ti}()
        f = KW.extract_lu_factors!(ex, c)
        @test _lu_err(f, A) < 1e-12
        @test all(isone, f.Rs)
        _lu_check_structure(f, n)
        @test f.p == Int.(c.active.p)
        @test f.q == Int.(c.active.q)

        # Warm refresh after a lean refactor with new values keeps the object.
        A2 = copy(A)
        SparseArrays.nonzeros(A2) .*=
            1 .+ 1e-3 .* randn(Random.MersenneTwister(19), SparseArrays.nnz(A2))
        PMC.factor!(c, A2)
        @test c.factored && c.numeric == C_NULL
        f2 = KW.extract_lu_factors!(ex, c)
        @test f2 === f
        @test _lu_err(f2, A2) < 1e-12
        @test iszero(_lu_measure_extract_alloc(ex, c))

        # Each factor is checked, not the sum of the two lengths.
        L, U = f2.L, f2.U
        saved = copy(SparseArrays.nonzeros(L)), copy(SparseArrays.nonzeros(U))
        resize!(SparseArrays.nonzeros(L), length(saved[1]) - 1)
        resize!(SparseArrays.nonzeros(U), length(saved[2]) + 1)
        @test_throws DimensionMismatch KW.extract_lu_factors!(ex, c)
        resize!(SparseArrays.nonzeros(L), length(saved[1]))
        resize!(SparseArrays.nonzeros(U), length(saved[2]))
        copyto!(SparseArrays.nonzeros(L), saved[1])
        copyto!(SparseArrays.nonzeros(U), saved[2])

        # selected_tsolve! on lean factors matches a dense transposed solve.
        rows = sort(Random.randperm(Random.MersenneTwister(13), n)[1:20])
        B = SparseArrays.sprand(Random.MersenneTwister(12), n, 16, 0.03)
        s = KW.SelectedRowsSolve(f2, rows)
        ws = KW.SelectedRowsWorkspace(s)
        X = zeros(length(rows), size(B, 2))
        KW.selected_tsolve!(X, s, B, ws)
        Xref = (transpose(Matrix(A2)) \ Matrix(B))[rows, :]
        @test maximum(abs, X - Xref) <= 1e-10 * maximum(abs, Xref)

        # A swap changes the pivot order: cold miss, old solve throws.
        D = SparseArrays.SparseMatrixCSC{Float64, Ti}(
            SparseArrays.sparse([4.0 1 0.5 0.2; 1 5 0.3 0.1; 0.5 0.3 6 1; 0.2 0.1 1 7]),
        )
        cd = _lu_lean_cache(D)
        exd = KW.LUFactorExtractor{Ti}()
        fd = KW.extract_lu_factors!(exd, cd)
        sd = KW.SelectedRowsSolve(fd, [1, 3])
        wsd = KW.SelectedRowsWorkspace(sd)
        Bd = SparseArrays.sparse(Float64[1 0; 0 1; 0 0; 0 0])
        Xd = zeros(2, 2)
        plan = cd.active
        PMC.start_sequence!(cd; swapped_columns = [(1, 2)])
        @test cd.active.q != plan.q
        @test PMC.factor!(cd, D) == PMC.Pivoting.REUSED
        fd2 = KW.extract_lu_factors!(exd, cd)
        @test fd2 !== fd
        @test fd2.q != fd.q
        @test _lu_err(fd2, D) < 1e-12
        @test isempty(fd.Rs)
        @test_throws DimensionMismatch KW.selected_tsolve!(Xd, sd, Bd, wsd)
        @test iszero(_lu_measure_extract_alloc(exd, cd))

        # A rejected static order: the source switches to KLU.
        Dbad = copy(D)
        SparseArrays.nonzeros(Dbad)[1:4] .= 1e-12
        @test PMC.factor!(cd, Dbad) == PMC.Pivoting.REPLACED
        Dk = D
        PMC.factor!(cd, Dk)
        @test cd.factored && cd.numeric != C_NULL
        fk = KW.extract_lu_factors!(exd, cd)
        @test fk !== fd2
        @test _lu_err(fk, Dk) < 1e-12
        @test exd.lean_plan === PMC.KLUWrapper._NO_LEAN_PLAN
        PMC.start_sequence!(cd)
        @test PMC.factor!(cd, Dk) == PMC.Pivoting.REUSED
        fl = KW.extract_lu_factors!(exd, cd)
        @test fl !== fk
        @test all(isone, fl.Rs)
        @test _lu_err(fl, Dk) < 1e-12

        # A btf = true cache with an active lean plan still extracts.
        cb = _lu_lean_cache(A; btf = true)
        @test cb.factored && cb.numeric == C_NULL
        fb = KW.extract_lu_factors!(KW.LUFactorExtractor{Ti}(), cb)
        @test _lu_err(fb, A) < 1e-12

        # After a lean reject, a multi-block btf = true cache has a KLU source and throws.
        B1 = SparseArrays.sparse([4.0 1 0.5; 1 5 0.3; 0.5 0.3 6])
        A2b = SparseArrays.SparseMatrixCSC{Float64, Ti}(SparseArrays.blockdiag(B1, B1))
        c2b = _lu_lean_cache(A2b; btf = true)
        ex2b = KW.LUFactorExtractor{Ti}()
        @test _lu_err(KW.extract_lu_factors!(ex2b, c2b), A2b) < 1e-12
        A2bad = copy(A2b)
        SparseArrays.nonzeros(A2bad)[1] = 1e-14
        @test PMC.factor!(c2b, A2bad) == PMC.Pivoting.REPLACED
        @test_throws ArgumentError KW.extract_lu_factors!(ex2b, c2b)

        # No factorization at all throws with context.
        ce = KW.KLULinSolveCache(A; btf = false)
        PMC.remember_order!(ce, A)
        @test_throws ArgumentError KW.extract_lu_factors!(KW.LUFactorExtractor{Ti}(), ce)
        PMC.start_sequence!(c)
        @test_throws ArgumentError KW.extract_lu_factors!(ex, c)
    end
end
