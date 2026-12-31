import SparseArrays
import SparseArrays: SparseMatrixCSC, nonzeros, rowvals, getcolptr, nnz
import LinearAlgebra: norm
import Random

const KW = PNM.KLUWrapper

function _lean_convection_diffusion(m; c = 0.3)
    T = SparseArrays.spdiagm(
        0 => fill(2.0, m), 1 => fill(-1.0 + c, m - 1), -1 => fill(-1.0 - c, m - 1),
    )
    Im = SparseArrays.sparse(1.0 * I, m, m)
    return kron(Im, T) + kron(T, Im)
end

# Full 2n polar Jacobian [dP/dθ dP/d|V|; dQ/dθ dQ/d|V|] of `Y` at `V`, with a pattern that
# does not depend on `V` (explicit zeros kept) and bus 1's rows replaced by identity rows.
function _lean_polar_jacobian(Y::SparseMatrixCSC, V::Vector{ComplexF64})
    n = size(Y, 1)
    Ibus = Y * V
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    function push4!(i, j, da, dm)
        append!(rows, (i, n + i, i, n + i))
        append!(cols, (j, j, n + j, n + j))
        append!(vals, (real(da), imag(da), real(dm), imag(dm)))
        return
    end
    for j in 1:n, e in SparseArrays.nzrange(Y, j)
        i = rowvals(Y)[e]
        y = ComplexF64(nonzeros(Y)[e])
        push4!(i, j, -im * V[i] * conj(y * V[j]), V[i] * conj(y * V[j] / abs(V[j])))
    end
    for i in 1:n
        push4!(i, i, im * V[i] * conj(Ibus[i]), conj(Ibus[i]) * V[i] / abs(V[i]))
    end
    J = SparseArrays.sparse(rows, cols, vals, 2n, 2n)
    for e in eachindex(rowvals(J))
        r = rowvals(J)[e]
        if r == 1 || r == n + 1
            J.nzval[e] = 0.0
        end
    end
    J[1, 1] = 1.0
    J[n + 1, n + 1] = 1.0
    return J
end

function _lean_jacobians(sys; nsteps = 4, seed = 1)
    Y = PNM.Ybus(sys).data
    n = size(Y, 1)
    rng = Random.Xoshiro(seed)
    J0 = _lean_polar_jacobian(Y, ones(ComplexF64, n))
    steps = [
        _lean_polar_jacobian(
            Y, (1.0 .+ 0.03 .* randn(rng, n)) .* cis.(0.1 .* randn(rng, n)),
        ) for _ in 1:nsteps
    ]
    @assert all(J -> getcolptr(J) == getcolptr(J0) && rowvals(J) == rowvals(J0), steps)
    return J0, steps
end

function _lean_perturbed(A, rng; scale = 0.1)
    B = copy(A)
    nonzeros(B) .*= 1.0 .+ scale .* (rand(rng, nnz(B)) .- 0.5)
    return B
end

# KLU (Int32, btf off) factor of A0, then klu_refactor on A1 with A0's pivot order:
# the reference the lean kernel reproduces. Returns the unscaled factors as sparse
# matrices in pivot space, plus a klu_solve of b.
function _klu_static_reference(A0, A1, b)
    n = size(A0, 1)
    ap = Int32.(getcolptr(A0) .- 1)
    ai = Int32.(rowvals(A0) .- 1)
    common = Ref(KW.KluCommon())
    KW.klu_defaults!(common)
    common[].btf = Cint(0)
    sym = GC.@preserve ap ai KW.klu_analyze(Int32(n), pointer(ap), pointer(ai), common)
    x0 = copy(nonzeros(A0))
    num = GC.@preserve ap ai x0 KW.klu_factor(
        pointer(ap), pointer(ai), pointer(x0), sym, common,
    )
    x1 = copy(nonzeros(A1))
    refactored = GC.@preserve ap ai x1 KW.klu_refactor(
        pointer(ap), pointer(ai), pointer(x1), sym, num, common,
    )
    @assert refactored == 1
    head = unsafe_load(Ptr{KW.KluNumericHead{Cint}}(num))
    lp = Vector{Cint}(undef, n + 1)
    li = Vector{Cint}(undef, head.lnz)
    lx = Vector{Float64}(undef, head.lnz)
    up = Vector{Cint}(undef, n + 1)
    ui = Vector{Cint}(undef, head.unz)
    ux = Vector{Float64}(undef, head.unz)
    rs = Vector{Float64}(undef, n)
    p = Vector{Cint}(undef, n)
    q = Vector{Cint}(undef, n)
    extracted = GC.@preserve lp li lx up ui ux p q rs KW.klu_extract(
        num, sym, pointer(lp), pointer(li), pointer(lx), pointer(up), pointer(ui),
        pointer(ux), Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL),
        pointer(p), pointer(q), pointer(rs), Ptr{Cint}(C_NULL), common,
    )
    @assert extracted == 1
    x = copy(b)
    solved = GC.@preserve x KW.klu_solve(sym, num, Cint(n), Cint(1), pointer(x), common)
    @assert solved == 1
    KW.klu_free_numeric!(Ref(num), common)
    KW.klu_free_symbolic!(Ref(sym), common)
    L = SparseMatrixCSC(n, n, Int.(lp) .+ 1, Int.(li) .+ 1, lx)
    U = SparseMatrixCSC(n, n, Int.(up) .+ 1, Int.(ui) .+ 1, ux)
    # KLU factors the row-scaled matrix; the unscaled factors on the same order are
    # (D L D⁻¹, D U), with D the row scales in pivot order.
    D = SparseArrays.spdiagm(0 => rs)
    Dinv = SparseArrays.spdiagm(0 => 1.0 ./ rs)
    return (L = D * L * Dinv, U = D * U, x = x, p = Int.(p) .+ 1, q = Int.(q) .+ 1)
end

_lean_plan_hash(plan) = hash(Tuple(getfield(plan, f) for f in fieldnames(typeof(plan))))

_lean_refactor_alloc(vals, plan, x) = @allocated KW.lean_refactor!(vals, plan, x)
_lean_solve_alloc(b, plan, vals) = @allocated KW.lean_solve!(b, plan, vals)

const _LEAN_SYS14 = PSB.build_system(PSB.PSITestSystems, "c_sys14")
const _LEAN_SYS2000 =
    PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")

@testset "lean plan pairs the bus columns of a polar Jacobian" begin
    J0, _ = _lean_jacobians(_LEAN_SYS14; nsteps = 1)
    plan = KW._build_lean_plan(J0)
    @test 0x01 in plan.lkind
    @test 0x01 in plan.ukind
end

@testset "_factor_stats" begin
    J0, _ = _lean_jacobians(_LEAN_SYS14; nsteps = 1)
    for A in (J0, _lean_convection_diffusion(30))
        n = size(A, 1)
        stats = KW._factor_stats(klu_factored(A))
        @test stats.lnz >= n && stats.unz >= n
        @test stats.flops > 0
        @test stats.nblocks >= 1
        # With BTF off the counts must match the lean plan's flat pattern.
        cache = PNM.KLULinSolveCache(A)
        cache.common[].btf = Cint(0)
        fresh_factor!(cache, A)
        flat = KW._factor_stats(cache)
        @test flat.nblocks == 1 && iszero(flat.nzoff)
        vals = KW.LeanLUValues(KW._build_lean_plan(A))
        @test flat.lnz + flat.unz - n == length(vals.l) + length(vals.u) + n
    end
    A32 = SparseMatrixCSC{Float64, Int32}(_lean_convection_diffusion(10))
    @test KW._factor_stats(klu_factored(A32)).flops > 0
    @test_throws ErrorException KW._factor_stats(PNM.KLULinSolveCache(A32))
end

@testset "KLU struct layout: mirrored header fields match klu_extract" begin
    B1 = [4.0 1.0 0.0 1.0; 1.0 4.0 1.0 0.0; 0.0 1.0 4.0 1.0; 1.0 0.0 1.0 4.0]
    B2 = [3.0 1.0 1.0; 1.0 3.0 0.0; 1.0 0.0 3.0]
    A = SparseArrays.blockdiag(
        SparseArrays.sparse(B1), SparseArrays.sparse(B2),
        SparseArrays.sparse(fill(5.0, 1, 1)),
    )
    A[1, 5] = 1.0
    A[2, 8] = 2.0
    A[5, 8] = 1.0
    A32 = SparseMatrixCSC{Float64, Int32}(A)
    n = size(A32, 1)
    cache = klu_factored(A32)
    shead = unsafe_load(Ptr{KW.KluSymbolicHead{Int32}}(cache.symbolic))
    nhead = unsafe_load(Ptr{KW.KluNumericHead{Int32}}(cache.numeric))

    # Buffers sized for a dense factor, so a wrong header cannot overrun them.
    cap = n * n + n
    lp = zeros(Cint, n + 1)
    li = zeros(Cint, cap)
    lx = zeros(Cdouble, cap)
    up = zeros(Cint, n + 1)
    ui = zeros(Cint, cap)
    ux = zeros(Cdouble, cap)
    fp = zeros(Cint, n + 1)
    fi = zeros(Cint, cap)
    fx = zeros(Cdouble, cap)
    r = zeros(Cint, n + 1)
    ok = GC.@preserve lp li lx up ui ux fp fi fx r KW.klu_extract(
        reinterpret(KW.NumericPtr32, cache.numeric),
        reinterpret(KW.SymbolicPtr32, cache.symbolic),
        pointer(lp), pointer(li), pointer(lx),
        pointer(up), pointer(ui), pointer(ux),
        pointer(fp), pointer(fi), pointer(fx),
        Ptr{Cint}(C_NULL), Ptr{Cint}(C_NULL), Ptr{Cdouble}(C_NULL), pointer(r),
        cache.common,
    )
    @test ok == 1

    nblocks = Int(shead.nblocks)
    @test nblocks > 1
    @test shead.n == n && nhead.n == n
    @test shead.nz == SparseArrays.nnz(A32)
    @test nhead.nblocks == shead.nblocks
    @test r[nblocks + 1] == n
    @test nhead.lnz == lp[n + 1]
    @test nhead.unz == up[n + 1]
    @test shead.nzoff == fp[n + 1]
    @test nhead.lnz >= n && nhead.unz >= n
end

@testset "Lean LU matches KLU on its frozen order" begin
    J0, steps = _lean_jacobians(_LEAN_SYS2000)
    rng = Random.Xoshiro(7)
    cd = _lean_convection_diffusion(60)
    # KLU factors the row-scaled matrix and the lean kernel the unscaled one, so their
    # roundings differ; element growth (|L| up to ~500 on the flat-start order of the
    # perturbed Jacobians) amplifies that to ~1e-10 in the factors and ~2e-11 in the
    # solves. The lean backward error is no worse than KLU's.
    cases = [
        ("ACTIVSg2000 J", J0, steps, 1e-9, 3e-11),
        ("convection-diffusion", cd, [_lean_perturbed(cd, rng) for _ in 1:4], 1e-12, 1e-12),
    ]
    for (label, A0, seq, ftol, xtol) in cases
        @testset "$label" begin
            plan = KW._build_lean_plan(A0)
            vals = KW.LeanLUValues(plan)
            @test plan.rcond0 > 0
            for A1 in seq
                b = randn(rng, size(A0, 1))
                ratio, _ = KW.lean_refactor!(vals, plan, nonzeros(A1))
                @test ratio >= KW.LEAN_REJECT_RATIO * plan.rcond0
                @test all(iszero, vals.work)
                ref = _klu_static_reference(A0, A1, b)
                @test ref.p == plan.p && ref.q == plan.q
                (; L, U) = KW._lean_factors(plan, vals)
                @test norm(L - ref.L) <= ftol * norm(ref.L)
                @test norm(U - ref.U) <= ftol * norm(ref.U)
                Ap = A1[plan.p, plan.q]
                @test norm(Ap - L * U) <= 1e-13 * norm(Ap)
                @test norm(Ap - L * U) <= 2 * norm(Ap - ref.L * ref.U)
                x = KW.lean_solve!(copy(b), plan, vals)
                @test norm(x - ref.x) <= xtol * norm(ref.x)
                @test norm(A1 * x - b) <= 1e-9 * norm(b)
            end
            A1 = seq[end]
            b = randn(rng, size(A0, 1))
            @test iszero(_lean_refactor_alloc(vals, plan, nonzeros(A1)))
            @test iszero(_lean_solve_alloc(b, plan, vals))
        end
    end
end

@testset "Lean LU rejects zero and non-finite pivots" begin
    A = _lean_convection_diffusion(8)
    plan = KW._build_lean_plan(A)
    vals = KW.LeanLUValues(plan)
    @test KW.lean_refactor!(vals, plan, zeros(nnz(A))) == (0.0, false)
    @test all(iszero, vals.work)
    bad = copy(nonzeros(A))
    bad[1] = NaN
    @test KW.lean_refactor!(vals, plan, bad) == (0.0, false)
    @test all(iszero, vals.work)
    bad[1] = Inf
    @test KW.lean_refactor!(vals, plan, bad) == (0.0, false)
    @test first(KW.lean_refactor!(vals, plan, nonzeros(A))) ≈ plan.rcond0
    @test_throws DimensionMismatch KW.lean_refactor!(vals, plan, zeros(3))
    @test_throws PNM.LinearAlgebra.SingularException KW._build_lean_plan(
        SparseArrays.spzeros(3, 3),
    )
end

# Structurally nonsymmetric, diagonally dominant, irreducible (has a full cycle).
function _lean_random_matrix(rng, n, ::Type{Ti}) where {Ti}
    A =
        SparseArrays.sprand(rng, n, n, 4 / n) +
        SparseArrays.spdiagm(1 => ones(n - 1), -(n - 1) => ones(1)) +
        SparseArrays.spdiagm(0 => fill(10.0, n))
    return SparseMatrixCSC{Float64, Ti}(A)
end

@testset "Lean LU refactor and solve match KLU ($Ti indices)" for Ti in (Int32, Int64)
    rng = Random.MersenneTwister(1)
    n = 300
    A = _lean_random_matrix(rng, n, Ti)
    plan = KW._build_lean_plan(A)
    vals = KW.LeanLUValues(plan)
    cache = PNM.KLULinSolveCache(A)
    fresh_factor!(cache, A)
    b = randn(rng, n)
    for _ in 1:5
        A2 = copy(A)
        nonzeros(A2) .*= 1 .+ 0.2 .* randn(rng, nnz(A2))
        @test first(KW.lean_refactor!(vals, plan, nonzeros(A2))) >= 1e-3
        x = KW.lean_solve!(copy(b), plan, vals)
        PNM.factor!(cache, A2)
        @test x ≈ PNM.solve!(cache, copy(b)) rtol = 1e-10
        @test all(iszero, vals.work)
    end
    @test_throws DimensionMismatch KW.lean_solve!(zeros(3), plan, vals)
end

@testset "Lean LU on reducible and block-diagonal matrices" begin
    U = SparseArrays.spdiagm(0 => fill(2.0, 5), 1 => ones(4))
    planU = KW._build_lean_plan(U)
    valsU = KW.LeanLUValues(planU)
    KW.lean_refactor!(valsU, planU, nonzeros(U))
    @test KW.lean_solve!(ones(5), planU, valsU) ≈ U \ ones(5)
    A = _lean_random_matrix(Random.MersenneTwister(3), 50, Int64)
    D = SparseArrays.blockdiag(A, A)
    planD = KW._build_lean_plan(D)
    valsD = KW.LeanLUValues(planD)
    KW.lean_refactor!(valsD, planD, nonzeros(D))
    @test KW.lean_solve!(ones(100), planD, valsD) ≈ D \ ones(100)
end

function _lean_task(plan, A0, t)
    vals = KW.LeanLUValues(plan)
    rng = Random.Xoshiro(t)
    out = Float64[]
    for _ in 1:20
        A1 = _lean_perturbed(A0, rng)
        KW.lean_refactor!(vals, plan, nonzeros(A1))
        append!(out, KW.lean_solve!(ones(size(A0, 1)), plan, vals))
    end
    return out
end

@testset "One lean plan shared by concurrent tasks" begin
    A0 = _lean_convection_diffusion(40)
    plan = KW._build_lean_plan(A0)
    h = _lean_plan_hash(plan)
    serial = [_lean_task(plan, A0, t) for t in 1:4]
    tasks = [Threads.@spawn _lean_task(plan, A0, t) for t in 1:4]
    @test fetch.(tasks) == serial
    @test _lean_plan_hash(plan) == h

    # The test worker runs one thread; repeat on four real threads in a subprocess.
    script = """
    using PowerNetworkMatrices, SparseArrays, LinearAlgebra, Random
    const KW = PowerNetworkMatrices.KLUWrapper
    m = 40
    T = spdiagm(0 => fill(2.0, m), 1 => fill(-0.7, m - 1), -1 => fill(-1.3, m - 1))
    A0 = kron(sparse(1.0I, m, m), T) + kron(T, sparse(1.0I, m, m))
    plan = KW._build_lean_plan(A0)
    phash(p) = hash(Tuple(getfield(p, f) for f in fieldnames(typeof(p))))
    h = phash(plan)
    function run(t)
        vals = KW.LeanLUValues(plan)
        rng = Xoshiro(t)
        out = Float64[]
        for _ in 1:200
            A1 = copy(A0)
            nonzeros(A1) .*= 1.0 .+ 0.1 .* (rand(rng, nnz(A1)) .- 0.5)
            KW.lean_refactor!(vals, plan, nonzeros(A1))
            append!(out, KW.lean_solve!(ones(size(A0, 1)), plan, vals))
        end
        return out
    end
    serial = [run(t) for t in 1:4]
    par = fetch.([Threads.@spawn run(t) for t in 1:4])
    println("nthreads=", Threads.nthreads(), " same=", par == serial, " hash=", phash(plan) == h)
    """
    project = "--project=$(Base.active_project())"
    cmd = `$(Base.julia_cmd()) -t 4 --startup-file=no $project -e $script`
    output = read(ignorestatus(cmd), String)
    @test occursin("nthreads=4 same=true hash=true", output)
end
