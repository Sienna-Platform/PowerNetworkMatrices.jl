import SparseArrays
import LinearAlgebra
import Random

# `n_islands` rings of `n` buses with chords, one reference bus for each ring. With two rings,
# the last arc joins the two reference buses. Arc 3 has a zero susceptance.
function _pad_network(rng, n, n_islands; negative_arc = 0, extra_ref = false)
    from, to, b = Int[], Int[], Float64[]
    for isl in 1:n_islands
        off = (isl - 1) * n
        for i in 1:n
            push!(from, off + i)
            push!(to, off + mod1(i + 1, n))
            push!(b, 1 + rand(rng))
        end
        for _ in 1:n
            f, t = rand(rng, 1:n, 2)
            f == t && continue
            push!(from, off + f)
            push!(to, off + t)
            push!(b, 1 + rand(rng))
        end
    end
    refs = [(isl - 1) * n + 1 for isl in 1:n_islands]
    if n_islands == 2
        push!(from, refs[1])
        push!(to, refs[2])
        push!(b, 1.0)
    end
    b[3] = 0.0
    iszero(negative_arc) || (b[negative_arc] = -b[negative_arc])
    extra_ref && push!(refs, n ÷ 2)
    nb, na = n * n_islands, length(from)
    A = SparseArrays.sparse(
        repeat(1:na, 2), vcat(from, to), vcat(fill(Int8(1), na), fill(Int8(-1), na)),
        na, nb,
    )
    BA = SparseArrays.sparse(
        vcat(from, to), repeat(1:na, 2), vcat(b, -b), nb, na,
    )
    SparseArrays.dropzeros!(BA)
    valid = setdiff(1:nb, refs)
    ABA = (BA * SparseArrays.sparse(Float64.(A)))[valid, valid]
    return (; A, BA, valid, ABA)
end

function _pad_reference(net)
    X = Matrix(net.ABA) \ Matrix(net.BA[net.valid, :])
    Af = Matrix(net.A[:, net.valid])
    return [LinearAlgebra.dot(Af[e, :], X[:, e]) for e in axes(X, 2)]
end

# Plain KLU factors: BTF splits an island network into several blocks.
function _pad_cache(::Val{:plain}, ABA)
    c = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.factor!(c, ABA)
    return c
end

# The factorization of a virtual matrix: a static order, one block for any network.
function _pad_cache(::Val{:created}, ABA)
    return PMC._create_factorization(PMC.KLUSolver(), ABA)
end

function _pad_cache(::Val{:lean}, ABA)
    c = PMC.LinearSolverCache(PMC.KLUSolver(), ABA; single_block = true)
    PMC.remember_order!(c, ABA)
    @assert PMC.factor!(c, ABA) == PMC.Pivoting.REUSED
    return c
end

_pad_cache(::Val{:aa}, ABA) = PMC._create_factorization(PMC.AppleAccelerateLUSolver(), ABA)

# The lean factorization is one block, so it has no two-island case.
function _pad_cases()
    cases = [(:plain, 1), (:plain, 2), (:lean, 1), (:created, 1), (:created, 2)]
    if Sys.isapple()
        append!(cases, [(:aa, 1), (:aa, 2)])
    end
    return cases
end

@testset "_get_PTDF_A_diag against the dense inverse ($kind, $n_islands islands)" for (
    kind,
    n_islands,
) in _pad_cases()

    # About 140 arcs for each island: more than one block of columns.
    net = _pad_network(Random.MersenneTwister(11), 70, n_islands)
    K = _pad_cache(Val(kind), net.ABA)
    @test PMC.supports_half_solves(K) ==
          (kind == :created || (kind != :aa && n_islands == 1))
    ref = _pad_reference(net)
    got = PMC._get_PTDF_A_diag(K, net.BA, net.A, net.valid)
    @test got ≈ ref atol = 1e-12 rtol = 0
    # An arc with a zero susceptance has an empty column of BA, and the arc between the two
    # reference buses has no entry in A.
    @test iszero(got[3])
    n_islands == 2 && @test iszero(got[end])
end

@testset "_get_PTDF_A_diag: the dense-block path and the cache stay unchanged" begin
    net = _pad_network(Random.MersenneTwister(12), 70, 2)
    K = _pad_cache(Val(:plain), net.ABA)
    blocks = PMC._ptdf_a_diag_blocks(K, net.BA, net.A, net.valid)
    @test blocks ≈ _pad_reference(net) atol = 1e-12 rtol = 0
    epoch = K.value_epoch
    PMC._get_PTDF_A_diag(K, net.BA, net.A, net.valid)
    @test K.value_epoch == epoch
    b = ones(size(net.ABA, 1))
    @test net.ABA * PMC.solve!(K, copy(b)) ≈ b
end

# The arc `negative_arc` has a negative susceptance. With `extra_ref`, one island has two
# reference buses, so its ABA matrix has fewer rows than its buses minus one.
@testset "_get_PTDF_A_diag: $label" for (label, kwargs) in (
    ("negative susceptance", (; negative_arc = 5)),
    ("two reference buses in one island", (; extra_ref = true)),
)
    net = _pad_network(Random.MersenneTwister(13), 70, 1; kwargs...)
    ref = _pad_reference(net)
    for kind in (:plain, :lean, :created)
        K = _pad_cache(Val(kind), net.ABA)
        got = PMC._get_PTDF_A_diag(K, net.BA, net.A, net.valid)
        @test got ≈ ref atol = 1e-12 rtol = 0
    end
end

@testset "_get_PTDF_A_diag: a cache without a factor is an error" begin
    A = SparseArrays.sparse(Int8[1 -1 0; 0 1 -1])
    BA = SparseArrays.sparse([2.0 0.0; -2.0 3.0; 0.0 -3.0])
    ABA = (BA * A)[2:3, 2:3]
    unfactored = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    @test_throws ErrorException PMC._get_PTDF_A_diag(unfactored, BA, A, [2, 3])
end

@testset "_ptdf_a_diag_blocks: one dense block for all arcs" begin
    n = 500
    n_arcs = 40 * PMC.PTDF_A_DIAG_BLOCK_WIDTH
    from = [mod1(e, n) for e in 1:n_arcs]
    to = [mod1(e + 1 + 7 * div(e - 1, n), n) for e in 1:n_arcs]
    A = SparseArrays.sparse(
        [1:n_arcs; 1:n_arcs], [from; to], [ones(Int8, n_arcs); -ones(Int8, n_arcs)],
        n_arcs, n,
    )
    BA = SparseArrays.sparse(transpose(Float64.(A)))
    valid = collect(2:n)
    ABA = (BA * A)[valid, valid]
    K = PMC.LinearSolverCache(PMC.KLUSolver(), ABA)
    PMC.factor!(K, ABA)
    PMC._ptdf_a_diag_blocks(K, BA, A, valid)
    block = sizeof(Float64) * length(valid) * PMC.PTDF_A_DIAG_BLOCK_WIDTH
    inputs = Base.summarysize(BA) + Base.summarysize(A)
    @test (@allocated PMC._ptdf_a_diag_blocks(K, BA, A, valid)) < 3 * block + 3 * inputs
end
