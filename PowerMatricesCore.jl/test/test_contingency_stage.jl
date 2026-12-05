const _Z32 = zero(ComplexF32)

# The five-bus network after the arcs `out` open, as a modification from the base network.
_five_bus_modification(label, out) = PMC.NetworkModification(label, _five_bus_outage(out))

# The topology that opens the arcs `k`; the base network when `k` is empty.
function _five_bus_topology(k)
    isempty(k) && return PMC._BASE_NETWORK
    return _five_bus_modification("K", k)
end

# The network after `c` on the topology that opens `k`.
function _five_bus_network(k, c, id = 1)
    topology = _five_bus_topology(k)
    post = _five_bus_modification("K ∪ c", union(k, c))
    return PMC.PostContingencyNetwork(topology, post, id)
end

# Buses connected to reference bus 1 once the arcs `out` open.
function _five_bus_live(core, out)
    live = Set([1])
    grew = true
    while grew
        grew = false
        for e in 1:size(core.BA, 2)
            e in out && continue
            f, t = PMC._arc_ends(core, e)
            if (f in live) != (t in live)
                push!(live, f, t)
                grew = true
            end
        end
    end
    return sort!(collect(live))
end

# Empty caches of changes from the base network and a `ContingencyStageCache` for `core`.
function _five_bus_caches(core)
    return (
        PMC.ContingencyStageCache(2^20, size(core.BA, 1)),
        Dict{PMC.NetworkModification, PMC.WoodburyFactors}(),
        Dict{PMC.NetworkModification, PMC.RowCache{PMC.RowCacheValue}}(),
    )
end

function _five_bus_rows(core, caches, m, nets)
    cache, woodbury, rows = caches
    return @lock core.solver_lock PMC._post_contingency_ptdf_rows!(
        cache, core, woodbury, rows, 2^20, m, nets)
end

@testset "a contingency change adds back to the post-contingency modification" begin
    # Arc 1 partly out on K and fully out after c; arc 3 out on K only; arc 2 out after c.
    topology = PMC.NetworkModification(
        "K",
        [
            PMC.ArcModification(1, -4.0, 0.0, _Z32, _Z32, _Z32, _Z32, 1),
            PMC.ArcModification(3, -8.0, 0.0, _Z32, _Z32, _Z32, _Z32, 1),
        ],
        [PMC.ShuntModification(2, ComplexF32(0.5))],
        false,
    )
    post = PMC.NetworkModification(
        "K ∪ c",
        [
            PMC.ArcModification(1, -10.0, 0.0, _Z32, _Z32, _Z32, _Z32, 2),
            PMC.ArcModification(2, -5.0, 0.0, _Z32, _Z32, _Z32, _Z32, 1),
        ],
        [PMC.ShuntModification(2, ComplexF32(0.5))],
        true,
    )
    change = PMC._contingency_change(post, topology)
    @test change.label == "K ∪ c"
    @test change.is_islanding
    @test [m.arc_index for m in change.arc_modifications] == [1, 2, 3]
    @test [m.delta_b for m in change.arc_modifications] == [-6.0, -5.0, 8.0]
    @test [m.opened for m in change.arc_modifications] == [1, 1, -1]
    @test isempty(change.shunt_modifications)
    merged = PMC._merge_arc_modifications(
        vcat(collect(topology.arc_modifications), collect(change.arc_modifications)),
    )
    @test [(m.arc_index, m.delta_b, m.opened) for m in merged if !PMC._is_zero_change(m)] ==
          [(m.arc_index, m.delta_b, m.opened) for m in post.arc_modifications]
end

@testset "a contingency change holds no negative zeros" begin
    topology = PMC.NetworkModification(
        "K",
        [PMC.ArcModification(3, -1.0, 0.0, _Z32, _Z32, _Z32, _Z32, 1)],
        [PMC.ShuntModification(4, ComplexF32(0.5))],
        false,
    )
    change = PMC._contingency_change(PMC._BASE_NETWORK, topology)
    reopened = only(change.arc_modifications)
    @test reopened.delta_b == 1.0
    @test reopened.delta_shift_injection === 0.0
    @test all(
        y -> y === _Z32,
        (reopened.delta_y11, reopened.delta_y12,
            reopened.delta_y21, reopened.delta_y22),
    )
    @test only(change.shunt_modifications).delta_y === ComplexF32(-0.5)
    @test reopened == PMC.ArcModification(3, 1.0, 0.0, _Z32, _Z32, _Z32, _Z32, -1)
end

@testset "post-contingency networks key by topology and contingency change" begin
    net = _five_bus_network([6], [1], 1)
    relabeled = _five_bus_network([6], [1], 2)
    @test net == relabeled
    @test hash(net) == hash(relabeled)
    @test net.key_hash == hash((net.topology, net.contingency_change))
    @test net != _five_bus_network([6], [2])
    @test !PMC._on_base_topology(net)
    base = _five_bus_network(Int[], [1])
    @test PMC._on_base_topology(base)
    @test base.contingency_change === base.post_contingency
    # A topology equal to the base network under another label is stored as the base network.
    unlabeled = PMC.NetworkModification("generators out", PMC.ArcModification[])
    relabeled_base = PMC.PostContingencyNetwork(unlabeled, base.post_contingency, 2)
    @test PMC._on_base_topology(relabeled_base)
    @test relabeled_base.topology === PMC._BASE_NETWORK
    @test relabeled_base == base
    @test hash(relabeled_base) == hash(base)
    @test_throws MethodError PMC.PostContingencyNetwork(
        net.topology, net.post_contingency, net.contingency_change, 1)
end

# (arcs out on K, contingency arcs)
const _FIVE_BUS_STAGED_CASES = [
    ([6], [1]),
    ([6], [2]),
    ([1], [6]),
    ([6], [4]),
    ([2], [3, 5]),
    ([1, 6], [2, 3]),
]

@testset "five-bus staged rows match a dense post-outage PTDF" begin
    core = _five_bus_core()
    n_arc = size(core.BA, 2)
    caches = _five_bus_caches(core)
    nets = [_five_bus_network(k, c) for (k, c) in _FIVE_BUS_STAGED_CASES]
    for m in 1:n_arc
        rows = _five_bus_rows(core, caches, m, nets)
        @test length(rows) == length(nets)
        for ((k, c), row) in zip(_FIVE_BUS_STAGED_CASES, rows)
            out = union(k, c)
            expected = _five_bus_dense_ptdf(core, out, _five_bus_live(core, out))
            @test row ≈ expected[m, :] atol = 1e-12
        end
    end
    cache, woodbury, _ = caches
    @test length(PMC.get_contingency_factor_cache(cache)) == length(nets)
    @test Set(keys(woodbury)) == Set(n.topology for n in nets)
    @test length(PMC.get_network_row_caches(cache)) == length(nets)
end

@testset "five-bus base-topology rows are the modification's rows bit for bit" begin
    core = _five_bus_core()
    caches = _five_bus_caches(core)
    net = _five_bus_network(Int[], [2, 3])
    _, woodbury, row_caches = caches
    for m in 1:size(core.BA, 2)
        row = only(_five_bus_rows(core, caches, m, [net]))
        plan = PMC._modification_row_plan(
            Dict{PMC.NetworkModification, PMC.WoodburyFactors}(), core, m,
            net.contingency_change)
        @test isequal(row, only(PMC._rows_from_plans(core, m, (plan,))))
    end
    @test isempty(PMC.get_contingency_factor_cache(caches[1]))
    @test keys(woodbury) == Set([net.contingency_change])
    @test keys(row_caches) == Set([net.contingency_change])
end

@testset "the five-bus base-solve cache is bounded and evicts the least recently used solve" begin
    core = _five_bus_core()
    n_bus = size(core.BA, 1)
    cache = PMC.ContingencyStageCache(2 * n_bus * sizeof(Float64), n_bus)
    B = _five_bus_laplacian(core, Int[])
    X = zeros(n_bus, n_bus)
    X[2:end, 2:end] = inv(B[2:end, 2:end])
    for (p, q) in ((2, 3), (4, 2), (3, 2), (3, 5))
        base_solve = @lock core.solver_lock PMC._cached_base_solve!(cache, core, p, q)
        a, b = minmax(p, q)
        @test base_solve ≈ X[:, a] .- X[:, b] atol = 1e-12
    end
    @test Set(keys(PMC.get_base_solve_cache(cache))) == Set([(2, 3), (3, 5)])
    last_use = PMC.get_base_solve_last_use(cache)
    @test Set(keys(last_use)) == Set([(2, 3), (3, 5)])
    @test last_use[(2, 3)] < last_use[(3, 5)]
    stats =
        PMC.cache_statistics(cache, Dict{PMC.NetworkModification, PMC.WoodburyFactors}(),
            Dict{PMC.NetworkModification, PMC.RowCache{PMC.RowCacheValue}}())
    @test stats.base_solves ==
          (; entries = 2, bytes = 2 * n_bus * sizeof(Float64), hits = 1,
        misses = 3)
    tiny = PMC.ContingencyStageCache(n_bus * sizeof(Float64) - 1, n_bus)
    @lock core.solver_lock PMC._cached_base_solve!(tiny, core, 2, 3)
    @test isempty(PMC.get_base_solve_cache(tiny))
end

@testset "a zero base-solve cache bound caches nothing and a negative one is rejected" begin
    core = _five_bus_core()
    n_bus = size(core.BA, 1)
    off = PMC.ContingencyStageCache(0, n_bus)
    @lock core.solver_lock PMC._cached_base_solve!(off, core, 2, 3)
    @test isempty(PMC.get_base_solve_cache(off))
    @test_throws ArgumentError PMC.ContingencyStageCache(-1, n_bus)
end

@testset "emptying network entries keeps the base solves; clearing empties all" begin
    core = _five_bus_core()
    caches = _five_bus_caches(core)
    cache, woodbury, row_caches = caches
    nets = [_five_bus_network([6], [1]), _five_bus_network([1], [6]),
        _five_bus_network(Int[], [2])]
    _five_bus_rows(core, caches, 3, nets)
    stats = PMC.cache_statistics(cache, woodbury, row_caches)
    @test stats.base_factors.entries == 3
    @test stats.contingency_factors.entries == 2
    @test stats.rows.entries == 3
    @test stats.rows.bytes == 3 * size(core.BA, 1) * sizeof(Float64)
    @test stats.base_solves.entries > 0
    @test stats.base_solves.misses == stats.base_solves.entries
    base_solves = stats.base_solves
    PMC._empty_network_entries!(cache)
    @test isempty(PMC.get_contingency_factor_cache(cache))
    @test isempty(PMC.get_network_row_caches(cache))
    @test PMC.cache_statistics(cache, woodbury, row_caches).base_solves == base_solves
    # The second build solves nothing the first one cached.
    _five_bus_rows(core, caches, 3, nets[1:2])
    again = PMC.cache_statistics(cache, woodbury, row_caches).base_solves
    @test again.misses == base_solves.misses
    @test again.hits > base_solves.hits
    PMC.clear_caches!(cache)
    @test PMC.cache_statistics(cache, woodbury, row_caches).base_solves ==
          (; entries = 0, bytes = 0, hits = 0, misses = 0)
    @test isempty(PMC.get_contingency_factor_cache(cache))
    @test isempty(PMC.get_base_solve_last_use(cache))
    @test iszero(cache.base_solve_clock)
end
