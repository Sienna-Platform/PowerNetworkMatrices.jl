import LinearAlgebra

# Signed DC Laplacian of the network `mods` takes the base network to.
function _signed_laplacian(core, mods)
    n_bus = size(core.BA, 1)
    B = zeros(n_bus, n_bus)
    for e in 1:size(core.BA, 2)
        b =
            core.arc_susceptance_signs[e] *
            PNM._post_modification_susceptance(core.arc_susceptances, e, mods)
        f, t = PMC._arc_ends(core, e)
        B[f, f] += b
        B[t, t] += b
        B[f, t] -= b
        B[t, f] -= b
    end
    return B
end

# Largest entry of `B̃ + U D Uᵀ − B_post` on the buses live after the change, where `B̃` is the
# Schur complement of the starting network's live block onto them and `post` takes the base
# network to the network after the change.
function _basis_identity_error(core, basis, start, start_labels, post, post_labels)
    n_bus = size(core.BA, 1)
    refs = PNM.get_ref_bus_position(core)
    live_start = PMC._live_buses(start_labels, refs, n_bus)
    live_post = PMC._live_buses(post_labels, refs, n_bus)
    L = findall(live_post)
    X = findall(live_start .& .!live_post)
    B_start = _signed_laplacian(core, start)
    B_tilde = B_start[L, L]
    if !isempty(X)
        B_tilde -= B_start[L, X] * (B_start[X, X] \ B_start[X, L])
    end
    U = zeros(n_bus, length(basis))
    for j in 1:length(basis)
        U[basis.p[j], j] += basis.scale[j]
        U[basis.q[j], j] -= basis.scale[j]
    end
    B_post = _signed_laplacian(core, post)
    return maximum(abs, B_tilde + U[L, :] * basis.D * U[L, :]' - B_post[L, L])
end

# Arc-form columns are `ν_e = BA[:, e] / arc_sus[e]` in the change's order and `D` is the
# diagonal of signed susceptance changes.
function _test_arc_form_columns(core, basis, change)
    kept = [m for m in change if !iszero(m.delta_b)]
    @test length(basis) == length(kept)
    for (j, m) in enumerate(kept)
        e = m.arc_index
        column = zeros(size(core.BA, 1))
        column[basis.p[j]] += basis.scale[j]
        column[basis.q[j]] -= basis.scale[j]
        @test column ≈ Vector(core.BA[:, e]) / core.arc_susceptances[e]
        @test basis.scale[j] == core.arc_susceptance_signs[e]
    end
    signed_delta_b = [core.arc_susceptance_signs[m.arc_index] * m.delta_b for m in kept]
    @test basis.D == LinearAlgebra.diagm(signed_delta_b)
end

# The base solves `(p, q) -> B⁻¹(e_min − e_max)` of `vmodf`'s base-solve cache, read under
# the core's `solver_lock` as every `ContingencyStageCache` function requires.
function _base_solve(vmodf)
    core = PNM.get_core(vmodf)
    cache = PNM.get_contingency_stage_cache(vmodf)
    return (p, q) -> @lock core.solver_lock PMC._cached_base_solve!(cache, core, p, q)
end

# (components out, minimal rank, arc form)
const _CORRIDOR_RANKS = [
    (["s15"], 1, true),
    (["L24"], 1, true),
    (["L56", "s15", "s67"], 1, false),
    (["s15", "s83", "s92"], 2, false),
    (["s15", "L56", "s67", "L78", "s83", "L79", "s92"], 2, false),
    (["L12", "L23", "L13"], 2, false),
    (["L78", "s83"], 1, false),
]

@testset "the basis has the minimal rank of the change and reproduces it" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    for (names, rank, arc_form) in _CORRIDOR_RANKS
        mods = PNM._arc_modification_vector(
            NetworkModification(vmodf, sys, _out_set(sys, names)))
        n_bus = size(core.BA, 1)
        labels = PNM._post_contingency_bus_labels(core.BA, core.arc_susceptances, mods,
            n_bus)
        live = PMC._live_buses(labels, PNM.get_ref_bus_position(core), n_bus)
        basis = PMC._woodbury_basis(core, PNM.ArcModification[], fill(true, n_bus), mods,
            live)
        @test length(basis) == rank
        @test basis.arc_form == arc_form
        @test length(basis) <= length(mods)
        @test _basis_identity_error(core, basis, PNM.ArcModification[], Int[], mods,
            labels) < 1e-10
        arc_form && _test_arc_form_columns(core, basis, mods)
    end
end

# (components out on the starting network, components the change adds, minimal rank, arc form)
const _CORRIDOR_CONTINGENCY_CHANGES = [
    (["s15"], ["L24"], 1, true),
    (["L56", "s15", "s67"], ["L78", "s83"], 1, false),
]

@testset "the basis reproduces a change on a starting network" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    n_bus = size(core.BA, 1)
    for (start_names, change_names, rank, arc_form) in _CORRIDOR_CONTINGENCY_CHANGES
        topology = NetworkModification(vmodf, sys, _out_set(sys, start_names))
        post = NetworkModification(vmodf, sys, _out_set(sys, [start_names; change_names]))
        change = PNM._arc_modification_vector(PMC._contingency_change(post, topology))
        start = PNM._arc_modification_vector(topology)
        start_labels = PNM._post_contingency_bus_labels(core.BA, core.arc_susceptances,
            start, n_bus)
        post_labels = PNM._post_contingency_bus_labels(core.BA, core.arc_susceptances,
            PNM._arc_modification_vector(post), n_bus)
        refs = PNM.get_ref_bus_position(core)
        basis =
            PMC._woodbury_basis(core, start, PMC._live_buses(start_labels, refs, n_bus),
                change, PMC._live_buses(post_labels, refs, n_bus))
        @test length(basis) == rank
        @test basis.arc_form == arc_form
        @test _basis_identity_error(core, basis, start, start_labels,
            PNM._arc_modification_vector(post), post_labels) < 1e-10
        arc_form && _test_arc_form_columns(core, basis, change)
    end
end

@testset "arc-form factors equal the per-arc assembly bit for bit" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = VirtualPTDF(sys)
    core = PNM.get_core(vptdf)
    for names in (["Line3"], ["Line5", "Line9"])
        mods = PNM._arc_modification_vector(
            NetworkModification(vptdf, sys, _out_set(sys, names)))
        basis_factors = PNM._compute_woodbury_factors(core, mods)
        per_arc_factors = PNM.with_solver(core.K, core.work_ba_col, core.temp_data,
            core.solver_lock) do K, w, t
            PNM._woodbury_factors_from_Z(
                PMC._base_woodbury_columns(core, K, w, length(t), mods),
                PMC._arc_form_basis(core, mods), core.BA, core.arc_susceptance_signs,
                core.arc_susceptances, mods, PNM._arcs_fully_opened(core, mods);
                post_labels = Int[], reference_labels = Int[])
        end
        @test basis_factors.basis.arc_form
        @test _bitwise_equal(basis_factors.Z, per_arc_factors.Z) &&
              _bitwise_equal(basis_factors.W_inv, per_arc_factors.W_inv)
    end
end

@testset "minimal-rank rows match rebuilt systems" begin
    for (names, rank, _) in _CORRIDOR_RANKS
        sys = _node_breaker_corridor()
        vmodf = VirtualMODF(VirtualPTDF(sys), sys)
        islands, n_islands =
            _checked_reference_islands(vmodf, sys, _node_breaker_corridor, names)
        ts = TopologySequence(vmodf, sys, [_out_set(sys, names)])
        arcs = PNM.get_arc_axis(vmodf)
        rows = Dict(a => get_topology_ptdf_rows(ts, a, [1])[1] for a in arcs)
        wf = PNM.get_woodbury_cache(vmodf)[PNM._topology_modification(ts, 1)]
        @test PNM._woodbury_rank(wf) == rank
        err =
            _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
                builder = _node_breaker_corridor,
                islands = n_islands > 1 ? islands : nothing)
        @test err < 1e-10
    end
end

@testset "minimal-rank rows honor distributed slack" begin
    names = ["L12", "L23", "L13"]
    sys = _node_breaker_corridor()
    buses = PSY.get_number.(PSY.get_components(PSY.ACBus, sys))
    dist = Dict(b => 1.0 / length(buses) for b in buses)
    vptdf = VirtualPTDF(sys; dist_slack = dist)
    wf = compute_woodbury_factors(
        vptdf,
        NetworkModification(vptdf, sys, _out_set(sys, names)),
    )
    @test PNM._woodbury_rank(wf) == 2
    @test !wf.basis.arc_form
    err = _max_error_against_rebuild(a -> apply_woodbury_correction(vptdf, a, wf),
        PNM.get_arc_axis(vptdf), PNM.get_bus_axis(vptdf), names;
        builder = _node_breaker_corridor, dist_slack = dist)
    @test err < 1e-10
end

@testset "a monitored arc outside the reference islands has the zero row" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["s15", "s83", "s92"])])
    for name in ("L56", "s67", "L78", "L79")
        @test all(iszero,
            get_topology_ptdf_rows(ts, _arc_numbers(_transmission(sys, name)), [1])[1])
    end
end

@testset "workers and populate_cache give a reduced contingency's rows" begin
    names = ["s15", "L56", "s67", "L78", "s83", "L79", "s92"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [names])
    ctg = PNM.get_registered_contingencies(vmodf)[ids[names]]
    arcs = PNM.get_arc_axis(vmodf)
    reference = Dict(a => vmodf[a, ctg] for a in arcs)
    _, vmodf2, ids2 = _staged_fixture(_node_breaker_corridor, [names])
    populate_cache(vmodf2, [ids2[names]]; monitored = arcs)
    worker = PNM.worker_core(vmodf2)
    for a in arcs
        @test _bitwise_equal(
            vmodf2[a, PNM.get_registered_contingencies(vmodf2)[ids2[names]]], reference[a])
        @test _bitwise_equal(
            get_post_modification_ptdf_row(vmodf2, a, ids2[names], worker), reference[a])
    end
end

@testset "base-network modification and contingency rows match the row plan" begin
    names = ["s15", "s83", "s92"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [names])
    core = PNM.get_core(vmodf)
    ctg = PNM.get_registered_contingencies(vmodf)[ids[names]]
    net = PostContingencyNetwork(vmodf, ids[names])
    mod = NetworkModification(vmodf, sys, _out_set(sys, ["L56", "s15", "s67"]))
    arcs = PNM.get_arc_axis(vmodf)
    function planned_row(a, modification)
        m = PNM.get_arc_lookup(vmodf)[a]
        wf = PNM.get_woodbury_cache(vmodf)[modification]
        plan = PNM._base_topology_row_plan(
            core,
            m,
            PNM._arc_modification_vector(modification),
            wf,
        )
        return PNM.apply_cutoff(PNM.get_cutoff(vmodf),
            only(PNM._rows_from_plans(core, m, (plan,))))
    end
    @test !PNM._get_woodbury_factors(vmodf, mod).basis.arc_form
    for a in arcs
        @test _bitwise_equal(vmodf[a, mod], planned_row(a, mod))
        @test _bitwise_equal(vmodf[a, ctg], planned_row(a, ctg.modification))
        @test _bitwise_equal(
            only(get_post_contingency_ptdf_rows(vmodf, a, [net])), vmodf[a, ctg])
    end
    PNM.clear_caches!(vmodf)
    for a in arcs
        @test _bitwise_equal(
            get_post_modification_ptdf_rows(vmodf, a, [mod])[1], planned_row(a, mod))
        @test _bitwise_equal(
            only(get_post_contingency_ptdf_rows(vmodf, a, [net])),
            planned_row(a, ctg.modification))
    end
end

# (components out at K, contingency, minimal contingency-stage rank, or 0 with no
# contingency-stage factors)
const _CORRIDOR_STAGED_ROWS = [
    (["L56", "s15", "s67"], ["L78", "s83"], 1),
    (["L56", "s15", "s67"], ["L79", "s92"], 1),
    (["L56", "s15", "s67"], ["L78", "s83", "L79", "s92"], 1),
    (["L24"], ["s15", "L56", "s67", "L78", "s83", "L79", "s92"], 2),
    # The contingency lies outside K's reference islands: K's rows, no contingency-stage
    # factors.
    (["s15", "s83", "s92"], ["L78"], 0),
]

@testset "minimal-rank contingency-stage rows match rebuilt systems" begin
    sys, vmodf, ids =
        _staged_fixture(_node_breaker_corridor, [c[2] for c in _CORRIDOR_STAGED_ROWS])
    topologies = unique([c[1] for c in _CORRIDOR_STAGED_ROWS])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k) for k in topologies])
    arcs = PNM.get_arc_axis(vmodf)
    for (k, c, rank) in _CORRIDOR_STAGED_ROWS
        net = get_post_contingency_network(ts, findfirst(==(k), topologies), ids[c])
        rows = Dict(
            a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs
        )
        contingency_factors = PNM.get_contingency_factor_cache(vmodf)
        if haskey(contingency_factors, net)
            @test PNM._woodbury_rank(contingency_factors[net]) == rank
        else
            @test rank == 0
        end
        names = union(k, c)
        islands, n = _checked_reference_islands(vmodf, sys, _node_breaker_corridor, names)
        if n == 1
            islands = nothing
        end
        @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
            builder = _node_breaker_corridor, islands = islands) < 1e-10
    end
end

@testset "a base solve shared by two topologies runs once" begin
    c = ["L79", "s92"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [c])
    ts = TopologySequence(vmodf, sys,
        [_out_set(sys, ["L56", "s15", "s67"]), _out_set(sys, ["L24"])])
    nets = [get_post_contingency_network(ts, t, ids[c]) for t in 1:2]
    get_post_contingency_ptdf_rows(vmodf, (1, 2), nets)
    stats = cache_statistics(vmodf)
    @test stats.base_solves.misses == 1
    @test stats.base_solves.hits >= 1
    clear_caches!(vmodf)
    @test cache_statistics(vmodf).base_solves ==
          (; entries = 0, bytes = 0, hits = 0, misses = 0)
end

@testset "the base-solve cache is bounded and evicts the least recently used solve" begin
    sys, vmodf0, ids = _staged_fixture(_node_breaker_corridor, [["L79", "s92"]])
    n_bus = size(vmodf0)[2]
    vmodf = VirtualMODF(PNM.get_core(vmodf0), sys;
        max_base_solve_cache_bytes = 2 * n_bus * sizeof(Float64))
    base_solve = _base_solve(vmodf)
    for (p, q) in ((1, 2), (1, 3), (1, 2), (2, 3))
        base_solve(p, q)
    end
    @test Set(keys(PMC.get_base_solve_cache(PNM.get_contingency_stage_cache(vmodf)))) ==
          Set([(1, 2), (2, 3)])
    stats = cache_statistics(vmodf).base_solves
    @test stats.entries == 2
    @test stats.bytes == 2 * n_bus * sizeof(Float64)
    @test (stats.hits, stats.misses) == (1, 3)
end

@testset "a VirtualMODF rejects a negative base-solve cache bound" begin
    sys = _node_breaker_corridor()
    @test_throws ArgumentError VirtualMODF(sys; max_base_solve_cache_bytes = -1)
end

@testset "a rank-0 contingency change that kills a bus zeroes its entries" begin
    # On K bus 8 hangs from bus 7 by L78 alone; opening L78 kills it with no column.
    k, c = ["s83", "s92"], ["L78"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [c])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k)])
    net = get_post_contingency_network(ts, 1, ids[c])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(
        a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs
    )
    contingency_wf = PNM.get_contingency_factor_cache(vmodf)[net]
    @test PNM._woodbury_rank(contingency_wf) == 0
    @test contingency_wf.is_islanding
    bus8 = PNM.get_bus_lookup(vmodf)[8]
    @test all(a -> rows[a][bus8] == 0.0, arcs)
    names = union(k, c)
    islands, n = _checked_reference_islands(vmodf, sys, _node_breaker_corridor, names)
    @test n > 1
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
        builder = _node_breaker_corridor, islands = islands) < 1e-10
end

@testset "retaining networks keeps factors and base solves, drops rows and contingency-stage factors" begin
    c = ["L79", "s92"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [c])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L24"])])
    net = get_post_contingency_network(ts, 1, ids[c])
    get_post_contingency_ptdf_rows(vmodf, (1, 2), [net])
    get_ptdf_row(vmodf, (1, 2))
    retain_modifications!(vmodf, [net])
    stats = cache_statistics(vmodf)
    @test haskey(PNM.get_woodbury_cache(vmodf), net.topology)
    @test stats.contingency_factors.entries == 0
    @test isempty(PNM.get_network_row_caches(vmodf))
    @test keys(PNM.get_row_caches(vmodf)) == Set([PNM._BASE_NETWORK])
    @test stats.base_solves.entries >= 1
end

# L78 (x = -0.01) and s83 (x = 0.01) cancel at bus 8, so outaging both leaves a dead block
# with zero susceptance.
_compensated_corridor() = _node_breaker_corridor(; reactances = Dict("L78" => -0.01))

@testset "a series-compensated dead section falls back to arc form" begin
    c = ["L78", "s83"]
    sys = _compensated_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    ts = TopologySequence(vmodf, sys, [_out_set(sys, c)])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => get_topology_ptdf_rows(ts, a, [1])[1] for a in arcs)
    wf = PNM.get_woodbury_cache(vmodf)[PNM._topology_modification(ts, 1)]
    @test wf.basis.arc_form
    @test PNM._woodbury_rank(wf) == 2
    islands, _ = _checked_reference_islands(vmodf, sys, _compensated_corridor, c)
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), c;
        builder = _compensated_corridor, islands = islands) < 1e-10

    k = ["L56", "s15", "s67"]
    sys, vmodf, ids = _staged_fixture(_compensated_corridor, [c])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k)])
    net = get_post_contingency_network(ts, 1, ids[c])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test PNM.get_contingency_factor_cache(vmodf)[net].basis.arc_form
    names = union(k, c)
    islands, _ = _checked_reference_islands(vmodf, sys, _compensated_corridor, names)
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
        builder = _compensated_corridor, islands = islands) < 1e-10
end

# `basis` with `D = -K⁻¹`, so that `S = I + D K` is zero.
function _singular_basis(basis, Z)
    r = length(basis)
    K = [basis.scale[i] * (Z[basis.p[i], j] - Z[basis.q[i], j]) for i in 1:r, j in 1:r]
    return PNM.WoodburyBasis(basis.p, basis.q, basis.scale, -inv(K), false)
end

@testset "a singular S on the base network falls back to the arc-form factors" begin
    names = ["s15", "s83", "s92"]
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    mods = PNM._arc_modification_vector(
        NetworkModification(vmodf, sys, _out_set(sys, names)))
    labels, reference_labels, live =
        PMC._post_islands(core, mods, PNM._post_contingency_bus_labels)
    basis = PMC._woodbury_basis(core, PNM.ArcModification[], fill(true, size(core.BA, 1)),
        mods, live)
    @test !basis.arc_form
    Z, arc_Z = PNM.with_solver(core.K, core.work_ba_col, core.temp_data,
        core.solver_lock) do K, w, t
        (PMC._basis_columns(core, K, w, length(t), basis, mods),
            PMC._base_woodbury_columns(core, K, w, length(t), mods))
    end
    arc_out = PNM._arcs_fully_opened(core, mods)
    fallback_calls = Ref(0)
    fallback = function ()
        fallback_calls[] += 1
        return PMC._woodbury_factors_from_Z(arc_Z, PMC._arc_form_basis(core, mods),
            core.BA, core.arc_susceptance_signs, core.arc_susceptances, mods, arc_out;
            post_labels = labels, reference_labels)
    end
    wf = PMC._woodbury_factors_from_basis(Z, _singular_basis(basis, Z), core.BA,
        core.arc_susceptance_signs, core.arc_susceptances, mods, arc_out, labels,
        reference_labels, fallback)
    @test fallback_calls[] == 1
    @test wf.basis.arc_form
    @test wf.is_islanding
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(
        a => PNM.apply_woodbury_correction(core, i, wf) for (i, a) in enumerate(arcs)
    )
    islands, _ = _checked_reference_islands(vmodf, sys, _node_breaker_corridor, names)
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
        builder = _node_breaker_corridor, islands = islands) < 1e-10
end

@testset "base-network factors take the arc-form fallback columns from `columns`" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    mods = PNM._arc_modification_vector(
        NetworkModification(vmodf, sys, _out_set(sys, ["L56", "s15", "s67"])))
    labeler = PNM._post_contingency_bus_labels
    labels, reference_labels, live = PMC._post_islands(core, mods, labeler)
    basis = PMC._woodbury_basis(core, PNM.ArcModification[], fill(true, size(core.BA, 1)),
        mods, live)
    @test !basis.arc_form
    @test length(basis) == 1
    solved(b) =
        PNM.with_solver(core.K, core.work_ba_col, core.temp_data,
            core.solver_lock) do K, w, t
            PMC._basis_columns(core, K, w, length(t), b, mods)
        end
    # The rank-one node-pair columns with `Z[p, 1]` shifted so that `S = I + D K` is zero.
    function singular_columns(b)
        Z = solved(b)
        b.arc_form && return Z
        @test length(b) == 1
        K = b.scale[1] * (Z[b.p[1], 1] - Z[b.q[1], 1])
        Z[b.p[1], 1] += (-inv(b.D[1, 1]) - K) / b.scale[1]
        return Z
    end
    wf = PMC._base_network_factors(core, mods, labeler, singular_columns)
    @test wf.basis.arc_form
    arc_basis = PMC._arc_form_basis(core, mods)
    expected = PMC._woodbury_factors_from_Z(solved(arc_basis), arc_basis, core.BA,
        core.arc_susceptance_signs, core.arc_susceptances, mods,
        PNM._arcs_fully_opened(core, mods); post_labels = labels, reference_labels)
    @test _bitwise_equal(wf.Z, expected.Z) && _bitwise_equal(wf.W_inv, expected.W_inv)
    @test wf.arc_indices == expected.arc_indices
    @test wf.arc_out == expected.arc_out
    @test wf.bus_island_labels == expected.bus_island_labels
end

# `base_solve` with the solve of the rank-one node-pair `basis` shifted so that its update on
# the topology whose factors are `topology_wf` has `S = I + D K` exactly singular. Every other
# pair is solved as by `base_solve`.
function _singular_node_pair_base_solve(base_solve, topology_wf, basis)
    @test length(basis) == 1
    p, q, scale = basis.p[1], basis.q[1], basis.scale[1]
    Z = PMC._contingency_stage_columns(base_solve, topology_wf, basis)
    K = scale * (Z[p, 1] - Z[q, 1])
    shifted = copy(base_solve(p, q))
    shifted[min(p, q)] += (-inv(basis.D[1, 1]) - K) / scale^2
    return function (i, j)
        minmax(i, j) == minmax(p, q) && return shifted
        return base_solve(i, j)
    end
end

@testset "a singular S on a topology falls back to the contingency-stage arc-form factors" begin
    k, c = ["L56", "s15", "s67"], ["L78", "s83"]
    sys, vmodf, ids = _staged_fixture(_node_breaker_corridor, [c])
    core = PNM.get_core(vmodf)
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k)])
    net = get_post_contingency_network(ts, 1, ids[c])
    topology_wf = PNM._get_woodbury_factors(vmodf, net.topology)
    change = PNM._arc_modification_vector(net.contingency_change)
    post = PNM._arc_modification_vector(net.post_contingency)
    _, _, live_post = PMC._post_islands(core, post, PNM._post_contingency_bus_labels)
    live_start = PMC._live_buses(topology_wf.bus_island_labels,
        PNM.get_ref_bus_position(core), size(core.BA, 1))
    basis = PMC._woodbury_basis(core, PNM._arc_modification_vector(net.topology),
        live_start, change, live_post)
    @test !basis.arc_form
    # The arc-form fallback solves the changed arcs' own pairs, which the shift leaves alone.
    pair = minmax(basis.p[1], basis.q[1])
    @test all(m -> minmax(PMC._arc_ends(core, m.arc_index)...) != pair, change)
    base_solve = _singular_node_pair_base_solve(_base_solve(vmodf), topology_wf, basis)
    wf = PMC._contingency_stage_factors(base_solve, core, topology_wf, net.topology,
        net.contingency_change,
        net.post_contingency)
    @test wf.basis.arc_form
    PNM.get_contingency_factor_cache(vmodf)[net] = wf
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test PNM.get_contingency_factor_cache(vmodf)[net] === wf
    names = union(k, c)
    islands, _ = _checked_reference_islands(vmodf, sys, _node_breaker_corridor, names)
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
        builder = _node_breaker_corridor, islands = islands) < 1e-10

    # A modification that leaves its arc unchanged gets no column and no factor entry.
    l24 = PNM.get_arc_lookup(vmodf)[_arc_numbers(_transmission(sys, "L24"))]
    padded = NetworkModification(net.contingency_change.label,
        [change[1]; PNM.ArcModification(l24, 0.0); change[2:end]],
        PNM.ShuntModification[], net.contingency_change.is_islanding)
    @test length(padded.arc_modifications) == length(change) + 1
    padded_wf =
        PMC._contingency_stage_factors(base_solve, core, topology_wf, net.topology, padded,
            net.post_contingency)
    @test padded_wf.basis.arc_form
    @test _bitwise_equal(padded_wf.Z, wf.Z) && _bitwise_equal(padded_wf.W_inv, wf.W_inv)
    @test padded_wf.arc_indices == wf.arc_indices
end

# The starting network with the corridor's tap buses 5-9 dead, its live buses, and the
# islands of the network after `change_names` on top.
function _dead_corridor_start(vmodf, sys, change_names)
    core = PNM.get_core(vmodf)
    k = ["s15", "s83", "s92"]
    topology = NetworkModification(vmodf, sys, _out_set(sys, k))
    post = NetworkModification(vmodf, sys, _out_set(sys, [k; change_names]))
    change = PNM._arc_modification_vector(PMC._contingency_change(post, topology))
    start = PNM._arc_modification_vector(topology)
    labeler = PNM._post_contingency_bus_labels
    _, _, live_start = PMC._post_islands(core, start, labeler)
    post_labels, reference_labels, live_post =
        PMC._post_islands(core, PNM._arc_modification_vector(post), labeler)
    return (; start, live_start, change, post_labels, reference_labels, live_post)
end

@testset "changed arcs dead on the starting network leave the basis" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    (; start, live_start, change, live_post) = _dead_corridor_start(vmodf, sys, ["L78"])
    basis = PMC._woodbury_basis(core, start, live_start, change, live_post)
    @test length(basis) == 0
    @test !basis.arc_form

    (; start, live_start, change, live_post) =
        _dead_corridor_start(vmodf, sys, ["L78", "L24"])
    basis = PMC._woodbury_basis(core, start, live_start, change, live_post)
    @test basis.arc_form
    l24 = PNM.get_arc_lookup(vmodf)[_arc_numbers(_transmission(sys, "L24"))]
    _test_arc_form_columns(core, basis, [m for m in change if m.arc_index == l24])
end

@testset "arc-form factors with a dead bus carry the island labels" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    (; start, change, post_labels, reference_labels) =
        _dead_corridor_start(vmodf, sys, ["L78"])
    topology_wf = PNM._compute_woodbury_factors(core, start)
    basis = PMC._arc_form_basis(core, change)
    arc_out = fill(true, length(change))
    wf = PMC._woodbury_factors_from_basis(
        PMC._contingency_stage_columns(_base_solve(vmodf), topology_wf, basis), basis,
        core.BA,
        core.arc_susceptance_signs, core.arc_susceptances, change, arc_out, post_labels,
        reference_labels, () -> error("no fallback expected"))
    @test wf.is_islanding
    @test wf.bus_island_labels == post_labels
    @test wf.reference_labels == reference_labels
end

@testset "a change that revives a dead bus is rejected" begin
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    (; start, live_start) = _dead_corridor_start(vmodf, sys, String[])
    err = try
        PMC._woodbury_basis(core, start, live_start, PNM.ArcModification[],
            fill(true, size(core.BA, 1)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("bus 5", sprint(showerror, err))
end

@testset "Woodbury flows read zero outside the reference islands" begin
    names = ["s15", "s83", "s92"]
    sys = _node_breaker_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    core = PNM.get_core(vmodf)
    mod = NetworkModification(vmodf, sys, _out_set(sys, names))
    wf = compute_woodbury_factors(vmodf, mod)
    @test wf.is_islanding
    n_bus, n_arc = size(core.BA)
    live = PMC._live_buses(wf.bus_island_labels, PNM.get_ref_bus_position(core), n_bus)
    p = collect(range(-1.0, 1.0; length = n_bus)) .* live
    θ = PNM.solve_bus_angles!(zeros(n_bus), vmodf, p)
    arcs = collect(1:n_arc)
    flows = PNM.arc_flows!(zeros(n_arc), vmodf, θ, arcs, wf)
    for a in arcs
        row = PNM.apply_woodbury_correction(core, a, wf)
        @test flows[a] ≈ LinearAlgebra.dot(row, p) atol = 1e-12
    end
    arc_lookup = PNM.get_arc_lookup(vmodf)
    for name in ("L56", "s67", "L78", "L79")
        @test flows[arc_lookup[_arc_numbers(_transmission(sys, name))]] === 0.0
    end
end

@testset "rows on two subnetworks match rebuilt systems" begin
    c = ["s1013", "s1412"]
    sys = _two_subnetwork_corridor()
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    ts = TopologySequence(vmodf, sys, [_out_set(sys, c)])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => get_topology_ptdf_rows(ts, a, [1])[1] for a in arcs)
    wf = PNM.get_woodbury_cache(vmodf)[PNM._topology_modification(ts, 1)]
    @test PNM._woodbury_rank(wf) == 1
    @test !wf.basis.arc_form
    islands, _ = _checked_reference_islands(vmodf, sys, _two_subnetwork_corridor, c)
    @test length(islands) == 2
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), c;
        builder = _two_subnetwork_corridor, islands = islands) < 1e-10

    k = ["L56", "s15", "s67"]
    sys, vmodf, ids = _staged_fixture(_two_subnetwork_corridor, [c])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k)])
    net = get_post_contingency_network(ts, 1, ids[c])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    contingency_wf = PNM.get_contingency_factor_cache(vmodf)[net]
    @test PNM._woodbury_rank(contingency_wf) == 1
    @test !contingency_wf.basis.arc_form
    names = union(k, c)
    islands, _ = _checked_reference_islands(vmodf, sys, _two_subnetwork_corridor, names)
    @test _max_error_against_rebuild(a -> rows[a], arcs, PNM.get_bus_axis(vmodf), names;
        builder = _two_subnetwork_corridor, islands = islands) < 1e-10
end
