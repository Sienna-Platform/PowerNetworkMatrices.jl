# c_sys14 with a lossy "dup" line parallel to Line1 and an unplanned outage on each of
# `outage_lines`. Returns the system, a VirtualMODF with the outages registered, and the
# outage id of each line by name.
function _staged_system(outage_lines::Vector{String})
    sys, _, _ = _c_sys14_with_parallel_pair(; r_scale = 2.0)
    ids = Dict{String, Int}()
    for name in outage_lines
        outage = PSY.FixedForcedOutage(; outage_status = 1.0)
        PSY.add_supplemental_attribute!(sys, PSY.get_component(PSY.Line, sys, name), outage)
        ids[name] = IS.get_id(outage)
    end
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    return sys, vmodf, ids
end

_staged_line(sys, name) = PSY.get_component(PSY.Line, sys, name)

_arc_fields(m::PNM.ArcModification) = (
    m.arc_index,
    m.delta_b,
    m.delta_shift_injection,
    m.delta_y11,
    m.delta_y12,
    m.delta_y21,
    m.delta_y22,
    m.opened,
)

@testset "the contingency change adds back to the post-contingency modification" begin
    sys, vmodf, ids = _staged_system(["Line1", "Line3"])
    pair_arc = PNM.get_arc_lookup(vmodf)[_arc_numbers(_staged_line(sys, "Line1"))]
    for (k_name, c_name) in (("dup", "Line1"), ("Line7", "Line3"))
        ts = TopologySequence(
            vmodf,
            sys,
            [Set{PSY.Component}([_staged_line(sys, k_name)])],
        )
        network = get_post_contingency_network(ts, 1, ids[c_name])
        @test network.contingency_id == ids[c_name]
        @test network.topology == get_network_modification(ts, 1)
        @test network.post_contingency == NetworkModification(
            vmodf,
            sys,
            [_staged_line(sys, k_name), _staged_line(sys, c_name)],
        )
        @test network.contingency_change.label == network.post_contingency.label
        @test network.contingency_change.is_islanding ==
              network.post_contingency.is_islanding
        @test all(
            m -> any(!iszero, _arc_fields(m)[2:end]),
            network.contingency_change.arc_modifications,
        )
        merged = PNM._merge_arc_modifications(
            vcat(
                collect(network.topology.arc_modifications),
                collect(network.contingency_change.arc_modifications),
            ),
        )
        post = collect(network.post_contingency.arc_modifications)
        @test length(merged) == length(post)
        for (m, p) in zip(merged, post)
            @test all(_arc_fields(m) .== _arc_fields(p))
        end
    end
    # The contingency opens the remaining member of a group the topology opened partly.
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}([_staged_line(sys, "dup")])])
    network = get_post_contingency_network(ts, 1, ids["Line1"])
    change_pair = only(network.contingency_change.arc_modifications)
    @test change_pair.arc_index == pair_arc
    @test change_pair.opened == 1
    @test only(network.post_contingency.arc_modifications).opened == 2
end

@testset "a contingency already out has no post-contingency network" begin
    sys, vmodf, ids = _staged_system(["Line3"])
    line3 = _staged_line(sys, "Line3")
    ts = TopologySequence(
        vmodf,
        sys,
        [Set{PSY.Component}(), Set{PSY.Component}([line3])],
    )
    id = ids["Line3"]
    @test has_post_contingency_network(ts, 1, id)
    @test get_post_contingency_network(ts, 1, id) == PostContingencyNetwork(vmodf, id)
    @test !has_post_contingency_network(ts, 2, id)
    err = @test_throws ArgumentError get_post_contingency_network(ts, 2, id)
    message = sprint(showerror, err.value)
    @test occursin("step 2", message)
    @test occursin("contingency $id", message)
    k = get_topology_index(ts, 2)
    @test_throws ArgumentError PNM._post_contingency_modification(ts, k, PSY.Component[])
end

@testset "steps on one topology share one network" begin
    sys, vmodf, ids = _staged_system(["Line3"])
    line7 = _staged_line(sys, "Line7")
    ts = TopologySequence(
        vmodf,
        sys,
        [
            Set{PSY.Component}([line7]),
            Set{PSY.Component}(),
            Set{PSY.Component}([line7]),
        ],
    )
    first_step = get_post_contingency_network(ts, 1, ids["Line3"])
    third_step = get_post_contingency_network(ts, 3, ids["Line3"])
    @test first_step == third_step
    @test hash(first_step) == hash(third_step)
    base_step = get_post_contingency_network(ts, 2, ids["Line3"])
    @test base_step != first_step
    # A network on the base topology is the registered contingency's network.
    @test base_step == PostContingencyNetwork(vmodf, ids["Line3"])
    @test hash(base_step) == hash(PostContingencyNetwork(vmodf, ids["Line3"]))
end

@testset "get_contingency_change returns the network's contingency change" begin
    sys, vmodf, ids = _staged_system(["Line1", "Line3"])
    ts = TopologySequence(
        vmodf,
        sys,
        [Set{PSY.Component}([_staged_line(sys, "Line7")])],
    )
    network = get_post_contingency_network(ts, 1, ids["Line3"])
    @test get_contingency_change(network) === network.contingency_change
    base = PostContingencyNetwork(vmodf, ids["Line3"])
    @test get_contingency_change(base) === base.contingency_change
end

@testset "a network hashes by value without walking its modifications" begin
    sys, vmodf, ids = _staged_system(["Line1", "Line3"])
    line7 = _staged_line(sys, "Line7")
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}([line7])])
    network = get_post_contingency_network(ts, 1, ids["Line3"])
    relabeled =
        PostContingencyNetwork(network.topology, network.post_contingency, ids["Line1"])
    @test relabeled == network
    @test hash(relabeled) == hash(network)
    renamed = PNM.NetworkModification(
        "renamed",
        PMC._arc_modification_vector(network.topology),
        PMC._shunt_modification_vector(network.topology),
        network.topology.is_islanding,
    )
    other_label = PostContingencyNetwork(renamed, network.post_contingency, ids["Line3"])
    @test other_label.topology !== network.topology
    @test other_label == network
    @test hash(other_label) == hash(network)
    @test fieldtype(PostContingencyNetwork, :key_hash) === UInt
    @test network.key_hash == hash((network.topology, network.contingency_change))
    @test hash(network, UInt(7)) == hash(network.key_hash, UInt(7))
    other = get_post_contingency_network(ts, 1, ids["Line1"])
    @test other != network
    @test other.key_hash != network.key_hash
    lookup = Dict(network => 1, other => 2)
    @test lookup[relabeled] == 1
end

@testset "a network's contingency change is always derived from its other two" begin
    sys, vmodf, ids = _staged_system(["Line3"])
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}([_staged_line(sys, "Line7")])])
    network = get_post_contingency_network(ts, 1, ids["Line3"])
    @test network.contingency_change ==
          PMC._contingency_change(network.post_contingency, network.topology)
    @test network.contingency_change != network.post_contingency
    @test_throws MethodError PostContingencyNetwork(
        network.topology,
        network.post_contingency,
        network.post_contingency,
        ids["Line3"],
    )
end

@testset "a base-topology network is the registered contingency" begin
    sys, vmodf, ids = _staged_system(["Line1", "Line3"])
    registered = get_registered_contingencies(vmodf)
    for id in values(ids)
        network = PostContingencyNetwork(vmodf, id)
        @test network.contingency_change == registered[id].modification
        @test network.post_contingency == registered[id].modification
        @test network.topology == PNM._BASE_NETWORK
        @test network.contingency_id == id
    end
    @test_throws ErrorException PostContingencyNetwork(vmodf, -1)
end

_case10() = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")

_case10_beside() = first(_case10_with_transformer_beside_winding())

# c_sys14 with "dup" parallel to Line1 at minus twice its reactance: the pair conducts with
# Line1's susceptance sign, and Line1 out leaves the series-compensated member, of the
# opposite sign.
_c_sys14_series_compensated() = first(_c_sys14_with_parallel_pair(; x_scale = -2.0))

# (system builder, components out at K, contingency components, whether K ∪ c islands)
const _STAGED_CASES = [
    (_c_sys14_for_row_batches, String[], ["Line3"], false),
    (_c_sys14_for_row_batches, String[], ["Line5", "Line9"], false),
    (_c_sys14_for_row_batches, ["Line7"], ["Line13"], false),
    (_c_sys14_for_row_batches, ["Line7"], ["Line4"], false),
    (_c_sys14_for_row_batches, ["Line7"], ["Line7", "Line13"], false),
    (_c_sys14_for_row_batches, ["dup"], ["Line1"], false),
    (_c_sys14_for_row_batches, ["dup"], ["Line10"], false),
    (_c_sys14_for_row_batches, ["Line7", "dup", "shifter"], ["Line12"], false),
    (_c_sys14_for_row_batches, ["Line7", "dup", "shifter"], ["Line6"], false),
    (_c_sys14_for_row_batches, ["Line7", "dup"], ["shifter"], false),
    (_c_sys14_for_row_batches, String[], ["Trans4"], true),
    (_c_sys14_for_row_batches, ["Line16"], ["Trans3"], true),
    (_case10, String[], ["LOOP1-LOOP2-i_1"], false),
    (_case10, String[], ["HV-LV-MV-i_1"], true),
    (_case10, ["LV-RADIAL1-i_1"], ["SERIES1-SERIES2-i_1"], false),
    (_case10, ["MV-SERIES1-i_1", "MV-SERIES1-i_2"], ["SERIES1-SERIES2-i_1"], true),
    (_case10, ["MV-SERIES1-i_1", "MV-SERIES1-i_2"], ["HV-LOOP2-i_1"], true),
    (_case10, ["MV-SERIES1-i_1", "MV-SERIES1-i_2"], ["RADIAL1-RADIAL2-i_1"], true),
    (_case10_beside, ["beside_winding"], ["HV-LOOP2-i_1"], false),
    (_case10_beside, ["beside_winding"], ["SERIES1-SERIES3-i_1"], false),
    (_case10_beside, ["HV-LV-MV-i_1"], ["HV-LOOP2-i_1"], true),
    (_case10_beside, ["HV-LV-MV-i_1"], ["beside_winding"], true),
]

# Every case on `builder`, resolved on one VirtualMODF and one sequence, with each arc's rows
# on every case's network from one call.
function _staged_rows(builder)
    cases = [c for c in _STAGED_CASES if c[1] === builder]
    sys, vmodf, ids = _staged_fixture(builder, [c[3] for c in cases])
    topologies = unique([c[2] for c in cases])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, k) for k in topologies])
    nets = [
        get_post_contingency_network(ts, findfirst(==(c[2]), topologies), ids[c[3]])
        for
        c in cases
    ]
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(arc => get_post_contingency_ptdf_rows(vmodf, arc, nets) for arc in arcs)
    return (; cases, sys, vmodf, nets, arcs, rows)
end

@testset "staged rows match rebuilt systems" begin
    for builder in unique(first.(_STAGED_CASES))
        r = _staged_rows(builder)
        bus_axis = PNM.get_bus_axis(r.vmodf)
        # Fresh caches on the same factorization, so the comparison is exact on any backend.
        fresh = VirtualMODF(PNM.get_core(r.vmodf), r.sys)
        for (i, case) in enumerate(r.cases)
            names = union(case[2], case[3])
            islands, n_islands =
                _checked_reference_islands(r.vmodf, r.sys, builder, names)
            @test (n_islands > 1) == case[4]
            if n_islands == 1
                islands = nothing
            end
            err = _max_error_against_rebuild(
                a -> r.rows[a][i],
                r.arcs,
                bus_axis,
                names;
                builder = builder,
                islands = islands,
            )
            @test err < 1e-10
            # On the base topology the rows are the registered contingency's rows, bit for bit.
            if r.nets[i].topology == PNM._BASE_NETWORK
                for a in r.arcs
                    @test _bitwise_equal(
                        r.rows[a][i],
                        fresh[a, r.nets[i].contingency_change],
                    )
                end
            end
        end
    end
end

@testset "opening the last member of a partly out group takes the arc out" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_for_row_batches, [["Line1"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["dup"])])
    net = get_post_contingency_network(ts, 1, ids[["Line1"]])
    pair = _arc_numbers(_transmission(sys, "dup"))
    m = PNM.get_arc_lookup(vmodf)[pair]
    @test only(net.contingency_change.arc_modifications).arc_index == m
    @test only(net.contingency_change.arc_modifications).opened == 1
    arc_sus = PNM._get_arc_susceptances(vmodf)
    @test PMC._post_contingency_arc_out(arc_sus, PNM.get_core(vmodf), m, net)
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test all(iszero, rows[pair])
    err = _max_error_against_rebuild(
        a -> rows[a],
        arcs,
        PNM.get_bus_axis(vmodf),
        ["dup", "Line1"],
    )
    @test err < 1e-10
end

@testset "a monitored arc partly out on K is scaled by its K ∪ c susceptance" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_for_row_batches, [["Line10"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["dup"])])
    net = get_post_contingency_network(ts, 1, ids[["Line10"]])
    pair = _arc_numbers(_transmission(sys, "dup"))
    m = PNM.get_arc_lookup(vmodf)[pair]
    arc_sus = PNM._get_arc_susceptances(vmodf)
    k_change = only(x for x in net.topology.arc_modifications if x.arc_index == m).delta_b
    @test all(x -> x.arc_index != m, net.contingency_change.arc_modifications)
    b_post = PMC._post_contingency_susceptance(arc_sus, m, net)
    @test b_post == arc_sus[m] + k_change
    @test !isapprox(b_post, arc_sus[m]; rtol = 1e-3)
    @test !PMC._post_contingency_arc_out(arc_sus, PNM.get_core(vmodf), m, net)
    row = only(get_post_contingency_ptdf_rows(vmodf, pair, [net]))
    err = _max_error_against_rebuild(
        _ -> row,
        [pair],
        PNM.get_bus_axis(vmodf),
        ["dup", "Line10"],
    )
    @test err < 1e-10
end

const _MV_PAIR = ["MV-SERIES1-i_1", "MV-SERIES1-i_2"]

@testset "a contingency inside a dead section leaves the topology rows" begin
    sys, vmodf, ids = _staged_fixture(_case10, [["SERIES1-SERIES2-i_1"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, _MV_PAIR)])
    islands, refs = get_islands(ts, 1)
    dead = Set(bus for (k, island) in enumerate(islands) if k ∉ refs for bus in island)
    @test length(dead) > 2
    @test all(in(dead), _arc_numbers(_transmission(sys, "SERIES1-SERIES2-i_1")))
    net = get_post_contingency_network(ts, 1, ids[["SERIES1-SERIES2-i_1"]])
    @test isempty(PNM.get_woodbury_cache(vmodf))
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test PNM.get_woodbury_cache(vmodf)[net.topology].is_islanding
    @test isempty(PNM.get_contingency_factor_cache(vmodf))
    tripped = _arc_numbers(_transmission(sys, "SERIES1-SERIES2-i_1"))
    @test all(iszero, rows[tripped])
    for a in arcs
        a == tripped && continue
        @test _bitwise_equal(rows[a], vmodf[a, net.topology])
    end
end

@testset "a contingency across an islanded topology's islands takes its live rows" begin
    # SERIES1-SERIES2 lies in the section K cuts off; HV-LOOP2 in the reference island.
    c = ["SERIES1-SERIES2-i_1", "HV-LOOP2-i_1"]
    live = ["HV-LOOP2-i_1"]
    sys, vmodf, ids = _staged_fixture(_case10, [c, live])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, _MV_PAIR)])
    net = get_post_contingency_network(ts, 1, ids[c])
    live_net = get_post_contingency_network(ts, 1, ids[live])
    arcs = PNM.get_arc_axis(vmodf)
    rows =
        Dict(a => get_post_contingency_ptdf_rows(vmodf, a, [net, live_net]) for a in arcs)
    for a in arcs
        @test _bitwise_equal(rows[a][1], rows[a][2])
    end
    @test only(keys(PNM.get_contingency_factor_cache(vmodf))) == live_net
    names = union(_MV_PAIR, c)
    err = _max_error_against_rebuild(
        a -> rows[a][1],
        arcs,
        PNM.get_bus_axis(vmodf),
        names;
        builder = _case10,
        islands = first(_checked_reference_islands(vmodf, sys, _case10, names)),
    )
    @test err < 1e-10
end

# case10 with LOOP1-LOOP2 at zero reactance: a loop arc with no DC susceptance.
function _case10_resistive_loop()
    sys = _case10()
    PSY.set_x!(_transmission(sys, "LOOP1-LOOP2-i_1"), 0.0 * u"CU")
    return sys
end

# case10 with SERIES1-SERIES2 at zero reactance: an arc with no DC susceptance in the section
# the MV-SERIES1 pair feeds.
function _case10_resistive_series()
    sys = _case10()
    PSY.set_x!(_transmission(sys, "SERIES1-SERIES2-i_1"), 0.0 * u"CU")
    return sys
end

@testset "an arc with no susceptance change does not count in the islanding rule" begin
    # The first arc of each contingency changes no susceptance: in the islands holding a
    # reference bus, then in the dead section. HV-LOOP2 is the live arc.
    for (builder, c) in (
        (_case10_resistive_loop, ["LOOP1-LOOP2-i_1", "HV-LOOP2-i_1"]),
        (_case10_resistive_series, ["SERIES1-SERIES2-i_1", "HV-LOOP2-i_1"]),
    )
        sys, vmodf, ids = _staged_fixture(builder, [c])
        ts = TopologySequence(vmodf, sys, [_out_set(sys, _MV_PAIR)])
        net = get_post_contingency_network(ts, 1, ids[c])
        lookup = PNM.get_arc_lookup(vmodf)
        unchanged = lookup[_arc_numbers(_transmission(sys, first(c)))]
        live = lookup[_arc_numbers(_transmission(sys, last(c)))]
        @test [m.arc_index for m in net.contingency_change.arc_modifications] ==
              sort!([unchanged, live])
        @test iszero(
            only(
                m for
                m in net.contingency_change.arc_modifications if m.arc_index == unchanged
            ).delta_b,
        )
        arcs = PNM.get_arc_axis(vmodf)
        rows =
            Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
        @test PNM.get_contingency_factor_cache(vmodf)[net].arc_indices == [live]
        @test all(row -> all(isfinite, row), values(rows))
        names = union(_MV_PAIR, c)
        err = _max_error_against_rebuild(
            a -> rows[a],
            arcs,
            PNM.get_bus_axis(vmodf),
            names;
            builder = builder,
            islands = first(_checked_reference_islands(vmodf, sys, builder, names)),
        )
        @test err < 1e-10
    end
end

@testset "a contingency that islands K further zeroes the disconnected buses" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_for_row_batches, [["Trans3"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["Line16"])])
    @test length(first(get_islands(ts, 1))) == 1
    net = get_post_contingency_network(ts, 1, ids[["Trans3"]])
    islands, n_islands = _checked_reference_islands(
        vmodf,
        sys,
        _c_sys14_for_row_batches,
        ["Line16", "Trans3"],
    )
    @test n_islands == 2
    arcs = PNM.get_arc_axis(vmodf)
    bus_axis = PNM.get_bus_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test !PNM.get_woodbury_cache(vmodf)[net.topology].is_islanding
    @test PNM.get_contingency_factor_cache(vmodf)[net].is_islanding
    cut_off = [j for (j, bus) in enumerate(bus_axis) if bus ∉ only(islands)]
    @test sort!(bus_axis[cut_off]) == [7, 8]
    @test (7, 8) in arcs
    # The rebuild comparison also checks that rows are zero at buses 7 and 8 and that rows of
    # arcs between them are zero.
    err = _max_error_against_rebuild(
        a -> rows[a],
        arcs,
        bus_axis,
        ["Line16", "Trans3"];
        islands = islands,
    )
    @test err < 1e-10
end

@testset "a series-compensated group partly out keeps its sign frame" begin
    sys, vmodf, ids =
        _staged_fixture(_c_sys14_series_compensated, [["Line10"], ["dup"], ["Line1"]])
    pair = _arc_numbers(_transmission(sys, "dup"))
    m = PNM.get_arc_lookup(vmodf)[pair]
    arc_sus = PNM._get_arc_susceptances(vmodf)
    signs = PNM.get_core(vmodf).arc_susceptance_signs
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["Line1"]), Set{PSY.Component}()])
    k_change = only(ts.modifications[1].arc_modifications).delta_b
    # Line1 out flips the sign of the group's remaining susceptance.
    @test signs[m] * (arc_sus[m] + k_change) < 0 < signs[m] * arc_sus[m]
    arcs = PNM.get_arc_axis(vmodf)
    bus_axis = PNM.get_bus_axis(vmodf)
    for (t, k_names, c_names) in
        ((1, ["Line1"], ["Line10"]), (1, ["Line1"], ["dup"]), (2, String[], ["Line1"]))
        net = get_post_contingency_network(ts, t, ids[c_names])
        rows =
            Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
        err = _max_error_against_rebuild(
            a -> rows[a],
            arcs,
            bus_axis,
            union(k_names, c_names);
            builder = _c_sys14_series_compensated,
        )
        @test err < 1e-10
    end
end

@testset "steps on one topology share contingency-stage factors and rows" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_for_row_batches, [["Line3"]])
    k = _out_set(sys, ["Line7"])
    ts = TopologySequence(vmodf, sys, [k, Set{PSY.Component}(), k])
    first_step, third_step =
        (get_post_contingency_network(ts, t, ids[["Line3"]]) for t in (1, 3))
    rows = get_post_contingency_ptdf_rows(vmodf, (2, 4), [first_step, third_step])
    @test _bitwise_equal(rows[1], rows[2])
    @test rows[1] !== rows[2]
    @test length(PNM.get_contingency_factor_cache(vmodf)) == 1
    @test length(PNM.get_network_row_caches(vmodf)) == 1
end

@testset "retaining networks keeps their base factors and drops rows and contingency-stage factors" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_for_row_batches, [["Line3"]])
    ts = TopologySequence(
        vmodf,
        sys,
        [_out_set(sys, ["Line7"]), _out_set(sys, ["dup"]), Set{PSY.Component}()],
    )
    net, other, base = (get_post_contingency_network(ts, t, ids[["Line3"]]) for t in 1:3)
    arc = (2, 5)
    rows = get_post_contingency_ptdf_rows(vmodf, arc, [net, other, base])
    get_ptdf_row(vmodf, arc)
    contingency_factors = PNM.get_contingency_factor_cache(vmodf)
    woodbury = PNM.get_woodbury_cache(vmodf)
    @test Set(keys(contingency_factors)) == Set([net, other])
    @test Set(keys(woodbury)) ==
          Set([net.topology, other.topology, base.contingency_change])
    @test haskey(PNM.get_row_caches(vmodf), base.contingency_change)
    @test !isempty(PNM.get_network_row_caches(vmodf))

    retain_modifications!(vmodf, [net.topology, net])
    @test isempty(contingency_factors)
    @test isempty(PNM.get_network_row_caches(vmodf))
    @test Set(keys(woodbury)) == Set([net.topology])
    @test keys(PNM.get_row_caches(vmodf)) == Set([PNM._BASE_NETWORK])
    kept = woodbury[net.topology]
    @test _bitwise_equal(only(get_post_contingency_ptdf_rows(vmodf, arc, [net])), rows[1])
    @test woodbury[net.topology] === kept

    # A retained network on the base topology keeps its contingency's factors.
    get_post_contingency_ptdf_rows(vmodf, arc, [other, base])
    retain_modifications!(vmodf, [other, base])
    @test isempty(contingency_factors)
    @test Set(keys(woodbury)) == Set([other.topology, base.contingency_change])
    @test keys(PNM.get_row_caches(vmodf)) == Set([PNM._BASE_NETWORK])

    clear_caches!(vmodf)
    @test isempty(contingency_factors)
    @test isempty(PNM.get_network_row_caches(vmodf))
    @test isempty(woodbury)
    again = get_post_contingency_ptdf_rows(vmodf, arc, [net, other, base])
    @test all(_bitwise_equal.(again, rows))

    PNM.clear_all_caches!(vmodf)
    @test isempty(contingency_factors)
    @test isempty(PNM.get_network_row_caches(vmodf))
end

# c_sys14 with "dup" parallel to Line1 at zero reactance: a lossy member with no DC
# susceptance of its own.
_c_sys14_resistive_member() =
    first(_c_sys14_with_parallel_pair(; r_scale = 2.0, x_scale = 0.0))

# c_sys14 with Line13 at zero reactance: an arc with no DC susceptance.
function _c_sys14_resistive_line()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    PSY.set_x!(PSY.get_component(PSY.Line, sys, "Line13"), 0.0 * u"CU")
    return sys
end

@testset "a contingency-change arc whose susceptance is unchanged leaves the Woodbury set" begin
    c = ["dup", "Line10"]
    sys, vmodf, ids = _staged_fixture(_c_sys14_resistive_member, [c])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["Line1"])])
    net = get_post_contingency_network(ts, 1, ids[c])
    lookup = PNM.get_arc_lookup(vmodf)
    pair = lookup[_arc_numbers(_transmission(sys, "dup"))]
    line10 = lookup[_arc_numbers(_transmission(sys, "Line10"))]
    # Line1 out leaves the resistive member alone on the arc, so opening it changes the
    # arc's Pi model but not its susceptance.
    @test [m.arc_index for m in net.contingency_change.arc_modifications] ==
          sort!([pair, line10])
    unchanged =
        only(m for m in net.contingency_change.arc_modifications if m.arc_index == pair)
    @test iszero(unchanged.delta_b)
    @test unchanged.opened == 1
    @test !iszero(unchanged.delta_y12)
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => only(get_post_contingency_ptdf_rows(vmodf, a, [net])) for a in arcs)
    @test PNM.get_contingency_factor_cache(vmodf)[net].arc_indices == [line10]
    @test all(row -> all(isfinite, row), values(rows))
    err = _max_error_against_rebuild(
        a -> rows[a],
        arcs,
        PNM.get_bus_axis(vmodf),
        union(["Line1"], c);
        builder = _c_sys14_resistive_member,
    )
    @test err < 1e-10
end

@testset "a contingency arc with no susceptance leaves the Woodbury set" begin
    c = ["Line13", "Line10"]
    sys, vmodf, ids = _staged_fixture(_c_sys14_resistive_line, [c])
    mod = get_registered_contingencies(vmodf)[ids[c]].modification
    lookup = PNM.get_arc_lookup(vmodf)
    line13 = lookup[_arc_numbers(_transmission(sys, "Line13"))]
    line10 = lookup[_arc_numbers(_transmission(sys, "Line10"))]
    @test iszero(PNM._get_arc_susceptances(vmodf)[line13])
    @test [m.arc_index for m in mod.arc_modifications] == sort!([line13, line10])
    outage = PSY.get_supplemental_attribute(sys, ids[c])
    arcs = PNM.get_arc_axis(vmodf)
    bus_axis = PNM.get_bus_axis(vmodf)
    rows = Dict(a => vmodf[a, outage] for a in arcs)
    @test PNM.get_woodbury_cache(vmodf)[mod].arc_indices == [line10]
    @test all(row -> all(isfinite, row), values(rows))
    err = _max_error_against_rebuild(
        a -> rows[a],
        arcs,
        bus_axis,
        c;
        builder = _c_sys14_resistive_line,
    )
    @test err < 1e-10
    vptdf = VirtualPTDF(sys)
    err = _max_error_against_rebuild(
        a -> vptdf[a, mod],
        arcs,
        bus_axis,
        c;
        builder = _c_sys14_resistive_line,
    )
    @test err < 1e-10
end

@testset "base-topology contingency rows are the registered contingency's rows" begin
    sys = PSB.build_system(PSB.PSITestSystems, "test_RTS_GMLC_sys")
    for branch in PSY.get_components(PSY.ACTransmission, sys)
        outage = PSY.FixedForcedOutage(; outage_status = 1.0)
        PSY.add_supplemental_attribute!(sys, branch, outage)
    end
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    registered = get_registered_contingencies(vmodf)
    @test length(registered) > 100
    ids = sort!(collect(keys(registered)))
    outages = Dict(id => PSY.get_supplemental_attribute(sys, id) for id in ids)
    arcs = PNM.get_arc_axis(vmodf)
    lookup = PNM.get_arc_lookup(vmodf)
    # Fresh caches on the same factorization, so the comparison is exact on any backend.
    core = PNM.get_core(vmodf)
    oracle = VirtualMODF(core, sys)
    mismatches = Tuple{Int, Tuple{Int, Int}}[]
    for id in ids, arc in arcs
        expected = only(
            get_post_contingency_ptdf_rows(
                oracle,
                arc,
                [PostContingencyNetwork(oracle, id)],
            ),
        )
        _bitwise_equal(vmodf[arc, outages[id]], expected) &&
            _bitwise_equal(vmodf[lookup[arc], outages[id]], expected) &&
            _bitwise_equal(vmodf[arc, registered[id]], expected) &&
            _bitwise_equal(vmodf[lookup[arc], registered[id]], expected) ||
            push!(mismatches, (id, arc))
    end
    @test isempty(mismatches)

    # Rows pinned by populate_cache are what both paths return, with no solve: the cached row
    # objects are the ones populate_cache stored.
    pinned = VirtualMODF(core, sys)
    pinned_ids = ids[1:5]
    monitored = arcs[1:10]
    populate_cache(pinned, [outages[id] for id in pinned_ids]; monitored = monitored)
    row_caches = PNM.get_row_caches(pinned)
    n_factors = length(PNM.get_woodbury_cache(pinned))
    for id in pinned_ids
        rc = row_caches[registered[id].modification]
        n_rows = length(rc)
        net = PostContingencyNetwork(pinned, id)
        stored = Dict(arc => rc[lookup[arc]] for arc in monitored)
        for arc in monitored
            @test _bitwise_equal(pinned[arc, outages[id]], stored[arc])
            @test _bitwise_equal(
                only(get_post_contingency_ptdf_rows(pinned, arc, [net])),
                stored[arc],
            )
        end
        @test all(rc[lookup[arc]] === stored[arc] for arc in monitored)
        @test length(rc) == n_rows
        @test row_caches[registered[id].modification] === rc
    end
    @test length(row_caches) == length(pinned_ids)
    @test length(PNM.get_woodbury_cache(pinned)) == n_factors
end

@testset "base-topology contingency rows honor distributed slack" begin
    cases = (
        (_c_sys14_for_row_batches, [["Line3"], ["Line5", "Line9"], ["shifter"]]),
        (_case10, [["LOOP1-LOOP2-i_1"]]),
    )
    for (builder, contingencies) in cases
        sys, _, ids = _staged_fixture(builder, contingencies)
        buses = sort!([PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys)])
        slack = Dict(b => Float64(k) for (k, b) in enumerate(buses))
        vptdf = VirtualPTDF(sys; dist_slack = slack)
        vmodf = VirtualMODF(vptdf, sys)
        weights = PNM.get_dist_slack_normalized(vptdf)
        arcs = PNM.get_arc_axis(vptdf)
        bus_axis = PNM.get_bus_axis(vptdf)
        for names in contingencies
            outage = PSY.get_supplemental_attribute(sys, ids[names])
            mod = NetworkModification(vptdf, sys, outage)
            @test mod == get_registered_contingencies(vmodf)[ids[names]].modification
            rows = Dict(a => vptdf[a, mod] for a in arcs)
            err = _max_error_against_rebuild(
                a -> rows[a],
                arcs,
                bus_axis,
                names;
                builder = builder,
                dist_slack = slack,
            )
            @test err < 1e-10
            # The slack shifts the registered contingency's reference-bus row.
            for a in arcs
                reference_row = vmodf[a, outage]
                @test _bitwise_equal(
                    rows[a],
                    reference_row .- PNM.LinearAlgebra.dot(reference_row, weights),
                )
                @test _bitwise_equal(
                    only(get_post_modification_ptdf_rows(vptdf, a, [mod])),
                    rows[a],
                )
            end
        end
    end
    # Distributed slack is not supported for a contingency that islands the network.
    sys, _, ids = _staged_fixture(_case10, [["HV-LV-MV-i_1"]])
    buses = [PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys)]
    vptdf = VirtualPTDF(sys; dist_slack = Dict(b => 1.0 for b in buses))
    outage = PSY.get_supplemental_attribute(sys, ids[["HV-LV-MV-i_1"]])
    @test_throws ErrorException vptdf[1, NetworkModification(vptdf, sys, outage)]
end

# Every entry point computing a base-topology row, each on its own fresh caches over `core`,
# keyed by name. `mod` is the network's modification and `net` its base-topology network.
function _base_topology_entry_point_rows(core, sys, vptdf, mod, net, arcs)
    lookup = PNM.get_arc_lookup(vptdf)
    oracle = VirtualMODF(core, sys)
    by_getindex = VirtualMODF(core, sys)
    by_rows = VirtualMODF(core, sys)
    by_worker = VirtualMODF(core, sys)
    by_worker_factors = VirtualMODF(core, sys)
    pinned = VirtualMODF(core, sys)
    populate_cache(pinned, [mod]; monitored = arcs)
    worker = PNM.worker_core(by_worker)
    worker_wf = PNM.get_woodbury_factors(by_worker_factors, mod, worker)
    vptdf_wf = compute_woodbury_factors(vptdf, mod)
    rows = Dict{String, Dict{Tuple{Int, Int}, Any}}()
    entry_points = (
        "row function" => a -> only(get_post_contingency_ptdf_rows(oracle, a, [net])),
        "getindex" => a -> by_getindex[a, mod],
        "getindex by index" => a -> by_getindex[lookup[a], mod],
        "get_post_modification_ptdf_rows" =>
            a -> only(get_post_modification_ptdf_rows(by_rows, a, [mod])),
        "populate_cache" => a -> PNM.get_row_caches(pinned)[mod][lookup[a]],
        "worker row" => a -> get_post_modification_ptdf_row(by_worker, a, mod, worker),
        "worker apply_woodbury_correction" =>
            a -> PNM.apply_woodbury_correction(worker, lookup[a], worker_wf),
        "VirtualPTDF getindex" => a -> vptdf[a, mod],
        "VirtualPTDF rows" =>
            a -> only(get_post_modification_ptdf_rows(vptdf, a, [mod])),
        "VirtualPTDF apply_woodbury_correction" =>
            a -> apply_woodbury_correction(vptdf, a, vptdf_wf),
    )
    for (name, f) in entry_points
        rows[name] = Dict(a => f(a) for a in arcs)
    end
    return rows
end

# Adds a FixedAdmittance named "shunt" at the lowest-numbered bus of `sys`.
function _add_shunt!(sys)
    bus = argmin(PSY.get_number, PSY.get_components(PSY.ACBus, sys))
    PSY.add_component!(
        sys,
        PSY.FixedAdmittance(;
            name = "shunt",
            available = true,
            bus = bus,
            Y = 0.01 + 0.05im,
        ),
    )
    return sys
end

# The outaged component named `name`: a branch, the "shunt" admittance, or, for "generator",
# the first generator by name.
function _outage_component(sys, name)
    name == "shunt" && return PSY.get_component(PSY.FixedAdmittance, sys, name)
    if name == "generator"
        return argmin(PSY.get_name, PSY.get_components(PSY.Generator, sys))
    end
    return _transmission(sys, name)
end

# Entry points that take only Woodbury factors, so cannot tell the base network from a
# modification whose factors have no columns.
const _FACTORS_ONLY_ENTRY_POINTS =
    ("worker apply_woodbury_correction", "VirtualPTDF apply_woodbury_correction")

# `row` divided and multiplied by the arc susceptance `b`, or the zero row when `b` is zero.
function _rescaled_row(row, b)
    iszero(b) && return zeros(length(row))
    return (row ./ b) .* b
end

@testset "every base-topology entry point returns the row function's rows" begin
    rts = _add_shunt!(PSB.build_system(PSB.PSITestSystems, "test_RTS_GMLC_sys"))
    lines = sort!([PSY.get_name(l) for l in PSY.get_components(PSY.Line, rts)])
    transformers = sort!([
        PSY.get_name(t) for t in PSY.get_components(PSY.TwoWindingTransformer, rts)
    ])
    cases = (
        (
            () -> rts,
            [
                [lines[1]],
                [lines[2], lines[3]],
                [transformers[1]],
                [lines[4], transformers[2]],
                ["shunt"],
                ["generator"],
            ],
        ),
        (
            () -> _add_shunt!(_case10_resistive_loop()),
            [
                ["LOOP1-LOOP2-i_1"],
                ["LOOP1-LOOP2-i_1", "SERIES1-SERIES3-i_1"],
                ["HV-LOOP1-i_1"],
                ["HV-LV-MV-i_1"],
                ["shunt"],
                ["generator"],
            ],
        ),
    )
    for (builder, contingencies) in cases
        sys = builder()
        ids = Dict{Vector{String}, Int}()
        for names in contingencies
            outage = PSY.FixedForcedOutage(; outage_status = 1.0)
            for name in names
                PSY.add_supplemental_attribute!(sys, _outage_component(sys, name), outage)
            end
            ids[names] = IS.get_id(outage)
        end
        vptdf = VirtualPTDF(sys; linear_solver = "KLU")
        core = PNM.get_core(vptdf)
        registered = get_registered_contingencies(VirtualMODF(core, sys))
        arcs = PNM.get_arc_axis(vptdf)
        networks = Pair{String, PostContingencyNetwork}[
            join(names, ", ") => PostContingencyNetwork(
                PNM._BASE_NETWORK,
                registered[ids[names]].modification,
                ids[names],
            ) for names in contingencies
        ]
        push!(
            networks,
            "base network" =>
                PostContingencyNetwork(PNM._BASE_NETWORK, PNM._BASE_NETWORK, 0),
        )
        # The arithmetic of a correction with no Woodbury columns: the base solve divided and
        # multiplied by the arc susceptance; the zero row for an arc with no susceptance.
        lookup = PNM.get_arc_lookup(vptdf)
        arc_sus = core.arc_susceptances
        base_rows = Dict(a => get_ptdf_row(VirtualMODF(core, sys), a) for a in arcs)
        scaled = Dict(a => _rescaled_row(base_rows[a], arc_sus[lookup[a]]) for a in arcs)
        @test any(a -> !_bitwise_equal(scaled[a], base_rows[a]), arcs)
        mismatches = Tuple{String, String, Tuple{Int, Int}}[]
        for (label, net) in networks
            rows = _base_topology_entry_point_rows(
                core,
                sys,
                vptdf,
                net.contingency_change,
                net,
                arcs,
            )
            expected = rows["row function"]
            on_base = net.contingency_change == PNM._BASE_NETWORK
            @test all(row -> all(isfinite, row), values(expected))
            for (name, by_arc) in rows, a in arcs
                want = expected[a]
                if on_base && name in _FACTORS_ONLY_ENTRY_POINTS
                    want = scaled[a]
                end
                _bitwise_equal(by_arc[a], want) || push!(mismatches, (label, name, a))
            end
            if on_base
                for a in arcs
                    _bitwise_equal(expected[a], base_rows[a]) ||
                        push!(mismatches, (label, "get_ptdf_row", a))
                end
            elseif isempty(net.contingency_change.arc_modifications)
                @test !isempty(net.contingency_change.shunt_modifications)
                for a in arcs
                    _bitwise_equal(expected[a], scaled[a]) ||
                        push!(mismatches, (label, "(x / b) * b", a))
                end
            end
        end
        @test registered[ids[["generator"]]].modification == PNM._BASE_NETWORK
        @test isempty(mismatches)
    end
end

@testset "a contingency whose every arc has no susceptance leaves the base rows" begin
    sys, vmodf, ids = _staged_fixture(_c_sys14_resistive_line, [["Line13"]])
    mod = get_registered_contingencies(vmodf)[ids[["Line13"]]].modification
    line13 = _arc_numbers(_transmission(sys, "Line13"))
    @test iszero(PNM._get_arc_susceptances(vmodf)[PNM.get_arc_lookup(vmodf)[line13]])
    outage = PSY.get_supplemental_attribute(sys, ids[["Line13"]])
    arcs = PNM.get_arc_axis(vmodf)
    rows = Dict(a => vmodf[a, outage] for a in arcs)
    @test isempty(PNM.get_woodbury_cache(vmodf)[mod].arc_indices)
    @test all(row -> all(isfinite, row), values(rows))
    @test all(iszero, rows[line13])
    for a in arcs
        a == line13 && continue
        @test maximum(abs.(rows[a] .- get_ptdf_row(vmodf, a))) < 1e-12
    end
end

# Ring 1-2-3-4 with bus 5 radial off bus 3 and the chord 2-4 carried by "ZI1" (x = 0.1) and
# "ZI2" (x = -0.1), whose susceptances cancel: the chord has no DC susceptance, and the
# outage of "ZI2" alone gives it a nonzero delta_b.
function _ring_with_cancelling_chord()
    sys, buses = _mk_bus_system(5)
    arcs = Dict{Tuple{Int, Int}, PSY.Arc}()
    for (name, i, j, r, x) in (
        ("L12", 1, 2, 0.0, 0.1),
        ("L23", 2, 3, 0.0, 0.1),
        ("L34", 3, 4, 0.0, 0.1),
        ("L41", 4, 1, 0.0, 0.1),
        ("L35", 3, 5, 0.0, 0.1),
        ("ZI1", 2, 4, 1e-4, 0.1),
        ("ZI2", 2, 4, 1e-4, -0.1),
    )
        arc = get!(arcs, (i, j)) do
            new_arc = PSY.Arc(buses[i], buses[j])
            PSY.add_component!(sys, new_arc)
            return new_arc
        end
        _add_test_line!(sys, name, arc, r, x)
    end
    return sys
end

@testset "a contingency changing an arc with no susceptance and an end live on K raises an error for every arc" begin
    # (components out at K, contingency components): K = L12 keeps the network whole and
    # K = L35 cuts off bus 5. "L23" and "L34" with "ZI2" kill bus 3 and join the chord to
    # the dead bus's component, which takes the node-pair basis.
    cases = [
        (["L12"], ["ZI2"]),
        (["L12"], ["ZI2", "L23", "L34"]),
        (["L35"], ["ZI2"]),
        (["L35"], ["ZI2", "L23"]),
        (["L35"], ["ZI2", "L23", "L34"]),
    ]
    sys, vmodf, ids = _staged_fixture(_ring_with_cancelling_chord, unique(last.(cases)))
    chord = PNM.get_arc_lookup(vmodf)[_arc_numbers(_transmission(sys, "ZI2"))]
    @test iszero(PNM._get_arc_susceptances(vmodf)[chord])
    arcs = PNM.get_arc_axis(vmodf)
    for (k, c) in cases
        ts = TopologySequence(vmodf, sys, [_out_set(sys, k)])
        net = get_post_contingency_network(ts, 1, ids[c])
        @test net.topology != PNM._BASE_NETWORK
        change = only(
            m for m in net.contingency_change.arc_modifications if m.arc_index == chord
        )
        @test !iszero(change.delta_b)
        for a in arcs
            @test_throws r"zero DC susceptance" get_post_contingency_ptdf_rows(
                vmodf,
                a,
                [net],
            )
        end
        @test isempty(PNM.get_network_row_caches(vmodf))
        PNM.clear_caches!(vmodf)
    end
end

@testset "an invalid topology raises an error for every arc, out-of-service arcs included" begin
    sys, vmodf, ids = _staged_fixture(_ring_with_cancelling_chord, [["L35"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L12", "L23", "ZI2"])])
    net = get_post_contingency_network(ts, 1, ids[["L35"]])
    for a in PNM.get_arc_axis(vmodf)
        @test_throws r"zero DC susceptance" get_post_contingency_ptdf_rows(vmodf, a, [net])
    end
    @test isempty(PNM.get_network_row_caches(vmodf))
end

@testset "a batch holding a rejected network raises an error and caches nothing" begin
    sys, vmodf, ids = _staged_fixture(_ring_with_cancelling_chord, [["ZI2"], ["L35"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L12"])])
    bad = get_post_contingency_network(ts, 1, ids[["ZI2"]])
    good = get_post_contingency_network(ts, 1, ids[["L35"]])
    open_arc = _arc_numbers(_transmission(sys, "L12"))
    @test_throws r"zero DC susceptance" get_post_contingency_ptdf_rows(
        vmodf,
        open_arc,
        [good, bad],
    )
    @test isempty(PNM.get_network_row_caches(vmodf))
    @test all(iszero, only(get_post_contingency_ptdf_rows(vmodf, open_arc, [good])))
end

@testset "islands count an arc whose cancelling members no longer cancel" begin
    sys, vmodf, ids = _staged_fixture(_ring_with_cancelling_chord, [["ZI2"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L12", "L23"])])
    @test get_islands(vmodf, get_post_contingency_network(ts, 1, ids[["ZI2"]])) ==
          ([[1, 2, 3, 4, 5]], Set([1]))
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L12", "L41", "L23"])])
    net = get_post_contingency_network(ts, 1, ids[["ZI2"]])
    @test get_islands(vmodf, net) == ([[1], [2, 3, 4, 5]], Set([1]))
    @test all(a -> all(iszero, only(get_post_contingency_ptdf_rows(vmodf, a, [net]))),
        PNM.get_arc_axis(vmodf))
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["L12", "L23", "ZI2"])])
    @test get_islands(ts, 1) == ([[1, 2, 3, 4, 5]], Set([1]))
    @test_throws r"zero DC susceptance" ts[_arc_numbers(_transmission(sys, "L34")), 1]
end

@testset "a supplemental attribute that is not an outage raises an error" begin
    sys, vmodf, _ = _staged_system(String[])
    bus = argmin(PSY.get_number, PSY.get_components(PSY.ACBus, sys))
    geo =
        IS.GeographicInfo(; geo_json = Dict("type" => "Point", "coordinates" => [1.0, 2.0]))
    PSY.add_supplemental_attribute!(sys, bus, geo)
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}()])
    err = @test_throws ArgumentError get_post_contingency_network(ts, 1, IS.get_id(geo))
    @test occursin("not a PSY.Outage", sprint(showerror, err.value))
end

@testset "a contingency's components resolve once per sequence" begin
    function builder()
        sys = first(_c_sys14_with_parallel_pair(; r_scale = 2.0))
        PSY.set_available!(PSY.get_component(PSY.Line, sys, "Line5"), false)
        return sys
    end
    with_unavailable = ["Line3", "Line5"]
    sys, vmodf, ids = _staged_fixture(builder, [["Line3"], with_unavailable])
    line7 = _transmission(sys, "Line7")
    removed = [
        Set{PSY.Component}([line7]),
        Set{PSY.Component}(),
        Set{PSY.Component}([line7]),
    ]
    ts = TopologySequence(vmodf, sys, removed)
    id = ids[with_unavailable]
    first_network = get_post_contingency_network(ts, 1, id)
    memoized = ts.contingency_components[id]
    networks = [
        first_network,
        [get_post_contingency_network(ts, t, id) for t in 2:length(removed)]...,
    ]
    @test ts.contingency_components[id] === memoized
    @test collect(keys(ts.contingency_components)) == [ids[with_unavailable]]
    @test only(values(ts.contingency_components)) ==
          PSY.Component[_transmission(sys, "Line3")]
    # The unavailable member is dropped, so on every topology the outage's network is the
    # one a fresh sequence resolves for Line3 alone.
    for (t, network) in enumerate(networks)
        fresh = TopologySequence(vmodf, sys, removed)
        @test network == get_post_contingency_network(fresh, t, ids[["Line3"]])
    end
end

@testset "Concurrent post-contingency row queries match serial queries" begin
    result = _concurrent_post_contingency_rows(4)
    @test result.same
    @test result.off_base == 2
    @test result.stats.contingency_factors.entries == 2
    @test result.stats.base_solves.misses == result.stats.base_solves.entries

    # The test worker runs one thread; repeat on four real threads in a subprocess.
    script = """
    include($(repr(joinpath(@__DIR__, "includes.jl"))))
    r = _concurrent_post_contingency_rows(4 * Threads.nthreads())
    println("nthreads=", Threads.nthreads(), " same=", r.same,
        " misses_equal_entries=", r.stats.base_solves.misses == r.stats.base_solves.entries)
    """
    project = "--project=$(Base.active_project())"
    cmd = `$(Base.julia_cmd()) -t 4 --startup-file=no $project -e $script`
    stdout_buf, stderr_buf = IOBuffer(), IOBuffer()
    process = run(pipeline(ignorestatus(cmd); stdout = stdout_buf, stderr = stderr_buf))
    output = String(take!(stdout_buf))
    errors = String(take!(stderr_buf))
    passed =
        success(process) &&
        occursin("nthreads=4 same=true misses_equal_entries=true", output)
    passed ||
        @error "The four-thread subprocess did not succeed with matching rows" output errors
    @test passed
end

# A row-batch system with one contingency on "Line3" and a zero-admittance shunt, whose
# registered modification keeps the shunt's zero entry.
function _zero_shunt_contingency()
    sys = _c_sys14_for_row_batches()
    bus = argmin(PSY.get_number, PSY.get_components(PSY.ACBus, sys))
    shunt =
        PSY.FixedAdmittance(; name = "zero_shunt", available = true, bus = bus, Y = 0.0im)
    PSY.add_component!(sys, shunt)
    outage = PSY.FixedForcedOutage(; outage_status = 1.0)
    for component in (_transmission(sys, "Line3"), shunt)
        PSY.add_supplemental_attribute!(sys, component, outage)
    end
    id = IS.get_id(outage)
    vmodf = VirtualMODF(VirtualPTDF(sys), sys)
    registered = get_registered_contingencies(vmodf)[id].modification
    @test any(s -> iszero(s.delta_y), registered.shunt_modifications)
    return sys, vmodf, id, registered
end

@testset "a base-topology network with a zero shunt out is the registered one" begin
    sys, vmodf, id, registered = _zero_shunt_contingency()
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}()])
    @test get_topology_index(ts, 1) == 0
    net = get_post_contingency_network(ts, 1, id)
    @test net == PostContingencyNetwork(vmodf, id)
    @test hash(net) == hash(PostContingencyNetwork(vmodf, id))
    @test net.contingency_change == registered
    arcs = PNM.get_arc_axis(vmodf)
    for arc in arcs
        get_post_contingency_ptdf_rows(vmodf, arc, [net])
    end
    row_caches = PNM.get_row_caches(vmodf)
    @test collect(keys(row_caches)) == [registered]
    @test length(row_caches[registered]) == length(arcs)
end

@testset "a generator-only step shares the registered contingency's network and caches" begin
    sys, vmodf, id, registered = _zero_shunt_contingency()
    generator = argmin(PSY.get_name, PSY.get_components(PSY.ThermalStandard, sys))
    ts = TopologySequence(vmodf, sys, [Set{PSY.Component}([generator])])
    @test get_topology_index(ts, 1) == 1
    @test PNM._topology_modification(ts, 1) == PNM._BASE_NETWORK
    net = get_post_contingency_network(ts, 1, id)
    base_net = PostContingencyNetwork(vmodf, id)
    @test net == base_net
    @test hash(net) == hash(base_net)
    @test net.contingency_change == registered
    arcs = PNM.get_arc_axis(vmodf)
    rows =
        Dict(arc => only(get_post_contingency_ptdf_rows(vmodf, arc, [net])) for arc in arcs)
    fresh = VirtualMODF(PNM.get_core(vmodf), sys)
    for arc in arcs
        @test rows[arc] == fresh[arc, registered]
    end
    row_caches = PNM.get_row_caches(vmodf)
    @test collect(keys(row_caches)) == [registered]
    @test length(row_caches[registered]) == length(arcs)
    @test collect(keys(PNM.get_woodbury_cache(vmodf))) == [registered]
    @test isempty(PNM.get_network_row_caches(vmodf))
    @test isempty(PNM.get_contingency_factor_cache(vmodf))
end

# Path 1-2-3 with the pair 1-2 carried by "P1" (x = 0.1), "P2" (x = -0.1) and "P3"
# (x = 0.1): with "P3" out the remaining members cancel and cut buses 2 and 3 off, and
# opening "P2" as well reconnects them.
function _path_with_cancelling_pair()
    sys, buses = _mk_bus_system(3)
    pair = PSY.Arc(buses[1], buses[2])
    PSY.add_component!(sys, pair)
    for (name, x) in (("P1", 0.1), ("P2", -0.1), ("P3", 0.1))
        _add_test_line!(sys, name, pair, 0.0, x)
    end
    tail = PSY.Arc(buses[2], buses[3])
    PSY.add_component!(sys, tail)
    _add_test_line!(sys, "L23", tail, 0.0, 0.1)
    return sys
end

@testset "a contingency reconnecting buses K cuts off raises an error for every arc" begin
    sys, vmodf, ids =
        _staged_fixture(_path_with_cancelling_pair, [["P2"], ["P2", "L23"]])
    ts = TopologySequence(vmodf, sys, [_out_set(sys, ["P3"])])
    islands, refs = get_islands(ts, 1)
    @test Set(Set(island) for island in islands) == Set([Set([1]), Set([2, 3])])
    @test [islands[r] for r in refs] == [[1]]
    for id in (ids[["P2"]], ids[["P2", "L23"]])
        net = get_post_contingency_network(ts, 1, id)
        for arc in PNM.get_arc_axis(vmodf)
            @test_throws r"cannot reconnect a dead island" get_post_contingency_ptdf_rows(
                vmodf,
                arc,
                [net],
            )
        end
        @test isempty(PNM.get_network_row_caches(vmodf))
    end
end
