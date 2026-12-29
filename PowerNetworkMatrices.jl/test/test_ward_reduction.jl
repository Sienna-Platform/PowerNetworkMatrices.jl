function _basic_test_ward_reduction(sys, study_buses)
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    wr = get_network_reduction_data(ybus)
    @test isa(wr, NetworkReductionData)
    @test get_reductions(wr) ==
          PNM.ReductionContainer(;
        ward_reduction = WardReduction(study_buses),
        zero_impedance_reduction = PNM.ZeroImpedanceBranchReduction(),
    )
    external_buses =
        setdiff([get_number(x) for x in get_components(ACBus, sys)], study_buses)
    @test !isempty(wr.added_admittance_map)
    @test !isempty(wr.added_arc_impedance_map)
    for external_bus in external_buses
        @test external_bus ∉ keys(wr.bus_reduction_map)
        @test external_bus ∈ keys(wr.reverse_bus_search_map)
    end
    # Validate boundary_bus_to_removed_arcs: for each boundary bus, its arc set should
    # match the set of arcs in the original system that connect it to external buses
    A_full = IncidenceMatrix(sys)
    study_buses_set = Set(study_buses)
    expected_bb_to_arcs = Dict{Int, Set{Tuple{Int, Int}}}()
    for arc in PNM.get_arc_axis(A_full)
        if arc[1] ∈ study_buses_set && arc[2] ∉ study_buses_set
            set = get!(expected_bb_to_arcs, arc[1], Set{Tuple{Int, Int}}())
            push!(set, arc)
        elseif arc[2] ∈ study_buses_set && arc[1] ∉ study_buses_set
            set = get!(expected_bb_to_arcs, arc[2], Set{Tuple{Int, Int}}())
            push!(set, arc)
        end
    end
    @test wr.boundary_bus_to_removed_arcs == expected_bb_to_arcs
end

function _check_for_repeated_arcs(matrix)
    nrd = get_network_reduction_data(matrix)
    arc_axis = PNM.get_arc_axis(matrix)
    for arc_tuple in keys(nrd.added_arc_impedance_map)
        @test arc_tuple ∈ arc_axis
        @test (arc_tuple[2], arc_tuple[1]) ∉ arc_axis
    end
    return
end

function _test_matrices_ward_reduction(sys, study_buses)
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    wr = get_network_reduction_data(ybus)
    added_branch_arcs = [x for x in keys(wr.added_arc_impedance_map)]
    direct_arcs = [x for x in keys(wr.direct_branch_map)]
    parallel_arcs = [x for x in keys(wr.parallel_branch_map)]
    expected_arc_axis = union(Set(added_branch_arcs), Set(direct_arcs), Set(parallel_arcs))
    A = IncidenceMatrix(
        sys;
        network_reductions = NetworkReduction[WardReduction(study_buses)],
    )
    _check_for_repeated_arcs(A)
    @test Set(A.axes[1]) == expected_arc_axis
    @test Set(A.axes[2]) == Set(study_buses)

    Adj = AdjacencyMatrix(
        sys;
        network_reductions = NetworkReduction[WardReduction(study_buses)],
    )
    @test Set(Adj.axes[1]) == Set(study_buses)
    @test Set(Adj.axes[2]) == Set(study_buses)

    BA = BA_Matrix(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    _check_for_repeated_arcs(BA)
    @test Set(BA.axes[2]) == expected_arc_axis
    @test Set(BA.axes[1]) == Set(study_buses)

    Y = Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    @test Set(Y.axes[1]) == Set(study_buses)
    @test Set(Y.axes[2]) == Set(study_buses)

    PTDF_ = PTDF(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    _check_for_repeated_arcs(PTDF_)
    @test Set(PNM.get_bus_axis(PTDF_)) == Set(study_buses)
    @test Set(PNM.get_arc_axis(PTDF_)) == expected_arc_axis

    LODF_ = LODF(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    _check_for_repeated_arcs(LODF_)
    @test Set(LODF_.axes[1]) == expected_arc_axis
    @test Set(LODF_.axes[2]) == expected_arc_axis

    vPTDF_ =
        VirtualPTDF(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    _check_for_repeated_arcs(vPTDF_)
    @test Set(PNM.get_bus_axis(vPTDF_)) == Set(study_buses)
    @test Set(PNM.get_arc_axis(vPTDF_)) == expected_arc_axis

    vLODF_ =
        VirtualLODF(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    _check_for_repeated_arcs(vLODF_)
    @test Set(vLODF_.axes[1]) == expected_arc_axis
    @test Set(vLODF_.axes[2]) == expected_arc_axis
end

@testset "Basic ward reduction" begin
    sys = PSB.build_system(PSB.PSIDSystems, "3 Bus Inverter Base")
    study_buses = [101, 102]
    _basic_test_ward_reduction(sys, study_buses)
    _test_matrices_ward_reduction(sys, study_buses)

    # Parked: `psid_test_ieee_9bus` predates IS4 integer ids and has no raw source. Restore with the dynamics campaign.
    # sys = PSB.build_system(PSB.PSIDTestSystems, "psid_test_ieee_9bus")
    # study_buses = [1, 2, 5, 4, 7]
    # _basic_test_ward_reduction(sys, study_buses)
    # _test_matrices_ward_reduction(sys, study_buses)

    sys = PSB.build_system(PSB.PSISystems, "RTS_GMLC_DA_sys")
    bus_numbers = [get_number(x) for x in get_components(ACBus, sys)]
    study_buses = filter!(x -> digits(x)[end] == 1, bus_numbers)  #study buses are from area 1
    _basic_test_ward_reduction(sys, study_buses)
    _test_matrices_ward_reduction(sys, study_buses)

    # 109 keeps the 110-109 phase shifter inside the study area; see the rejection test.
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    study_buses = [101, 114, 110, 111, 109]
    _basic_test_ward_reduction(sys, study_buses)
    _test_matrices_ward_reduction(sys, study_buses)
end

@testset "Test similarity of PTDF with Ward" begin
    sys = PSB.build_system(PSB.PSIDSystems, "3 Bus Inverter Base")
    ptdf_3 = PTDF(sys)
    ptdf_2 = @test_logs (
        :warn,
        r"Equivalent arc impedance computed during Ward reduction is in parallel with existing system arc.",
    ) match_mode = :any PTDF(
        sys;
        network_reductions = NetworkReduction[WardReduction([101, 102])],
    )
    existing_line_susceptance = PNM.get_series_susceptance(
        get_network_reduction_data(ptdf_2).direct_branch_map[(101, 102)],
        u"SU",
    )
    # The ward equivalent is a detached synthetic branch storing system-base
    # impedance; read it back with device base (identity).
    ward_line_susceptance = PNM.get_series_susceptance(
        get_network_reduction_data(ptdf_2).added_arc_impedance_map[(101, 102)],
        u"CU",
    )
    ward_multiplier =
        existing_line_susceptance / (existing_line_susceptance + ward_line_susceptance)
    @test abs(ptdf_3[(101, 102), 102] - ward_multiplier * ptdf_2[(101, 102), 102]) < 0.007
end

@testset "Ward corner cases" begin
    sys = build_hvdc_with_small_island()
    wr = get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[WardReduction([1, 2, 3])]),
    )

    @test isa(wr, NetworkReductionData)
    @test length(wr.bus_reduction_map) == 3

    wr = get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[WardReduction([1])]),
    )
    @test isa(wr, NetworkReductionData)
    @test length(wr.bus_reduction_map) == 1
    @test length(wr.added_arc_impedance_map) == 0
    @test length(wr.added_admittance_map) == 1

    # Study buses covering one island entirely: Ward cannot reduce inside it, but the other
    # islands are still eliminated, so this is legitimate and only warns. Asserted by
    # behavior; `@test_logs` MethodErrors on failure in this suite.
    wr = get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[WardReduction([15, 16, 17])]),
    )
    @test isa(wr, NetworkReductionData)
    @test !isempty(PNM.get_removed_buses(wr))
    @test length(wr.added_arc_impedance_map) == 0
    @test length(wr.added_admittance_map) == 0

    @test_throws IS.DataFormatError get_network_reduction_data(
        Ybus(
            sys;
            network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4, 5, 17])],
        ),
    )
    @test_throws IS.DataFormatError get_network_reduction_data(
        Ybus(
            sys;
            network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4, 5, 100])],
        ),
    )
    @test_throws IS.DataFormatError get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[WardReduction([2, 3, 4])]),
    )
end

@testset "WardReduction with isolated buses" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    sys_with_isolated = deepcopy(sys)
    bus6 = ACBus(;
        number = 6,
        name = "Bus 6",
        available = true,
        bustype = ACBusTypes.REF,
        voltage_setpoint = 1.0,
        voltage_limits = (min = 0.9, max = 1.05),
        base_voltage = 69.0,
        input_basis = u"CU",
    )
    add_component!(sys_with_isolated, bus6)
    bus5 = get_component(ACBus, sys_with_isolated, "nodeD")
    hvdc1 = TwoTerminalGenericHVDCLine(; input_basis = u"CU",
        name = "Line18",
        available = true,
        active_power_setpoint = 0.0,
        arc = Arc(; from = bus5, to = bus6),
        rating = 100.0,
        reactive_power_limits_from = (min = -100.0, max = 100.0),
        reactive_power_limits_to = (min = -100.0, max = 100.0),
    )
    add_component!(sys_with_isolated, hvdc1)
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4])])
    ybus_with_isolated = Ybus(
        sys_with_isolated;
        network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4])],
    )
    @test ybus.data == ybus_with_isolated.data
    # Building PTDF tests handling of subnetwork_axes when an entire subnetwork is eliminated during reduction:
    @test isa(PTDF(ybus_with_isolated), PTDF)
end

@testset "Ward: a total no-op is rejected rather than silently recorded" begin
    # A study area covering the whole of the only island leaves Ward nothing to do: no
    # bus is eliminated inside it, and there is no other island to drop. Recording the
    # reduction as applied would let every downstream consumer believe the network was
    # reduced when it was not.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    ybus = Ybus(sys)
    all_buses = collect(PNM.get_bus_axis(ybus))
    @test length(ybus.subnetwork_axes) == 1

    @test_throws IS.DataFormatError Ybus(
        sys;
        network_reductions = NetworkReduction[WardReduction(all_buses)],
    )
end

@testset "Ward: study buses covering one island still drops the others" begin
    # The same condition is legitimate when other islands exist: Ward cannot reduce inside
    # the study island but does eliminate every other one, so it must not throw. The extra
    # island is a bus reachable only over an HVDC line, which the AC Ybus never sees.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    bus6 = ACBus(;
        number = 6, name = "Bus 6", available = true, bustype = ACBusTypes.REF,
        voltage_setpoint = 1.0, voltage_limits = (min = 0.9, max = 1.05),
        base_voltage = 69.0,
        input_basis = u"CU",
    )
    add_component!(sys, bus6)
    add_component!(
        sys,
        TwoTerminalGenericHVDCLine(; input_basis = u"CU",
            name = "Line18", available = true, active_power_setpoint = 0.0,
            arc = Arc(; from = get_component(ACBus, sys, "nodeD"), to = bus6),
            rating = 100.0,
            reactive_power_limits_from = (min = -100.0, max = 100.0),
            reactive_power_limits_to = (min = -100.0, max = 100.0),
        ),
    )

    ybus = Ybus(sys)
    @test length(ybus.subnetwork_axes) > 1
    main = [b for b in PNM.get_bus_axis(ybus) if b != 6]

    reduced = Ybus(sys; network_reductions = NetworkReduction[WardReduction(main)])
    @test Set(PNM.get_bus_axis(reduced)) == Set(main)
    @test 6 ∉ PNM.get_bus_axis(reduced)
end

@testset "Ward: an outaged branch outside the study area is rejected" begin
    # Ward's `study_buses` defines the retained network, so a contingency on a branch
    # outside it can never be represented: after the reduction that arc is gone and the
    # MODF would silently return the base-case row. Reject at specification time rather
    # than quietly widening the study area to swallow it.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    nums = sort([PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys)])
    study = nums[1:5]
    sset = Set(study)

    external = nothing
    for br in PSY.get_components(PSY.ACTransmission, sys)
        (fb, tb) = PNM.get_arc_tuple(br)
        if !(fb in sset) && !(tb in sset)
            external = br
            break
        end
    end
    @test external !== nothing
    PSY.add_supplemental_attribute!(
        sys, external, PSY.FixedForcedOutage(; outage_status = 1.0),
    )

    @test_throws IS.ConflictingInputsError VirtualMODF(
        sys;
        network_reductions = NetworkReduction[WardReduction(study)],
    )
end

@testset "Ward: an irreducible bus outside the study area is rejected" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    study = [1, 2, 3, 4, 5]
    reductions = NetworkReduction[WardReduction(study)]
    result = @test_throws IS.DataFormatError Ybus(
        sys;
        network_reductions = reductions,
        irreducible_components = bus_number_selector([2, 9]),
    )
    @test occursin("exclude buses the reductions must keep: 9 (irreducible_components).",
        sprint(showerror, result.value))

    ybus = Ybus(
        sys;
        network_reductions = reductions,
        irreducible_components = bus_number_selector([2]),
    )
    @test Set(PNM.get_bus_axis(ybus)) == Set(study)
end

# The first component of type `T` in `sys` that touches no bus in `study`.
function _component_outside(::Type{T}, sys, study) where {T}
    for component in PSY.get_components(T, sys)
        buses = PNM.get_irreducible_bus_numbers(
            sys,
            make_selector(T, PSY.get_name(component)),
        )
        isdisjoint(buses, study) && return component
    end
    error("no $(T) outside the study area")
end

@testset "Ward: an outaged generator outside the study area builds" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    study = [1, 2, 3, 4, 5]
    generator = _component_outside(PSY.ThermalStandard, sys, study)
    PSY.add_supplemental_attribute!(
        sys, generator, PSY.FixedForcedOutage(; outage_status = 1.0),
    )
    reductions = NetworkReduction[WardReduction(study)]
    vmodf = VirtualMODF(sys; network_reductions = reductions)
    nrd = PNM.get_network_reduction_data(vmodf)
    @test Set(keys(PNM.get_bus_reduction_map(nrd))) == Set(study)

    @test_throws IS.DataFormatError VirtualMODF(
        sys;
        network_reductions = reductions,
        irreducible_components = bus_number_selector([9]),
    )
end

@testset "Ward: an unregistered outaged branch outside the study area builds" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    study = [1, 2, 3, 4, 5]
    branch = _component_outside(PSY.Line, sys, study)
    PSY.add_supplemental_attribute!(
        sys, branch, PSY.FixedForcedOutage(; outage_status = 1.0),
    )
    vmodf = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[WardReduction(study)],
        automatically_register_outages = false,
    )
    nrd = PNM.get_network_reduction_data(vmodf)
    @test Set(keys(PNM.get_bus_reduction_map(nrd))) == Set(study)
end

@testset "Ward: an outaged branch inside the study area is accepted" begin
    # The complement of the case above: a contingency wholly inside the study area
    # survives the reduction, so the specification is consistent and the build proceeds.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    nums = sort([PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys)])
    study = nums[1:8]
    sset = Set(study)

    internal = nothing
    for br in PSY.get_components(PSY.ACTransmission, sys)
        (fb, tb) = PNM.get_arc_tuple(br)
        if fb in sset && tb in sset
            internal = br
            break
        end
    end
    @test internal !== nothing
    PSY.add_supplemental_attribute!(
        sys, internal, PSY.FixedForcedOutage(; outage_status = 1.0),
    )

    vmodf = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[WardReduction(study)],
    )
    nrd = PNM.get_network_reduction_data(vmodf)
    # Ward actually reduced: the retained bus set is the study area, not the whole system.
    @test Set(keys(PNM.get_bus_reduction_map(nrd))) == sset
    @test length(nums) > length(study)
end

@testset "Ward: added arcs answer get_effective_series_susceptance" begin
    # Added Ward arcs are detached; their r/x are already system base, so read u"CU".
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4, 5])])
    nr = get_network_reduction_data(ybus)
    added = nr.added_arc_impedance_map
    @test !isempty(added)
    for (arc, component) in added
        b = PNM.get_effective_series_susceptance(component, nr)
        @test isfinite(b)
        @test b ≈ 1 / PSY.get_x(component, u"CU")
    end
end

@testset "Ward: BA adds the line and the equivalent on an arc shared with the equivalent" begin
    # 101-102 carries an existing line and gets a Ward equivalent filed under the same key
    # (`ward_reduction.jl`). BA adds the susceptances of both, as for a parallel group, and
    # does not take only the co-keyed entry.
    sys = PSB.build_system(PSB.PSIDSystems, "3 Bus Inverter Base")
    ybus = @test_logs (
        :warn,
        r"Equivalent arc impedance computed during Ward reduction is in parallel with existing system arc.",
    ) match_mode = :any Ybus(
        sys;
        network_reductions = NetworkReduction[WardReduction([101, 102])],
    )
    nr = get_network_reduction_data(ybus)
    arc = (101, 102)
    @test haskey(PNM.get_added_arc_impedance_map(nr), arc)
    @test haskey(PNM.get_direct_branch_map(nr), arc)

    line = PNM.get_direct_branch_map(nr)[arc]
    b_direct_only = PNM.get_effective_series_susceptance(line, nr)

    bus_lookup = PNM.get_bus_lookup(ybus)
    ix_from = PNM.get_bus_index(101, bus_lookup, nr)
    ix_arc = findfirst(==(arc), PNM.get_arc_axis(nr))
    b_BA = BA_Matrix(ybus).data[ix_from, ix_arc]

    ward = PNM.get_added_arc_impedance_map(nr)[arc]
    b_expected = b_direct_only + PNM.get_effective_series_susceptance(ward, nr)

    @test b_BA ≈ b_expected rtol = 1e-5
    @test !isapprox(b_BA, b_direct_only; rtol = 1e-3)
end

@testset "Ward: a phase shifter in the external area is rejected" begin
    # A phase shift makes the external equivalent asymmetric (y_eq[i, j] != y_eq[j, i]);
    # GenericArcImpedance is symmetric, so Ward must refuse instead of keeping one triangle.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    study = [1, 2, 3, 4, 5]
    @test !isempty(
        get_network_reduction_data(
            Ybus(sys; network_reductions = NetworkReduction[WardReduction(study)]),
        ).added_arc_impedance_map,
    )
    arc = Arc(; from = PSY.get_bus(sys, 6), to = PSY.get_bus(sys, 9))
    add_component!(sys, arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "PST_6_9",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = arc,
                tap = 1.0,
                alpha = 0.2,
                available = true,
                
                
                rating = 1.0,
                base_power = 100.0,
                base_voltage_primary = PSY.get_base_voltage(PSY.get_bus(sys, 6)),
                r = 0.0,
                x = 0.2,
            ),
            magnetizing_shunt = Complex(0.0, 0.0),
        ),
    )
    @test_throws r"asymmetric.*bus" Ybus(
        sys;
        network_reductions = NetworkReduction[WardReduction(study)],
    )

    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    @test_throws r"asymmetric.*bus" Ybus(
        sys;
        network_reductions = NetworkReduction[WardReduction([101, 114, 110, 111])],
    )
end

@testset "Ward reduction maps external buses to the electrically closest boundary bus" begin
    # The PSS/E 14-bus case has a phase shifter in the external area, so its Ward
    # equivalent is refused (see the test above); c_sys14 has none.
    sys = PSB.build_system(PSITestSystems, "c_sys14")
    study_buses = [1, 2, 5, 6]
    ybus_full = Ybus(sys)
    wr = get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)]),
    )
    bus_axis = PNM.get_bus_axis(ybus_full)
    lookup = Dict(b => i for (i, b) in enumerate(bus_axis))
    Z = inv(Matrix(ybus_full.data))
    boundary_buses = collect(keys(wr.boundary_bus_to_removed_arcs))
    external_buses = setdiff(bus_axis, study_buses)
    for b in external_buses
        distances = [
            imag(
                Z[lookup[b], lookup[b]] + Z[lookup[j], lookup[j]] -
                2 * Z[lookup[b], lookup[j]],
            ) for j in boundary_buses
        ]
        @test wr.reverse_bus_search_map[b] == boundary_buses[argmin(distances)]
    end
end

@testset "Ward reduction maps an external bus to the boundary bus it is tied to most tightly" begin
    # Bus 103 is external. It is tied to boundary bus 102 by a short line and to boundary
    # bus 101 by a long one, and bus 101 has a strong shunt to ground. The shunt makes
    # every transfer impedance into 101 small, but 102 is still the electrically closer bus.
    sys = PSB.build_system(PSB.PSIDSystems, "3 Bus Inverter Base")
    set_x!(get_component(Line, sys, "BUS 1-BUS 2-i_1"), 0.9 * u"SU")
    set_x!(get_component(Line, sys, "BUS 1-BUS 3-i_1"), 0.9 * u"SU")
    set_x!(get_component(Line, sys, "BUS 2-BUS 3-i_1"), 0.05 * u"SU")
    add_component!(
        sys,
        FixedAdmittance(;
            name = "shunt_bus_1",
            available = true,
            bus = get_component(ACBus, sys, "BUS 1"),
            Y = complex(0.0, -10.0),
        ),
    )
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction([101, 102])])
    wr = get_network_reduction_data(ybus)
    @test wr.reverse_bus_search_map[103] == 102
end
