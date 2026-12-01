import Logging

function _sys_with_open_switch(; x = 0.05, r = 0.01)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    arc = PSY.Arc(buses[1], buses[3])
    PSY.add_component!(sys, arc)
    switch = PSY.DiscreteControlledACBranch(nothing)
    switch.name = "tie_switch"
    switch.arc = arc
    switch.x = x
    switch.r = r
    switch.available = true
    switch.branch_status = PSY.DiscreteControlledBranchStatus.OPEN
    PSY.add_component!(sys, switch)
    return sys, switch, (PSY.get_number(buses[1]), PSY.get_number(buses[3]))
end

const _STUB_BUS = 99

# A new leaf bus joined to the network by a line and, in parallel, an open switch. A radial
# reduction removes the leaf with both branches unless the leaf is kept.
function _sys_with_open_stub_switch()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    hub = first(sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number))
    leaf = PSY.ACBus(;
        number = _STUB_BUS,
        name = "leaf_bus",
        available = true,
        bustype = PSY.ACBusTypes.PQ,
        angle = 0.0,
        magnitude = 1.0,
        voltage_limits = (min = 0.9, max = 1.1),
        base_voltage = PSY.get_base_voltage(hub),
        input_basis = u"CU",
    )
    PSY.add_component!(sys, leaf)
    arc = PSY.Arc(; from = hub, to = leaf)
    PSY.add_component!(sys, arc)
    line = PSY.Line(; input_basis = u"CU",
        name = "stub_line",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = arc,
        r = 0.01,
        x = 0.1,
        b = (from = 0.0, to = 0.0),
        rating = 10.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    PSY.add_component!(sys, line)
    switch = PSY.DiscreteControlledACBranch(nothing)
    switch.name = "stub_switch"
    switch.arc = arc
    switch.x = 0.05
    switch.r = 0.01
    switch.available = true
    switch.branch_status = PSY.DiscreteControlledBranchStatus.OPEN
    PSY.add_component!(sys, switch)
    return sys, switch
end

function _has_arc(ybus, arc)
    nrd = PNM.get_network_reduction_data(ybus)
    return haskey(PNM.get_direct_branch_map(nrd), arc) ||
           haskey(PNM.get_parallel_branch_map(nrd), arc)
end

_irreducible_branch_buses(ybus) =
    PNM.get_irreducible_branch_buses(PNM.get_reductions(PNM.get_network_reduction_data(ybus)))

_arc_bus_numbers(branch) = (
    PSY.get_number(PSY.get_from(PSY.get_arc(branch))),
    PSY.get_number(PSY.get_to(PSY.get_arc(branch))),
)

@testset "closed_switches includes an OPEN switch in the base network" begin
    sys, switch, arc = _sys_with_open_switch()
    @test !_has_arc(PNM.Ybus(sys), arc)
    ybus = PNM.Ybus(sys; closed_switches = [switch])
    @test _has_arc(ybus, arc)

    sys_closed, switch_closed, _ = _sys_with_open_switch()
    switch_closed.branch_status = PSY.DiscreteControlledBranchStatus.CLOSED
    @test PNM.Ybus(sys_closed).data ≈ ybus.data
end

@testset "closed_switches never adds an unavailable switch" begin
    sys, switch, arc = _sys_with_open_switch()
    PSY.set_available!(switch, false)
    @test !_has_arc(PNM.Ybus(sys; closed_switches = [switch]), arc)
end

@testset "Zero-impedance switch kept for its schedule survives and logs at debug" begin
    # r = 0 with |y| above the threshold qualifies for zero-impedance merging without the
    # r = x = 0 substitution warning that assembly would emit.
    sys, switch, arc = _sys_with_open_switch(; x = 1e-6, r = 0.0)
    pins = Set(collect(arc))
    for kwargs in (
        (closed_switches = [switch],),
        (closed_switches = [switch], irreducible_branches = [switch]),
    )
        ybus = @test_logs min_level = Logging.Warn PNM.Ybus(sys; kwargs...)
        @test _has_arc(ybus, arc)
        @test _irreducible_branch_buses(ybus) == pins

        @test_logs (:debug, r"between irreducible-branch buses") match_mode = :any min_level =
            Logging.Debug PNM.Ybus(sys; kwargs...)
    end

    switch.branch_status = PSY.DiscreteControlledBranchStatus.CLOSED
    @test_logs (:warn, r"Zero-impedance branch between two irreducible buses") match_mode =
        :any PNM.Ybus(sys; irreducible_buses = bus_number_selector(pins))
end

@testset "closed_switches rejects a switch that is not in the system" begin
    sys, _, _ = _sys_with_open_switch()
    _, foreign_switch, _ = _sys_with_open_switch()
    @test_throws IS.ConflictingInputsError PNM.Ybus(sys; closed_switches = [foreign_switch])
end

@testset "irreducible_branches rejects a branch that is not in the system" begin
    sys, _, _ = _sys_with_open_switch()
    foreign_sys, _, _ = _sys_with_open_switch()
    foreign_line = first(PSY.get_components(PSY.Line, foreign_sys))
    @test_throws IS.ConflictingInputsError PNM.Ybus(
        sys;
        irreducible_branches = [foreign_line],
    )
end

@testset "ReductionContainer records closed switches and protected buses apart from the user set" begin
    sys, switch, arc = _sys_with_open_switch()
    pins = Set(collect(arc))
    other = first(
        PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys) if
        !(PSY.get_number(b) in pins)
    )
    ybus = PNM.Ybus(
        sys;
        closed_switches = [switch],
        irreducible_buses = bus_number_selector([other]),
    )
    rc = PNM.get_reductions(PNM.get_network_reduction_data(ybus))
    @test PNM.get_closed_switches(rc) == Set(["tie_switch"])
    @test PNM.get_user_irreducible_buses(rc) == Set([other])
    @test PNM.get_irreducible_branch_buses(rc) == pins
    @test PNM.get_reduction_exempt_buses(rc) == union(pins, Set([other]))

    @test rc != PNM.ReductionContainer(;
        user_irreducible_buses = Set([other]),
        irreducible_branch_buses = pins,
    )
    empty!(rc)
    @test isempty(PNM.get_closed_switches(rc))
    @test isempty(PNM.get_irreducible_branch_buses(rc))
    @test rc == PNM.ReductionContainer()

    PSY.set_available!(switch, false)
    rc_unavailable = PNM.get_reductions(
        PNM.get_network_reduction_data(
            PNM.Ybus(sys; closed_switches = [switch], irreducible_branches = [switch]),
        ),
    )
    @test isempty(PNM.get_closed_switches(rc_unavailable))
    @test isempty(PNM.get_irreducible_branch_buses(rc_unavailable))
end

@testset "Reductions keep the buses of irreducible branches" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    for reduction in (RadialReduction(), DegreeTwoReduction())
        reduced = PNM.get_bus_axis(
            PNM.Ybus(sys; network_reductions = NetworkReduction[reduction]),
        )
        eliminated = setdiff(
            Set(PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys)),
            Set(reduced),
        )
        @test !isempty(eliminated)
        branch = first(
            sort!(
                [
                    br for br in PSY.get_components(PSY.Line, sys) if
                    !isdisjoint(_arc_bus_numbers(br), eliminated)
                ];
                by = PSY.get_name,
            ),
        )
        ends = Set(_arc_bus_numbers(branch))
        ybus = PNM.Ybus(
            sys;
            network_reductions = NetworkReduction[reduction],
            irreducible_branches = [branch],
        )
        @test issubset(ends, PNM.get_bus_axis(ybus))
        rc = PNM.get_reductions(PNM.get_network_reduction_data(ybus))
        @test isempty(PNM.get_user_irreducible_buses(rc))
        @test PNM.get_irreducible_branch_buses(rc) == ends
    end
end

@testset "Ward reduction rejects a study area that drops an irreducible branch" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    study = [1, 2, 3, 4, 5]
    branches = sort!(
        collect(PSY.get_components(PSY.ACTransmission, sys));
        by = PSY.get_name,
    )
    crossing = first(
        br for br in branches if count(in(study), _arc_bus_numbers(br)) == 1
    )
    outside = only(setdiff(_arc_bus_numbers(crossing), study))
    reductions = NetworkReduction[WardReduction(study)]
    err = try
        PNM.Ybus(sys; network_reductions = reductions, irreducible_branches = [crossing])
        nothing
    catch e
        e
    end
    @test err isa IS.DataFormatError
    @test occursin("[$(outside)]", sprint(showerror, err))

    inside = first(br for br in branches if all(in(study), _arc_bus_numbers(br)))
    ybus = PNM.Ybus(sys; network_reductions = reductions, irreducible_branches = [inside])
    @test issubset(_arc_bus_numbers(inside), PNM.get_bus_axis(ybus))
end

@testset "A switch closed by its schedule has a reduction record" begin
    sys, switch = _sys_with_open_stub_switch()
    reductions = NetworkReduction[RadialReduction()]
    open_vptdf = VirtualPTDF(sys; network_reductions = reductions)
    @test _STUB_BUS ∉ PNM.get_bus_axis(open_vptdf)
    @test branch_reduction(BranchReductionTable(open_vptdf, sys), IS.get_id(switch)) ==
          BRANCH_REDUCTION_NOT_IN_NETWORK

    vptdf = VirtualPTDF(sys; closed_switches = [switch], network_reductions = reductions)
    @test _STUB_BUS in PNM.get_bus_axis(vptdf)
    table = BranchReductionTable(vptdf, sys)
    @test branch_reduction(table, IS.get_id(switch)) == BRANCH_REDUCTION_HAS_ARC
end

@testset "A closed switch keeps its buses without being listed as irreducible" begin
    reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()]
    closed_sys, closed_switch = _sys_with_open_stub_switch()
    closed_switch.branch_status = PSY.DiscreteControlledBranchStatus.CLOSED
    @test _STUB_BUS ∉
          PNM.get_bus_axis(PNM.Ybus(closed_sys; network_reductions = reductions))

    sys, switch = _sys_with_open_stub_switch()
    ybus = PNM.Ybus(sys; closed_switches = [switch], network_reductions = reductions)
    buses = PNM.get_irreducible_branch_buses(
        PNM.get_reductions(PNM.get_network_reduction_data(ybus)),
    )
    from_bus, to_bus = _arc_bus_numbers(switch)
    @test from_bus in buses
    @test to_bus in buses
    @test issubset((from_bus, to_bus), PNM.get_bus_axis(ybus))
    @test _has_arc(ybus, (from_bus, to_bus))
end

@testset "A closed switch that leaves the branch maps without a record is an error" begin
    sys, switch, arc = _sys_with_open_switch()
    vptdf = VirtualPTDF(sys; closed_switches = [switch])
    @test branch_reduction(BranchReductionTable(vptdf, sys), IS.get_id(switch)) ==
          BRANCH_REDUCTION_HAS_ARC
    delete!(PNM.get_direct_branch_map(PNM.get_network_reduction_data(vptdf)), arc)
    @test_throws r"no branch map entry and no reduction record" BranchReductionTable(
        vptdf,
        sys,
    )
end

# case10 with its secondary 3WT winding out and the winding's terminal bus 103, and the
# radial section 109-110 beyond it, isolated.
function _sys_with_isolated_winding_bus()
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions"))
    trf = only(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    PSY.set_available!(PSY.get_secondary_circuit(trf), false)
    for line in PSY.get_components(PSY.Line, sys)
        isdisjoint(_arc_bus_numbers(line), (103, 109, 110)) && continue
        PSY.set_available!(line, false)
    end
    for gen in PSY.get_components(PSY.Generator, sys)
        PSY.get_number(PSY.get_bus(gen)) == 110 && PSY.set_available!(gen, false)
    end
    for bus in PSY.get_components(PSY.ACBus, sys)
        PSY.get_number(bus) in (103, 109, 110) || continue
        PSY.set_bustype!(bus, PSY.ACBusTypes.ISOLATED)
    end
    return sys, trf
end

@testset "An irreducible 3WT does not keep the isolated bus of an unavailable winding" begin
    sys, trf = _sys_with_isolated_winding_bus()
    for reduction in (RadialReduction(), DegreeTwoReduction())
        ybus = PNM.Ybus(
            sys;
            network_reductions = NetworkReduction[reduction],
            irreducible_branches = [trf],
        )
        pins = PNM.get_irreducible_branch_buses(
            PNM.get_reductions(PNM.get_network_reduction_data(ybus)),
        )
        @test 103 ∉ pins
        @test issubset((101, 102), pins)
        @test issubset(pins, PNM.get_bus_axis(ybus))
    end
end
