import Logging

function _ba_arc_value(ba::BA_Matrix, nr::PNM.NetworkReductionData, arc::Tuple{Int, Int})
    bus_lookup, arc_lookup = PNM.get_lookup(ba)
    return ba.data[PNM.get_bus_index(arc[1], bus_lookup, nr), arc_lookup[arc]]
end

# BA's value for `arc` from `get_dc_arc_susceptance`: the arc's entry, plus the Ward equivalent
# filed beside it when there is one.
function _accessor_arc_value(nr::PNM.NetworkReductionData, arc::Tuple{Int, Int}, entry)
    added = PNM.get_added_arc_impedance_map(nr)
    b = get_dc_arc_susceptance(entry, nr)
    if haskey(added, arc) && added[arc] !== entry
        b += get_dc_arc_susceptance(added[arc], nr)
    end
    return b
end

# Compares the accessor with BA on every arc and returns the entry types seen.
function _check_every_arc(ybus::Ybus)
    nr = get_network_reduction_data(ybus)
    ba = BA_Matrix(ybus)
    kinds = Set{Type}()
    for arc in PNM.get_arc_axis(nr)
        _, entry = PNM._resolve_arc_entry(nr, arc)
        push!(kinds, typeof(entry))
        @test _accessor_arc_value(nr, arc, entry) == _ba_arc_value(ba, nr, arc)
    end
    return kinds
end

# `_check_every_arc` where building BA warns that an impedance correction applies in DC.
function _check_every_arc_warning_correction(ybus::Ybus)
    return @test_logs (:warn, r"impedance correction") match_mode = :any _check_every_arc(
        ybus,
    )
end

@testset "get_dc_arc_susceptance: lines and transformers match BA" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    kinds = _check_every_arc(Ybus(sys))
    @test PSY.Line in kinds
    @test PSY.TwoWindingTransformer in kinds
end

@testset "get_dc_arc_susceptance: a closed switch matches BA" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    _add_node_breaker_branches!(sys, buses, [], [("tie_switch", 1, 14)], Dict())
    switch = PSY.get_component(PSY.DiscreteControlledACBranch, sys, "tie_switch")
    arc = _arc_numbers(switch)
    ybus = Ybus(sys; irreducible_components = bus_number_selector(collect(arc)))
    nr = get_network_reduction_data(ybus)
    kinds = _check_every_arc(ybus)
    @test PSY.DiscreteControlledACBranch in kinds
    @test get_dc_arc_susceptance(switch, nr) == _ba_arc_value(BA_Matrix(ybus), nr, arc)
end

@testset "get_dc_arc_susceptance: a parallel pair matches BA" begin
    sys, base, _ = _c_sys14_with_parallel_pair(; x_scale = 1.7)
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    kinds = _check_every_arc(ybus)
    @test any(k -> k <: PNM.AbstractBranchesParallel, kinds)
    bp = PNM.get_parallel_branch_map(nr)[_arc_numbers(base)]
    @test get_dc_arc_susceptance(bp, nr) ≈
          sum(member -> get_dc_arc_susceptance(member, nr), bp)
end

@testset "get_dc_arc_susceptance: a subset of a parallel group matches BA without the rest" begin
    sys, base, dup = _c_sys14_with_parallel_pair(; x_scale = 1.7)
    third = PSY.Line(;
        input_basis = u"CU",
        name = "dup2",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = PSY.get_arc(base),
        r = PSY.get_r(base, u"Ω"),
        x = 2.3 * PSY.get_x(base, u"Ω"),
        b = (from = 0.0, to = 0.0),
        rating = 10.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    PSY.add_component!(sys, third)
    nr = get_network_reduction_data(Ybus(sys))
    arc = _arc_numbers(base)
    @test length(PNM.get_parallel_branch_map(nr)[arc]) == 3

    subset = PNM.BranchesParallel([base, dup])
    without_third = deepcopy(sys)
    PSY.set_available!(PSY.get_component(PSY.Line, without_third, "dup2"), false)
    ybus_without = Ybus(without_third)
    nr_without = get_network_reduction_data(ybus_without)
    @test get_dc_arc_susceptance(subset, nr) ==
          _ba_arc_value(BA_Matrix(ybus_without), nr_without, arc)
end

@testset "get_dc_arc_susceptance: series chains and a corrected transformer match BA" begin
    sys = build_corrected_transformer_chain_system()
    ybus = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nr = get_network_reduction_data(ybus)
    kinds = _check_every_arc_warning_correction(ybus)
    @test PNM.BranchesSeries in kinds
    tr = PSY.get_component(PSY.TwoWindingTransformer, sys, "T_2_4")
    @test haskey(PNM.get_direct_branch_map(nr), _arc_numbers(tr))
    @test !(get_dc_arc_susceptance(tr, nr) ≈ get_effective_series_susceptance(tr, nr))
end

@testset "get_dc_arc_susceptance: a series chain takes 1/Σx" begin
    # Ring core plus the chain 1-10-3 with x = 0.10 and 0.11 per unit; the DC susceptance
    # ignores r.
    sys = _build_degree_two_chain_system(
        vcat(
            _CHAIN_CORE_EDGES,
            [(1, 10, 0.010, 0.10, 0.0, 0.0), (10, 3, 0.012, 0.11, 0.0, 0.0)],
        ),
    )
    ybus = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nr = get_network_reduction_data(ybus)
    chain = PNM.get_series_branch_map(nr)[(1, 3)]
    @test length(chain) == 2
    @test get_dc_arc_susceptance(chain, nr) ≈ 1 / (0.10 + 0.11) rtol = 1e-12
    @test get_dc_arc_susceptance(chain, nr) == _ba_arc_value(BA_Matrix(ybus), nr, (1, 3))
end

@testset "get_dc_arc_susceptance: a corrected transformer in PSB data matches BA" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    tr = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.add_supplemental_attribute!(
        sys,
        tr,
        PSY.ImpedanceCorrectionData(;
            table_number = 1,
            tap_ratio_correction_curve = IS.PiecewiseLinearData([
                (x = 0.5, y = 1.5),
                (x = 1.5, y = 1.5),
            ]),
            transformer_winding = PSY.WindingCategory.TR2W_WINDING,
            transformer_control_mode =
            PSY.ImpedanceCorrectionTransformerControlMode.TAP_RATIO,
        ),
    )
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    _check_every_arc_warning_correction(ybus)
    b = get_dc_arc_susceptance(tr, nr)
    @test b == _ba_arc_value(BA_Matrix(ybus), nr, _arc_numbers(tr))
    @test b ≈ get_effective_series_susceptance(tr, nr) / 1.5
end

@testset "get_dc_arc_susceptance: three-winding windings match BA" begin
    sys, _, beside, arc = _case10_with_transformer_beside_winding()
    ybus = Ybus(sys)
    kinds = _check_every_arc(ybus)
    @test any(k -> k <: PNM.AbstractBranchesParallel, kinds)
    nr = get_network_reduction_data(ybus)
    bp = PNM.get_parallel_branch_map(nr)[arc]
    @test any(member -> member isa PNM.ThreeWindingTransformerCircuit, bp)
    plain =
        deepcopy(PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions"))
    @test PNM.ThreeWindingTransformerCircuit in _check_every_arc(Ybus(plain))
end

@testset "get_dc_arc_susceptance: a phase-shifting transformer takes its component value" begin
    sys = _c_sys14_for_row_batches()
    shifter = PSY.get_component(PSY.TwoWindingTransformer, sys, "shifter")
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    _check_every_arc(ybus)
    @test get_dc_arc_susceptance(shifter, nr) ==
          get_effective_series_susceptance(shifter, nr)
end

@testset "get_dc_arc_susceptance: Ward equivalents match BA" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction([1, 2, 3, 4])])
    @test PSY.GenericArcImpedance in _check_every_arc(ybus)

    shared = deepcopy(PSB.build_system(PSB.PSIDSystems, "3 Bus Inverter Base"))
    ybus =
        @test_logs (:warn, r"in parallel with existing system arc") match_mode = :any Ybus(
            shared;
            network_reductions = NetworkReduction[WardReduction([101, 102])],
        )
    nr = get_network_reduction_data(ybus)
    arc = (101, 102)
    line = PNM.get_direct_branch_map(nr)[arc]
    ward = PNM.get_added_arc_impedance_map(nr)[arc]
    @test get_dc_arc_susceptance(line, nr) + get_dc_arc_susceptance(ward, nr) ==
          _ba_arc_value(BA_Matrix(ybus), nr, arc)
end

@testset "get_dc_arc_susceptance: a purely resistive line has no DC coupling" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = PSY.get_component(PSY.Line, sys, "Line13")
    PSY.set_x!(line, 0.0u"SU")
    @test !iszero(PSY.get_r(line, u"SU"))
    ybus = @test_logs (:warn, r"Line13.*no DC coupling") match_mode = :any Ybus(sys)
    nr = get_network_reduction_data(ybus)
    @test iszero(get_dc_arc_susceptance(line, nr))
    @test iszero(_ba_arc_value(BA_Matrix(ybus), nr, _arc_numbers(line)))
    _check_every_arc(ybus)
end

@testset "get_dc_arc_susceptance: a resistive phase shifter is not warned about and matches BA" begin
    sys = _c_sys14_for_row_batches()
    shifter = PSY.get_component(PSY.TwoWindingTransformer, sys, "shifter")
    PSY.set_x!(PSY.get_circuit(shifter), 0.0u"SU")
    PSY.set_r!(PSY.get_circuit(shifter), 0.02u"SU")
    logger = Test.TestLogger(; min_level = Logging.Warn)
    ybus = Logging.with_logger(() -> Ybus(sys), logger)
    @test !any(r -> occursin("no DC coupling", r.message), logger.logs)
    nr = get_network_reduction_data(ybus)
    _check_every_arc(ybus)
    @test get_dc_arc_susceptance(shifter, nr) ==
          _ba_arc_value(BA_Matrix(ybus), nr, _arc_numbers(shifter))
end

@testset "get_dc_arc_susceptance: a zero-impedance tie included in irreducible_components matches BA" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = PSY.get_component(PSY.Line, sys, "Line13")
    PSY.set_r!(line, 0.0u"SU")
    PSY.set_x!(line, 0.0u"SU")
    arc = _arc_numbers(line)
    ybus = @test_logs (:warn, r"Line13 has r=0.0 and x=0.0") match_mode = :any Ybus(
        sys;
        irreducible_components = make_selector(PSY.Line, "Line13"),
    )
    nr = get_network_reduction_data(ybus)
    @test haskey(PNM.get_direct_branch_map(nr), arc)
    b = get_dc_arc_susceptance(line, nr)
    @test b ≈ 1 / PNM._minimum_retained_impedance(nr)
    @test b == _ba_arc_value(BA_Matrix(ybus), nr, arc)
end
