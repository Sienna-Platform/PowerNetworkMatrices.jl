@testset "Invalid reduction combinations" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    @test_throws IS.DataFormatError("Radial reduction is applied twice to the same system") Ybus(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), RadialReduction()],
    )
    @test_throws IS.DataFormatError("Ward reduction must be the last applied reduction") Ybus(
        sys;
        network_reductions = NetworkReduction[WardReduction([1, 2, 4]), RadialReduction()],
    )
    @test_logs (
        :warn,
        r"When applying both RadialReduction and DegreeTwoReduction, it is likely beneficial to apply RadialReduction first",
    ) match_mode = :any Ybus(
        sys;
        network_reductions = NetworkReduction[DegreeTwoReduction(), RadialReduction()],
    )
end

function check_bus_arc_axis_consistency(A::IncidenceMatrix)
    arc_axis_numbers = Set()
    for arc in PNM.get_arc_axis(A)
        push!(arc_axis_numbers, arc[1])
        push!(arc_axis_numbers, arc[2])
    end
    bus_axis_numbers = Set(A.axes[2])
    @test isempty(setdiff(arc_axis_numbers, bus_axis_numbers))
    @test isempty(setdiff(bus_axis_numbers, arc_axis_numbers))
end

@testset "14 bus; default reductions" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    A = IncidenceMatrix(sys)
    check_bus_arc_axis_consistency(A)
    ybus = Ybus(sys)
    nrd = get_network_reduction_data(ybus)
    @test nrd.irreducible_buses == Set{Int}()
    @test length(keys(nrd.bus_reduction_map)) == 18
    @test nrd.bus_reduction_map[112] == Set([113])
    @test nrd.bus_reduction_map[104] == Set([105])
    @test nrd.reverse_bus_search_map == Dict{Int, Int}(105 => 104, 113 => 112)
    # 14 non-winding direct branches plus 6 three-winding windings, all in direct_branch_map.
    @test length(keys(nrd.direct_branch_map)) == 20
    @test count(
        v -> v isa PNM.ThreeWindingTransformerCircuit,
        values(nrd.direct_branch_map),
    ) == 6
    @test length(keys(nrd.parallel_branch_map)) == 3
    @test length(keys(nrd.series_branch_map)) == 0
    @test nrd.removed_buses == Set{Int}()
    @test nrd.removed_arcs == Set([(112, 113), (104, 105)])
    @test Set(keys(nrd.added_admittance_map)) == Set{Int}()
    @test Set(keys(nrd.added_arc_impedance_map)) == Set{Tuple{Int, Int}}()
    @test Set(A.axes[1]) == union(
        Set(keys(nrd.direct_branch_map)),
        Set(keys(nrd.parallel_branch_map)),
        Set(keys(nrd.series_branch_map)),
    )
    @test Set(A.axes[2]) == Set(keys(nrd.bus_reduction_map))
end

@testset "14 bus; + radial reduction" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    A = IncidenceMatrix(sys; network_reductions = NetworkReduction[RadialReduction()])
    check_bus_arc_axis_consistency(A)
    ybus = Ybus(sys; network_reductions = NetworkReduction[RadialReduction()])
    nrd = get_network_reduction_data(ybus)
    @test nrd.irreducible_buses == Set{Int}()
    @test length(keys(nrd.bus_reduction_map)) == 15
    @test nrd.bus_reduction_map[112] == Set([113])
    @test nrd.bus_reduction_map[104] == Set([105])
    @test nrd.bus_reduction_map[103] == Set([116])
    @test nrd.bus_reduction_map[1001] == Set([107, 108])
    @test nrd.reverse_bus_search_map ==
          Dict(113 => 112, 105 => 104, 116 => 103, 108 => 1001, 107 => 1001)
    # 12 non-winding direct branches plus 5 three-winding windings, all in direct_branch_map.
    @test length(keys(nrd.direct_branch_map)) == 17
    @test count(
        v -> v isa PNM.ThreeWindingTransformerCircuit,
        values(nrd.direct_branch_map),
    ) == 5
    @test length(keys(nrd.parallel_branch_map)) == 3
    @test length(keys(nrd.series_branch_map)) == 0
    @test nrd.removed_buses == Set{Int}()
    @test nrd.removed_arcs ==
          Set([(107, 108), (107, 1001), (103, 116), (112, 113), (104, 105)])
    @test Set(keys(nrd.added_admittance_map)) == Set{Int}()
    @test Set(keys(nrd.added_arc_impedance_map)) == Set{Tuple{Int, Int}}()
    @test Set(A.axes[1]) == union(
        Set(keys(nrd.direct_branch_map)),
        Set(keys(nrd.parallel_branch_map)),
        Set(keys(nrd.series_branch_map)),
    )
    @test Set(A.axes[2]) == Set(keys(nrd.bus_reduction_map))
end

@testset "14 bus; + degree two reduction" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    A = IncidenceMatrix(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    check_bus_arc_axis_consistency(A)
    ybus = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = get_network_reduction_data(ybus)
    @test nrd.irreducible_buses ==
          Set([112, 101, 114, 110, 105, 108, 103, 102, 111, 113, 104, 106, 109])
    @test length(keys(nrd.bus_reduction_map)) == 14
    @test nrd.bus_reduction_map[112] == Set([113])
    @test nrd.bus_reduction_map[104] == Set([105])
    @test nrd.reverse_bus_search_map == Dict(113 => 112, 105 => 104)
    # 9 non-winding direct branches plus 5 three-winding windings, all in direct_branch_map.
    @test length(keys(nrd.direct_branch_map)) == 14
    @test count(
        v -> v isa PNM.ThreeWindingTransformerCircuit,
        values(nrd.direct_branch_map),
    ) == 5
    @test length(keys(nrd.parallel_branch_map)) == 2
    @test length(keys(nrd.series_branch_map)) == 3
    @test length(keys(nrd.reverse_series_branch_map)) == 8
    @test nrd.removed_buses == Set([117, 107, 115, 118])
    @test nrd.removed_arcs == Set([
        (107, 108),
        (107, 1001),
        (118, 104),
        (115, 102),
        (101, 117),
        (112, 113),
        (104, 105),
        (101, 115),
        (117, 118),
    ])
    @test Set(keys(nrd.added_admittance_map)) == Set{Int}()
    @test Set(keys(nrd.added_arc_impedance_map)) == Set{Tuple{Int, Int}}()
    @test Set(A.axes[1]) == union(
        Set(keys(nrd.direct_branch_map)),
        Set(keys(nrd.parallel_branch_map)),
        Set(keys(nrd.series_branch_map)),
    )
    @test Set(A.axes[2]) == Set(keys(nrd.bus_reduction_map))
    ybus_full = Ybus(sys)
    # sqrt(eps) tolerance: reduced Ybus goes through a dense solve, so composed
    # numerical error is expected up to O(sqrt(eps)) for well-conditioned systems.
    @test isapprox(
        ybus[108, 1001]^-1,
        (ybus_full[108, 107])^-1 + ybus_full[107, 1001]^-1;
        rtol = sqrt(eps(real(YBUS_ELTYPE))),
    )
end

@testset "14 bus; radial + degree two reduction" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    A_both = IncidenceMatrix(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )
    check_bus_arc_axis_consistency(A_both)
    ybus_both = Ybus(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )
    nrd_both = get_network_reduction_data(ybus_both)
    A_radial =
        IncidenceMatrix(sys; network_reductions = NetworkReduction[RadialReduction()])
    ybus_radial = Ybus(sys; network_reductions = NetworkReduction[RadialReduction()])
    nrd_radial = get_network_reduction_data(ybus_radial)
    A_d2 = IncidenceMatrix(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    ybus_d2 = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd_d2 = get_network_reduction_data(ybus_d2)

    @test nrd_both.bus_reduction_map != nrd_radial.bus_reduction_map
    @test nrd_both.reverse_bus_search_map == nrd_radial.reverse_bus_search_map
    @test isempty(nrd_radial.removed_buses)
    @test !isempty(nrd_both.removed_buses)
end

@testset "14 bus; Ward reduction" begin
    # 109 keeps the 110-109 phase shifter inside the study area; Ward refuses it outside.
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    study_buses = [101, 114, 110, 111, 109]
    boundary_buses = [101, 114, 110, 111, 109]
    A = IncidenceMatrix(
        sys;
        network_reductions = NetworkReduction[WardReduction(study_buses)],
    )
    check_bus_arc_axis_consistency(A)
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    nrd = get_network_reduction_data(ybus)
    @test Set(ybus.axes[1]) == Set(study_buses)
    @test length(nrd.added_admittance_map) == length(boundary_buses)
    @test length(nrd.added_arc_impedance_map) == binomial(length(boundary_buses), 2)
    ybus_full = Ybus(sys)
    for i in study_buses, j in study_buses
        if i ∈ boundary_buses && j ∈ boundary_buses
            @test ybus_full[i, j] != ybus[i, j]
        else
            @test ybus_full[i, j] == ybus[i, j]
        end
    end
    @test Set(A.axes[1]) == union(
        Set(keys(nrd.direct_branch_map)),
        Set(keys(nrd.parallel_branch_map)),
        Set(keys(nrd.series_branch_map)),
        Set(keys(nrd.added_arc_impedance_map)),
    )
    @test Set(A.axes[2]) == Set(keys(nrd.bus_reduction_map))
end

@testset "Test irreducible_components" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    # Test irreducible bus input for radial reduction
    ybus = Ybus(sys; network_reductions = NetworkReduction[RadialReduction()])
    @test haskey(get_network_reduction_data(ybus).reverse_bus_search_map, 116)
    ybus = Ybus(
        sys;
        network_reductions = NetworkReduction[RadialReduction()],
        irreducible_components = bus_number_selector(Set([116])),
    )
    @test !haskey(get_network_reduction_data(ybus).reverse_bus_search_map, 116)
    @test get_network_reduction_data(ybus).irreducible_buses == Set{Int}(116)

    # Test irreducible bus input for degree two reduction
    ybus = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    @test 117 ∈ get_network_reduction_data(ybus).removed_buses
    ybus = Ybus(
        sys;
        network_reductions = NetworkReduction[DegreeTwoReduction()],
        irreducible_components = bus_number_selector(Set([117])),
    )
    @test 117 ∉ get_network_reduction_data(ybus).removed_buses
    @test get_network_reduction_data(ybus).irreducible_buses ==
          Set{Int}([112, 101, 114, 110, 105, 108, 103, 102, 111, 113, 117, 104, 106, 109])
end

function set_radial_removed_arcs_to_unavailable!(sys, radial_removed_arcs, rbsm)
    for l in get_components(ACTransmission, sys)
        if typeof(l) <: ThreeWindingTransformer
            # Star arcs are the per-winding arcs; availability is per winding.
            for winding in get_circuits(l)
                star_arc = get_arc(winding)
                if ((star_arc.from.number, star_arc.to.number) ∈ radial_removed_arcs) ||
                   ((star_arc.to.number, star_arc.from.number) ∈ radial_removed_arcs)
                    set_available!(winding, false)
                    if star_arc.from.number ∈ keys(rbsm)
                        set_available!(star_arc.from, false)
                    end
                    if star_arc.to.number ∈ keys(rbsm)
                        set_available!(star_arc.to, false)
                    end
                end
            end
        else
            arc = get_arc(l)
            if (arc.from.number, arc.to.number) ∈ radial_removed_arcs
                set_available!(l, false)
                if arc.from.number ∈ keys(rbsm)
                    set_available!(arc.from, false)
                end
                if arc.to.number ∈ keys(rbsm)
                    set_available!(arc.to, false)
                end
            end
        end
    end
    return
end

# This test is designed to test the Ybus modifications needed when removing radial branches
@testset "Test compare Ybus matrices with radial reduction and manually removing radial components" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    ybus_1 = Ybus(sys; network_reductions = NetworkReduction[RadialReduction()])
    # Take the setdiff to ignore removed_arcs from breaker/switch reduction:
    radial_removed_arcs = setdiff(
        get_network_reduction_data(ybus_1).removed_arcs,
        get_network_reduction_data(Ybus(sys)).removed_arcs,
    )
    rbsm = get_network_reduction_data(ybus_1).reverse_bus_search_map
    set_radial_removed_arcs_to_unavailable!(sys, radial_removed_arcs, rbsm)
    ybus_2 = Ybus(sys)

    for ix in PNM.get_bus_axis(ybus_1)
        for jx in PNM.get_bus_axis(ybus_1)
            @test isapprox(ybus_1[ix, jx], ybus_2[ix, jx])
        end
    end
end

function _set_zero_impedance!(branch)
    set_r!(branch, 0.0u"SU")
    set_x!(branch, 1e-5u"SU")
end

@testset "ZeroImpedanceBranchReduction: chained bus merge" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    _set_zero_impedance!(get_component(Line, sys, "Line3"))  # bus 2 → 3
    _set_zero_impedance!(get_component(Line, sys, "Line6"))  # bus 3 → 4

    ybus = Ybus(sys)
    nrd = get_network_reduction_data(ybus)
    rbsm = nrd.reverse_bus_search_map

    @test get(rbsm, 3, nothing) == 2
    @test get(rbsm, 4, nothing) == 2

    @test 3 ∉ PNM.get_bus_axis(ybus)
    @test 4 ∉ PNM.get_bus_axis(ybus)
    @test length(PNM.get_bus_axis(ybus)) == 14 - 2
end

# c_sys14 with the named lines made zero-impedance and an available HVDC line "HVDC_4_2"
# from bus 4 to bus 2. Line3 joins buses 2-3, Line4 2-4, Line6 3-4 and Line7 4-5.
function _sys14_with_hvdc_4_2(zeroed...)
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    for name in zeroed
        _set_zero_impedance!(get_component(Line, sys, name))
    end
    _add_test_hvdc!(sys, "HVDC_4_2", "Bus 4", "Bus 2")
    return sys
end

function _add_test_hvdc!(sys, name, from, to)
    hvdc = TwoTerminalGenericHVDCLine(; input_basis = u"CU",
        name = name,
        available = true,
        active_power_flow = 0.0,
        arc = Arc(;
            from = get_component(ACBus, sys, from),
            to = get_component(ACBus, sys, to),
        ),
        rating = 100.0,
        reactive_power_limits_from = (min = -100.0, max = 100.0),
        reactive_power_limits_to = (min = -100.0, max = 100.0),
    )
    add_component!(sys, hvdc)
    return hvdc
end

_hvdc_4_2_selector() = make_selector(TwoTerminalGenericHVDCLine, "HVDC_4_2")

@testset "ZeroImpedanceBranchReduction: an HVDC line included in irreducible_components keeps a parallel jumper" begin
    sys = _sys14_with_hvdc_4_2("Line4")

    ybus =
        @test_logs (:debug, r"arc \(2, 4\) is not merged.*HVDC_4_2 \(buses 4 and 2\)") match_mode =
            :any min_level = Logging.Debug Ybus(
            sys;
            irreducible_components = _hvdc_4_2_selector(),
        )
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_user_kept_hvdc_terminals(PNM.get_reductions(nrd)) == Set([(4, 2)])
    @test PNM.get_mapped_bus_number(nrd, 2) != PNM.get_mapped_bus_number(nrd, 4)
    @test 2 ∈ PNM.get_bus_axis(ybus)
    @test 4 ∈ PNM.get_bus_axis(ybus)
    @test (2, 4) ∉ PNM.get_removed_arcs(nrd)
    @test haskey(PNM.get_arc_lookup(ybus), (2, 4))
end

@testset "ZeroImpedanceBranchReduction: an HVDC line included in irreducible_components keeps a jumper chain apart" begin
    # Line3 (2-3) and Line6 (3-4) form a zero-impedance path between the HVDC terminals
    # 4 and 2: one of them merges, the other keeps its arc.
    sys = _sys14_with_hvdc_4_2("Line3", "Line6")

    ybus = @test_logs (:debug, r"is not merged.*HVDC_4_2") match_mode = :any min_level =
        Logging.Debug Ybus(sys; irreducible_components = _hvdc_4_2_selector())
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_mapped_bus_number(nrd, 2) != PNM.get_mapped_bus_number(nrd, 4)
    merged = count(
        arc ->
            PNM.get_mapped_bus_number(nrd, arc[1]) ==
            PNM.get_mapped_bus_number(nrd, arc[2]),
        ((2, 3), (3, 4)),
    )
    @test merged == 1
end

_hvdc_self_merge_message(arc_key) =
    "Zero-impedance branch $arc_key would join the terminals of two-terminal HVDC line " *
    "HVDC_4_2 (buses 4 and 2) into one bus. Include HVDC_4_2 in `irreducible_components` to " *
    "keep its terminals apart, or fix the system data."

@testset "ZeroImpedanceBranchReduction: a jumper parallel to an HVDC line not in irreducible_components throws" begin
    sys = _sys14_with_hvdc_4_2("Line4")

    result = @test_throws IS.DataFormatError Ybus(sys)
    @test occursin(_hvdc_self_merge_message((2, 4)), sprint(showerror, result.value))
    @test_throws IS.DataFormatError VirtualMODF(sys)
end

@testset "ZeroImpedanceBranchReduction: including both HVDC terminal buses does not include the line" begin
    # Including the terminal buses keeps them through the later reductions, but only including
    # the line keeps them apart in the merge; the error names the line to include.
    sys = _sys14_with_hvdc_4_2("Line4")

    selector = make_selector(
        make_selector(ACBus, "Bus 2"),
        make_selector(ACBus, "Bus 4"),
    )
    result = @test_throws IS.DataFormatError Ybus(sys; irreducible_components = selector)
    @test occursin(_hvdc_self_merge_message((2, 4)), sprint(showerror, result.value))
end

@testset "ZeroImpedanceBranchReduction: a jumper chain across an HVDC line not in irreducible_components throws" begin
    sys = _sys14_with_hvdc_4_2("Line3", "Line6")

    # The error names the HVDC terminals, which only the chain as a whole joins.
    result = @test_throws IS.DataFormatError Ybus(sys)
    @test occursin("(buses 4 and 2)", sprint(showerror, result.value))
    # Including an AC branch elsewhere does not keep the HVDC terminals apart.
    @test_throws IS.DataFormatError Ybus(
        sys;
        irreducible_components = make_selector(Line, "Line1"),
    )
end

@testset "ZeroImpedanceBranchReduction: a kept arc between HVDC terminals not in irreducible_components skips instead of throwing" begin
    # The zero-impedance Line4 (2-4), included in irreducible_components, keeps buses 2 and 4
    # apart, so the merge never joins the terminals of HVDC_4_2 and nothing throws.
    sys = _sys14_with_hvdc_4_2("Line3", "Line4", "Line6")

    ybus = Ybus(sys; irreducible_components = make_selector(Line, "Line4"))
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_mapped_bus_number(nrd, 2) != PNM.get_mapped_bus_number(nrd, 4)
    @test isempty(PNM.get_user_kept_hvdc_terminals(PNM.get_reductions(nrd)))
end

@testset "ZeroImpedanceBranchReduction: the throw names every HVDC line on the joined terminals" begin
    sys = _sys14_with_hvdc_4_2("Line4")
    _add_test_hvdc!(sys, "HVDC_4_2_b", "Bus 4", "Bus 2")

    result = @test_throws IS.DataFormatError Ybus(sys)
    message = sprint(showerror, result.value)
    @test occursin("two-terminal HVDC lines HVDC_4_2, HVDC_4_2_b (buses 4 and 2)", message)
    @test occursin("Include HVDC_4_2, HVDC_4_2_b in `irreducible_components`", message)
end

@testset "ZeroImpedanceBranchReduction: a kept arc on the terminals of an HVDC line not in irreducible_components is logged as a kept arc" begin
    # HVDC_2_4 shares the orientation of the included Line4 (2-4); the jumper chain Line3,
    # Line6 is skipped because of Line4, not because of the HVDC line.
    sys = _sys14_with_hvdc_4_2("Line3", "Line4", "Line6")
    _add_test_hvdc!(sys, "HVDC_2_4", "Bus 2", "Bus 4")

    logs, _ = Test.collect_test_logs(; min_level = Logging.Debug) do
        Ybus(sys; irreducible_components = make_selector(Line, "Line4"))
    end
    skips = [
        string(log.message) for
        log in logs if occursin("is not merged", string(log.message))
    ]
    @test !isempty(skips)
    @test all(m -> occursin("ends of kept arc (2, 4)", m), skips)
    @test !any(m -> occursin("HVDC", m), skips)
end

@testset "ZeroImpedanceBranchReduction: VirtualMODF keeps the terminals of an HVDC line included in irreducible_components apart" begin
    sys = _sys14_with_hvdc_4_2("Line4")

    modf = VirtualMODF(sys; irreducible_components = _hvdc_4_2_selector())
    nrd = get_network_reduction_data(modf)
    @test PNM.get_user_kept_hvdc_terminals(PNM.get_reductions(nrd)) == Set([(4, 2)])
    @test PNM.get_mapped_bus_number(nrd, 2) != PNM.get_mapped_bus_number(nrd, 4)
end

@testset "ZeroImpedanceBranchReduction: an unavailable HVDC line does not keep a jumper" begin
    sys = _sys14_with_hvdc_4_2("Line4")
    set_available!(get_component(TwoTerminalGenericHVDCLine, sys, "HVDC_4_2"), false)

    nrd = get_network_reduction_data(Ybus(sys))
    @test PNM.get_mapped_bus_number(nrd, 4) == 2
    @test (2, 4) ∈ PNM.get_removed_arcs(nrd)
end

@testset "ZeroImpedanceBranchReduction: transformer arcs are excluded" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    t = get_component(TwoWindingTransformer, sys, "Trans4")  # from=7, to=8
    set_r!(t, 0.0u"SU")
    set_x!(t, 1e-5u"SU")

    ybus = Ybus(sys)
    nrd = get_network_reduction_data(ybus)

    @test !haskey(nrd.reverse_bus_search_map, 7)
    @test !haskey(nrd.reverse_bus_search_map, 8)

    @test 7 ∈ PNM.get_bus_axis(ybus)
    @test 8 ∈ PNM.get_bus_axis(ybus)
end

@testset "min_x_eps substitutes for a zero-impedance transformer" begin
    # ZeroImpedanceBranchReduction excludes transformer arcs, so nothing downstream rescues a
    # transformer with r == x == 0: before `min_x_eps` reached the circuit methods, its
    # admittance came out NaN and Ybus assembly died on the `isfinite` guard.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    t = get_component(TwoWindingTransformer, sys, "Trans4")
    set_r!(t, 0.0u"SU")
    set_x!(t, 0.0u"SU")

    min_x_eps = 1e-3
    eb = PNM.equivalent_branch(t; min_x_eps = min_x_eps)
    @test PNM.get_equivalent_r(eb) ≈ 0.0 atol = 1e-12
    @test PNM.get_equivalent_x(eb) ≈ min_x_eps atol = 1e-12

    nrd_configured = PNM.NetworkReductionData(;
        reductions = PNM.ReductionContainer(;
            zero_impedance_reduction = PNM.ZeroImpedanceBranchReduction(;
                minimum_retained_impedance = min_x_eps,
            ),
        ),
    )
    adm = PNM.branch_admittance(t, nrd_configured)
    @test isfinite(adm.g)
    @test isfinite(adm.b)
    @test adm.b ≈ -1.0 / min_x_eps atol = 1e-6

    # The whole matrix builds off the ZIR-configured substitute rather than erroring.
    ybus = Ybus(
        sys;
        network_reductions = PNM.NetworkReduction[PNM.ZeroImpedanceBranchReduction(;
            minimum_retained_impedance = min_x_eps,
        )],
    )
    @test all(isfinite, ybus.data.nzval)
    @test 7 ∈ PNM.get_bus_axis(ybus)
    @test 8 ∈ PNM.get_bus_axis(ybus)
end

@testset "configured minimum_retained_impedance reaches parallel-group members" begin
    # Aggregate members get the configured substitute reactance, not the default.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    t = get_component(TwoWindingTransformer, sys, "Trans4")
    set_r!(t, 0.0u"SU")
    set_x!(t, 0.0u"SU")
    arc = PSY.get_arc(t)
    sibling = PSY.TwoWindingTransformer(; input_basis = u"CU",
        name = "Trans4_parallel",
        circuit = PSY.TransformerCircuit(; input_basis = u"CU",
            arc = arc, tap = 1.0, alpha = 0.0, available = true,
            active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
            base_power = 100.0,
            base_voltage_primary = PSY.get_base_voltage(PSY.get_from(arc)),
            r = 0.01, x = 0.1,
        ),
        magnetizing_shunt = Complex(0.0, 0.0),
    )
    PSY.add_component!(sys, sibling)

    min_x_eps = 1e-3
    ybus = Ybus(
        sys;
        network_reductions = PNM.NetworkReduction[PNM.ZeroImpedanceBranchReduction(;
            minimum_retained_impedance = min_x_eps,
        )],
    )
    nrd = PNM.get_network_reduction_data(ybus)
    bp = PNM.get_parallel_branch_map(nrd)[PNM.get_arc_tuple(t, nrd)]

    sibling_entries = PNM.ybus_branch_entries(sibling, nrd)
    configured = PNM.ybus_branch_entries(t, nrd) .+ sibling_entries
    unconfigured =
        PNM.ybus_branch_entries(t, PNM.NetworkReductionData()) .+ sibling_entries
    entries = PNM.ybus_branch_entries(bp, nrd)
    @test all(isapprox.(entries, configured; rtol = 1e-12))
    @test !isapprox(entries[2], unconfigured[2]; rtol = 1e-3)
    # The DC side reads the same spec, so the two models agree on the group.
    @test PNM.get_effective_series_susceptance(bp, nrd) ≈
          PNM._zero_impedance_susceptance(bp, min_x_eps) rtol = 1e-12

    # The name-indexed share scales those same matrix entries, so it reads the same spec.
    # The group is mixed, so the epsilon does not cancel out of the ratio.
    @test_throws ErrorException PNM.compute_parallel_multiplier(bp, t)
    @test_throws ErrorException PNM.get_impedance_averaged_rating(bp)
    # Hand values, both taps 1.0: b_Trans4 = 1/1e-3 = 1000, b_sibling = 1/0.1 = 10. The 1e-6
    # default would give 1e6 and 1e10 ratings/shares one part in 1e5 from the group total.
    share = PNM.compute_parallel_multiplier(bp, t, nrd)
    @test share ≈ 1000.0 / 1010.0 rtol = 1e-12
    @test share < 0.995
    # Ratings 20.0 (Trans4) and 1.0 (the sibling), susceptance-weighted.
    @test PNM.get_impedance_averaged_rating(bp, nrd) ≈ (1000.0 * 20.0 + 10.0 * 1.0) / 1010.0 rtol =
        1e-12
end

@testset "configured minimum_retained_impedance reaches series-chain segments" begin
    # ZIR excludes transformer arcs, so an r == x == 0 transformer survives into the chain.
    sys, buses = _mk_bus_system(4)
    function _mk_line(name, f, t, x)
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(; input_basis = u"CU",
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = arc,
                r = 0.0,
                x = x,
                b = (from = 0.0, to = 0.0),
                rating = 1.0,
                angle_limits = (min = -1.5, max = 1.5),
            ),
        )
    end
    zi_arc = Arc(; from = buses[1], to = buses[2])
    add_component!(sys, zi_arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "T12_zero_impedance",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = zi_arc, tap = 1.0, alpha = 0.0, available = true,
                active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
                base_power = 100.0, base_voltage_primary = 230.0, r = 0.0, x = 0.0,
            ),
            magnetizing_shunt = Complex(0.0, 0.0),
        ),
    )
    x_l23 = 1e-3
    _mk_line("L23", 2, 3, x_l23)
    _mk_line("L34", 3, 4, 0.1)
    _mk_line("L41", 4, 1, 0.1)

    min_x_eps = 1e-3
    ybus = Ybus(
        sys;
        irreducible_components = bus_number_selector([1, 3, 4]),
        network_reductions = NetworkReduction[
            ZeroImpedanceBranchReduction(; minimum_retained_impedance = min_x_eps),
            DegreeTwoReduction(),
        ],
    )
    nrd = PNM.get_network_reduction_data(ybus)
    chain = PNM.get_series_branch_map(nrd)[(1, 3)]
    @test length(chain) == 2

    # Lossless, unit taps, no shunts: the chain's series reactance is the sum of the segments'.
    _, Y12, _, _ = PNM.ybus_branch_entries(chain, nrd)
    @test imag(Y12) ≈ 1 / (min_x_eps + x_l23) rtol = 1e-4
    # The 1e-6 default would nearly double it, to 1/(1e-6 + 1e-3).
    @test imag(Y12) < 600.0
end

@testset "ZeroImpedanceBranchReduction: degenerate 3WT merge promotes windings to a parallel group" begin
    # A NON-winding zero-impedance branch between two REAL terminal buses of the same
    # three-winding transformer gets ZIR-merged. Both winding arcs then remap to the same
    # (merged, star) arc and collide in the direct map, promoting the two windings into a
    # BranchesParallel group. Pin that the group's equivalent Ybus entry is the sum of the
    # two windings' Pi-models (physically, the windings really are in parallel between the
    # merged bus and the star point) and matches the merged matrix entry.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5_ml")
    busD = PSY.get_component(PSY.ACBus, sys, "nodeD")
    sec_bus, ter_bus, star_bus = _add_star_buses!(sys, busD)
    t3w = _add_three_winding_transformer!(
        sys, busD, sec_bus, ter_bus, star_bus; name = "T3W_degenerate",
    )
    zi_arc = PSY.Arc(; from = busD, to = sec_bus)
    PSY.add_component!(sys, zi_arc)
    zi_line = PSY.Line(; input_basis = u"CU",
        name = "zi_line",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = zi_arc,
        r = 0.0,
        x = 1.0e-5,
        b = (from = 0.0, to = 0.0),
        rating = 10.0,
        angle_limits = (min = -1.57, max = 1.57),
    )
    PSY.add_component!(sys, zi_line)

    ybus = Ybus(sys)
    nrd = PNM.get_network_reduction_data(ybus)
    busD_no = PSY.get_number(busD)
    sec_no = PSY.get_number(sec_bus)
    star_no = PSY.get_number(star_bus)
    ter_no = PSY.get_number(ter_bus)

    # The zero-impedance line merged the secondary terminal into the primary terminal.
    @test get(nrd.reverse_bus_search_map, sec_no, nothing) == busD_no

    # After the merge, windings 1 and 2 share the (busD, star) arc as a parallel group.
    merged_arc = (busD_no, star_no)
    @test haskey(nrd.parallel_branch_map, merged_arc)
    bp = nrd.parallel_branch_map[merged_arc]
    @test bp isa PNM.BranchesParallel{PNM.ThreeWindingTransformerCircuit}
    @test Set(PNM.get_name.(bp.branches)) ==
          Set(["T3W_degenerate_winding_1", "T3W_degenerate_winding_2"])
    @test !haskey(nrd.direct_branch_map, merged_arc)
    # Winding 3 keeps its own direct arc to the star point.
    @test nrd.direct_branch_map[(ter_no, star_no)] isa PNM.ThreeWindingTransformerCircuit

    # Hand computation: with r12=r23=r31=0.01 and x12=x23=x31=0.1 (the helper defaults) each
    # star leg is z_leg = (0.01 + 0.1im)/2, so two identical legs in parallel give
    # y = 2 / z_leg with the standard Pi-model sign pattern (unit taps, no shunt).
    y_expected = 2 / (0.005 + 0.05im)
    Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(bp, nrd)
    @test Y11 ≈ y_expected atol = 1e-8
    @test Y12 ≈ -y_expected atol = 1e-8
    @test Y21 ≈ -y_expected atol = 1e-8
    @test Y22 ≈ y_expected atol = 1e-8
    # The group equivalent equals the sum of the member windings' own Pi-models.
    w1 = PNM.ThreeWindingTransformerCircuit(t3w, 1)
    w2 = PNM.ThreeWindingTransformerCircuit(t3w, 2)
    expected_sum = PNM.ybus_branch_entries(w1, nrd) .+ PNM.ybus_branch_entries(w2, nrd)
    @test all(isapprox.((Y11, Y12, Y21, Y22), expected_sum; atol = 1e-10))
    # And the merged matrix entry agrees with the group's off-diagonal.
    @test isapprox(ybus[busD_no, star_no], Y12; atol = 1e-4)
end

@testset "ZeroImpedanceBranchReduction ignores irreducible buses" begin
    # The psse_14_network_reduction_test_system has two ZI branches:
    #   arc (112, 113) → bus 113 merged into 112
    #   arc (104, 105) → bus 105 merged into 104
    # Pinning either or both ends of (112, 113) leaves the merge as it is unpinned.
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    for pins in ([113], [112, 113])
        ybus = Ybus(
            sys;
            network_reductions = NetworkReduction[RadialReduction()],
            irreducible_components = bus_number_selector(Set(pins)),
        )
        nrd = get_network_reduction_data(ybus)
        @test get(nrd.reverse_bus_search_map, 113, nothing) == 112
        @test get(nrd.reverse_bus_search_map, 105, nothing) == 104
        @test 112 ∈ PNM.get_bus_axis(ybus)
    end
end

function _zero_lines!(sys::System, names)
    for name in names
        line = get_component(Line, sys, name)
        set_r!(line, 0.0u"SU")
        set_x!(line, 0.0u"SU")
    end
    return sys
end

_zero_c_sys14_lines(names) =
    _zero_lines!(deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14")), names)

@testset "ZeroImpedanceBranchReduction: chained merge maps to one survivor that pins never move" begin
    # Zero-impedance chain 2 -> 3 -> 4 (Line3, Line6): both merged buses map to the one
    # survivor, not to the next bus along the chain, and pins on the chain do not change it.
    sys = _zero_c_sys14_lines(("Line3", "Line6"))
    nrd = get_network_reduction_data(Ybus(sys))
    survivor = PNM.get_mapped_bus_number(nrd, 4)
    merge_map = PNM.get_zero_impedance_merge_map(nrd)
    @test merge_map == Dict(b => survivor for b in (2, 3, 4) if b != survivor)

    # A later reduction leaves the zero-impedance merges as they were.
    radial = get_network_reduction_data(
        Ybus(sys; network_reductions = NetworkReduction[RadialReduction()]),
    )
    @test PNM.get_zero_impedance_merge_map(radial) == merge_map
    @test any(b -> !haskey(merge_map, b), keys(PNM.get_reverse_bus_search_map(radial)))

    for pins in (Set([4]), Set([2, 4]))
        ybus = Ybus(sys; irreducible_components = bus_number_selector(pins))
        pinned = get_network_reduction_data(ybus)
        @test survivor ∈ PNM.get_bus_axis(ybus)
        for bus in (2, 3, 4)
            @test PNM.get_mapped_bus_number(pinned, bus) == survivor
        end
    end
end

@testset "ZeroImpedanceBranchReduction keeps the stronger bus type" begin
    # Bus 1 is REF, bus 2 is PV. The power flow types a merged bus from its survivor
    # alone, so the merge must keep REF over PV over PQ regardless of arc direction.

    # PQ -> PV: a PQ bus inserted between Line1 and bus 2, tied to bus 2 by a
    # zero-impedance line oriented from the PQ bus.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = get_component(Line, sys, "Line1")
    from_bus, to_bus = get_from(get_arc(line)), get_to(get_arc(line))
    @test get_number(to_bus) == 2
    @test get_bustype(to_bus) == ACBusTypes.PV
    mid = ACBus(;
        number = 100,
        name = "mid",
        available = true,
        bustype = ACBusTypes.PQ,
        angle = 0.0,
        magnitude = 1.0,
        voltage_limits = (min = 0.9, max = 1.1),
        base_voltage = get_base_voltage(from_bus),
        input_basis = u"CU",
    )
    add_component!(sys, mid)
    line_arc = Arc(; from = from_bus, to = mid)
    tie_arc = Arc(; from = mid, to = to_bus)
    add_component!(sys, line_arc)
    add_component!(sys, tie_arc)
    set_arc!(line, line_arc)
    add_component!(
        sys,
        Line(;
            name = "tie",
            available = true,
            active_power_flow = 0.0,
            reactive_power_flow = 0.0,
            arc = tie_arc,
            r = 0.0,
            x = 0.0,
            b = (from = 0.0, to = 0.0),
            rating = 10.0,
            angle_limits = (min = -1.0, max = 1.0),
            input_basis = u"CU",
        ),
    )
    ybus = Ybus(sys)
    nrd = get_network_reduction_data(ybus)
    @test 2 ∈ PNM.get_bus_axis(ybus)
    @test 100 ∉ PNM.get_bus_axis(ybus)
    @test get(nrd.reverse_bus_search_map, 100, nothing) == 2

    # PV -> REF: Line1 reversed to run from bus 2 to bus 1 and shorted.
    sys2 = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line2 = get_component(Line, sys2, "Line1")
    bus1 = get_component(ACBus, sys2, get_name(get_from(get_arc(line2))))
    bus2 = get_component(ACBus, sys2, get_name(get_to(get_arc(line2))))
    @test get_bustype(bus1) == ACBusTypes.REF
    reversed_arc = Arc(; from = bus2, to = bus1)
    add_component!(sys2, reversed_arc)
    set_arc!(line2, reversed_arc)
    set_r!(line2, 0.0u"SU")
    set_x!(line2, 0.0u"SU")
    ybus2 = Ybus(sys2)
    nrd2 = get_network_reduction_data(ybus2)
    @test 1 ∈ PNM.get_bus_axis(ybus2)
    @test 2 ∉ PNM.get_bus_axis(ybus2)
    @test get(nrd2.reverse_bus_search_map, 2, nothing) == 1
end

@testset "ZeroImpedanceBranchReduction: zero-impedance cycle drops its closing arc" begin
    # Line3 (2-3), Line6 (3-4) and Line4 (2-4) form a zero-impedance triangle. Whichever
    # arc the map iteration reaches last has both endpoints already in one merged group:
    # it is a self-loop, not a skipped merge, so it must still land in removed_arcs or it
    # survives in the subnetwork arc axis on a bus that is no longer on the bus axis.
    for pinned in (Set{Int}(), Set([4]))
        sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
        for name in ("Line3", "Line6", "Line4")
            line = get_component(Line, sys, name)
            set_r!(line, 0.0u"SU")
            set_x!(line, 0.0u"SU")
        end
        ybus = Ybus(sys; irreducible_components = bus_number_selector(pinned))
        nrd = get_network_reduction_data(ybus)
        bus_ax = Set(PNM.get_bus_axis(ybus))
        @test Set([(2, 3), (3, 4), (2, 4)]) ⊆ PNM.get_removed_arcs(nrd)
        for (_, arcs) in ybus.arc_subnetwork_axis, arc in arcs
            @test arc ∉ ((2, 3), (3, 4), (2, 4))
        end
        for arc in PNM.get_arc_axis(nrd), bus in arc
            @test bus ∈ bus_ax
        end
    end
end

@testset "Pinning a PQ bus keeps the PV survivor" begin
    # Line4 joins bus 2 (PV) to bus 4 (PQ).
    sys =
        _zero_c_sys14_lines(("Line4",))
    @test get_bustype(get_component(ACBus, sys, "Bus 2")) == ACBusTypes.PV
    @test get_bustype(get_component(ACBus, sys, "Bus 4")) == ACBusTypes.PQ
    ybus = Ybus(sys; irreducible_components = bus_number_selector(Set([4])))
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_mapped_bus_number(nrd, 4) == 2
    @test 2 ∈ PNM.get_bus_axis(ybus)
    @test 4 ∉ PNM.get_bus_axis(ybus)
end

function _has_arc_between(ybus::Ybus, a::Int, b::Int)
    lookup = PNM.get_arc_lookup(ybus)
    return haskey(lookup, (a, b)) || haskey(lookup, (b, a))
end

_mapped_arc(nrd, arc::Tuple{Int, Int}) =
    (PNM.get_mapped_bus_number(nrd, arc[1]), PNM.get_mapped_bus_number(nrd, arc[2]))

@testset "A zero-impedance branch included in irreducible_components keeps its arc" begin
    sys =
        _zero_c_sys14_lines(("Line3",))
    ybus =
        @test_logs (:warn, r"1 zero-impedance arc\(s\) stay arcs: \(2, 3\)\.") match_mode =
            :any Ybus(sys; irreducible_components = make_selector(Line, "Line3"))
    from_no, to_no = _arc_numbers(_transmission(sys, "Line3"))
    @test from_no ∈ PNM.get_bus_axis(ybus)
    @test to_no ∈ PNM.get_bus_axis(ybus)
    @test _has_arc_between(ybus, from_no, to_no)
end

@testset "A zero-impedance line included in irreducible_components gets the narrowed diagonal" begin
    # A jumper from bus 1 to bus 3, where c_sys14 has no branch, stamps 1e6 pu on both buses.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    open_ybus = Ybus(sys)
    buses = sort!(collect(get_components(ACBus, sys)); by = get_number)
    arc = Arc(buses[1], buses[3])
    add_component!(sys, arc)
    _add_test_line!(sys, "jumper_13", arc, 0.0, 0.0)
    selector = make_selector(Line, "jumper_13")
    ybus = Ybus(sys; irreducible_components = selector)
    for bus in (1, 3)
        i = PNM.get_bus_lookup(ybus)[bus]
        j = PNM.get_bus_lookup(open_ybus)[bus]
        open_diagonal = ComplexF64(open_ybus.data[j, j])
        # A shunt equal to minus the diagonal cancels the ComplexF32 assembly sum, so without
        # the Float64 narrowing `dropzeros!` leaves the diagonal empty.
        shunt = -ComplexF64(ybus.data[i, i])
        shunted = deepcopy(sys)
        add_component!(
            shunted,
            FixedAdmittance(;
                name = "cancelling_shunt",
                available = true,
                bus = PSY.get_bus(shunted, bus),
                Y = shunt,
            ),
        )
        narrowed = Ybus(shunted; irreducible_components = selector).data[i, i]
        expected = open_diagonal + shunt + 1 / complex(0.0, 1e-6)
        @test abs(expected) > 1e-3
        @test abs(narrowed - expected) <= 4 * eps(Float32(abs(open_diagonal)))
    end
end

@testset "A branch included in irreducible_components in a zero-impedance ring keeps one other ring arc" begin
    # Line3 (2-3), Line6 (3-4) and Line4 (2-4) form a zero-impedance triangle; Line3 is
    # included in irreducible_components. The merge visits zero-impedance arcs in sorted order: (2, 4) merges bus 4
    # into bus 2, and (3, 4) would then join bus 2 to bus 3, so Line6 keeps its arc.
    ring = ("Line3", "Line6", "Line4")
    sys = _zero_c_sys14_lines(ring)
    selector = make_selector(Line, "Line3")
    ybus = @test_logs (:debug, r"arc \(3, 4\).*kept arc \(2, 3\)") (
        :warn,
        r"2 zero-impedance arc\(s\) stay arcs: \(2, 3\), \(3, 4\) \(\(3, 2\) after the merge\)\.",
    ) match_mode = :any min_level = Logging.Debug Ybus(
        sys;
        irreducible_components = selector,
    )
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_zero_impedance_merge_map(nrd) == Dict(4 => 2)
    kept = _mapped_arc(nrd, _arc_numbers(_transmission(sys, "Line3")))
    @test kept[1] != kept[2]
    @test _has_arc_between(ybus, kept...)
    @test _mapped_arc(nrd, _arc_numbers(_transmission(sys, "Line6"))) == (3, 2)
    @test _has_arc_between(ybus, 3, 2)
end

function _add_jumper!(sys::System, from::ACBus, to::ACBus)
    arc = Arc(; from = from, to = to)
    add_component!(sys, arc)
    add_component!(
        sys,
        Line(;
            name = "jumper",
            available = true,
            active_power_flow = 0.0,
            reactive_power_flow = 0.0,
            arc = arc,
            r = 0.0,
            x = 0.0,
            b = (from = 0.0, to = 0.0),
            rating = 10.0,
            angle_limits = (min = -1.0, max = 1.0),
            input_basis = u"CU",
        );
        skip_validation = true,
    )
    return
end

@testset "A line included in irreducible_components keeps a parallel or an anti-parallel jumper" begin
    # Line1 runs from bus 1 to bus 2. The parallel jumper reuses Line1's own arc; the
    # anti-parallel one runs from bus 2 to bus 1. The skipped jumper stays an arc and is
    # named in the warning.
    for skipped in ((1, 2), (2, 1))
        sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
        line = get_component(Line, sys, "Line1")
        from_bus, to_bus = get_from(get_arc(line)), get_to(get_arc(line))
        if skipped == (1, 2)
            _add_test_line!(sys, "jumper", get_arc(line), 0.0, 0.0)
        else
            _add_jumper!(sys, to_bus, from_bus)
        end
        message = Regex(
            "arc \\($(skipped[1]), $(skipped[2])\\) is not merged.*kept arc \\(1, 2\\)",
        )
        ybus =
            @test_logs (:debug, message) (:warn, r"1 zero-impedance arc\(s\) stay arcs") match_mode =
                :any min_level = Logging.Debug Ybus(
                sys;
                irreducible_components = make_selector(Line, "Line1"),
            )
        @test get_number(from_bus) ∈ PNM.get_bus_axis(ybus)
        @test get_number(to_bus) ∈ PNM.get_bus_axis(ybus)
        @test _has_arc_between(ybus, get_number(from_bus), get_number(to_bus))
    end
end

@testset "A three-winding transformer included in irreducible_components keeps every winding arc" begin
    # The kept arcs of a three-winding transformer are its terminal-to-star windings. A
    # jumper between two terminals joins no winding's ends, so it merges the terminals and
    # their two windings share one arc to the star bus; no winding collapses.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions"))
    xfmr = first(get_components(ThreeWindingTransformer, sys))
    circuits = PSY.get_circuits(xfmr)
    terminals = [get_from(get_arc(c)) for c in circuits]
    _add_jumper!(sys, terminals[1], terminals[2])
    ybus = Ybus(
        sys;
        irreducible_components = make_selector(ThreeWindingTransformer, get_name(xfmr)),
    )
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_mapped_bus_number(nrd, get_number(terminals[1])) ==
          PNM.get_mapped_bus_number(nrd, get_number(terminals[2]))
    for circuit in circuits
        a, b = _mapped_arc(nrd, _arc_numbers(circuit))
        @test a != b
        @test _has_arc_between(ybus, a, b)
    end
end

@testset "Degree-two treats a merged pinned bus as a chain boundary" begin
    # Line13 joins bus 10 to bus 11 (both PQ, so the from-bus 10 survives). With their
    # injectors removed, the merged bus 10 has two neighbors, bus 9 and bus 6, so
    # degree-two folds it unless the pin on bus 11 holds it as a chain boundary.
    function build()
        sys = _zero_c_sys14_lines(("Line13",))
        at_10_or_11 = c -> get_number(get_bus(c)) in (10, 11)
        for c in collect(get_components(at_10_or_11, StaticInjection, sys))
            remove_component!(sys, c)
        end
        return sys
    end
    reductions = NetworkReduction[DegreeTwoReduction()]
    unpinned = Ybus(build(); network_reductions = reductions)
    @test PNM.get_mapped_bus_number(get_network_reduction_data(unpinned), 11) == 10
    @test 10 ∉ PNM.get_bus_axis(unpinned)
    ybus = Ybus(
        build();
        network_reductions = reductions,
        irreducible_components = bus_number_selector(Set([11])),
    )
    nrd = get_network_reduction_data(ybus)
    @test PNM.get_mapped_bus_number(nrd, 11) == 10
    @test 10 ∈ PNM.get_bus_axis(ybus)
    @test _has_arc_between(ybus, 9, 10)
    @test _has_arc_between(ybus, 6, 10)
end

@testset "Many kept arcs: merge result is correct" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg10k_sys")
    lines = sort!(collect(get_components(Line, sys)); by = get_name)
    collapsed(nrd, ls) =
        count(l -> ((a, b) = _mapped_arc(nrd, _arc_numbers(l)); a == b), ls)
    ybus = Ybus(sys; irreducible_components = make_selector(Line))
    @test collapsed(get_network_reduction_data(ybus), lines) == 0

    # Short every seventh line and keep the rest: the merge then joins buses around
    # many kept arcs, and none of them may collapse.
    zeroed = Set(get_name(l) for l in lines[1:7:end])
    _zero_lines!(sys, zeroed)
    ybus =
        Ybus(sys; irreducible_components = make_selector(l -> get_name(l) ∉ zeroed, Line))
    nrd = get_network_reduction_data(ybus)
    kept_lines = filter(l -> get_name(l) ∉ zeroed, lines)
    zeroed_lines = filter(l -> get_name(l) ∈ zeroed, lines)
    @test collapsed(nrd, kept_lines) == 0

    # The merge is maximal: a zeroed line whose ends stay apart joins two groups that the
    # ends of some kept arc also span, so merging it would collapse that kept arc.
    kept_group_pairs = Set(minmax(_mapped_arc(nrd, _arc_numbers(l))...) for l in kept_lines)
    merged = collapsed(nrd, zeroed_lines)
    unblocked = count(zeroed_lines) do l
        a, b = _mapped_arc(nrd, _arc_numbers(l))
        return a != b && minmax(a, b) ∉ kept_group_pairs
    end
    @test merged > 0
    @test unblocked == 0
end

@testset "ZeroImpedanceBranchReduction: custom susceptance_threshold" begin
    # Line3 (bus 2 → 3) gets r=0 and a reactance giving |imag(Y)| ≈ 1e3, below the
    # default 1e4 threshold, so it is NOT merged by default. A custom, lower threshold
    # makes it qualify and bus 3 merges into bus 2.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = get_component(Line, sys, "Line3")
    set_r!(line, 0.0u"SU")
    set_x!(line, 1e-3u"SU")  # susceptance ≈ 1 / 1e-3 = 1e3

    ybus_default = Ybus(sys)
    @test 3 ∈ PNM.get_bus_axis(ybus_default)
    @test !haskey(get_network_reduction_data(ybus_default).reverse_bus_search_map, 3)

    ybus_custom = Ybus(
        sys;
        network_reductions = PNM.NetworkReduction[PNM.ZeroImpedanceBranchReduction(;
            susceptance_threshold = 1e2,
        )],
    )
    @test 3 ∉ PNM.get_bus_axis(ybus_custom)
    @test get(get_network_reduction_data(ybus_custom).reverse_bus_search_map, 3, nothing) ==
          2
end

@testset "ZeroImpedanceBranchReduction: custom minimum_retained_impedance" begin
    # A branch with r == x == 0 has its reactance replaced by `minimum_retained_impedance`
    # during assembly. With the default (1e-6) the substituted susceptance (~1e6) exceeds
    # the threshold and the branch is merged; a large custom value (1.0 → susceptance ~1.0)
    # drops below the threshold, so the branch is retained instead.
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = get_component(Line, sys, "Line3")  # bus 2 → 3
    set_r!(line, 0.0u"SU")
    set_x!(line, 0.0u"SU")

    ybus_default = Ybus(sys)
    @test 3 ∉ PNM.get_bus_axis(ybus_default)  # merged with the default tiny substitute reactance

    ybus_custom = Ybus(
        sys;
        network_reductions = PNM.NetworkReduction[PNM.ZeroImpedanceBranchReduction(;
            minimum_retained_impedance = 1.0,
        )],
    )
    @test 3 ∈ PNM.get_bus_axis(ybus_custom)  # retained: substituted susceptance below threshold
    @test !haskey(get_network_reduction_data(ybus_custom).reverse_bus_search_map, 3)
end

@testset "ZeroImpedanceBranchReduction: stub off a merged junction (no fake island)" begin
    # Regression for the chained zero-impedance topology
    #     grid ──normal── M(903) ──[ZI]──► J(901) ◄──[ZI]── S(902, stub)
    # where both zero-impedance branches are oriented INTO the junction J. The
    # junction must fold the WHOLE cluster {S, J, M} into one survivor. Previously
    # J was merged twice (its reverse-map entry overwritten), dropping the stub's
    # arc from the branch maps -> S stranded in BA (fake island) -> singular ABA.
    sys = PSB.build_system(PSITestSystems, "c_sys5")
    template = first(get_components(ACBus, sys))
    grid_bus = first(
        b for b in get_components(ACBus, sys) if get_bustype(b) != PSY.ACBusTypes.REF &&
        get_bustype(b) != PSY.ACBusTypes.ISOLATED
    )
    function _mk_bus(num, name)
        b = deepcopy(template)
        b.internal = IS.InfrastructureSystemsInternal()
        set_number!(b, num)
        set_name!(b, name)
        set_bustype!(b, PSY.ACBusTypes.PQ)
        return b
    end
    J = _mk_bus(901, "JUNCTION")
    S = _mk_bus(902, "STUB")
    M = _mk_bus(903, "MID")
    foreach(b -> add_component!(sys, b), (J, S, M))
    function _mk_line(name, from, to, r, x)
        arc = Arc(from, to)
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(
                name,
                true,
                0.0,
                0.0,
                arc,
                r,
                x,
                (from = 0.0, to = 0.0),
                100.0,
                (-1.5, 1.5),
            ),
        )
    end
    _mk_line("MID_grid", M, grid_bus, 0.01, 0.10)  # normal: M joins the grid
    _mk_line("ZI_M_J", M, J, 0.0, 1e-5)            # zero-impedance, into J
    _mk_line("ZI_S_J", S, J, 0.0, 1e-5)            # zero-impedance, into J

    Y = Ybus(sys)
    nr = get_network_reduction_data(Y)
    # The whole zero-impedance cluster collapses to a single surviving bus. Which member
    # survives follows component iteration order and is not stable across Julia versions,
    # so assert the invariant -- exactly one of the three is left, and all three map to it
    # (the stub is merged, not stranded) -- rather than naming the survivor.
    cluster = (901, 902, 903)
    surv = PNM.get_mapped_bus_number(nr, 901)
    @test surv in cluster
    @test all(PNM.get_mapped_bus_number(nr, b) == surv for b in cluster)
    @test count(in(PNM.get_bus_axis(Y)), cluster) == 1
    @test surv in PNM.get_bus_axis(Y)
    # The ABA must be non-singular: a KLU PTDF builds without a singular solve.
    ptdf = PTDF(sys; linear_solver = "KLU")
    @test all(isfinite, ptdf.data)
end

@testset "ZeroImpedanceBranchReduction: column merge symmetric when survivor index > removed" begin
    # When ZIR merges a removed bus into a survivor whose bus index is GREATER than the
    # removed bus's (i > j), the column merge must still copy every mutual from
    # the removed column. The old offset bookkeeping only held for i < j, so for i > j a
    # remapped arc's mutual was dropped on one side -> asymmetric Ybus -> BA computes
    # 1/imag(1/0) = NaN. Regression for that index-ordering bug.
    sys = PSB.build_system(PSITestSystems, "c_sys5")
    template = first(get_components(ACBus, sys))
    grid_bus = first(
        b for b in get_components(ACBus, sys) if get_bustype(b) != PSY.ACBusTypes.REF &&
        get_bustype(b) != PSY.ACBusTypes.ISOLATED
    )
    function _mk_bus(num, name)
        b = deepcopy(template)
        b.internal = IS.InfrastructureSystemsInternal()
        set_number!(b, num)
        set_name!(b, name)
        set_bustype!(b, PSY.ACBusTypes.PQ)
        return b
    end
    lo = _mk_bus(910, "ZI_LOW")
    hi = _mk_bus(920, "ZI_HIGH")
    foreach(b -> add_component!(sys, b), (lo, hi))
    function _mk_line(name, from, to, r, x)
        arc = Arc(from, to)
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(
                name,
                true,
                0.0,
                0.0,
                arc,
                r,
                x,
                (from = 0.0, to = 0.0),
                100.0,
                (-1.5, 1.5),
            ),
        )
    end
    # Zero-impedance arc HIGH(920) -> LOW(910): survivor = from = 920, removed = to = 910,
    # so the surviving column index exceeds the removed one (the i > j case).
    _mk_line("ZI_hi_lo", hi, lo, 0.0, 1e-5)
    # A normal line to the REMOVED bus; after the merge it remaps onto the survivor and
    # needs a brand-new structural entry in the survivor's column.
    _mk_line("grid_lo", grid_bus, lo, 0.01, 0.10)

    yb = Ybus(sys)
    @test PNM.get_mapped_bus_number(get_network_reduction_data(yb), 910) == 920
    bl = yb.lookup[1]
    g = bl[get_number(grid_bus)]
    s = bl[920]
    # The remapped mutual must be present and symmetric (the bug zeroed one side).
    @test yb.data[g, s] != 0
    @test yb.data[g, s] == yb.data[s, g]
    @test all(isfinite, BA_Matrix(yb).data.nzval)
    @test all(isfinite, ABA_Matrix(yb; factorize = false).data.nzval)
end

@testset "ZeroImpedanceBranchReduction: anti-parallel merge keeps a bus's degree" begin
    # Regression: ZIB L13 merges bus 3 into bus 1, making L23 anti-parallel to L12; their
    # signed-adjacency entries cancel and hide the 1-2 edge. Without the repair, D2 wrongly
    # folds bus 2 (looks degree-2) and IncidenceMatrix then KeyErrors on the orphaned arc.
    sys = System(100.0)
    buses = ACBus[]
    for i in 1:5
        b = ACBus(;
            number = i,
            name = "b$i",
            available = true,
            bustype = i == 1 ? ACBusTypes.REF : ACBusTypes.PV,
            angle = 0.0,
            magnitude = 1.0,
            voltage_limits = (min = 0.9, max = 1.1),
            base_voltage = 230.0,
            input_basis = u"CU",
        )
        add_component!(sys, b)
        push!(buses, b)
    end
    function _mk_line(name, f, t, x)
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(; input_basis = u"CU",
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = arc,
                r = 0.0,
                x = x,
                b = (from = 0.0, to = 0.0),
                rating = 1.0,
                angle_limits = (min = -1.5, max = 1.5),
            ),
        )
    end
    _mk_line("L12", 1, 2, 0.1)
    _mk_line("L23", 2, 3, 0.1)
    _mk_line("L13", 1, 3, 1e-5)   # zero-impedance: merges bus 3 into bus 1
    _mk_line("L24", 2, 4, 0.1)
    _mk_line("L25", 2, 5, 0.1)
    _mk_line("L14", 1, 4, 0.1)    # keeps bus 1 connected after bus 2's neighbors

    ybus = Ybus(
        sys;
        irreducible_components = bus_number_selector([1, 4, 5]),
        network_reductions = NetworkReduction[DegreeTwoReduction()],
    )
    nr = get_network_reduction_data(ybus)
    # Bus 2 stays degree-3 (1 via the parallel group, plus 4 and 5), so it is not folded.
    @test 2 ∉ nr.removed_buses
    @test 2 ∈ PNM.get_bus_axis(ybus)
    # Every arc endpoint must resolve, i.e. IncidenceMatrix builds without a KeyError.
    @test IncidenceMatrix(ybus) isa IncidenceMatrix
end

@testset "anti-parallel asymmetric group: orientation-correct equivalent Ybus" begin
    # Regression: ZIB merges bus 3 into bus 1, making asymmetric L2 (b.from != b.to)
    # anti-parallel to L1. The equivalent must swap L2's 2x2 into the key frame; the old
    # positional sum gave a wrong Y11. Oracle: the independently merged ybus.data.
    sys = System(100.0)
    buses = ACBus[]
    for i in 1:3
        b = ACBus(;
            number = i,
            name = "b$i",
            available = true,
            bustype = i == 1 ? ACBusTypes.REF : ACBusTypes.PV,
            angle = 0.0,
            magnitude = 1.0,
            voltage_limits = (min = 0.9, max = 1.1),
            base_voltage = 230.0,
            input_basis = u"CU",
        )
        add_component!(sys, b)
        push!(buses, b)
    end
    function _mk_line(name, f, t, x, b_from)
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(; input_basis = u"CU",
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = arc,
                r = 0.0,
                x = x,
                b = (from = b_from, to = 0.0),
                rating = 1.0,
                angle_limits = (min = -1.5, max = 1.5),
            ),
        )
    end
    _mk_line("L1", 1, 2, 0.1, 0.0)     # symmetric
    _mk_line("L2", 2, 3, 0.2, 0.3)     # asymmetric shunt; anti-parallel after the merge
    _mk_line("ZIB", 1, 3, 1e-5, 0.0)   # zero-impedance: merges bus 3 into bus 1

    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    @test length(nr.parallel_branch_map) == 1
    key, bp = first(nr.parallel_branch_map)
    bl = ybus.lookup[1]
    ip = bl[key[1]]
    iq = bl[key[2]]

    aware = PNM.ybus_branch_entries(bp, nr)
    # Oracle: ybus.data is built by accumulation (an independent code path).
    @test aware[1] ≈ ybus.data[ip, ip]
    @test aware[2] ≈ ybus.data[ip, iq]
    @test aware[3] ≈ ybus.data[iq, ip]
    @test aware[4] ≈ ybus.data[iq, iq]
    # The old orientation-blind positional sum mis-places the reversed member's self admittance.
    blind11 = zero(eltype(ybus.data))
    for br in bp.branches
        blind11 += PNM.ybus_branch_entries(br, nr)[1]
    end
    @test !isapprox(blind11, ybus.data[ip, ip])
end

@testset "anti-parallel asymmetric group: phase-shifting transformer member" begin
    # Regression: a PhaseShiftingTransformer makes both diagonals (tap: Y11 != Y22) and
    # off-diagonals (phase shift: Y12 != Y21) asymmetric. When ZIB merges bus 3 into bus 1
    # the transformer goes anti-parallel to L1, so the equivalent must swap its full 2x2 into
    # the key frame. Unlike the shunt-only case above, here the off-diagonal swap matters too.
    sys = System(100.0)
    buses = ACBus[]
    for i in 1:3
        bustype = ACBusTypes.PV
        if i == 1
            bustype = ACBusTypes.REF
        end
        b = ACBus(;
            number = i,
            name = "b$i",
            available = true,
            bustype = bustype,
            angle = 0.0,
            magnitude = 1.0,
            voltage_limits = (min = 0.9, max = 1.1),
            base_voltage = 230.0,
            input_basis = u"CU",
        )
        add_component!(sys, b)
        push!(buses, b)
    end
    function _mk_line(name, f, t, x)
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        add_component!(
            sys,
            Line(; input_basis = u"CU",
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = arc,
                r = 0.0,
                x = x,
                b = (from = 0.0, to = 0.0),
                rating = 1.0,
                angle_limits = (min = -1.5, max = 1.5),
            ),
        )
    end
    _mk_line("L1", 1, 2, 0.1)        # symmetric
    _mk_line("ZIB", 1, 3, 1e-5)      # zero-impedance: merges bus 3 into bus 1
    # Asymmetric member oriented (2, 3); becomes anti-parallel to L1 after the merge. tap != 1
    # breaks Y11 == Y22 and α != 0 breaks Y12 == Y21, so the whole block must be reoriented.
    arc = Arc(; from = buses[2], to = buses[3])
    add_component!(sys, arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "PST",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = arc,
                tap = 1.05,
                alpha = 0.15,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                rating = 1.0,
                base_power = 100.0,
                base_voltage_primary = 230.0,
                r = 0.0,
                x = 0.2,
            ),
            magnetizing_shunt = Complex(0.0, 0.3),
        ),
    )

    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    @test length(nr.parallel_branch_map) == 1
    key, bp = first(nr.parallel_branch_map)
    bl = ybus.lookup[1]
    ip = bl[key[1]]
    iq = bl[key[2]]

    aware = PNM.ybus_branch_entries(bp, nr)
    # The phase shift makes the equivalent itself off-diagonal-asymmetric.
    @test !isapprox(aware[2], aware[3])
    # Oracle: ybus.data is built by accumulation (an independent code path).
    @test aware[1] ≈ ybus.data[ip, ip]
    @test aware[2] ≈ ybus.data[ip, iq]
    @test aware[3] ≈ ybus.data[iq, ip]
    @test aware[4] ≈ ybus.data[iq, iq]
    # The old orientation-blind positional sum mis-places both the self admittance (tap) and
    # the off-diagonal (phase shift) of the reversed member.
    blind11 = zero(eltype(ybus.data))
    blind12 = zero(eltype(ybus.data))
    for br in bp.branches
        entries = PNM.ybus_branch_entries(br, nr)
        blind11 += entries[1]
        blind12 += entries[2]
    end
    @test !isapprox(blind11, ybus.data[ip, ip])
    @test !isapprox(blind12, ybus.data[ip, iq])
end

# Every branch filed on the arc must be reachable in exactly one reverse map, and the arc must
# live in exactly one forward map.
function _assert_arc_maps_complete(nr, branches)
    arc_tuple = (1, 2)
    direct = PNM.get_direct_branch_map(nr)
    parallel = PNM.get_parallel_branch_map(nr)
    if length(branches) == 1
        @test haskey(direct, arc_tuple)
        @test !haskey(parallel, arc_tuple)
        @test PNM.get_reverse_direct_branch_map(nr)[branches[1]] == arc_tuple
    else
        @test !haskey(direct, arc_tuple)
        @test haskey(parallel, arc_tuple)
        @test length(parallel[arc_tuple]) == length(branches)
        for br in branches
            @test PNM.get_reverse_parallel_branch_map(nr)[br] == arc_tuple
        end
    end
end

@testset "issue 305: add_to_branch_maps! never drops a co-arc branch" begin
    (line, line2, pst1, pst2) = _mk_detached_pst_fixture()
    orderings = [
        [line, pst1],          # regular first, shifter second (issue's table)
        [pst1, line],          # shifter first
        [pst1, pst2],          # PST ∥ PST (m-bossart's question)
        [line, pst1, pst2],    # Line+PST+PST (orennia-juan's question)
        [pst1, pst2, line],    # shifters first, regular last
        [line, line2, pst1],   # shifter joins an existing homogeneous group
    ]
    for branches in orderings
        nr = PNM.NetworkReductionData()
        for br in branches
            PNM.add_to_branch_maps!(nr, PSY.get_arc(br), br)
        end
        _assert_arc_maps_complete(nr, branches)
    end
end

@testset "issue 305: Line ∥ PST — Ybus, NRD completeness, BA susceptance" begin
    sys = _mk_line_pst_parallel_system()
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)

    # NRD completeness: both branches on (1, 2) are in the parallel maps.
    parallel = PNM.get_parallel_branch_map(nr)
    @test haskey(parallel, (1, 2))
    @test length(parallel[(1, 2)]) == 2
    @test !haskey(PNM.get_direct_branch_map(nr), (1, 2))
    reverse_parallel = PNM.get_reverse_parallel_branch_map(nr)
    for br in parallel[(1, 2)]
        @test reverse_parallel[br] == (1, 2)
    end

    # Group ybus entries match the accumulated Ybus (independent code path), including
    # the phase-shift asymmetry. Bus 1 touches only the group, so its diagonal and both
    # off-diagonals compare directly. Bus 2 also carries L2 (arc (2, 3)), so its diagonal
    # in the accumulated Ybus is the group's contribution plus L2's own — isolate L2's
    # share via the single-branch overload before comparing.
    bl = ybus.lookup[1]
    ip = bl[1]
    iq = bl[2]
    aware = PNM.ybus_branch_entries(parallel[(1, 2)], nr)
    @test !isapprox(aware[2], aware[3])
    @test aware[1] ≈ ybus.data[ip, ip]
    @test aware[2] ≈ ybus.data[ip, iq]
    @test aware[3] ≈ ybus.data[iq, ip]
    l2 = PNM.get_direct_branch_map(nr)[(2, 3)]
    l2_self = PNM.ybus_branch_entries(l2, nr)[1]
    @test aware[4] + l2_self ≈ ybus.data[iq, iq]

    # BA takes the asymmetric-arc fallback: b = sum of member susceptances (α-independent).
    # BA_Matrix stores the transpose of the docstring's row/column description — bus is the
    # first axis/index and arc is the second (`get_bus_axis` = axes[1], `get_arc_axis` =
    # axes[2]) — so the (from-bus, arc) entry is `ba.data[bus_ix, arc_ix]`.
    ba = BA_Matrix(ybus)
    b_expected = sum(
        PNM.get_series_susceptance(br, u"SU") for br in parallel[(1, 2)]
    )
    arc_ix = findfirst(==((1, 2)), ba.axes[2])
    @test ba.data[bl[1], arc_ix] ≈ b_expected
end

@testset "issue 305: group-level _is_phase_shifting" begin
    (line, line2, pst1, pst2) = _mk_detached_pst_fixture()
    @test PNM._is_phase_shifting(PNM.MixedBranchesParallel([line, pst1]))
    @test !PNM._is_phase_shifting(PNM.BranchesParallel([line, line2]))
    @test PNM._is_phase_shifting(
        PNM.BranchesParallel(PSY.TwoWindingTransformer[pst1, pst2]),
    )
end

@testset "issue 305: equivalent branch for shifted parallel groups" begin
    # Lossless members: |y12| == |y21|, the single-π equivalent is exact.
    sys = _mk_line_pst_parallel_system()
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    eq = PNM.arc_equivalent_branch(nr, (1, 2))
    @test eq isa PNM.EquivalentBranch
    # The extracted shift is intermediate between the members' angles (0 and 0.15).
    @test 0.0 < abs(PNM.get_equivalent_shift(eq)) < 0.15

    # Lossy members: no single-π equivalent exists; the error must name the group.
    # pst_r = 0.05 clears the atol = 1e-6 real-part tolerance in
    # `_get_equivalent_physical_branch_parameters`; smaller r can be absorbed by it.
    sys_lossy = _mk_line_pst_parallel_system(; pst_r = 0.05)
    ybus_lossy = Ybus(sys_lossy)
    nr_lossy = get_network_reduction_data(ybus_lossy)
    err = try
        PNM.arc_equivalent_branch(nr_lossy, (1, 2))
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("Offending group", err.msg)
end

@testset "ZIBR item 2: a single near-short branch merges despite a small combined entry" begin
    # Two parallel members on arc (2, 3): member 1 is a near-short (y = +1.2e4·im,
    # |y| = 1.2e4 ≥ 1e4), member 2 (y = -6e3·im) partially cancels it so the combined
    # off-diagonal is only 6e3·im (|Y| = 6e3 < 1e4). The old summed-entry test missed the
    # merge; the per-branch term now catches it (issue #322 item 2).
    sys = _mk_zi_parallel_sys([(0.0, -1 / 1.2e4), (0.0, 1 / 6e3)])
    ybus = Ybus(sys)
    rbsm = get_network_reduction_data(ybus).reverse_bus_search_map
    @test get(rbsm, 3, nothing) == 2
    @test 3 ∉ PNM.get_bus_axis(ybus)
end

@testset "ZIBR item 3: sub-threshold branches are not merged (PSS(e) parity)" begin
    # Two parallel members each below threshold (y = -6e3·im, |y| = 6e3 < 1e4) whose
    # combined off-diagonal (-1.2e4·im, |Y| = 1.2e4 ≥ 1e4) clears it. Under the strict
    # per-branch rule (PSS(e) parity) no single branch qualifies, so the buses are NOT
    # merged (issue #322 item 3).
    sys = _mk_zi_parallel_sys([(0.0, 1 / 6e3), (0.0, 1 / 6e3)])
    ybus = Ybus(sys)
    rbsm = get_network_reduction_data(ybus).reverse_bus_search_map
    @test !haskey(rbsm, 3)
    @test 3 ∈ PNM.get_bus_axis(ybus)
end

@testset "ZIBR: parallel group below threshold by both measures is not merged" begin
    # Each member and the combined entry are below threshold, so no merge occurs.
    sys = _mk_zi_parallel_sys([(0.0, 1 / 3e3), (0.0, 1 / 3e3)])  # |y|=3e3 each, |Y|=6e3
    ybus = Ybus(sys)
    rbsm = get_network_reduction_data(ybus).reverse_bus_search_map
    @test !haskey(rbsm, 3)
    @test 3 ∈ PNM.get_bus_axis(ybus)
end

@testset "ZIBR item 1: a branch with nonzero resistance is not merged (PSS(e) r==0 gate)" begin
    # PSS(e) treats only r == 0 branches as zero-impedance. A branch with r = x = 1e-5 has
    # |y| ≈ 7.07e4 ≥ 1e4 but r ≠ 0, so it is NOT merged (issue #322 item 1).
    sys = _mk_zi_parallel_sys([(1e-5, 1e-5)])  # single direct branch on arc (2, 3)
    ybus = Ybus(sys)
    rbsm = get_network_reduction_data(ybus).reverse_bus_search_map
    @test !haskey(rbsm, 3)
    @test 3 ∈ PNM.get_bus_axis(ybus)
end

@testset "ZIBR fast merge matches a rewire-and-rebuild oracle" begin
    # Validates the pure-merge fast path (relabel-and-sum rebuild of the reduced Ybus)
    # against an independent oracle: merging bus 3 into bus 2 across a zero-impedance line
    # must equal a system where bus 3's non-ZI branch is rewired onto bus 2 and the ZI line
    # removed. The ZI branch's huge self/mutual entries cancel exactly in the row/column sum,
    # so the survivor's admittances are those of the rewired network.
    function _mk_sys(; with_zi::Bool, x_zi::Float64 = 5e-5)
        if with_zi
            n = 3
        else
            n = 2  # oracle has no bus 3 (it merged into bus 2)
        end
        sys, bs = _mk_bus_system(n)
        function mkarc(f, t)
            arc = Arc(; from = bs[f], to = bs[t])
            add_component!(sys, arc)
            return arc
        end
        arc12 = mkarc(1, 2)
        _add_test_line!(sys, "L12", arc12, 0.01, 0.1)
        if with_zi
            _add_test_line!(sys, "L23", mkarc(2, 3), 0.0, x_zi)  # |y| ≥ 1e4 -> merge 3 into 2
            _add_test_line!(sys, "L13", mkarc(1, 3), 0.02, 0.2)  # on bus 3, rewired onto bus 2
        else
            _add_test_line!(sys, "L13on2", arc12, 0.02, 0.2)  # oracle: parallel on bus 2
        end
        return sys
    end

    oracle = Ybus(_mk_sys(; with_zi = false))
    for (x_zi, rtol) in ((5e-5, sqrt(eps(real(YBUS_ELTYPE)))), (1e-6, 1e-6))
        yb = Ybus(_mk_sys(; with_zi = true, x_zi = x_zi))
        @test get(get_network_reduction_data(yb).reverse_bus_search_map, 3, nothing) == 2
        @test 3 ∉ PNM.get_bus_axis(yb)
        @test length(yb.subnetwork_axes) == 1

        @test Set(PNM.get_bus_axis(yb)) == Set(PNM.get_bus_axis(oracle))
        lk_y, lk_o = yb.lookup[1], oracle.lookup[1]
        for a in (1, 2), b in (1, 2)
            @test isapprox(yb.data[lk_y[a], lk_y[b]], oracle.data[lk_o[a], lk_o[b]];
                rtol = rtol)
        end
        # Reduced Ybus stays symmetric and yields finite susceptance matrices.
        @test yb.data[lk_y[1], lk_y[2]] == yb.data[lk_y[2], lk_y[1]]
        @test all(isfinite, BA_Matrix(yb).data.nzval)
        @test all(isfinite, ABA_Matrix(yb; factorize = false).data.nzval)
    end
end

@testset "ZIBR fast merge: a cancelled (stored-zero) merged off-diagonal keeps the real edge" begin
    # A merged off-diagonal can sum to a stored zero when two branches cancel exactly: here
    # bus 3 merges into bus 2, and L24 (x = +0.1) plus the merged-in L43 (x = -0.1) cancel to
    # data[2, 4] = 0. That stored zero still marks a *real* edge (two physical lines between the
    # merged bus and bus 4), so `_repair_merged_adjacencies!` must keep the adjacency entry —
    # dropping it would re-introduce the anti-parallel-cancellation islanding bug. Exact
    # cancellation needs equal-magnitude opposite reactances, so this is a rare-but-reachable
    # case worth pinning.
    sys, buses = _mk_bus_system(4)
    function arc!(f, t)
        a = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, a)
        return a
    end
    _add_test_line!(sys, "L12", arc!(1, 2), 0.01, 0.1)   # keeps bus 1 connected
    _add_test_line!(sys, "L23", arc!(2, 3), 0.0, 5e-5)   # |y| = 2e4 ≥ 1e4 -> merge 3 into 2
    _add_test_line!(sys, "L24", arc!(2, 4), 0.0, 0.1)    # off-diagonal +10im
    _add_test_line!(sys, "L43", arc!(4, 3), 0.0, -0.1)   # anti-parallel cap, cancels at (2, 4)
    yb = Ybus(sys)
    @test get(get_network_reduction_data(yb).reverse_bus_search_map, 3, nothing) == 2
    lk = yb.lookup[1]
    i2, i4 = lk[2], lk[4]
    # The merged mutual admittance cancels to ~0 ...
    @test isapprox(yb.data[i2, i4], 0; atol = sqrt(eps(real(YBUS_ELTYPE))))
    # ... but the real edge survives in the signed adjacency (not dropped as spurious).
    @test !iszero(yb.adjacency_data[i2, i4])
    @test !iszero(yb.adjacency_data[i4, i2])
    # Bus 4 therefore stays in the single island; the susceptance matrix stays nonsingular.
    @test length(yb.subnetwork_axes) == 1
    @test all(isfinite, ABA_Matrix(yb; factorize = false).data.nzval)
end

@testset "ZIBR merge preserves arc-admittance columns (merge-and-slice oracle)" begin
    # A ZIBR merge must fold each removed bus's arc-admittance column into its survivor's
    # column before the bus-removal slice, or the to/from-side entries of arcs terminating
    # at the removed bus are silently dropped. Pin the merged values against an unreduced
    # build of the same system: bus 3 merges into bus 2, so the relabeled arc (2, 4) must
    # carry exactly the raw (3, 4) entries with the bus-3 column moved onto bus 2.
    function _mk_arc_adm_sys()
        sys, buses = _mk_bus_system(4)
        function arc!(f, t)
            a = Arc(; from = buses[f], to = buses[t])
            add_component!(sys, a)
            return a
        end
        _add_test_line!(sys, "L12", arc!(1, 2), 0.01, 0.1)   # untouched by the merge
        _add_test_line!(sys, "L23", arc!(2, 3), 0.0, 5e-5)   # |y| = 2e4 ≥ 1e4 -> merge 3 into 2
        _add_test_line!(sys, "L34", arc!(3, 4), 0.02, 0.2)   # from-side terminates at removed bus 3
        return sys
    end

    y_red = Ybus(_mk_arc_adm_sys(); make_arc_admittance_matrices = true)
    @test get(get_network_reduction_data(y_red).reverse_bus_search_map, 3, nothing) == 2
    y_raw = Ybus(
        _mk_arc_adm_sys();
        network_reductions = PNM.NetworkReduction[PNM.ZeroImpedanceBranchReduction(;
            susceptance_threshold = Inf,
        )],
        make_arc_admittance_matrices = true,
    )

    rtol = sqrt(eps(real(YBUS_ELTYPE)))
    for (m_red, m_raw) in (
        (y_red.arc_admittance_from_to, y_raw.arc_admittance_from_to),
        (y_red.arc_admittance_to_from, y_raw.arc_admittance_to_from),
    )
        a_red, b_red = PNM.get_arc_lookup(m_red), PNM.get_bus_lookup(m_red)
        a_raw, b_raw = PNM.get_arc_lookup(m_raw), PNM.get_bus_lookup(m_raw)
        # The removed bus and the ZI arc are gone from the reduced matrix.
        @test !haskey(b_red, 3)
        @test !haskey(a_red, (2, 3))
        # Arc (3, 4) is relabeled to (2, 4); its bus-3 column folded onto bus 2.
        @test isapprox(
            m_red.data[a_red[(2, 4)], b_red[2]],
            m_raw.data[a_raw[(3, 4)], b_raw[3]];
            rtol = rtol,
        )
        @test isapprox(
            m_red.data[a_red[(2, 4)], b_red[4]],
            m_raw.data[a_raw[(3, 4)], b_raw[4]];
            rtol = rtol,
        )
        # The arc not touching the removed bus is unchanged.
        @test isapprox(
            m_red.data[a_red[(1, 2)], b_red[1]],
            m_raw.data[a_raw[(1, 2)], b_raw[1]];
            rtol = rtol,
        )
        @test isapprox(
            m_red.data[a_red[(1, 2)], b_red[2]],
            m_raw.data[a_raw[(1, 2)], b_raw[2]];
            rtol = rtol,
        )
    end
end

@testset "parallel multiplier resolves members by identity" begin
    # `get_series_susceptance` needs an attached system (device-base -> system-base unit
    # conversion reads `base_value`, populated only by `add_component!`); detached fixture
    # components error here, unlike the map-filing tests above that never read impedances.
    sys, buses = _mk_bus_system(2)
    arc = Arc(; from = buses[1], to = buses[2])
    add_component!(sys, arc)
    line = Line(; input_basis = u"CU",
        name = "L1", available = true, active_power_flow = 0.0,
        reactive_power_flow = 0.0, arc = arc, r = 0.0, x = 0.1,
        b = (from = 0.0, to = 0.0), rating = 1.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    add_component!(sys, line)
    pst1 = PSY.TwoWindingTransformer(; input_basis = u"CU",
        name = "PST1",
        circuit = PSY.TransformerCircuit(; input_basis = u"CU",
            arc = arc, tap = 1.0, alpha = 0.0,
            available = true, active_power_flow = 0.0, reactive_power_flow = 0.0,
            rating = 1.0, base_power = 100.0, base_voltage_primary = 230.0,
            r = 0.0, x = 0.2,
        ),
        magnetizing_shunt = Complex(0.0, 0.0),
    )
    add_component!(sys, pst1)

    # line: x=0.1 -> b=10; pst1: tap=1.0, x=0.2 -> b=5
    group = PNM.MixedBranchesParallel([line, pst1])
    @test PNM.compute_parallel_multiplier(group, line) ≈ 10.0 / 15.0
    @test PNM.compute_parallel_multiplier(group, pst1) ≈ 5.0 / 15.0

    # Name collision across concrete types: was silently double-counted, now loud.
    pst_same_name = PSY.TwoWindingTransformer(; input_basis = u"CU",
        name = PSY.get_name(line),
        circuit = PSY.TransformerCircuit(; input_basis = u"CU",
            arc = arc, tap = 1.0, alpha = 0.0,
            available = true, active_power_flow = 0.0, reactive_power_flow = 0.0,
            rating = 1.0, base_power = 100.0, base_voltage_primary = 230.0,
            r = 0.0, x = 0.2,
        ),
        magnetizing_shunt = Complex(0.0, 0.0),
    )
    add_component!(sys, pst_same_name)
    collided = PNM.MixedBranchesParallel([line, pst_same_name])
    err = try
        PNM.compute_parallel_multiplier(collided, PSY.get_name(line))
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("matches 2", err.msg)

    # Unambiguous name still resolves (delegates to the identity method).
    @test PNM.compute_parallel_multiplier(group, PSY.get_name(line)) ≈ 10.0 / 15.0

    # Non-member is a loud error. Never dereferenced for susceptance, so the detached
    # fixture (no system attachment) is fine here.
    (_, line2, _, _) = _mk_detached_pst_fixture()
    err2 = try
        PNM.compute_parallel_multiplier(group, line2)
        nothing
    catch e
        e
    end
    @test err2 isa ErrorException
    @test occursin("not a member", err2.msg)
end

@testset "Ybus with grouped degree-two chains matches the unreduced network" begin
    sys = build_two_parallel_degree_two_chains()
    y_full = Ybus(sys)
    y_red = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = get_network_reduction_data(y_red)

    # Only the four core buses survive.
    @test Set(PNM.get_bus_axis(y_red)) == Set([1, 2, 3, 4])

    # The reduced Ybus equals the exact Schur complement of the full Ybus onto the surviving
    # buses. That is the definition of an exact elimination of the chain interiors, so it pins
    # both the presence of every grouped chain's admittance and the value of every entry the
    # composite arc contributes.
    keep = [PNM.get_bus_lookup(y_full)[b] for b in PNM.get_bus_axis(y_red)]
    drop = setdiff(1:size(y_full.data, 1), keep)
    Ykk = Matrix(y_full.data[keep, keep])
    Ykd = Matrix(y_full.data[keep, drop])
    Ydk = Matrix(y_full.data[drop, keep])
    Ydd = Matrix(y_full.data[drop, drop])
    expected = Ykk - Ykd * (Ydd \ Ydk)
    @test isapprox(Matrix(y_red.data), expected; rtol = 1e-4)
end

# Entrywise Schur complement of the full Ybus onto the surviving buses. Entrywise rather than a
# whole-matrix `isapprox`, which spreads the tolerance over the Frobenius norm and at
# rtol = 1e-4 admits ~1e-2 concentrated in a single entry. `rtol`/`atol` are the ComplexF32
# storage allowance.
function _test_kron_oracle(y_full, y_red)
    keep = [PNM.get_bus_lookup(y_full)[b] for b in PNM.get_bus_axis(y_red)]
    drop = setdiff(1:size(y_full.data, 1), keep)
    Ykk = Matrix(y_full.data[keep, keep])
    Ykd = Matrix(y_full.data[keep, drop])
    Ydk = Matrix(y_full.data[drop, keep])
    Ydd = Matrix(y_full.data[drop, drop])
    expected = Ykk - Ykd * (Ydd \ Ydk)
    reduced = Matrix(y_red.data)
    n_bad = count(
        i -> !isapprox(reduced[i], expected[i]; rtol = 1e-4, atol = 1e-4),
        CartesianIndices(reduced),
    )
    @test n_bad == 0
    return
end

@testset "Ybus with reversed-orientation grouped chains matches the unreduced network" begin
    sys = build_reversed_asymmetric_degree_two_chains()
    y_full = Ybus(sys)
    y_red = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = get_network_reduction_data(y_red)

    @test Set(PNM.get_bus_axis(y_red)) == Set([1, 2, 3, 4])

    # The group's arc frame is the reverse of one member's, so the composite-arc arithmetic
    # transposes that member's two-port. These two guards keep the fixture able to detect a
    # wrong transpose: one member must be keyed the other way, and each member's two-port must
    # be asymmetric enough that swapping its 2x2 changes the result.
    group = PNM.get_parallel_branch_map(nrd)[(1, 3)]
    @test length(group) == 2
    @test Set(PNM.get_arc_tuple(m, nrd) for m in group) == Set([(1, 3), (3, 1)])
    Y11, _, _, Y22 = PNM.ybus_branch_entries(group, nrd)
    @test abs(Y11 - Y22) > 0.1

    # Same Schur-complement oracle as the symmetric fixture.
    keep = [PNM.get_bus_lookup(y_full)[b] for b in PNM.get_bus_axis(y_red)]
    drop = setdiff(1:size(y_full.data, 1), keep)
    Ykk = Matrix(y_full.data[keep, keep])
    Ykd = Matrix(y_full.data[keep, drop])
    Ydk = Matrix(y_full.data[drop, keep])
    Ydd = Matrix(y_full.data[drop, drop])
    expected = Ykk - Ykd * (Ydd \ Ydk)
    # Entrywise rather than a whole-matrix `isapprox`, which spreads the tolerance over the
    # Frobenius norm and at rtol = 1e-4 would admit ~1e-2 concentrated in a single entry — the
    # same order as the transpose asymmetry above. `rtol` is the ComplexF32 storage allowance.
    reduced = Matrix(y_red.data)
    for i in axes(reduced, 1), j in axes(reduced, 2)
        @test isapprox(reduced[i, j], expected[i, j]; rtol = 1e-4, atol = 1e-4)
    end
end

@testset "adjacency carries composite arcs created by a reduction" begin
    sys = build_composite_arc_adjacency_system()
    y = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    bus_lookup = PNM.get_bus_lookup(y)
    bus_ax = PNM.get_bus_axis(y)
    A = AdjacencyMatrix(y)

    # Guard the precondition: the fixture must actually produce a composite arc.
    @test (1, 3) in keys(PNM.get_parallel_branch_map(PNM.get_network_reduction_data(y)))
    @test Set(bus_ax) == Set([1, 3, 5])

    # Every surviving bus's adjacency degree must match its Ybus off-diagonal degree.
    for b in bus_ax
        col = bus_lookup[b]
        ybus_deg = count(r -> r != col, findall(!iszero, Vector(y.data[:, col])))
        adj_deg = length(SparseArrays.nzrange(A.data, A.lookup[1][b]))
        @test adj_deg == ybus_deg
    end
end

@testset "arc subnetwork axis carries composite arcs" begin
    sys = build_composite_arc_adjacency_system()
    y = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = PNM.get_network_reduction_data(y)
    @test (1, 3) in keys(PNM.get_parallel_branch_map(nrd))

    # Every arc in the reduction's arc axis must appear in at least one subnetwork's arc list.
    all_subnetwork_arcs =
        reduce(union!, values(y.arc_subnetwork_axis); init = Set{Tuple{Int, Int}}())
    for arc in PNM.get_arc_axis(nrd)
        @test arc in all_subnetwork_arcs
    end
end

@testset "arc subnetwork axis restricts composite arcs to their own island" begin
    sys = build_multi_island_composite_arc_system()
    y = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = PNM.get_network_reduction_data(y)
    @test (1, 3) in keys(PNM.get_parallel_branch_map(nrd))

    # Two independent reference buses must produce two distinct subnetwork keys; otherwise the
    # fixture collapsed to one island and the test below would be vacuous.
    @test length(y.arc_subnetwork_axis) == 2

    reducing_island_arcs = y.arc_subnetwork_axis[1]
    other_island_arcs = y.arc_subnetwork_axis[200]
    @test (1, 3) in reducing_island_arcs
    @test (1, 3) ∉ other_island_arcs
end

# Every physical branch a composite arc resolves to, following the nesting. `keys` of the
# production reverse-map builder is the same recursion the reduction itself uses.
function _composite_leaf_branches(entry)
    reverse_map = Dict{PSY.ACTransmission, Tuple{Int, Int}}()
    PNM._register_composite_members!(reverse_map, (0, 0), entry)
    return Set(keys(reverse_map))
end

@testset "DegreeTwoReduction folds both twins of an anti-parallel chain segment" begin
    sys = build_antiparallel_chain_segment_system()
    y_full = Ybus(sys)
    y_red = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = PNM.get_network_reduction_data(y_red)

    @test Set(PNM.get_bus_axis(y_red)) == Set([1, 2, 3, 4])

    # No arc key may survive referencing an eliminated bus. The anti-parallel twin keyed `(3, 10)`
    # is the one that does when a chain segment resolves to a single entry on its bus pair.
    surviving = Set(PNM.get_bus_axis(y_red))
    for map in (
        PNM.get_direct_branch_map(nrd),
        PNM.get_parallel_branch_map(nrd),
        PNM.get_series_branch_map(nrd),
    )
        for arc in keys(map)
            @test arc[1] in surviving
            @test arc[2] in surviving
        end
    end
    for arc in PNM.get_arc_axis(nrd)
        @test arc[1] in surviving
        @test arc[2] in surviving
    end

    # All three chain branches are folded into the composite arc: the single `1-10` segment and
    # both twins of the `10-3` segment.
    chain = PNM.get_series_branch_map(nrd)[(1, 3)]
    @test _composite_leaf_branches(chain) ==
          Set(PSY.get_component(Line, sys, n) for n in ("L_1_10", "L_10_3", "L_3_10"))

    # Consumers that build off the arc axis must be able to resolve every arc's endpoints.
    @test size(IncidenceMatrix(y_red).data, 1) == length(PNM.get_arc_axis(nrd))

    _test_kron_oracle(y_full, y_red)
end

@testset "reduction validation rejects an arc key on an eliminated bus" begin
    sys = build_antiparallel_chain_segment_system()
    nr = get_network_reduction_data(AdjacencyMatrix(sys))

    # The full bus set is consistent with every arc key, so the validation is silent.
    @test isnothing(PNM._validate_surviving_arc_keys(nr, [1, 2, 3, 4, 10]))

    # Dropping bus 10 without retiring the arcs on it is the corrupt state a reduction reaches
    # when it eliminates a bus and leaves one of its arc keys live. Consumers that resolve arc
    # endpoints — `IncidenceMatrix` first among them — fail with a bare `KeyError` several
    # reductions downstream, so the reduction that produced it must raise instead.
    err = try
        PNM._validate_surviving_arc_keys(nr, [1, 2, 3, 4])
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("10", err.msg)
end

@testset "GenericArcImpedance in series (degree-two) reduction" begin
    sys = PSB.build_system(PSITestSystems, "c_sys5")
    template = first(get_components(ACBus, sys))
    grid_bus = first(
        b for b in get_components(ACBus, sys) if
        get_bustype(b) != PSY.ACBusTypes.REF && get_bustype(b) != PSY.ACBusTypes.ISOLATED
    )
    grid_bus_num = get_number(grid_bus)
    function _mk_bus(num, name)
        b = deepcopy(template)
        b.internal = IS.InfrastructureSystemsInternal()
        set_number!(b, num)
        set_name!(b, name)
        set_bustype!(b, PSY.ACBusTypes.PQ)
        return b
    end
    junction = _mk_bus(901, "GAI_JUNCTION")
    stub = _mk_bus(902, "GAI_STUB")
    foreach(b -> add_component!(sys, b), (junction, stub))

    # grid_bus -- junction (Line)
    arc1 = Arc(grid_bus, junction)
    add_component!(sys, arc1)
    add_component!(
        sys,
        Line(
            "GAI_grid_to_junction",
            true,
            0.0,
            0.0,
            arc1,
            0.01,
            0.10,
            (from = 0.0, to = 0.0),
            100.0,
            (-1.5, 1.5),
        ),
    )

    # junction -- stub (GenericArcImpedance), forming the second segment of the chain.
    arc2 = Arc(junction, stub)
    add_component!(sys, arc2)
    add_component!(
        sys,
        PSY.GenericArcImpedance(; input_basis = u"CU",
            name = "GAI_junction_to_stub",
            available = true,
            active_power_flow = 0.0,
            reactive_power_flow = 0.0,
            operational_flow_limit = (
                from_to = (min = -100.0, max = 100.0),
                to_from = (min = -100.0, max = 100.0),
            ),
            arc = arc2,
            r = 0.02,
            x = 0.08,
        ),
    )

    ybus_full = Ybus(sys)
    ybus = Ybus(sys; network_reductions = NetworkReduction[DegreeTwoReduction()])
    nrd = PNM.get_network_reduction_data(ybus)

    @test 901 ∉ PNM.get_bus_axis(ybus)
    @test 902 ∈ PNM.get_bus_axis(ybus)
    @test PSY.GenericArcImpedance in PNM.get_ac_transmission_types(nrd)

    @test isapprox(
        ybus[grid_bus_num, 902]^-1,
        ybus_full[grid_bus_num, 901]^-1 + ybus_full[901, 902]^-1;
        rtol = sqrt(eps(real(YBUS_ELTYPE))),
    )
end

@testset "ZIR: aggregate with a transformer is a transformer arc" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    transformer = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    line = first(PSY.get_components(PSY.Line, sys))

    chain = PNM.BranchesSeries(PNM.get_arc_tuple(line))
    PNM.add_branch!(chain, line, :FromTo)
    PNM.add_branch!(chain, transformer, :FromTo)
    @test PNM._is_transformer(chain)
    @test !PNM._is_zero_impedance_arc(
        chain,
        PNM.ZERO_IMPEDANCE_BRANCH_YBUS_SUSCEPTANCE_THRESHOLD,
        PNM.ZERO_IMPEDANCE_X_EPSILON,
        0.0,
    )

    # Without a transformer the chain has no `(r, x)` of its own, so eligibility is rejected
    # loudly rather than answered off a member.
    plain_chain = PNM.BranchesSeries(PNM.get_arc_tuple(line))
    PNM.add_branch!(plain_chain, line, :FromTo)
    @test !PNM._is_transformer(plain_chain)
    @test_throws ErrorException PNM._is_zero_impedance_arc(
        plain_chain,
        PNM.ZERO_IMPEDANCE_BRANCH_YBUS_SUSCEPTANCE_THRESHOLD,
        PNM.ZERO_IMPEDANCE_X_EPSILON,
        0.0,
    )
end

function _test_arc_subnetwork_axis_partitions(ybus::Ybus)
    @test Set(keys(ybus.arc_subnetwork_axis)) == Set(keys(ybus.subnetwork_axes))
    @test sort(reduce(vcat, values(ybus.arc_subnetwork_axis))) ==
          sort(PNM.get_arc_axis(ybus))
    for (k, arcs) in ybus.arc_subnetwork_axis
        island = Set(ybus.subnetwork_axes[k][1])
        @test all(arc -> arc[1] in island && arc[2] in island, arcs)
    end
    return
end

@testset "arc_subnetwork_axis carries surviving bus labels after a merge" begin
    # Lines 2-3, 3-4 and 2-4 merge buses 2, 3 and 4 into one bus.
    zeroed = ("Line3", "Line6", "Line4")

    ybus = Ybus(_zero_c_sys14_lines(zeroed))
    @test 2 ∈ PNM.get_bus_axis(ybus)
    arcs = reduce(vcat, values(ybus.arc_subnetwork_axis))
    @test (2, 7) ∈ arcs
    @test (4, 7) ∉ arcs
    _test_arc_subnetwork_axis_partitions(ybus)

    # A pin on a merged bus does not move the labels off the surviving bus.
    ybus =
        Ybus(
            _zero_c_sys14_lines(zeroed);
            irreducible_components = bus_number_selector(Set([4])),
        )
    @test 4 ∉ PNM.get_bus_axis(ybus)
    arcs = reduce(vcat, values(ybus.arc_subnetwork_axis))
    @test (2, 5) ∈ arcs
    @test (4, 5) ∉ arcs
    _test_arc_subnetwork_axis_partitions(ybus)

    _test_arc_subnetwork_axis_partitions(
        Ybus(
            _zero_c_sys14_lines(zeroed);
            network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
        ),
    )

    # Line 1-2 merges bus 2 into the reference bus 1, even with bus 2 pinned, so the
    # island keeps its key and bus 2's arcs move to bus 1.
    @test only(keys(Ybus(_zero_c_sys14_lines(())).subnetwork_axes)) == 1
    ybus = Ybus(
        _zero_c_sys14_lines(("Line1",));
        irreducible_components = bus_number_selector(Set([2])),
    )
    @test 2 ∉ PNM.get_bus_axis(ybus)
    @test only(keys(ybus.subnetwork_axes)) == 1
    arcs = reduce(vcat, values(ybus.arc_subnetwork_axis))
    @test (1, 5) ∈ arcs
    @test (2, 5) ∉ arcs
    _test_arc_subnetwork_axis_partitions(ybus)
end

@testset "arc_subnetwork_axis partitions the arc axis under every reduction" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    for reductions in (
        NetworkReduction[RadialReduction()],
        NetworkReduction[DegreeTwoReduction()],
        NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )
        _test_arc_subnetwork_axis_partitions(Ybus(sys; network_reductions = reductions))
    end

    _test_arc_subnetwork_axis_partitions(
        Ybus(
            build_multi_island_composite_arc_system();
            network_reductions = NetworkReduction[DegreeTwoReduction()],
        ),
    )

    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    _test_arc_subnetwork_axis_partitions(
        Ybus(
            sys;
            network_reductions = NetworkReduction[WardReduction([101, 114, 110, 111, 109])],
        ),
    )
end

@testset "reduction validation rejects a stale arc subnetwork axis" begin
    ybus = Ybus(_zero_c_sys14_lines(("Line3", "Line6", "Line4")))
    subnetwork_axes = ybus.subnetwork_axes
    arc_ax = PNM.get_arc_axis(ybus)
    k = only(keys(subnetwork_axes))
    good = ybus.arc_subnetwork_axis[k]

    @test isnothing(
        PNM._validate_arc_subnetwork_axis(
            subnetwork_axes,
            ybus.arc_subnetwork_axis,
            arc_ax,
        ),
    )

    # A pre-merge arc that is not on the reduced arc axis.
    @test_throws r"not on the reduced arc axis or has an endpoint outside" PNM._validate_arc_subnetwork_axis(
        subnetwork_axes, Dict(k => vcat(good, [(4, 7)])), arc_ax,
    )
    # An arc of the arc axis in no island.
    @test_throws r"Each arc must belong to exactly" PNM._validate_arc_subnetwork_axis(
        subnetwork_axes, Dict(k => good[2:end]), arc_ax,
    )
    # The same arc twice.
    @test_throws r"Each arc must belong to exactly" PNM._validate_arc_subnetwork_axis(
        subnetwork_axes, Dict(k => vcat(good, good[1:1])), arc_ax,
    )
    # A key that is not a bus subnetwork key.
    @test !haskey(subnetwork_axes, k + 1000)
    @test_throws r"not a bus subnetwork key" PNM._validate_arc_subnetwork_axis(
        subnetwork_axes, Dict(k + 1000 => good), arc_ax,
    )

    # An arc on the arc axis, listed under an island that does not hold its endpoints.
    y2 = Ybus(
        build_multi_island_composite_arc_system();
        network_reductions = NetworkReduction[DegreeTwoReduction()],
    )
    axes2 = y2.subnetwork_axes
    arc_ax2 = PNM.get_arc_axis(y2)
    @test isnothing(
        PNM._validate_arc_subnetwork_axis(axes2, y2.arc_subnetwork_axis, arc_ax2),
    )
    moved = Dict(kk => copy(v) for (kk, v) in y2.arc_subnetwork_axis)
    arc = pop!(moved[200])
    push!(moved[1], arc)
    @test arc in arc_ax2
    @test_throws r"not on the reduced arc axis or has an endpoint outside" PNM._validate_arc_subnetwork_axis(
        axes2, moved, arc_ax2,
    )
end
