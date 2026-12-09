import Logging

function _sys_with_open_switch(; x = 0.05, r = 0.01, name = "tie_switch")
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys5"))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    arc = PSY.Arc(buses[1], buses[3])
    PSY.add_component!(sys, arc)
    switch = PSY.DiscreteControlledACBranch(nothing)
    switch.name = name
    switch.arc = arc
    switch.x = x
    switch.r = r
    switch.available = true
    PSY.set_branch_status!(switch, PSY.DiscreteControlledBranchStatus.OPEN)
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
    PSY.set_branch_status!(switch, PSY.DiscreteControlledBranchStatus.OPEN)
    PSY.add_component!(sys, switch)
    return sys, switch
end

function _has_arc(ybus, arc)
    nrd = PNM.get_network_reduction_data(ybus)
    return haskey(PNM.get_direct_branch_map(nrd), arc) ||
           haskey(PNM.get_parallel_branch_map(nrd), arc)
end

_exempt_buses(ybus) =
    PNM.get_reduction_exempt_buses(PNM.get_reductions(PNM.get_network_reduction_data(ybus)))

_branch_selector(branch) = make_selector(typeof(branch), PSY.get_name(branch))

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
    PSY.set_branch_status!(switch_closed, PSY.DiscreteControlledBranchStatus.CLOSED)
    @test PNM.Ybus(sys_closed).data ≈ ybus.data
end

# The row sum of bus `bus` in `ybus`, summed in Float64.
_row_sum(ybus, bus) =
    sum(ComplexF64, ybus.data[PNM.get_bus_lookup(ybus)[bus], :]; init = zero(ComplexF64))

# The row-sum error at `bus` of `ybus` against its true shunt, and the bound the documented
# single narrowing of the diagonal allows there.
function _row_sum_error_and_bound(ybus, open_ybus, bus)
    i = PNM.get_bus_lookup(ybus)[bus]
    err = abs(_row_sum(ybus, bus) - _row_sum(open_ybus, bus))
    return err, eps(Float32(abs(ybus.data[i, i]))) / 2
end

@testset "zero-impedance closed switch keeps the AC row sum" begin
    # r = x = 0 stamps the substitute admittance 1/min_x_eps = 1e6 pu, where a ComplexF32
    # diagonal holds only multiples of eps(Float32(1e6)) = 0.0625 pu.
    sys, switch, (bus1, bus3) =
        _sys_with_open_switch(; x = 0.0, r = 0.0, name = "zero_tie_switch")
    @test PNM.ZERO_IMPEDANCE_X_EPSILON == 1e-6
    bound = eps(Float32(1e6)) / 2
    ybus =
        @test_logs (:warn, r"1 zero-impedance arc\(s\) stay arcs.*\(1, 3\).* 0\.03125 pu") match_mode =
            :any PNM.Ybus(
            sys;
            closed_switches = [switch],
        )
    @test _has_arc(ybus, (bus1, bus3))
    # Without the switch, a bus row sums to its true shunt.
    open_ybus = PNM.Ybus(sys)
    for bus in (bus1, bus3)
        err, diagonal_bound = _row_sum_error_and_bound(ybus, open_ybus, bus)
        @test diagonal_bound == bound
        @test err <= diagonal_bound
    end
    # The DC susceptance is exact.
    nr = PNM.get_network_reduction_data(ybus)
    @test get_dc_arc_susceptance(switch, nr) == 1e6
end

@testset "the narrowed diagonal of a switch bus is inserted when its slot is absent" begin
    # Bus 1 has no stored diagonal: its ComplexF32 sum 1e6 + 0.03 - 1e6 cancels to zero.
    ybus = PNM.SparseArrays.sparse(
        [2, 1, 2],
        [1, 2, 2],
        PNM.YBUS_ELTYPE[-1.0im, -1.0im, 1.0im],
        2,
        2,
    )
    PNM._narrow_diagonal_once!(
        ybus,
        Dict(1 => 1, 2 => 2),
        [(1, 2)],
        Dict{Int, Int}(),
        [1, 2],
        PNM.YBUS_ELTYPE[1e6im, 0.03im],
        PNM.YBUS_ELTYPE[-1.0im, 0.0im],
        PNM.YBUS_ELTYPE[-1.0im, 0.0im],
        PNM.YBUS_ELTYPE[1.0im, 0.0im],
        PNM.YBUS_ELTYPE[-1e6im],
        [1, 1],
        [2, 2],
        [1],
    )
    @test ybus[1, 1] == PNM.YBUS_ELTYPE(0.03im)
    @test ybus[2, 2] == PNM.YBUS_ELTYPE(1.0im)
end

@testset "zero-impedance closed switch restores a diagonal that cancelled in ComplexF32" begin
    sys, switch, (bus1, _) =
        _sys_with_open_switch(; x = 0.0, r = 0.0, name = "zero_tie_switch")
    ybus = PNM.Ybus(sys; closed_switches = [switch])
    i = PNM.get_bus_lookup(ybus)[bus1]
    open_diagonal = ComplexF64(PNM.Ybus(sys).data[i, i])
    # A shunt equal to minus the narrowed diagonal cancels the ComplexF32 assembly sum
    # exactly, so `dropzeros!` removes the slot while the Float64 sum stays nonzero.
    shunt = -ComplexF64(ybus.data[i, i])
    PSY.add_component!(
        sys,
        PSY.FixedAdmittance(;
            name = "cancelling_shunt",
            available = true,
            bus = PSY.get_bus(sys, bus1),
            Y = shunt,
        ),
    )
    ybus = PNM.Ybus(sys; closed_switches = [switch])
    expected = open_diagonal + shunt + 1 / complex(0.0, 1e-6)
    @test abs(expected) > 1e-3
    @test abs(ybus.data[i, i] - expected) <= 4 * eps(Float32(abs(open_diagonal)))
end

@testset "two zero-impedance closed switches at one bus keep the AC row sums" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    switches = PSY.DiscreteControlledACBranch[]
    # Bus 3 is the hub: neither 1-3 nor 3-5 has a branch in c_sys14.
    for (name, i, j) in (("zero_tie_13", 1, 3), ("zero_tie_35", 3, 5))
        arc = PSY.Arc(buses[i], buses[j])
        PSY.add_component!(sys, arc)
        switch = PSY.DiscreteControlledACBranch(nothing)
        switch.name = name
        switch.arc = arc
        switch.x = 0.0
        switch.r = 0.0
        switch.available = true
        PSY.set_branch_status!(switch, PSY.DiscreteControlledBranchStatus.OPEN)
        PSY.add_component!(sys, switch)
        push!(switches, switch)
    end
    ybus =
        @test_logs (:warn, r"2 zero-impedance arc\(s\) stay arcs: \(1, 3\), \(3, 5\)") match_mode =
            :any PNM.Ybus(sys; closed_switches = switches)
    open_ybus = PNM.Ybus(sys)
    hub = PNM.get_bus_lookup(ybus)[PSY.get_number(buses[3])]
    # Both switches stamp 1e6 pu on the hub bus, where a Float32 step is 0.125 pu.
    @test abs(ybus.data[hub, hub]) > 2e6
    for bus in PSY.get_number.(buses[[1, 3, 5]])
        err, bound = _row_sum_error_and_bound(ybus, open_ybus, bus)
        @test err <= bound
    end
end

@testset "a parallel pair of zero-impedance closed switches warns once, for their one arc" begin
    sys, first_switch, (bus1, bus3) =
        _sys_with_open_switch(; x = 0.0, r = 0.0, name = "pair_switch_a")
    second_switch = PSY.DiscreteControlledACBranch(nothing)
    second_switch.name = "pair_switch_b"
    second_switch.arc = PSY.get_arc(first_switch)
    second_switch.x = 0.0
    second_switch.r = 0.0
    second_switch.available = true
    PSY.set_branch_status!(second_switch, PSY.DiscreteControlledBranchStatus.OPEN)
    PSY.add_component!(sys, second_switch)
    logs, ybus = Test.collect_test_logs() do
        PNM.Ybus(sys; closed_switches = [first_switch, second_switch])
    end
    nr = PNM.get_network_reduction_data(ybus)
    @test haskey(PNM.get_parallel_branch_map(nr), (bus1, bus3))
    warnings = [
        l.message for
        l in logs if l.level == Logging.Warn && occursin("stay arcs", l.message)
    ]
    @test length(warnings) == 1
    @test occursin("1 zero-impedance arc(s) stay arcs", only(warnings))
end

@testset "a Ybus without kept zero-impedance arcs is the plain ComplexF32 assembly" begin
    reference = Dict{String, Dict{Tuple{Int, Int}, ComplexF32}}()
    for line in readlines(joinpath(TEST_DATA_DIR, "ybus_plain_assembly_reference.txt"))
        startswith(line, "#") && continue
        name, i, j, re, im = split(line)
        entry = complex(
            reinterpret(Float32, parse(UInt32, re; base = 16)),
            reinterpret(Float32, parse(UInt32, im; base = 16)),
        )
        get!(Dict{Tuple{Int, Int}, ComplexF32}, reference, name)[(
            parse(Int, i),
            parse(Int, j),
        )] = entry
    end
    @test length(reference) == 3
    for (name, expected) in reference
        data = PNM.Ybus(PSB.build_system(PSB.PSITestSystems, name)).data
        rows, cols, vals = PNM.SparseArrays.findnz(data)
        @test Set(zip(rows, cols)) == Set(keys(expected))
        @test length(vals) == length(expected)
        @test all(
            isequal(v, expected[(i, j)]) for
            (i, j, v) in zip(rows, cols, vals) if haskey(expected, (i, j))
        )
    end
end

@testset "closed_switches never adds an unavailable switch" begin
    sys, switch, arc = _sys_with_open_switch()
    PSY.set_available!(switch, false)
    @test !_has_arc(PNM.Ybus(sys; closed_switches = [switch]), arc)
end

@testset "Zero-impedance switch kept for its schedule survives and warns about the Ybus" begin
    # r = 0 with |y| above the threshold qualifies for zero-impedance merging without the
    # r = x = 0 substitution warning that assembly would emit.
    sys, switch, arc = _sys_with_open_switch(; x = 1e-6, r = 0.0)
    pins = Set(collect(arc))
    for kwargs in (
        (closed_switches = [switch],),
        (closed_switches = [switch], irreducible_components = _branch_selector(switch)),
    )
        ybus =
            @test_logs (:warn, r"stay arcs.*\(1, 3\).* 0\.03125 pu") min_level =
                Logging.Warn PNM.Ybus(sys; kwargs...)
        @test _has_arc(ybus, arc)
        @test _exempt_buses(ybus) == pins
    end

    # Each build warns once.
    logs, _ = Test.collect_test_logs() do
        PNM.Ybus(sys; closed_switches = [switch])
        PNM.Ybus(sys; closed_switches = [switch])
    end
    @test count(l -> occursin("stay arcs", l.message), logs) == 2

    # Without closed_switches, pinning the switch's buses does not block the merge; including
    # the switch in irreducible_components keeps its arc and warns the same way.
    PSY.set_branch_status!(switch, PSY.DiscreteControlledBranchStatus.CLOSED)
    pinned = @test_logs min_level = Logging.Info PNM.Ybus(
        sys;
        irreducible_components = bus_number_selector(pins),
    )
    @test !_has_arc(pinned, arc)
    included =
        @test_logs (:warn, r"stay arcs.*\(1, 3\).* 0\.03125 pu") min_level = Logging.Warn PNM.Ybus(
            sys;
            irreducible_components = _branch_selector(switch),
        )
    @test _has_arc(included, arc)
end

# A zero-impedance line from bus `from_no` to bus `to_no`, on the existing arc between them in
# that orientation when there is one.
function _add_zero_impedance_line!(sys, name, from_no, to_no)
    from_bus = only(PSY.get_components(b -> PSY.get_number(b) == from_no, PSY.ACBus, sys))
    to_bus = only(PSY.get_components(b -> PSY.get_number(b) == to_no, PSY.ACBus, sys))
    existing = [
        arc for arc in PSY.get_components(PSY.Arc, sys) if
        PSY.get_from(arc) === from_bus && PSY.get_to(arc) === to_bus
    ]
    if isempty(existing)
        arc = PSY.Arc(; from = from_bus, to = to_bus)
        PSY.add_component!(sys, arc)
    else
        arc = only(existing)
    end
    line = PSY.Line(; input_basis = u"CU",
        name = name,
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = arc,
        r = 0.0,
        x = 1e-6,
        b = (from = 0.0, to = 0.0),
        rating = 10.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    PSY.add_component!(sys, line)
    return line
end

@testset "A closed switch keeps its arc and the merge picks the bus it keeps by type" begin
    sys, switch, (a, b) = _sys_with_open_switch()
    # A jumper between the switch's buses, in the reverse orientation so it is its own arc.
    _add_zero_impedance_line!(sys, "reverse_jumper", b, a)
    ybus = @test_logs (
        :debug,
        r"\(3, 1\) is not merged: merging it would join the ends of kept arc \(1, 3\)",
    ) (:warn, r"1 zero-impedance arc\(s\) stay arcs: \(3, 1\)\.") match_mode = :any min_level =
        Logging.Debug PNM.Ybus(sys; closed_switches = [switch])
    @test _has_arc(ybus, (b, a))
    @test _has_arc(ybus, (a, b))

    # With a zero-impedance switch, both arcs stay and the build warns once, naming both.
    sys, switch, (a, b) =
        _sys_with_open_switch(; x = 0.0, r = 0.0, name = "zero_switch_with_jumper")
    _add_zero_impedance_line!(sys, "reverse_jumper", b, a)
    logs, ybus = Test.collect_test_logs(; min_level = Logging.Info) do
        PNM.Ybus(sys; closed_switches = [switch])
    end
    @test count(l -> occursin("stay arcs", l.message), logs) == 1
    @test any(
        l -> occursin("2 zero-impedance arc(s) stay arcs: (1, 3), (3, 1).", l.message),
        logs,
    )
    @test !any(l -> occursin("is not merged", l.message), logs)
    @test _has_arc(ybus, (b, a))
    @test _has_arc(ybus, (a, b))

    # A switch bus merges into a stronger bus type (bus 4 is REF), and the switch's arc moves
    # with it.
    sys, switch, (a, b) = _sys_with_open_switch()
    @test PSY.get_bustype(
        only(PSY.get_components(x -> PSY.get_number(x) == 4, PSY.ACBus, sys)),
    ) == PSY.ACBusTypes.REF
    _add_zero_impedance_line!(sys, "ref_jumper", 4, a)
    nrd = PNM.get_network_reduction_data(PNM.Ybus(sys; closed_switches = [switch]))
    @test PNM.get_zero_impedance_merge_map(nrd) == Dict(a => 4)
    @test PNM.get_arc_tuple(switch, nrd) == (4, b)
end

# c_sys14 with a zero-impedance switch "zero_tie_13" from bus 1 to bus 3, open by its status,
# and a zero-impedance jumper beside Line3 (2 -> 3). Buses 2 and 3 are both PV, so the jumper
# merges bus 3 into bus 2 (the from-bus), and the switch's arc becomes (1, 2).
function _sys14_with_switch_and_jumper()
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    arc = PSY.Arc(buses[1], buses[3])
    PSY.add_component!(sys, arc)
    switch = _add_test_switch!(sys, "zero_tie_13", arc; r = 0.0, x = 0.0)
    _add_zero_impedance_line!(sys, "jumper_23", 2, 3)
    return sys, switch
end

@testset "A zero-impedance closed switch keeps its arc while a jumper merges one of its buses" begin
    sys, switch = _sys14_with_switch_and_jumper()
    logs, ybus = Test.collect_test_logs() do
        PNM.Ybus(sys; closed_switches = [switch])
    end
    @test count(l -> l.level == Logging.Warn && occursin("stay arcs", l.message), logs) == 1
    nrd = PNM.get_network_reduction_data(ybus)
    @test any(
        l -> occursin("stay arcs: (1, 3) ((1, 2) after the merge).", l.message),
        logs,
    )
    @test PNM.get_zero_impedance_merge_map(nrd) == Dict(3 => 2)
    @test PNM.get_arc_tuple(switch, nrd) == (1, 2)
    @test (1, 2) in PNM.get_arc_axis(nrd)
    @test get_dc_arc_susceptance(switch, nrd) == 1e6

    # The same merge without the switch: closing it adds its series admittance
    # y = 1/(1e-6 im) between buses 1 and 2 and changes no other entry.
    open_ybus = PNM.Ybus(sys)
    @test PNM.get_bus_axis(open_ybus) == PNM.get_bus_axis(ybus)
    lookup = PNM.get_bus_lookup(ybus)
    i, j = lookup[1], lookup[2]
    y = 1 / complex(0.0, 1e-6)
    expected = zeros(ComplexF64, size(ybus.data))
    expected[i, i] = expected[j, j] = y
    expected[i, j] = expected[j, i] = -y
    difference = ComplexF64.(ybus.data) - ComplexF64.(open_ybus.data)
    # Each Float32 entry is within half a Float32 step of its exact value.
    half_step(m, k, l) = eps(Float32(abs(m[k, l]))) / 2
    for (k, l) in ((i, i), (j, j), (i, j), (j, i))
        @test abs(difference[k, l] - expected[k, l]) <=
              half_step(ybus.data, k, l) + half_step(open_ybus.data, k, l)
        difference[k, l] = expected[k, l]
    end
    @test difference == expected

    # The diagonal of the merged bus is summed in Float64 and narrowed once.
    for bus in (1, 2)
        err, bound = _row_sum_error_and_bound(ybus, open_ybus, bus)
        @test bound == eps(Float32(1e6)) / 2
        @test err <= bound
    end
end

@testset "Ward reduction accepts a closed switch bus merged into a study bus" begin
    sys, switch =
        _c_sys14_with_switch_on_merged_bus(PSY.DiscreteControlledBranchStatus.OPEN)
    # Bus 14 is outside the study area but merges into bus 13 inside it.
    study = [1, 2, 3, 4, 5, 6, 11, 12, 13]
    ybus = PNM.Ybus(
        sys;
        closed_switches = [switch],
        network_reductions = NetworkReduction[WardReduction(study)],
    )
    nrd = PNM.get_network_reduction_data(ybus)
    @test PNM.get_zero_impedance_merge_map(nrd) == Dict(14 => 13)
    @test sort(PNM.get_bus_axis(ybus)) == study
    # The merge puts the switch beside Line14 (12 -> 13).
    @test any(br -> br === switch, PNM.get_parallel_branch_map(nrd)[(12, 13)])

    # Bus 12 is a bus of the switch, so a study area without it is rejected, naming the
    # switch.
    result = @test_throws IS.DataFormatError PNM.Ybus(
        sys;
        closed_switches = [switch],
        network_reductions = NetworkReduction[WardReduction(setdiff(study, [12]))],
    )
    @test occursin("12 (closed switch switch_1412)", sprint(showerror, result.value))

    # Listing the merged-away bus 14 instead of bus 13 is rejected at bus 13.
    result = @test_throws IS.DataFormatError PNM.Ybus(
        sys;
        closed_switches = [switch],
        network_reductions = NetworkReduction[WardReduction([setdiff(study, [13]); 14])],
    )
    @test occursin("13 (closed switch switch_1412)", sprint(showerror, result.value))

    # The Ward check names the closed switch missing from the system it is given.
    other_sys, _ =
        _c_sys14_with_switch_on_merged_bus(PSY.DiscreteControlledBranchStatus.OPEN)
    PSY.remove_component!(
        other_sys,
        PSY.get_component(PSY.ACTransmission, other_sys, "switch_1412"),
    )
    ybus = PNM.Ybus(sys; closed_switches = [switch])
    result = @test_throws IS.ConflictingInputsError PNM.get_reduction(
        ybus,
        other_sys,
        WardReduction(setdiff(study, [12])),
    )
    @test occursin(
        "Closed switch switch_1412 of the Ybus is not a component of the system",
        sprint(showerror, result.value),
    )
end

@testset "closed_switches rejects a switch that is not in the system" begin
    sys, _, _ = _sys_with_open_switch()
    _, foreign_switch, _ = _sys_with_open_switch()
    @test_throws IS.ConflictingInputsError PNM.Ybus(sys; closed_switches = [foreign_switch])
end

@testset "ReductionContainer records closed switches, keeps their arcs and folds their buses into the exempt set" begin
    sys, switch, arc = _sys_with_open_switch()
    pins = Set(collect(arc))
    other = first(
        PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys) if
        !(PSY.get_number(b) in pins)
    )
    ybus = PNM.Ybus(
        sys;
        closed_switches = [switch],
        irreducible_components = bus_number_selector([other]),
    )
    rc = PNM.get_reductions(PNM.get_network_reduction_data(ybus))
    @test PNM.get_closed_switches(rc) == Set(["tie_switch"])
    @test PNM.get_reduction_exempt_buses(rc) == union(pins, Set([other]))
    @test PNM.get_user_kept_arcs(rc) == Set([arc])
    @test PNM.get_user_kept_branches(rc) == Set([IS.get_id(switch)])

    @test rc != PNM.ReductionContainer(; exempt_buses = Set([other]))
    empty!(rc)
    @test isempty(PNM.get_closed_switches(rc))
    @test isempty(PNM.get_reduction_exempt_buses(rc))
    @test rc == PNM.ReductionContainer()

    PSY.set_available!(switch, false)
    rc_unavailable = PNM.get_reductions(
        PNM.get_network_reduction_data(
            PNM.Ybus(
                sys;
                closed_switches = [switch],
                irreducible_components = _branch_selector(switch),
            ),
        ),
    )
    @test isempty(PNM.get_closed_switches(rc_unavailable))
    @test isempty(PNM.get_reduction_exempt_buses(rc_unavailable))
    @test isempty(PNM.get_user_kept_arcs(rc_unavailable))
    @test isempty(PNM.get_user_kept_branches(rc_unavailable))
end

@testset "Reductions keep the buses of branches selected as irreducible" begin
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
            irreducible_components = _branch_selector(branch),
        )
        @test issubset(ends, PNM.get_bus_axis(ybus))
        @test _exempt_buses(ybus) == ends
    end
end

@testset "Ward reduction rejects a study area that drops a branch selected as irreducible" begin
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
    result = @test_throws IS.DataFormatError PNM.Ybus(
        sys;
        network_reductions = reductions,
        irreducible_components = _branch_selector(crossing),
    )
    @test occursin("$(outside) (irreducible_components)", sprint(showerror, result.value))

    inside = first(br for br in branches if all(in(study), _arc_bus_numbers(br)))
    ybus = PNM.Ybus(
        sys;
        network_reductions = reductions,
        irreducible_components = _branch_selector(inside),
    )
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
    PSY.set_branch_status!(closed_switch, PSY.DiscreteControlledBranchStatus.CLOSED)
    @test _STUB_BUS ∉
          PNM.get_bus_axis(PNM.Ybus(closed_sys; network_reductions = reductions))

    sys, switch = _sys_with_open_stub_switch()
    ybus = PNM.Ybus(sys; closed_switches = [switch], network_reductions = reductions)
    buses = _exempt_buses(ybus)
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
            irreducible_components = _branch_selector(trf),
        )
        pins = _exempt_buses(ybus)
        @test 103 ∉ pins
        @test issubset((101, 102), pins)
        @test issubset(pins, PNM.get_bus_axis(ybus))
    end
end

_core(ybus, sys) = PNM.VirtualFactorCore(ybus; system_uuid = PSY.get_system_uuid(sys))

@testset "Ybus(sys, core) rebuilds the Ybus the core was built from" begin
    sys, switch = _sys14_with_switch_and_jumper()
    ybus = PNM.Ybus(
        sys;
        closed_switches = [switch],
        irreducible_components = make_selector(PSY.Line, "Line1"),
        network_reductions = NetworkReduction[RadialReduction()],
    )
    rebuilt = PNM.Ybus(sys, _core(ybus, sys))
    nrd = PNM.get_network_reduction_data(ybus)
    rebuilt_nrd = PNM.get_network_reduction_data(rebuilt)
    @test PNM.has_radial_reduction(rebuilt_nrd)
    @test PNM.get_reductions(rebuilt_nrd) == PNM.get_reductions(nrd)
    @test PNM.get_bus_reduction_map(rebuilt_nrd) == PNM.get_bus_reduction_map(nrd)
    @test rebuilt.data == ybus.data

    # VirtualMODF adds the buses of its outaged branch to the exempt buses after the merge.
    outaged = PSY.get_component(PSY.Line, sys, "jumper_23")
    PSY.add_supplemental_attribute!(
        sys,
        outaged,
        PSY.FixedForcedOutage(; outage_status = 1.0),
    )
    modf = VirtualMODF(sys)
    modf_nrd = PNM.get_network_reduction_data(modf)
    rebuilt_nrd = PNM.get_network_reduction_data(PNM.Ybus(sys, PNM.get_core(modf)))
    @test PNM.get_reductions(rebuilt_nrd) == PNM.get_reductions(modf_nrd)
    @test PNM.get_bus_reduction_map(rebuilt_nrd) == PNM.get_bus_reduction_map(modf_nrd)
end

@testset "Ybus(sys, core) rejects a core it cannot rebuild" begin
    sys, switch = _sys14_with_switch_and_jumper()
    ybus = PNM.Ybus(sys; closed_switches = [switch])

    path = joinpath(mktempdir(), "core.h5")
    to_hdf5(VirtualPTDF(ybus), path)
    restored = PNM.get_core(from_hdf5(VirtualPTDF, path))
    result = @test_throws IS.ConflictingInputsError PNM.Ybus(sys, restored)
    @test occursin("restored from a factor file", sprint(showerror, result.value))

    other = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    result = @test_throws IS.ConflictingInputsError PNM.Ybus(other, _core(ybus, sys))
    @test occursin("UUID", sprint(showerror, result.value))

    core = _core(ybus, sys)
    PSY.remove_component!(sys, switch)
    result = @test_throws IS.ConflictingInputsError PNM.Ybus(sys, core)
    @test occursin("Closed switch zero_tie_13", sprint(showerror, result.value))

    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    core = _core(PNM.Ybus(sys), sys)
    line = PSY.get_component(PSY.Line, sys, "Line1")
    PSY.set_r!(line, 0.0u"SU")
    PSY.set_x!(line, 0.0u"SU")
    result = @test_throws IS.ConflictingInputsError PNM.Ybus(sys, core)
    @test occursin("another bus set", sprint(showerror, result.value))
end
