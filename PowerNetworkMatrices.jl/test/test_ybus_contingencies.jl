@testset "compute_ybus_delta: N-1 branch outages match rebuilt Ybus" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    ybus = Ybus(sys)
    vptdf = VirtualPTDF(sys)

    for branch in get_components(ACTransmission, sys)
        mod_new = NetworkModification(vptdf, branch)
        result_new = apply_ybus_modification(ybus, mod_new)

        # Reference: disable branch and rebuild
        set_available!(branch, false)
        ybus_ref = Ybus(sys)
        set_available!(branch, true)

        @test isapprox(result_new, ybus_ref.data, atol = 1e-4)
    end
end

@testset "compute_ybus_delta: multiple branch outage (N-2)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    ybus = Ybus(sys)
    vptdf = VirtualPTDF(sys)

    line1 = get_component(Line, sys, "1")
    line2 = get_component(Line, sys, "2")

    outage = GeometricDistributionForcedOutage(;
        mean_time_to_recovery = 0.0,
        outage_transition_probability = 0.0,
    )
    add_supplemental_attribute!(sys, line1, outage)
    add_supplemental_attribute!(sys, line2, outage)

    mod = NetworkModification(vptdf, sys, outage)
    result = apply_ybus_modification(ybus, mod)

    # Reference: disable both and rebuild
    set_available!(line1, false)
    set_available!(line2, false)
    ybus_ref = Ybus(sys)

    @test isapprox(result, ybus_ref.data, atol = 1e-4)
end

@testset "compute_ybus_delta: N-3 contingency (3 branches)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    ybus = Ybus(sys)
    vptdf = VirtualPTDF(sys)

    line1 = get_component(Line, sys, "1")
    line2 = get_component(Line, sys, "2")
    line3 = get_component(Line, sys, "3")

    outage = GeometricDistributionForcedOutage(;
        mean_time_to_recovery = 0.0,
        outage_transition_probability = 0.0,
    )
    add_supplemental_attribute!(sys, line1, outage)
    add_supplemental_attribute!(sys, line2, outage)
    add_supplemental_attribute!(sys, line3, outage)

    mod = NetworkModification(vptdf, sys, outage)
    result = apply_ybus_modification(ybus, mod)

    # Reference: disable all three and rebuild
    set_available!(line1, false)
    set_available!(line2, false)
    set_available!(line3, false)
    ybus_ref = Ybus(sys)

    @test isapprox(result, ybus_ref.data, atol = 1e-4)
    @test length(mod.arc_modifications) >= 1
end

@testset "compute_ybus_delta: N-4 contingency (4 branches)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    ybus = Ybus(sys)
    vptdf = VirtualPTDF(sys)

    line1 = get_component(Line, sys, "1")
    line2 = get_component(Line, sys, "2")
    line3 = get_component(Line, sys, "3")
    line4 = get_component(Line, sys, "4")

    outage = GeometricDistributionForcedOutage(;
        mean_time_to_recovery = 0.0,
        outage_transition_probability = 0.0,
    )
    add_supplemental_attribute!(sys, line1, outage)
    add_supplemental_attribute!(sys, line2, outage)
    add_supplemental_attribute!(sys, line3, outage)
    add_supplemental_attribute!(sys, line4, outage)

    mod = NetworkModification(vptdf, sys, outage)
    result = apply_ybus_modification(ybus, mod)

    # Reference: disable all four and rebuild
    set_available!(line1, false)
    set_available!(line2, false)
    set_available!(line3, false)
    set_available!(line4, false)
    ybus_ref = Ybus(sys)

    @test isapprox(result, ybus_ref.data, atol = 1e-4)
    @test length(mod.arc_modifications) >= 1
end

@testset "compute_ybus_delta: parallel branch outage on RTS_GMLC" begin
    sys = PSB.build_system(PSB.PSITestSystems, "test_RTS_GMLC_sys")
    ybus = Ybus(sys)
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(ybus)

    # Find a branch in the parallel map
    parallel_branch = nothing
    for (br, _) in nr.reverse_parallel_branch_map
        parallel_branch = br
        break
    end

    if !isnothing(parallel_branch)
        mod = NetworkModification(vptdf, parallel_branch)
        result = apply_ybus_modification(ybus, mod)

        # Reference: disable branch and rebuild
        set_available!(parallel_branch, false)
        ybus_ref = Ybus(sys)

        @test isapprox(result, ybus_ref.data, atol = 1e-4)
    end
end

@testset "compute_ybus_delta: series chain outage with DegreeTwoReduction" begin
    sys = PSB.build_system(PSSEParsingTestSystems, "psse_14_network_reduction_test_system")
    reductions = NetworkReduction[DegreeTwoReduction()]
    ybus = Ybus(sys; network_reductions = reductions)
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(ybus)

    # Find an ACBranch (not ThreeWindingTransformerCircuit) in the series map.
    # Dict iteration order is not stable across Julia versions, so sort the
    # candidates by name for determinism. Only standalone segments (not nested
    # inside BranchesParallel) yield a full-chain outage when removed; partial
    # series outages are unsupported by `_compute_arc_ybus_delta`.
    series_branch = nothing
    candidates = [
        entry for entry in nr.reverse_series_branch_map if
        !(entry[1] isa PNM.ThreeWindingTransformerCircuit)
    ]
    sort!(candidates; by = entry -> PSY.get_name(entry[1]))
    for (br, composite_arc) in candidates
        series_chain = nr.series_branch_map[composite_arc]
        is_standalone_segment =
            any(seg -> seg === br, series_chain.branches)
        if is_standalone_segment
            series_branch = br
            break
        end
    end

    if !isnothing(series_branch)
        mod = NetworkModification(vptdf, series_branch)
        result = apply_ybus_modification(ybus, mod)

        @test size(result) == size(ybus.data)
        @test length(mod.arc_modifications) == 1
    end
end

@testset "compute_ybus_delta: contingency with no associated components errors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)

    outage = GeometricDistributionForcedOutage(;
        mean_time_to_recovery = 0.0,
        outage_transition_probability = 0.0,
    )
    @test_throws ErrorException NetworkModification(vptdf, sys, outage)
end

@testset "compute_ybus_delta: shunt outage produces correct diagonal delta" begin
    sys = PSB.build_system(PSB.PSYTestSystems, "psse_3bus_gen_cls_sys")
    bus_103 = PSY.get_component(PSY.ACBus, sys, "BUS 3")
    fix_shunt = FixedAdmittance("FixAdm_Bus3", true, bus_103, 0.0 + 0.2im)
    add_component!(sys, fix_shunt)

    ybus = Ybus(sys)
    bus_lookup = PNM.get_bus_lookup(ybus)
    nr = PNM.get_network_reduction_data(ybus)
    bus_ix = PNM.get_bus_index(fix_shunt, bus_lookup, nr)

    mod = NetworkModification(
        "shunt_outage",
        ArcModification[],
        [PNM.ShuntModification(bus_ix, PNM.YBUS_ELTYPE(-(0.0 + 0.2im)))],
        false,
    )
    result = apply_ybus_modification(ybus, mod)

    # Reference: disable shunt and rebuild
    set_available!(fix_shunt, false)
    ybus_ref = Ybus(sys)

    @test isapprox(result, ybus_ref.data, atol = 1e-4)
end

@testset "issue 305: contingencies on a Line ∥ PST group" begin
    sys = _mk_line_pst_parallel_system()
    line = get_component(Line, sys, "L1")
    pst = get_component(TwoWindingTransformer, sys, "PST")
    vptdf = VirtualPTDF(sys)

    # Tripping the non-shifting member classifies as a parallel-arc modification
    # carrying only that member's susceptance.
    mod = NetworkModification(vptdf, line)
    @test length(mod.arc_modifications) == 1
    @test isapprox(
        mod.arc_modifications[1].delta_b,
        -PNM.get_series_susceptance(line, u"SU"),
    )

    # Tripping the phase-shifting member drops that member's susceptance and its share of
    # the group's DC shift injection.
    mod_pst = NetworkModification(vptdf, pst)
    @test length(mod_pst.arc_modifications) == 1
    b_pst = PNM.get_series_susceptance(pst, u"SU")
    @test isapprox(mod_pst.arc_modifications[1].delta_b, -b_pst)
    @test isapprox(
        mod_pst.arc_modifications[1].delta_shift_injection,
        -b_pst * PSY.get_alpha(PSY.get_circuit(pst)),
    )
end

@testset "parallel member outage resolves by identity, not susceptance value" begin
    # White-box: PST filed FIRST so the old value-scan would hit it before the line.
    # Line x=0.1 and PST (tap=1.0, x=0.1) both have b = 10.0 — deliberate collision.
    # Attached (not detached, as in `_mk_detached_pst_fixture`) because
    # `ybus_branch_entries`/`get_series_susceptance` read impedances in `u"SU"`, which
    # needs a system base power; `NetworkReductionData` is still built manually (PST
    # filed first) so map order, not `add_component!` order, drives the collision.
    sys, buses = _mk_bus_system(2)
    arc = Arc(; from = buses[1], to = buses[2])
    add_component!(sys, arc)
    line = Line(; input_basis = u"CU",
        name = "L1",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = arc,
        r = 0.0,
        x = 0.1,
        b = (from = 0.0, to = 0.0),
        rating = 1.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    add_component!(sys, line)
    pst = PSY.TwoWindingTransformer(; input_basis = u"CU",
        name = "PSTx01",
        circuit = PSY.TransformerCircuit(; input_basis = u"CU",
            arc = arc,
            tap = 1.0,
            alpha = 0.15,
            available = true,
            active_power_flow = 0.0,
            reactive_power_flow = 0.0,
            rating = 1.0,
            base_power = 100.0,
            base_voltage_primary = 230.0,
            r = 0.0,
            x = 0.1,
        ),
        magnetizing_shunt = Complex(0.0, 0.0),
    )
    add_component!(sys, pst)

    nr = PNM.NetworkReductionData()
    PNM.add_to_branch_maps!(nr, PSY.get_arc(pst), pst)
    PNM.add_to_branch_maps!(nr, PSY.get_arc(line), line)
    b_line = PNM.get_series_susceptance(line, u"SU")

    # Identity-resolved delta for tripping the line: the negated LINE pi-model
    # (symmetric), never the PST's asymmetric one.
    dy = PNM._compute_arc_ybus_delta(nr, (1, 2), -b_line, line)
    expected = PNM.ybus_branch_entries(line, nr)
    @test dy[1] ≈ -expected[1]
    @test dy[2] ≈ -expected[2]
    @test dy[3] ≈ -expected[3]
    @test dy[4] ≈ -expected[4]
    @test dy[2] ≈ dy[3]

    # The arc-tuple-only entry point cannot know which member tripped: partial
    # parallel outages must be rejected loudly, not value-guessed.
    err = try
        PNM._compute_arc_ybus_delta(nr, (1, 2), -b_line)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("identity", err.msg) || occursin("component", err.msg)

    # A component that is not a member of the group is a loud error.
    (_, line2, _, _) = _mk_detached_pst_fixture()
    err2 = try
        PNM._compute_arc_ybus_delta(nr, (1, 2), -b_line, line2)
        nothing
    catch e
        e
    end
    @test err2 isa ErrorException
    @test occursin("not a member", err2.msg)
end

@testset "black-box: tripping the line member of an equal-b Line ∥ PST group" begin
    sys = _mk_line_pst_parallel_system(; pst_x = 0.1)
    line = get_component(Line, sys, "L1")
    vptdf = VirtualPTDF(sys)

    mod = NetworkModification(vptdf, line)
    @test length(mod.arc_modifications) == 1
    m = mod.arc_modifications[1]
    @test m.delta_b == -PNM.get_series_susceptance(line, u"SU")
    @test m.delta_y12 ≈ m.delta_y21
    @test m.delta_y11 ≈
          -PNM.ybus_branch_entries(line, PNM.get_network_reduction_data(vptdf))[1]
end

@testset "ArcModification stores correct Ybus delta entries" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)

    for branch in get_components(ACTransmission, sys)
        mod = NetworkModification(vptdf, branch)
        for arc_mod in mod.arc_modifications
            # ΔY fields should be nonzero for a real outage
            @test !iszero(arc_mod.delta_y12)

            # Verify off-diagonal ΔY matches negated ybus_branch_entries for full outage
            arc_tuple = PNM.get_arc_axis(nr)[arc_mod.arc_index]
            if haskey(nr.direct_branch_map, arc_tuple)
                br = nr.direct_branch_map[arc_tuple]
                _, Y12, _, _ = PNM.ybus_branch_entries(br, nr)
                @test isapprox(arc_mod.delta_y12, PNM.YBUS_ELTYPE(-Y12); atol = 1e-6)
            end
        end
    end
end

@testset "anti-parallel asymmetric member outage delta is swapped into the key frame" begin
    # 3-bus: L1 on (1,2), ZIB on (1,3) merges bus 3 into 1, transformer PST on (2,3)
    # becomes anti-parallel to L1. tap = 1.05 makes PST's diagonals asymmetric
    # (Y11 != Y22); α = 0 keeps it non-phase-shifting so the outage is allowed.
    # Copied from the "anti-parallel asymmetric group: phase-shifting transformer
    # member" testset (test/test_ybus_reductions.jl:725-823), with α = 0.0.
    sys = System(100.0)
    buses = ACBus[]
    for i in 1:3
        bustype = ACBusTypes.PV
        if i == 1
            bustype = ACBusTypes.REF
        end
        b = ACBus(;
            input_basis = u"CU",
            number = i,
            name = "b$i",
            available = true,
            bustype = bustype,
            angle = 0.0,
            magnitude = 1.0,
            voltage_limits = (min = 0.9, max = 1.1),
            base_voltage = 230.0,
        )
        add_component!(sys, b)
        push!(buses, b)
    end
    function _mk_pin_line(name, f, t, x)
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
    _mk_pin_line("L1", 1, 2, 0.1)        # symmetric
    _mk_pin_line("ZIB", 1, 3, 1e-5)      # zero-impedance: merges bus 3 into bus 1
    # Asymmetric member oriented (2, 3); becomes anti-parallel to L1 after the merge.
    arc = Arc(; from = buses[2], to = buses[3])
    add_component!(sys, arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "PST",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = arc,
                tap = 1.05,
                alpha = 0.0,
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
    (_, bp) = first(PNM.get_parallel_branch_map(nr))
    t = PSY.get_component(PSY.TwoWindingTransformer, sys, "PST")
    l1 = get_component(Line, sys, "L1")

    @test length(PNM.get_parallel_branch_map(nr)) == 1
    @test PNM.get_arc_tuple(t, nr) != PNM.get_arc_tuple(bp, nr)

    vptdf = VirtualPTDF(sys)
    mod = NetworkModification(vptdf, t)
    @test length(mod.arc_modifications) == 1

    # Oracle: removal delta == (remaining member alone) - (full group), both already
    # oriented in the key frame (L1 seeds the key, so no swap on the survivor).
    group_entries = PNM.ybus_branch_entries(bp, nr)
    remaining_entries = PNM.ybus_branch_entries(l1, nr)
    m = only(mod.arc_modifications)
    @test m.delta_y11 ≈ remaining_entries[1] - group_entries[1] atol = 1e-5
    @test m.delta_y12 ≈ remaining_entries[2] - group_entries[2] atol = 1e-5
    @test m.delta_y21 ≈ remaining_entries[3] - group_entries[3] atol = 1e-5
    @test m.delta_y22 ≈ remaining_entries[4] - group_entries[4] atol = 1e-5
end

@testset "contingency: full outage of a zero-impedance direct branch is not a no-op" begin
    # `arc_susceptances` comes from BA (substituted) while `_direct_arc_ybus_delta` read the
    # component (`Inf`), so the full-outage test failed and the delta scaled by `delta_b / Inf`.
    sys, buses = _mk_bus_system(3)
    zi_arc = Arc(; from = buses[2], to = buses[3])
    add_component!(sys, zi_arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "ZI_T",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = zi_arc, tap = 1.0, alpha = 0.0, available = true,
                active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
                base_power = 100.0, base_voltage_primary = 230.0, r = 0.0, x = 0.0,
            ),
            magnetizing_shunt = Complex(0.0, 0.0),
        ),
    )
    for (f, t) in ((1, 2), (1, 3))
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        _add_test_line!(sys, "L$(f)$(t)", arc, 0.0, 0.1)
    end

    vptdf = VirtualPTDF(sys)
    mod = NetworkModification(vptdf, (2, 3))
    @test length(mod.arc_modifications) == 1
    m = mod.arc_modifications[1]
    b_zi = 1 / PNM.ZERO_IMPEDANCE_X_EPSILON
    @test m.delta_b ≈ -b_zi
    # The defect: every delta entry was 0.0 or NaN, so the outage changed nothing.
    @test isfinite(m.delta_y12)
    @test !iszero(m.delta_y12)
    @test abs(m.delta_y12) ≈ b_zi rtol = 1e-6
end

@testset "contingency: full outage of a group holding a zero-impedance member" begin
    # A finite BA-derived `delta_b` compared against a group susceptance summing an `Inf`
    # member, so a legitimate full outage was rejected as needing the tripped component.
    sys = _mk_zi_parallel_sys([(0.0, 0.0), (0.0, 0.1)])
    # Including a member in irreducible_components keeps its arc, so the zero-impedance merge
    # leaves the group.
    ybus = Ybus(sys; irreducible_components = make_selector(Line, "ZI1"))
    vptdf = VirtualPTDF(sys; irreducible_components = make_selector(Line, "ZI1"))
    nr = get_network_reduction_data(ybus)
    @test haskey(PNM.get_parallel_branch_map(nr), (2, 3))

    mod = NetworkModification(vptdf, (2, 3))
    m = mod.arc_modifications[1]
    @test isfinite(m.delta_y12)
    @test !iszero(m.delta_y12)
end

@testset "series outage delta is finite when a segment is zero-impedance" begin
    sys, buses = _mk_bus_system(4)
    for (f, t) in ((1, 2), (3, 4))
        arc = Arc(; from = buses[f], to = buses[t])
        add_component!(sys, arc)
        _add_test_line!(sys, "L$(f)$(t)", arc, 0.0, 0.1)
    end
    zi_arc = Arc(; from = buses[2], to = buses[3])
    add_component!(sys, zi_arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "ZI_T",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = zi_arc, tap = 1.0, alpha = 0.0, available = true,
                active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
                base_power = 100.0, base_voltage_primary = 230.0, r = 0.0, x = 0.0,
            ),
            magnetizing_shunt = Complex(0.0, 0.0),
        ),
    )
    tripped = PSY.get_component(Line, sys, "L12")

    vptdf = VirtualPTDF(
        sys;
        network_reductions = PNM.NetworkReduction[
            PNM.DegreeTwoReduction(; reduce_reactive_power_injectors = false),
        ],
    )
    nr = get_network_reduction_data(vptdf)
    @test !isempty(PNM.get_series_branch_map(nr))
    delta = only(NetworkModification(vptdf, tripped).arc_modifications).delta_b
    @test isfinite(delta)
    @test delta < 0.0
end

@testset "Outage deltas of impedance-corrected transformers" begin
    # A full outage must cancel the corrected π-model exactly. BA holds the corrected
    # susceptance for a symmetric arc, so the full/partial classification has to read the same
    # value; the component reactance is off by the correction factor and scaled a full outage
    # to 1/factor of the transformer.
    sys = build_system(PSSEParsingTestSystems, "psse_modified_14bus_off_nominal_icd")
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)
    n_corrected = 0
    for (arc, br) in nr.direct_branch_map
        mod = NetworkModification(vptdf, arc)
        arc_mod = only(mod.arc_modifications)
        _, Y12, _, _ = PNM.ybus_branch_entries(br, nr)
        @test isapprox(arc_mod.delta_y12, PNM.YBUS_ELTYPE(-Y12); rtol = 1e-5)
        n_corrected += !isone(PNM._impedance_correction_factor(br, nr))
    end
    @test n_corrected >= 1
end

@testset "apply_ybus_modification! is in place, pattern-preserving and exactly undone" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    colptr = copy(SparseArrays.getcolptr(work.data))
    rowval = copy(SparseArrays.rowvals(work.data))
    for branch in get_components(ACTransmission, sys)
        mod = NetworkModification(vptdf, branch)
        apply_ybus_modification!(work, mod)
        @test SparseArrays.getcolptr(work.data) == colptr
        @test SparseArrays.rowvals(work.data) == rowval
        @test work.data == apply_ybus_modification(base, mod)
        restore_ybus_modification!(work, base, mod)
        @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
        @test SparseArrays.nonzeros(work.arc_admittance_from_to.data) ==
              SparseArrays.nonzeros(base.arc_admittance_from_to.data)
        @test SparseArrays.nonzeros(work.arc_admittance_to_from.data) ==
              SparseArrays.nonzeros(base.arc_admittance_to_from.data)
    end
end

@testset "apply_ybus_modification! accumulates a multi-branch bus-1 outage exactly" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    bus1 = first(b for b in get_components(PSY.ACBus, sys) if PSY.get_number(b) == 1)
    bus1_lines = [
        br for br in get_components(PSY.Line, sys) if
        PSY.get_from(PSY.get_arc(br)) == bus1 ||
        PSY.get_to(PSY.get_arc(br)) == bus1
    ]
    @test length(bus1_lines) == 3

    outage = PSY.FixedForcedOutage(; outage_status = 1.0)
    for br in bus1_lines
        PSY.add_supplemental_attribute!(sys, br, outage)
    end
    mod = NetworkModification(vptdf, sys, outage)
    apply_ybus_modification!(work, mod)
    @test work.data == apply_ybus_modification(base, mod)

    # Variant that also removes a FixedAdmittance at bus 1.
    shunt_bus = first(b for b in get_components(PSY.ACBus, sys) if PSY.get_number(b) == 1)
    shunt = PSY.FixedAdmittance("Bus1Shunt", true, shunt_bus, 0.0 + 0.1im)
    PSY.add_component!(sys, shunt)
    PSY.add_supplemental_attribute!(sys, shunt, outage)
    base2 = Ybus(sys; make_arc_admittance_matrices = true)
    work2 = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf2 = VirtualPTDF(sys)
    mod2 = NetworkModification(vptdf2, sys, outage)
    apply_ybus_modification!(work2, mod2)
    @test work2.data == apply_ybus_modification(base2, mod2)
end

@testset "apply_ybus_modification! empties a fully outaged arc's admittance rows" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    line = get_component(Line, sys, "1")
    arc = PNM.get_arc_tuple(line)
    mod = NetworkModification(vptdf, line)
    apply_ybus_modification!(work, mod)
    for (w, b) in ((work.arc_admittance_from_to, base.arc_admittance_from_to),
        (work.arc_admittance_to_from, base.arc_admittance_to_from))
        row = PNM.get_arc_lookup(w)[arc]
        @test iszero(w.data[row, :])
        for r in axes(w.data, 1)
            r == row && continue
            @test w.data[r, :] == b.data[r, :]
        end
    end
end

@testset "apply_ybus_modification! refuses an entry outside the pattern" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    ybus = Ybus(sys; make_arc_admittance_matrices = true)
    A = ybus.data
    # Find a bus pair with no stored entry.
    n = size(A, 1)
    pair = first(
        (i, j) for i in 1:n, j in 1:n if i != j && iszero(A[i, j]) &&
        !(i in SparseArrays.rowvals(A)[SparseArrays.nzrange(A, j)])
    )
    @test_throws ErrorException PNM._stored_index(A, pair[1], pair[2])
end

@testset "apply/restore round trip for a FixedAdmittance outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    bus = first(get_components(ACBus, sys))
    shunt = FixedAdmittance("TestShunt", true, bus, 0.0 + 0.2im)
    add_component!(sys, shunt)
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    outage = PSY.FixedForcedOutage(; outage_status = 1.0)
    add_supplemental_attribute!(sys, shunt, outage)
    mod = NetworkModification(vptdf, sys, outage)
    apply_ybus_modification!(work, mod)

    set_available!(shunt, false)
    ybus_ref = Ybus(sys)
    set_available!(shunt, true)
    @test work.data == ybus_ref.data
    @test work.data != base.data

    restore_ybus_modification!(work, base, mod)
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
    @test SparseArrays.nonzeros(work.arc_admittance_from_to.data) ==
          SparseArrays.nonzeros(base.arc_admittance_from_to.data)
    @test SparseArrays.nonzeros(work.arc_admittance_to_from.data) ==
          SparseArrays.nonzeros(base.arc_admittance_to_from.data)
end

@testset "apply/restore without arc admittance matrices" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    base = Ybus(sys; make_arc_admittance_matrices = false)
    work = Ybus(sys; make_arc_admittance_matrices = false)
    vptdf = VirtualPTDF(sys)
    line = get_component(Line, sys, "1")
    mod = NetworkModification(vptdf, line)
    apply_ybus_modification!(work, mod)
    @test work.data == apply_ybus_modification(base, mod)
    restore_ybus_modification!(work, base, mod)
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
end

@testset "restore_ybus_modification! errors on mismatched arc admittance matrices" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    work = Ybus(sys; make_arc_admittance_matrices = true)
    base = Ybus(sys; make_arc_admittance_matrices = false)
    vptdf = VirtualPTDF(sys)
    line = get_component(Line, sys, "1")
    mod = NetworkModification(vptdf, line)
    apply_ybus_modification!(work, mod)
    @test_throws ErrorException restore_ybus_modification!(work, base, mod)
end

@testset "parallel-arc apply/restore pins the Float32 bitwise contract" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    l1 = get_component(Line, sys, "1")
    par = Line(;
        name = "1p",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = get_arc(l1),
        r = get_r(l1, u"CU") * 1.37,
        x = get_x(l1, u"CU") * 0.91,
        b = get_b(l1, u"CU"),
        rating = get_rating(l1, u"CU"),
        angle_limits = get_angle_limits(l1),
        input_basis = u"CU",
    )
    add_component!(sys, par)
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    arc = PNM.get_arc_tuple(l1)
    bus_lookup = PNM.get_bus_lookup(work)
    f_ix = bus_lookup[arc[1]]
    mod = NetworkModification(vptdf, l1)
    apply_ybus_modification!(work, mod)
    @test work.data == apply_ybus_modification(base, mod)
    @test work.data != base.data
    row = PNM.get_arc_lookup(work.arc_admittance_from_to)[arc]
    @test !iszero(work.arc_admittance_from_to.data[row, f_ix])

    restore_ybus_modification!(work, base, mod)
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
    @test SparseArrays.nonzeros(work.arc_admittance_from_to.data) ==
          SparseArrays.nonzeros(base.arc_admittance_from_to.data)
    @test SparseArrays.nonzeros(work.arc_admittance_to_from.data) ==
          SparseArrays.nonzeros(base.arc_admittance_to_from.data)
end

# In place against `ybus.data + compute_ybus_delta(ybus, mod)`, through the out-of-place form.
# `==` is exact but for signed zeros: the sparse sum turns an untouched -0.0 into 0.0.
function _check_apply_bitwise(base::Ybus, work::Ybus, mod::NetworkModification)
    apply_ybus_modification!(work, mod)
    got = SparseArrays.dropzeros(work.data)
    expected = apply_ybus_modification(base, mod)
    same =
        SparseArrays.getcolptr(got) == SparseArrays.getcolptr(expected) &&
        SparseArrays.rowvals(got) == SparseArrays.rowvals(expected) &&
        SparseArrays.nonzeros(got) == SparseArrays.nonzeros(expected)
    restore_ybus_modification!(work, base, mod)
    return same
end

@testset "apply_ybus_modification! equals the delta-matrix apply bitwise ($name)" for (
    group,
    name,
) in (
    (PSB.PSITestSystems, "c_sys14"),
    (PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys"),
)
    sys = PSB.build_system(group, name)
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    arcs = PNM.get_arc_axis(PNM.get_network_reduction_data(base))
    single = [only(NetworkModification(vptdf, arc).arc_modifications) for arc in arcs]
    @test all(
        _check_apply_bitwise(base, work, NetworkModification("n1", [m])) for
        m in single
    )
    # Every arc at a bus: the shared diagonal takes several deltas.
    bus_ax = PNM.get_bus_axis(base)
    n_multi = 0
    for bus in bus_ax[1:min(length(bus_ax), 60)]
        at_bus = [single[i] for (i, a) in enumerate(arcs) if bus in a]
        length(at_bus) < 2 && continue
        n_multi += 1
        @test _check_apply_bitwise(base, work, NetworkModification("bus", at_bus))
    end
    @test n_multi > 0
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)

    # The cost is O(touched entries), independent of the size.
    mod = NetworkModification("n1", [first(single)])
    apply_ybus_modification!(work, mod)
    restore_ybus_modification!(work, base, mod)
    @test (@allocated apply_ybus_modification!(work, mod)) < 4096
    @test (@allocated restore_ybus_modification!(work, base, mod)) < 4096
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
end

@testset "apply_ybus_modification! islands a bus whose parallel group is tripped one by one" begin
    # Members whose admittances do not cancel exactly in Float32 when subtracted one by one.
    sys = _mk_parallel_cancel_sys([(0.013, 0.071), (0.029, 0.217), (0.041, 0.333)])
    base = Ybus(sys; make_arc_admittance_matrices = true)
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    mods = [
        NetworkModification(vptdf, get_component(Line, sys, n)) for
        n in ("L23_3", "L23_1", "L23_2")
    ]
    for mod in mods
        apply_ybus_modification!(work, mod)
    end
    lookup = PNM.get_bus_lookup(work)
    i, j = lookup[2], lookup[3]
    @test iszero(work.data[i, j])
    @test iszero(work.data[j, i])
    # A diagonal is never rounded to zero; bus 3 keeps only Float32 residue.
    @test abs(work.data[j, j]) < 1e-5
    @test SparseArrays.nnz(work.data) == SparseArrays.nnz(base.data)
    @test length(PNM.find_subnetworks(work.data, PNM.get_bus_axis(work))) == 2
    row = PNM.get_arc_lookup(work.arc_admittance_from_to)[(2, 3)]
    @test iszero(work.arc_admittance_from_to.data[row, :])
    @test iszero(work.arc_admittance_to_from.data[row, :])

    for mod in reverse(mods)
        restore_ybus_modification!(work, base, mod)
    end
    @test SparseArrays.nonzeros(work.data) == SparseArrays.nonzeros(base.data)
    @test SparseArrays.nonzeros(work.arc_admittance_from_to.data) ==
          SparseArrays.nonzeros(base.arc_admittance_from_to.data)
end

@testset "apply_ybus_modification! leaves the Ybus untouched when an entry is not stored" begin
    # ZI1 ∥ ZI2 cancel exactly on (2, 3), so construction drops that off-diagonal; L13 keeps
    # bus 3 connected.
    sys = _mk_zi_parallel_sys([(0.0, 0.1), (0.0, -0.1)])
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    lookup = PNM.get_bus_lookup(work)
    @test_throws ErrorException PNM._stored_index(work.data, lookup[2], lookup[3])

    line_a = get_component(Line, sys, "ZI1")
    mod = NetworkModification(vptdf, line_a)
    y_before = copy(SparseArrays.nonzeros(work.data))
    ft_before = copy(SparseArrays.nonzeros(work.arc_admittance_from_to.data))
    @test_throws ErrorException apply_ybus_modification!(work, mod)
    @test SparseArrays.nonzeros(work.data) == y_before
    @test SparseArrays.nonzeros(work.arc_admittance_from_to.data) == ft_before

    set_available!(line_a, false)
    ref = Ybus(sys)
    set_available!(line_a, true)
    @test isapprox(apply_ybus_modification(work, mod), ref.data; atol = 1e-4)
end

function _add_arc_line!(sys, name, from, to, r, x)
    arc = Arc(; from = PSY.get_bus(sys, from), to = PSY.get_bus(sys, to))
    add_component!(sys, arc)
    _add_test_line!(sys, name, arc, r, x)
    return
end

@testset "restore_ybus_modification! rejects a base that does not match" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    line = get_component(Line, sys, "1")
    mod = NetworkModification(vptdf, line)
    apply_ybus_modification!(work, mod)
    applied = copy(SparseArrays.nonzeros(work.data))

    # Same buses and stored-entry count, but the base moves the outaged line from (1, 2) to
    # (2, 4), so it stores no entry where the modification wrote.
    set_available!(line, false)
    _add_arc_line!(sys, "moved", 2, 4, 0.01, 0.1)
    base_moved = Ybus(sys; make_arc_admittance_matrices = true)
    @test SparseArrays.nnz(base_moved.data) == SparseArrays.nnz(work.data)
    @test_throws ErrorException restore_ybus_modification!(work, base_moved, mod)
    @test SparseArrays.nonzeros(work.data) == applied

    other = Ybus(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    @test_throws ErrorException restore_ybus_modification!(work, other, mod)
    @test SparseArrays.nonzeros(work.data) == applied
end

@testset "restore_ybus_modification! rejects a base with a different arc axis" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    work = Ybus(sys)
    mod = NetworkModification(VirtualPTDF(sys), get_component(Line, sys, "1"))
    apply_ybus_modification!(work, mod)
    # Moving line "1" from (1, 2) to (2, 4) keeps the bus axis and changes the arc axis.
    set_available!(get_component(Line, sys, "1"), false)
    _add_arc_line!(sys, "moved", 2, 4, 0.01, 0.1)
    base_moved = Ybus(sys)
    @test PNM.get_bus_axis(base_moved) == PNM.get_bus_axis(work)
    @test PNM.get_arc_axis(base_moved) != PNM.get_arc_axis(work)
    @test_throws r"different arc axes" restore_ybus_modification!(work, base_moved, mod)
end

@testset "Ybus stores the arc axis of its reduction data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    ybus = Ybus(
        sys;
        network_reductions = PNM.NetworkReduction[
            PNM.RadialReduction(),
            PNM.DegreeTwoReduction(),
        ],
    )
    arc_ax = PNM.get_arc_axis(ybus)
    @test arc_ax == PNM.get_arc_axis(PNM.get_network_reduction_data(ybus))
    @test !isempty(arc_ax)
    @test length(PNM.get_arc_lookup(ybus)) == length(arc_ax)
    @test all(PNM.get_arc_lookup(ybus)[arc] == i for (i, arc) in enumerate(arc_ax))
    @test length(ybus.arc_susceptance_scale) == length(arc_ax)
    @test length(ybus.arc_live_members) == length(arc_ax)
end

# A direct arc's outage applied in place gives the DC matrices of the Ybus rebuilt with it out
# of service: ABA shares its axes either way, PTDF is compared on the surviving arcs.
function _test_dc_matrices_match_rebuild(sys, branch)
    base = Ybus(sys)
    work = Ybus(sys)
    mod = NetworkModification(VirtualPTDF(sys), branch)
    apply_ybus_modification!(work, mod)

    set_available!(branch, false)
    ref = Ybus(sys)
    set_available!(branch, true)
    @test isapprox(ABA_Matrix(work).data, ABA_Matrix(ref).data; atol = 1e-6)
    ptdf_work = PTDF(work)
    ptdf_ref = PTDF(ref)
    for arc in PNM.get_arc_axis(ptdf_ref), bus in PNM.get_bus_axis(ptdf_ref)
        @test isapprox(ptdf_work[arc, bus], ptdf_ref[arc, bus]; atol = 1e-6)
    end

    restore_ybus_modification!(work, base, mod)
    @test BA_Matrix(work).data == BA_Matrix(base).data
    return
end

# A parallel member's outage applied in place gives the post-modification PTDF the Woodbury
# path computes for the same modification. A lossy group's DC susceptance is not additive, so
# neither matches a rebuilt Ybus exactly; the two DC paths must agree with each other.
function _test_dc_matrices_match_modf(sys, branch)
    base = Ybus(sys)
    work = Ybus(sys)
    vptdf = VirtualPTDF(sys)
    mod = NetworkModification(vptdf, branch)
    apply_ybus_modification!(work, mod)
    ptdf_work = PTDF(work)
    for (arc_ix, arc) in enumerate(PNM.get_arc_axis(vptdf))
        row = get_post_modification_ptdf_row(vptdf, arc_ix, mod)
        for (bus_ix, bus) in enumerate(PNM.get_bus_axis(vptdf))
            @test isapprox(ptdf_work[arc, bus], row[bus_ix]; atol = 1e-10)
        end
    end
    restore_ybus_modification!(work, base, mod)
    @test BA_Matrix(work).data == BA_Matrix(base).data
    return
end

@testset "BA/ABA/PTDF built from a modified Ybus reflect the modification" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    _test_dc_matrices_match_rebuild(sys, get_component(Line, sys, "1"))

    # Parallel members, one of them a series capacitor (negative reactance).
    l1 = get_component(Line, sys, "1")
    _add_test_line!(sys, "1p", get_arc(l1), 0.0, 0.2)
    _add_test_line!(sys, "1c", get_arc(l1), 0.0, -0.5)
    _test_dc_matrices_match_modf(sys, get_component(Line, sys, "1p"))
    _test_dc_matrices_match_modf(sys, get_component(Line, sys, "1c"))

    # A negative-reactance arc on its own.
    sys2 = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    _add_arc_line!(sys2, "cap", 2, 4, 0.0, -0.5)
    _test_dc_matrices_match_rebuild(sys2, get_component(Line, sys2, "cap"))
end

@testset "BA_Matrix rejects a Ybus whose in-place modifications island a bus" begin
    sys = _mk_parallel_cancel_sys([(0.013, 0.071), (0.029, 0.217)])
    work = Ybus(sys)
    vptdf = VirtualPTDF(sys)
    arc_ix = PNM.get_arc_lookup(vptdf)[(2, 3)]
    apply_ybus_modification!(
        work,
        NetworkModification(vptdf, get_component(Line, sys, "L23_1")),
    )
    @test 0.0 < work.arc_susceptance_scale[arc_ix] < 1.0
    @test size(BA_Matrix(work).data) == size(BA_Matrix(Ybus(sys)).data)
    apply_ybus_modification!(
        work,
        NetworkModification(vptdf, get_component(Line, sys, "L23_2")),
    )
    @test iszero(work.arc_susceptance_scale[arc_ix])
    @test_throws r"island part of the network" BA_Matrix(work)
end

_bus_entry(ybus::Ybus, i::Int, j::Int) =
    ybus.data[PNM.get_bus_lookup(ybus)[i], PNM.get_bus_lookup(ybus)[j]]

@testset "a live anti-parallel twin does not hide a dead group (arc matrices: $arc_mats)" for arc_mats in
                                                                                              (
    false,
    true,
)
    # Lossy members: their fractions of the group's DC susceptance do not sum to one.
    sys = _mk_parallel_cancel_sys([(0.013, 0.071), (0.029, 0.217)])
    _add_arc_line!(sys, "L32", 3, 2, 0.02, 0.15)
    work = Ybus(sys; make_arc_admittance_matrices = arc_mats)
    vptdf = VirtualPTDF(sys)
    arc_ix = PNM.get_arc_lookup(vptdf)[(2, 3)]
    for name in ("L23_1", "L23_2")
        apply_ybus_modification!(
            work,
            NetworkModification(vptdf, get_component(Line, sys, name)),
        )
    end
    @test iszero(work.arc_susceptance_scale[arc_ix])
    @test iszero(BA_Matrix(work).data[:, arc_ix])
    for name in ("L23_1", "L23_2")
        set_available!(get_component(Line, sys, name), false)
    end
    @test isapprox(_bus_entry(work, 2, 3), _bus_entry(Ybus(sys), 2, 3); rtol = 1e-5)
end

@testset "a partial trip beside a cancelling anti-parallel twin keeps its share" begin
    sys, _ = _mk_bus_system(3)
    _add_arc_line!(sys, "L12", 1, 2, 0.0, 0.1)
    _add_arc_line!(sys, "L13", 1, 3, 0.0, 0.1)
    _add_arc_line!(sys, "L23", 2, 3, 0.0, 0.1)
    _add_arc_line!(sys, "C32", 3, 2, 0.0, -0.2)
    work = Ybus(sys)
    nr = PNM.get_network_reduction_data(work)
    arc_ix = PNM.get_arc_lookup(work)[(2, 3)]
    delta_b = -abs(PNM._ba_arc_susceptance(nr, (2, 3))) / 2
    dy = PNM._compute_arc_ybus_delta(nr, (2, 3), delta_b)
    mod = NetworkModification("half", [ArcModification(arc_ix, delta_b, 0.0, dy..., 0)])
    apply_ybus_modification!(work, mod)
    @test iszero(_bus_entry(work, 2, 3))
    @test work.arc_susceptance_scale[arc_ix] ≈ 0.5
end

@testset "apply_ybus_modification! keeps a live member beside a tripped stiff one" begin
    # r ≠ 0 keeps the stiff member out of the zero-impedance reduction.
    sys = _mk_parallel_cancel_sys([(1e-7, 1e-6), (0.0, 0.2)])
    work = Ybus(sys; make_arc_admittance_matrices = true)
    vptdf = VirtualPTDF(sys)
    arc_ix = PNM.get_arc_lookup(vptdf)[(2, 3)]
    stiff = get_component(Line, sys, "L23_1")
    mod = NetworkModification(vptdf, stiff)
    apply_ybus_modification!(work, mod)
    @test isapprox(_bus_entry(work, 2, 3), 5im; rtol = 0.05)
    @test isapprox(_bus_entry(work, 3, 3), -5im; rtol = 0.05)
    @test work.arc_susceptance_scale[arc_ix] > 0.0
    @test length(PNM.find_subnetworks(work.data, PNM.get_bus_axis(work))) == 1
    @test BA_Matrix(work) isa BA_Matrix
    # One member is left, so a full outage of the arc opens one too many.
    @test_throws r"opens 2 member" apply_ybus_modification!(
        work,
        NetworkModification(vptdf, (2, 3)),
    )
end

@testset "tripping a stiff direct arc keeps the diagonals of its buses" begin
    sys, _ = _mk_bus_system(3)
    _add_arc_line!(sys, "L12", 1, 2, 0.0, 0.2)
    _add_arc_line!(sys, "L13", 1, 3, 0.0, 0.2)
    _add_arc_line!(sys, "L23", 2, 3, 1e-7, 1e-6)
    work = Ybus(sys)
    stiff = get_component(Line, sys, "L23")
    apply_ybus_modification!(work, NetworkModification(VirtualPTDF(sys), stiff))
    set_available!(stiff, false)
    truth = Ybus(sys)
    for bus in (2, 3)
        @test isapprox(_bus_entry(work, bus, bus), _bus_entry(truth, bus, bus); rtol = 0.05)
    end
    @test iszero(_bus_entry(work, 2, 3))
end

@testset "BA_Matrix connectivity ignores arcs without DC susceptance" begin
    # Bus 3 hangs on L23 and a resistive arc, which holds zero in BA.
    sys, _ = _mk_bus_system(3)
    _add_arc_line!(sys, "L12", 1, 2, 0.01, 0.1)
    _add_arc_line!(sys, "L23", 2, 3, 0.01, 0.1)
    _add_arc_line!(sys, "R13", 1, 3, 0.05, 0.0)
    work = Ybus(sys)
    apply_ybus_modification!(
        work,
        NetworkModification(VirtualPTDF(sys), get_component(Line, sys, "L23")),
    )
    @test_throws r"island part of the network" BA_Matrix(work)

    # A resistive spur the base already has is no new island.
    sys2, _ = _mk_bus_system(4)
    _add_arc_line!(sys2, "L12", 1, 2, 0.0, 0.1)
    _add_arc_line!(sys2, "L13", 1, 3, 0.0, 0.1)
    _add_arc_line!(sys2, "L23", 2, 3, 0.0, 0.1)
    _add_arc_line!(sys2, "R34", 3, 4, 0.05, 0.0)
    work2 = Ybus(sys2)
    nr = PNM.get_network_reduction_data(work2)
    arc_ix = findfirst(==((1, 2)), PNM.get_arc_axis(nr))
    b = PNM._ba_arc_susceptance(nr, (1, 2))
    half = NetworkModification("half", [ArcModification(arc_ix, -abs(b) / 2)])
    apply_ybus_modification!(work2, half)
    @test BA_Matrix(work2) isa BA_Matrix
end
