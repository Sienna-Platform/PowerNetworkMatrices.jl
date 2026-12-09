# Tests that a VirtualMODF built with outages + network reductions keeps every
# outaged component AND every monitored component (declared on the outage via
# `monitored_components`) expressible as an arc, so post-contingency PTDF queries
# never silently return the unmodified base row or crash with a raw KeyError.

# --- helpers ---------------------------------------------------------------

# Build a reduced VirtualMODF and an unreduced one on a system with NO outages
# yet, then return the set of arcs the reduction eliminates (present full, absent
# reduced). With no outages there is nothing to protect, so the reduction runs
# fully — this is exactly the set of arcs that WOULD be lost without protection.
function _rts_reduced_away_arcs()
    sys = PSB.build_system(PSB.PSITestSystems, "test_RTS_GMLC_sys")
    base = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )
    full = VirtualMODF(sys)
    reduced_away = setdiff(
        Set(keys(PNM.get_arc_lookup(full))),
        Set(keys(PNM.get_arc_lookup(base))),
    )
    return sys, full, reduced_away
end

# First branch whose reduction-mapped arc is in `arcs`.
function _branch_on_arcs(sys, nrd, arcs)
    for br in PSY.get_components(PSY.ACTransmission, sys)
        if PNM.get_arc_tuple(br, nrd) in arcs
            return br
        end
    end
    return nothing
end

_fixed_outage(; monitored = Int[]) =
    PSY.FixedForcedOutage(; outage_status = 0.0, monitored_components = monitored)

function _arc_buses(branch)
    arc = PSY.get_arc(branch)
    return PSY.get_number(PSY.get_from(arc)), PSY.get_number(PSY.get_to(arc))
end

# The protected buses are not stored separately on the MODF. The reduction data
# is the single source of truth for which buses survived reduction: the keys of
# `bus_reduction_map` are exactly the retained buses, for every reduction type
# (Radial/DegreeTwo via `irreducible_buses`, Ward via `study_buses`).
_retained_buses(vmodf) =
    Set(keys(PNM.get_bus_reduction_map(PNM.get_network_reduction_data(vmodf))))

# --- Phase 1: pure helpers -------------------------------------------------

@testset "collect protected buses from outaged component" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    outaged = PSY.ACTransmission[]
    for name in ["1", "2"]
        line = PSY.get_component(PSY.ACTransmission, sys, name)
        @test line !== nothing
        push!(outaged, line)
        PSY.add_supplemental_attribute!(sys, line, _fixed_outage())
    end

    protected = first(PNM._collect_protected_set(sys, Set{String}()))
    for line in outaged
        fb, tb = _arc_buses(line)
        @test fb in protected
        @test tb in protected
    end
end

@testset "collect protected buses from monitored components on the outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    outaged = PSY.get_component(PSY.ACTransmission, sys, "1")
    monitored = PSY.get_component(PSY.ACTransmission, sys, "4")
    # The monitored set is carried ON the outage as device UUIDs.
    PSY.add_supplemental_attribute!(
        sys,
        outaged,
        _fixed_outage(; monitored = [monitored]),
    )

    protected = first(PNM._collect_protected_set(sys, Set{String}()))
    # Both the outaged branch and its monitored branch contribute their buses.
    for branch in (outaged, monitored)
        fb, tb = _arc_buses(branch)
        @test fb in protected
        @test tb in protected
    end
end

@testset "collect protected buses handles ThreeWindingTransformer outage without crashing" begin
    sys = PSB.build_system(
        PSB.PSSEParsingTestSystems,
        "psse_4_zero_impedance_3wt_test_system",
    )
    t3w = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    PSY.add_supplemental_attribute!(sys, t3w, _fixed_outage())

    # Regression: Transformer3W <: ACTransmission but has no `get_arc`, so the
    # generic ACTransmission path would throw MethodError. It must route to the
    # 3WT-specific method and protect all of the transformer's buses.
    protected = first(PNM._collect_protected_set(sys, Set{String}()))
    @test !isempty(protected)
    for arc in PSY.get_arc.(PSY.get_circuits(t3w))
        @test PSY.get_number(PSY.get_from(arc)) in protected
        @test PSY.get_number(PSY.get_to(arc)) in protected
    end
end

_planned_outage() = PSY.PlannedOutage(; outage_schedule = "planned")

@testset "planned outages are not contingencies" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    forced_line = PSY.get_component(PSY.ACTransmission, sys, "1")
    planned_line = PSY.get_component(PSY.ACTransmission, sys, "2")
    forced = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, forced_line, forced)
    PSY.add_supplemental_attribute!(sys, planned_line, _planned_outage())

    contingencies = get_registered_contingencies(VirtualMODF(sys))
    @test length(contingencies) == 1
    @test collect(keys(contingencies)) == [IS.get_id(forced)]
end

@testset "a planned outage does not protect buses; a forced outage does" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    line = PSY.get_component(PSY.ACTransmission, sys, "1")
    fb, tb = _arc_buses(line)
    planned = _planned_outage()
    PSY.add_supplemental_attribute!(sys, line, planned)
    protected = first(PNM._collect_protected_set(sys, Set{String}()))
    @test fb ∉ protected
    @test tb ∉ protected
    @test isempty(PNM._contingency_relevant_branches(sys))

    PSY.add_supplemental_attribute!(sys, line, _fixed_outage())
    protected = first(PNM._collect_protected_set(sys, Set{String}()))
    @test fb in protected
    @test tb in protected
    @test line in PNM._contingency_relevant_branches(sys)
end

# --- Phase 2/3: constructor wiring + validation ----------------------------

@testset "VirtualMODF auto-protects outaged branch under reduction (RTS)" begin
    sys, full, reduced_away = _rts_reduced_away_arcs()
    @test !isempty(reduced_away)  # sanity: reduction actually removed arcs

    target = _branch_on_arcs(sys, get_network_reduction_data(full), reduced_away)
    @test target !== nothing

    PSY.add_supplemental_attribute!(sys, target, _fixed_outage())
    protected_modf = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )

    fb, tb = _arc_buses(target)
    @test fb in _retained_buses(protected_modf)
    @test tb in _retained_buses(protected_modf)

    arc_lookup = PNM.get_arc_lookup(protected_modf)
    @test haskey(arc_lookup, (fb, tb)) || haskey(arc_lookup, (tb, fb))

    outage = PSY.get_supplemental_attributes(target)[1]
    ctg = get_registered_contingencies(protected_modf)[IS.get_id(outage)]
    @test !isempty(ctg.modification.arc_modifications)
end

@testset "VirtualMODF protects monitored component declared on the outage (RTS)" begin
    sys, full, reduced_away = _rts_reduced_away_arcs()
    nrd_full = get_network_reduction_data(full)

    # Monitored branch sits on a reduced-away arc; the outaged branch can be any
    # retained branch.
    monitored = _branch_on_arcs(sys, nrd_full, reduced_away)
    @test monitored !== nothing
    outaged = nothing
    for br in PSY.get_components(PSY.ACTransmission, sys)
        br === monitored && continue
        outaged = br
        break
    end
    @test outaged !== nothing

    PSY.add_supplemental_attribute!(
        sys,
        outaged,
        _fixed_outage(; monitored = [monitored]),
    )
    vmodf = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )

    mfb, mtb = _arc_buses(monitored)
    @test mfb in _retained_buses(vmodf)
    @test mtb in _retained_buses(vmodf)
    arc_lookup = PNM.get_arc_lookup(vmodf)
    @test haskey(arc_lookup, (mfb, mtb)) || haskey(arc_lookup, (mtb, mfb))
end

@testset "VirtualMODF protects monitored branch endpoint merged by zero-impedance reduction" begin
    # `psse_14_network_reduction_test_system` has a zero-impedance branch (104, 105), and
    # the auto-applied ZeroImpedanceBranchReduction merges bus 105 into bus 104 whether or
    # not either bus is pinned. The monitored branch (102, 105) must keep an arc between
    # the merged ends of its two buses.
    sys = PSB.build_system(
        PSB.PSSEParsingTestSystems,
        "psse_14_network_reduction_test_system",
    )
    monitored = PSY.get_component(PSY.ACTransmission, sys, "BUS 102_102-BUS 105_105-i_1")
    outaged = PSY.get_component(PSY.ACTransmission, sys, "BUS 107_107-BUS 108_108-i_1")
    @test monitored !== nothing
    @test outaged !== nothing

    PSY.add_supplemental_attribute!(
        sys,
        outaged,
        _fixed_outage(; monitored = [monitored]),
    )
    vmodf = VirtualMODF(sys)

    nrd = PNM.get_network_reduction_data(vmodf)
    mfb, mtb = (PNM.get_mapped_bus_number(nrd, b) for b in _arc_buses(monitored))
    @test mfb != mtb
    @test mfb in _retained_buses(vmodf)
    @test mtb in _retained_buses(vmodf)
    arc_lookup = PNM.get_arc_lookup(vmodf)
    @test haskey(arc_lookup, (mfb, mtb)) || haskey(arc_lookup, (mtb, mfb))
end

@testset "VirtualMODF registers an outage of a zero-impedance branch" begin
    # VirtualMODF keeps the arc of an outaged branch, so the outaged jumper is not merged
    # and its outage registers as a change on its own arc.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = PSY.get_component(PSY.Line, sys, "Line3")
    PSY.set_r!(line, 0.0u"SU")
    PSY.set_x!(line, 0.0u"SU")
    outage = PSY.FixedForcedOutage(; outage_status = 1.0)
    PSY.add_supplemental_attribute!(sys, line, outage)
    # The skipped arc is the outaged jumper itself, so the skip is reported at debug level.
    vmodf = @test_logs (:debug, r"arc \(2, 3\) holds a selected branch") min_level =
        Logging.Debug match_mode = :any VirtualMODF(sys)
    contingencies = get_registered_contingencies(vmodf)
    @test haskey(contingencies, IS.get_id(outage))
    @test length(NetworkModification(contingencies[IS.get_id(outage)]).arc_modifications) ==
          1
end

@testset "An unavailable outaged branch keeps no arc, so a parallel jumper merges" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    line = PSY.get_component(PSY.Line, sys, "Line3")
    jumper = PSY.Line(;
        input_basis = u"CU",
        name = "jumper",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = PSY.get_arc(line),
        r = 0.0,
        x = 1e-6,
        b = (from = 0.0, to = 0.0),
        rating = 1.0,
        angle_limits = (min = -1.5, max = 1.5),
    )
    PSY.add_component!(sys, jumper)
    PSY.set_available!(line, false)
    PSY.add_supplemental_attribute!(sys, line, PSY.FixedForcedOutage(; outage_status = 1.0))

    plain = PNM.get_network_reduction_data(Ybus(sys))
    @test PNM.get_zero_impedance_merge_map(plain) == Dict(3 => 2)
    nrd = PNM.get_network_reduction_data(VirtualMODF(sys))
    @test PNM.get_zero_impedance_merge_map(nrd) == PNM.get_zero_impedance_merge_map(plain)
    @test isempty(PNM.get_user_kept_arcs(PNM.get_reductions(nrd)))
    @test isempty(PNM.get_user_kept_branches(PNM.get_reductions(nrd)))
    @test isempty(PNM.get_reduction_exempt_buses(PNM.get_reductions(nrd)))
    @test keys(PNM.get_bus_reduction_map(nrd)) == keys(PNM.get_bus_reduction_map(plain))
    @test PNM.get_arc_axis(nrd) == PNM.get_arc_axis(plain)
end

@testset "An outaged open switch protects its buses only when closed_switches closes it" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    switch = PSY.DiscreteControlledACBranch(nothing)
    switch.name = "open_switch"
    switch.arc = PSY.get_arc(PSY.get_component(PSY.Line, sys, "Line13"))
    switch.r = 0.01
    switch.x = 0.05
    switch.available = true
    PSY.set_branch_status!(switch, PSY.DiscreteControlledBranchStatus.OPEN)
    PSY.add_component!(sys, switch)
    PSY.add_supplemental_attribute!(
        sys,
        switch,
        PSY.FixedForcedOutage(; outage_status = 1.0),
    )

    open_rc = PNM.get_reductions(PNM.get_network_reduction_data(VirtualMODF(sys)))
    @test isempty(PNM.get_reduction_exempt_buses(open_rc))
    @test isempty(PNM.get_user_kept_arcs(open_rc))
    closed_rc = PNM.get_reductions(
        PNM.get_network_reduction_data(VirtualMODF(sys; closed_switches = [switch])),
    )
    @test PNM.get_reduction_exempt_buses(closed_rc) == Set([10, 11])
    @test PNM.get_user_kept_arcs(closed_rc) == Set([(10, 11)])
end

# Minimal capturing logger: keeps every emitted record so the assertion below can be an
# ordinary predicate over them rather than a log-pattern match. Used by the out-of-service
# no-op test.
mutable struct _CollectLogs <: Logging.AbstractLogger
    records::Vector{Tuple{Any, String}}
end
Logging.min_enabled_level(::_CollectLogs) = Logging.Debug
Logging.shouldlog(::_CollectLogs, args...) = true
Logging.catch_exceptions(::_CollectLogs) = false
function Logging.handle_message(
    l::_CollectLogs,
    level,
    message,
    _module,
    group,
    id,
    file,
    line;
    kwargs...,
)
    push!(l.records, (level, string(message)))
    return
end

@testset "VirtualMODF errors only when a transmission outage is dropped, not for generators" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    line = PSY.get_component(PSY.ACTransmission, sys, "1")
    line_outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, line, line_outage)
    gen = first(PSY.get_components(PSY.Generator, sys))
    gen_outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, gen, gen_outage)

    # A transmission outage whose arc was dropped (empty modification) MUST error.
    empty_mod = NetworkModification("dropped_line", ArcModification[])
    @test_throws IS.ConflictingInputsError PNM._validate_transmission_survived(
        sys,
        line_outage,
        empty_mod,
        Set{String}(),
    )

    # A generator-only outage with an empty modification is benign.
    @test PNM._validate_transmission_survived(sys, gen_outage, empty_mod, Set{String}()) ===
          nothing

    # A transmission outage that DID resolve to an arc modification is fine.
    real_mod = NetworkModification("real_line", [ArcModification(1, -1.0)])
    @test PNM._validate_transmission_survived(sys, line_outage, real_mod, Set{String}()) ===
          nothing
end

# First branch the reduction leaves on no map; series-map membership counts as surviving.
function _branch_off_every_map(sys, nrd)
    for br in PSY.get_components(PSY.ACTransmission, sys)
        tag, _ = PNM._resolve_branch_arc(nrd, br)
        tag in (:direct, :parallel, :series) || return br
    end
    return error(
        "No branch of this system is off every reduction map; the fixture no longer " *
        "reproduces a reduction-eliminated outage.",
    )
end

@testset "VirtualMODF: out-of-service outage is a no-op" begin
    # available = false: never entered Ybus, so a no-op.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    line = PSY.get_component(PSY.ACTransmission, sys, "1")
    PSY.set_available!(line, false)
    PSY.add_supplemental_attribute!(sys, line, _fixed_outage())

    collector = _CollectLogs(Tuple{Any, String}[])
    vmodf = Logging.with_logger(collector) do
        VirtualMODF(sys)
    end
    @test length(PNM.get_registered_contingencies(vmodf)) == 1
    # Legitimate, but not silent: the contingency screens nothing.
    @test any(
        r -> r[1] == Logging.Warn && occursin("out-of-service transmission", r[2]),
        collector.records,
    )

    # The same empty modification from an in-service branch is still rejected.
    in_service = PSY.get_component(PSY.ACTransmission, sys, "2")
    @test PSY.get_available(in_service)
    live_outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, in_service, live_outage)
    @test_throws IS.ConflictingInputsError PNM._validate_transmission_survived(
        sys,
        live_outage,
        NetworkModification("dropped", ArcModification[]),
        Set{String}(),
    )
end

@testset "VirtualMODF over a shared core rejects an outage branch reduced away" begin
    sys = PSB.build_system(PSB.PSITestSystems, "test_RTS_GMLC_sys")
    reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()]

    # A reduced-before-outages core cannot protect the branch.
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    target = _branch_off_every_map(sys, get_network_reduction_data(vptdf))
    PSY.add_supplemental_attribute!(sys, target, _fixed_outage())

    @test_throws IS.ConflictingInputsError VirtualMODF(vptdf, sys)

    # Building from the system protects the branch, so the same reductions succeed.
    protected = VirtualMODF(sys; network_reductions = reductions)
    @test !isempty(PNM.get_registered_contingencies(protected))
end

@testset "VirtualMODF tuple getindex gives a clear error for a reduced arc" begin
    # No outages on `sys`, so the reduction runs fully and `reduced_away` arcs are
    # genuinely absent from the reduced network.
    sys, _, reduced_away = _rts_reduced_away_arcs()
    base = VirtualMODF(
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )
    missing_arc = first(reduced_away)

    e = 1
    b_e = base.arc_susceptances[e]
    ctg = ContingencySpec(
        123456,
        NetworkModification("ctg", [ArcModification(e, -b_e)]),
    )
    base.contingency_cache[ctg.id] = ctg

    err = try
        base[missing_arc, ctg]
        nothing
    catch ex
        ex
    end
    @test err isa ErrorException
    @test occursin("not present in the reduced network", err.msg)
end

# --- Phase 4: numerical correctness ----------------------------------------

@testset "VirtualMODF Ward rejects an outaged branch outside the study area (RTS)" begin
    # Ward retains exactly its study area, so a contingency on a branch outside it cannot
    # survive and the specification is rejected. RTS carries forced-outage data on 120
    # branches spanning all 73 buses, so no proper subset of them is a valid study area.
    sys = PSB.build_system(PSB.PSISystems, "RTS_GMLC_DA_sys")
    bus_numbers = [PSY.get_number(x) for x in PSY.get_components(PSY.ACBus, sys)]
    # Study area = area 1 (leading digit 1), matching test_ward_reduction.jl.
    study_buses = filter(x -> digits(x)[end] == 1, bus_numbers)
    @test !isempty(study_buses)
    @test length(study_buses) < length(bus_numbers)

    @test_throws IS.ConflictingInputsError VirtualMODF(
        sys;
        network_reductions = NetworkReduction[WardReduction(study_buses)],
    )
end

@testset "VirtualMODF Ward accepts an outaged branch whose bus merges into a study bus" begin
    sys, switch =
        _c_sys14_with_switch_on_merged_bus(PSY.DiscreteControlledBranchStatus.CLOSED)
    PSY.add_supplemental_attribute!(sys, switch, _fixed_outage())
    # Bus 14 is outside the study area but merges into bus 13 inside it.
    study = [1, 2, 3, 4, 5, 6, 11, 12, 13]
    vmodf = VirtualMODF(sys; network_reductions = NetworkReduction[WardReduction(study)])
    nrd = get_network_reduction_data(vmodf)
    @test PNM.get_zero_impedance_merge_map(nrd) == Dict(14 => 13)
    @test any(br -> br === switch, PNM.get_parallel_branch_map(nrd)[(12, 13)])
    @test length(get_registered_contingencies(vmodf)) == 1

    # Bus 12 is an end of the outaged switch, so a study area without it is rejected.
    @test_throws IS.ConflictingInputsError VirtualMODF(
        sys;
        network_reductions = NetworkReduction[WardReduction(setdiff(study, [12]))],
    )
end

# Seven PV buses (bus 1 the reference) with an outaged line "O34". With `with_jumper`, O34 runs
# 3 -> 4 and a zero-impedance jumper "J54" merges bus 4 into bus 5 (both PV; the from-bus
# survives); without it, O34 runs 3 -> 5. Either way bus 5 joins only O34 and L56, so a
# degree-two reduction folds it away unless the outage protection keeps it.
function _sys_with_outaged_line_on_merged_bus(with_jumper::Bool)
    sys, buses = _mk_bus_system(7)
    arc(i, j) = (a = PSY.Arc(buses[i], buses[j]); PSY.add_component!(sys, a); a)
    for (name, i, j) in (("L12", 1, 2), ("L13", 1, 3), ("L23", 2, 3), ("L17", 1, 7),
        ("L27", 2, 7), ("L37", 3, 7), ("L56", 5, 6), ("L61", 6, 1), ("L62", 6, 2))
        _add_test_line!(sys, name, arc(i, j), 0.01, 0.1)
    end
    if with_jumper
        _add_test_line!(sys, "O34", arc(3, 4), 0.01, 0.1)
        _add_test_line!(sys, "J54", arc(5, 4), 0.0, 1e-6)
    else
        _add_test_line!(sys, "O34", arc(3, 5), 0.01, 0.1)
    end
    PSY.add_supplemental_attribute!(
        sys,
        PSY.get_component(PSY.Line, sys, "O34"),
        _fixed_outage(),
    )
    return sys
end

@testset "VirtualMODF protects an outaged branch bus that merges into a study bus" begin
    reductions = NetworkReduction[DegreeTwoReduction(), WardReduction([1, 2, 3, 5, 6])]
    for with_jumper in (false, true)
        sys = _sys_with_outaged_line_on_merged_bus(with_jumper)
        vmodf = VirtualMODF(sys; network_reductions = reductions)
        nrd = get_network_reduction_data(vmodf)
        @test PNM.get_zero_impedance_merge_map(nrd) ==
              (with_jumper ? Dict(4 => 5) : Dict{Int, Int}())
        @test sort(PNM.get_bus_axis(vmodf)) == [1, 2, 3, 5, 6]
        @test PNM.get_arc_tuple(PSY.get_component(PSY.Line, sys, "O34"), nrd) in
              PNM.get_arc_axis(nrd)
        @test length(get_registered_contingencies(vmodf)) == 1
    end
end

@testset "VirtualMODF reduced+protected matches unreduced at common buses (RTS)" begin
    # Seed the candidate set with a branch that WOULD be reduced away, so the
    # protection path is exercised numerically and not just on retained backbone
    # branches (otherwise the test could pass without the feature working).
    sys, full_no_outage, reduced_away = _rts_reduced_away_arcs()
    target = _branch_on_arcs(sys, get_network_reduction_data(full_no_outage), reduced_away)
    @test target !== nothing

    candidate = PSY.ACTransmission[target]
    for br in PSY.get_components(PSY.ACTransmission, sys)
        br === target && continue
        push!(candidate, br)
        length(candidate) >= 8 && break
    end
    for br in candidate
        PSY.add_supplemental_attribute!(sys, br, _fixed_outage())
    end

    full = VirtualMODF(sys)                                   # ground truth
    reduced = VirtualMODF(                                    # reduced + protected
        sys;
        network_reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()],
    )

    # The would-be-reduced target must have survived in the reduced network.
    tfb, ttb = _arc_buses(target)
    target_arc = haskey(PNM.get_arc_lookup(reduced), (tfb, ttb)) ? (tfb, ttb) : (ttb, tfb)
    @test haskey(PNM.get_arc_lookup(reduced), target_arc)
    target_id = IS.get_id(PSY.get_supplemental_attributes(target)[1])

    bus_lookup_full = PNM.get_bus_lookup(full)
    nrd_full = get_network_reduction_data(full)
    bus_lookup_red = PNM.get_bus_lookup(reduced)
    nrd_red = get_network_reduction_data(reduced)

    arcs_to_compare = collect(keys(PNM.get_arc_lookup(reduced)))
    buses_to_compare = collect(keys(nrd_red.bus_reduction_map))

    tested_any = false
    tested_target = false
    for br in candidate
        outage = PSY.get_supplemental_attributes(br)[1]
        id = IS.get_id(outage)
        haskey(get_registered_contingencies(full), id) || continue
        haskey(get_registered_contingencies(reduced), id) || continue
        ctg_full = get_registered_contingencies(full)[id]
        ctg_red = get_registered_contingencies(reduced)[id]
        for arc in arcs_to_compare
            haskey(PNM.get_arc_lookup(full), arc) || continue
            ix_full = PNM.get_arc_lookup(full)[arc]
            ix_red = PNM.get_arc_lookup(reduced)[arc]
            row_full = full[ix_full, ctg_full]
            row_red = reduced[ix_red, ctg_red]
            for bus in buses_to_compare
                ib_full = PNM.get_bus_index(bus, bus_lookup_full, nrd_full)
                ib_red = PNM.get_bus_index(bus, bus_lookup_red, nrd_red)
                @test isapprox(row_red[ib_red], row_full[ib_full]; atol = 1e-6)
                tested_any = true
                id == target_id && (tested_target = true)
            end
        end
    end
    @test tested_any
    # The would-be-reduced branch's own contingency was numerically validated.
    @test tested_target
end

@testset "VirtualMODF over a shared core rejects a partly eliminated outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = VirtualPTDF(sys; network_reductions = NetworkReduction[RadialReduction()])
    nrd = get_network_reduction_data(vptdf)
    eliminated = _branch_off_every_map(sys, nrd)
    surviving = first(
        br for br in PSY.get_components(PSY.ACTransmission, sys) if
        PNM._resolve_branch_arc(nrd, br)[1] === :direct
    )
    @test PSY.get_available(eliminated)

    outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, surviving, outage)
    PSY.add_supplemental_attribute!(sys, eliminated, outage)

    err = try
        VirtualMODF(vptdf, sys)
        nothing
    catch e
        e
    end
    @test err isa IS.ConflictingInputsError
    @test occursin(PSY.get_name(eliminated), sprint(showerror, err))
    @test !occursin(PSY.get_name(surviving), sprint(showerror, err))

    # An out-of-service eliminated component stays a no-op.
    PSY.set_available!(eliminated, false)
    vmodf = VirtualMODF(vptdf, sys)
    @test length(PNM.get_registered_contingencies(vmodf)) == 1
end

@testset "A component set holding an eliminated in-service component throws" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = VirtualPTDF(sys; network_reductions = NetworkReduction[RadialReduction()])
    nrd = get_network_reduction_data(vptdf)
    eliminated = _branch_off_every_map(sys, nrd)
    surviving = first(
        br for br in PSY.get_components(PSY.ACTransmission, sys) if
        PNM._resolve_branch_arc(nrd, br)[1] === :direct
    )
    @test PSY.get_available(eliminated)

    err = try
        NetworkModification(vptdf, sys, [surviving, eliminated])
        nothing
    catch e
        e
    end
    @test err isa IS.ConflictingInputsError
    @test occursin(PSY.get_name(eliminated), sprint(showerror, err))
    @test !occursin(PSY.get_name(surviving), sprint(showerror, err))

    # An out-of-service eliminated component is skipped.
    PSY.set_available!(eliminated, false)
    mod = NetworkModification(vptdf, sys, [surviving, eliminated])
    @test length(mod.arc_modifications) == 1
end

@testset "an outage holding an open switch registers" begin
    sys = _node_breaker_corridor()
    open_switch = PSY.DiscreteControlledACBranch(nothing)
    open_switch.name = "s24"
    open_switch.arc = PSY.get_arc(_transmission(sys, "L24"))
    open_switch.r = 0.0
    open_switch.x = 0.01
    open_switch.available = true
    PSY.set_branch_status!(open_switch, PSY.DiscreteControlledBranchStatus.OPEN)
    PSY.add_component!(sys, open_switch)

    line_outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, _transmission(sys, "L12"), line_outage)
    PSY.add_supplemental_attribute!(sys, open_switch, line_outage)
    switch_outage = _fixed_outage()
    PSY.add_supplemental_attribute!(sys, open_switch, switch_outage)

    collector = _CollectLogs(Tuple{Any, String}[])
    vmodf = Logging.with_logger(collector) do
        VirtualMODF(sys)
    end
    contingencies = PNM.get_registered_contingencies(vmodf)
    @test length(contingencies) == 2
    @test any(
        r -> r[1] == Logging.Warn && occursin("out-of-service transmission", r[2]),
        collector.records,
    )
    ctg = contingencies[IS.get_id(line_outage)]
    arcs = PNM.get_arc_axis(vmodf)
    @test _max_error_against_rebuild(a -> vmodf[a, ctg], arcs, PNM.get_bus_axis(vmodf),
        ["L12"]; builder = _node_breaker_corridor) < 1e-10
end

@testset "a system with only planned outages registers no contingencies" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    line = PSY.get_component(PSY.ACTransmission, sys, "1")
    PSY.add_supplemental_attribute!(sys, line, _planned_outage())
    vmodf = @test_logs (:warn, r"No unplanned outage") match_mode = :any VirtualMODF(sys)
    @test isempty(get_registered_contingencies(vmodf))
end

# c_sys14 with a dangling line from "Bus 8" to a new bus, which RadialReduction removes.
function _c_sys14_with_radial_line()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    new_bus = deepcopy(first(PSY.get_components(PSY.ACBus, sys)))
    new_bus.internal = IS.InfrastructureSystemsInternal()
    PSY.set_name!(new_bus, "TestBus")
    PSY.set_number!(new_bus, 61)
    PSY.set_base_voltage!(new_bus, 18.0)
    PSY.add_component!(sys, new_bus)
    arc = PSY.Arc(PSY.get_component(PSY.ACBus, sys, "Bus 8"), new_bus)
    PSY.add_component!(sys, arc)
    line = PSY.Line(
        "tl",
        true,
        0.0,
        0.0,
        arc,
        0.0,
        0.01,
        (from = 0.0, to = 0.0),
        100.0,
        (0.0, 0.0),
    )
    PSY.add_component!(sys, line)
    return sys, line
end

@testset "a planned outage on a radial line does not keep it; a forced outage does" begin
    reductions = () -> NetworkReduction[RadialReduction()]
    has_arc(m, fb, tb) =
        (arcs = PNM.get_arc_lookup(m); haskey(arcs, (fb, tb)) || haskey(arcs, (tb, fb)))

    sys, line = _c_sys14_with_radial_line()
    PSY.add_supplemental_attribute!(sys, line, _planned_outage())
    @test !has_arc(VirtualMODF(sys; network_reductions = reductions()), 8, 61)

    sys, line = _c_sys14_with_radial_line()
    PSY.add_supplemental_attribute!(sys, line, _fixed_outage())
    @test has_arc(VirtualMODF(sys; network_reductions = reductions()), 8, 61)
end
